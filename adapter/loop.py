"""One serialized control loop: engine events, snapshots, actions, results."""
from __future__ import annotations

import threading
import time
from typing import Iterable

from .actions import ActionExecutor
from .contract import Action, SessionEvent
from .controller_client import ControllerClient
from .engine import EngineProxy
from .kv_index import KvEventIndex
from .snapshot import SnapshotBuilder


class ControlLoop:
    """Serialized PARK ↔ vLLM glue. All public methods take ``self._lock``."""

    def __init__(
        self,
        client: ControllerClient,
        engine: EngineProxy,
        index: KvEventIndex,
        snapshots: SnapshotBuilder,
        executor: ActionExecutor,
        *,
        stream_id: str = 'engine:run-1',
        clock=time.monotonic,
    ):
        self.client = client
        self.engine = engine
        self.index = index
        self.snapshots = snapshots
        self.executor = executor
        self.stream_id = stream_id
        self.clock = clock
        self._seq = 0
        self._last_posted_revision = 0
        self._lock = threading.RLock()

    def _next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def _build_snapshot(self):
        return self.snapshots.build(
            claimed_tiers=self.executor.claimed_tiers,
            inflight_sessions=self.engine.inflight_sessions,
            reserved_action_ids=self.executor.reservations(),
            now=self.clock(),
            context_versions=self.executor.context_versions,
        )

    def _dispatch(self, actions: Iterable[Action]) -> None:
        """Accept new proposals; report accepted/rejected. Dedup is in the executor."""
        for action in actions:
            result = self.executor.accept(action)
            if result.status == 'accepted':
                self.client.post_result(result)
            else:
                self.client.post_result(result, self._build_snapshot())

    def publish_snapshot(self, *, force: bool = False):
        with self._lock:
            snapshot = self._build_snapshot()
            if not force and snapshot.revision == self._last_posted_revision:
                return snapshot
            self._last_posted_revision = snapshot.revision
            self._dispatch(self.client.post_snapshot(snapshot))
            return snapshot

    def on_request_started(self, session_id: str, request_id: str, *, context_version: int = 0) -> None:
        with self._lock:
            self.executor.context_versions[session_id] = context_version
            self.engine.mark_inflight(request_id, session_id, internal=False)
            event = SessionEvent(
                session_id=session_id,
                context_version=context_version,
                sequence=self._next_seq(),
                timestamp=self.clock(),
                kind='request_started',
                stream_id=self.stream_id,
                request_id=request_id,
            )
            self._dispatch(self.client.post_engine_event(event))

    def on_request_finished(self, session_id: str, request_id: str, *, context_version: int = 0) -> None:
        with self._lock:
            self.engine.clear_inflight(request_id)
            event = SessionEvent(
                session_id=session_id,
                context_version=context_version,
                sequence=self._next_seq(),
                timestamp=self.clock(),
                kind='request_finished',
                stream_id=self.stream_id,
                request_id=request_id,
            )
            self._dispatch(self.client.post_engine_event(event))
            snapshot = self._build_snapshot()
            self._last_posted_revision = snapshot.revision
            self._dispatch(self.client.post_snapshot(snapshot))
            self._dispatch(self.client.post_pressure('gpu', 0, snapshot=snapshot))

    def poll_actions(self) -> None:
        with self._lock:
            self._dispatch(self.client.get_actions())

    def tick(self) -> None:
        """Complete pending actions and push terminal results with a fresh snapshot."""
        with self._lock:
            results = self.executor.progress()
            if results:
                snapshot = self._build_snapshot()
                self._last_posted_revision = snapshot.revision
                for result in results:
                    self._dispatch(self.client.post_result(result, snapshot))
            self._dispatch(self.client.get_actions())

    def handle_completion(self, body: dict) -> dict:
        """Proxy a generator completion through vLLM and emit lifecycle events."""
        payload, request_id, session_id, prompt = self.engine.prepare_user_body(body)
        context_version = self.executor.context_versions.get(session_id, 0)
        self.on_request_started(session_id, request_id, context_version=context_version)
        try:
            # Inflight already marked; do not clear until on_request_finished.
            result = self.engine.forward_prepared(
                payload, request_id, session_id, prompt,
                internal=False, track_inflight=False,
            )
        except Exception:
            self.on_request_finished(session_id, request_id, context_version=context_version)
            raise
        self.on_request_finished(session_id, request_id, context_version=context_version)
        self.tick()
        return result.body

    def on_kv_index_changed(self) -> None:
        """Call after draining KV events so residency claims and snapshots refresh."""
        with self._lock:
            for session_id in self.index.known_sessions():
                self.executor.ensure_claims_from_physical(session_id)
            snapshot = self._build_snapshot()
            self._last_posted_revision = snapshot.revision
            self._dispatch(self.client.post_snapshot(snapshot))
            results = self.executor.progress()
            if results:
                snapshot = self._build_snapshot()
                self._last_posted_revision = snapshot.revision
                for result in results:
                    self._dispatch(self.client.post_result(result, snapshot))
            self._dispatch(self.client.get_actions())
