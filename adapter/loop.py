"""One serialized control loop: engine events, snapshots, actions, results."""
from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from http.client import HTTPException
import json
import threading
import time
from typing import Iterable

from .actions import ActionExecutor
from .contract import Action, EngineSnapshot, SessionEvent
from .controller_client import ControllerClient
from .engine import EngineProxy
from .kv_index import KvEventIndex
from .kv_subscriber import KvEventSubscriber
from .snapshot import SnapshotBuilder


_CONTROLLER_RPC_ERRORS = (OSError, RuntimeError, HTTPException, json.JSONDecodeError)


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
        self._admission_holds: dict[str, tuple[str, int]] = {}
        self._pending_finishes: deque[SessionEvent] = deque()
        self._finish_state_dirty = False
        self._lock = threading.RLock()

    def _next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def _build_snapshot(self) -> EngineSnapshot:
        return self.snapshots.build(
            inflight_sessions=self.engine.inflight_sessions,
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

    def _publish_snapshot(self, snapshot: EngineSnapshot) -> None:
        if snapshot.revision != self._last_posted_revision:
            self._dispatch(self.client.post_snapshot(snapshot))
            self._last_posted_revision = snapshot.revision

    def _publish_pressure(self, snapshot: EngineSnapshot) -> None:
        required = sum(size for _, size in self._admission_holds.values())
        excluded = tuple(sorted({session for session, _ in self._admission_holds.values()}))
        required = min(required, snapshot.gpu_capacity_bytes)
        self._dispatch(self.client.post_pressure('gpu', required, snapshot=snapshot, exclude_sessions=excluded))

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
            self._admission_holds.pop(request_id, None)
            self._pending_finishes.append(SessionEvent(
                session_id=session_id,
                context_version=context_version,
                sequence=self._next_seq(),
                timestamp=self.clock(),
                kind='request_finished',
                stream_id=self.stream_id,
                request_id=request_id,
            ))
            self._finish_state_dirty = True
            self._reconcile_finishes()

    def _reconcile_finishes(self) -> None:
        while self._pending_finishes:
            actions = self.client.post_engine_event(self._pending_finishes[0])
            self._pending_finishes.popleft()
            self._dispatch(actions)
        if self._finish_state_dirty:
            snapshot = self._build_snapshot()
            self._publish_snapshot(snapshot)
            self._publish_pressure(snapshot)
            self._finish_state_dirty = False

    def _tick(self, *, changed: bool = False) -> None:
        try:
            self._reconcile_finishes()
        except _CONTROLLER_RPC_ERRORS:
            # Retry the finish or pressure update before sending newer lifecycle events.
            return
        results = self.executor.progress()
        if results:
            snapshot = self._build_snapshot()
            # Post the entire terminal batch before dispatch can publish a
            # newer snapshot. Follow-up proposals remain on /actions.
            for result in results:
                self.client.post_result(result, snapshot)
            self._last_posted_revision = snapshot.revision
        elif changed:
            self._publish_snapshot(self._build_snapshot())
        self._dispatch(self.client.get_actions())

    def poll_kv_events(self, subscriber: KvEventSubscriber) -> None:
        """Apply KV events and report results under the same lock as lifecycle events."""
        with self._lock:
            self._tick(changed=subscriber.poll())

    def _finish_after_error(self, session_id: str, request_id: str, context_version: int) -> None:
        try:
            self.on_request_finished(session_id, request_id, context_version=context_version)
        except _CONTROLLER_RPC_ERRORS:
            # Preserve the request error. The pending feedback will be retried.
            pass

    @contextmanager
    def _completion(self, body: dict):
        with self._lock:
            self._reconcile_finishes()
            payload, request_id, session_id, prompt = self.engine.prepare_user_body(body)
            context_version = self.executor.context_versions.get(session_id, 0)
            try:
                self.on_request_started(session_id, request_id, context_version=context_version)
                if self.executor.eviction is not None:
                    # Reserve an upper bound until lifecycle feedback can clear the hold.
                    output_tokens = payload.get('max_tokens')
                    if type(output_tokens) is not int or output_tokens <= 0:
                        output_tokens = self.engine.max_model_len or 1
                    blocks = (len(prompt) + output_tokens + 63) // 64
                    self._admission_holds[request_id] = session_id, blocks * 64 * self.index.bytes_per_token
                    self._publish_pressure(self._build_snapshot())
            except BaseException:
                # A failed POST can still have delivered the start. Roll back
                # the request before another admission can reuse its hold.
                self._finish_after_error(session_id, request_id, context_version)
                raise
        try:
            yield payload, request_id, session_id, prompt
        except BaseException:
            self._finish_after_error(session_id, request_id, context_version)
            raise
        else:
            self.on_request_finished(session_id, request_id, context_version=context_version)

    def handle_completion(self, body: dict) -> dict:
        """Proxy a generator completion through vLLM and emit lifecycle events."""
        with self._completion(body) as (payload, request_id, session_id, prompt):
            # Inflight already marked; do not clear until on_request_finished.
            result = self.engine.forward_prepared(
                payload, request_id, session_id, prompt,
                internal=False, track_inflight=False,
            )
        return result.body

    @contextmanager
    def stream_completion(self, body: dict):
        token_ids: list[int] = []

        def frames(response):
            for line in response:
                if line.startswith(b'data:'):
                    data = line[5:].strip()
                    if data == b'[DONE]':
                        with self._lock:
                            self.engine.record_output(session_id, prompt, token_ids)
                        yield line + b'\n'
                        return
                    chunk = json.loads(data)
                    for choice in chunk.get('choices') or ():
                        if choice.get('index', 0) == 0:
                            token_ids.extend(choice.get('token_ids') or ())
                yield line
            raise RuntimeError('vLLM stream ended before [DONE]')

        with self._completion(body) as (payload, request_id, session_id, prompt):
            with self.engine.open_prepared(payload, request_id, session_id) as response:
                if response.headers.get_content_type() != 'text/event-stream':
                    raise RuntimeError('vLLM did not return a completion stream')
                yield frames(response)
