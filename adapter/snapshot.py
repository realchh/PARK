"""Build controller snapshots from observed vLLM prefix-cache occupancy."""
from __future__ import annotations

from dataclasses import replace

from .contract import EngineSnapshot
from .kv_index import KvEventIndex


class SnapshotBuilder:
    def __init__(
        self,
        index: KvEventIndex,
        *,
        gpu_capacity_bytes: int,
        cpu_capacity_bytes: int,
        ssd_capacity_bytes: int = 0,
        calibration_id: str = 'unconfigured',
    ):
        self.index = index
        self.gpu_capacity_bytes = gpu_capacity_bytes
        self.cpu_capacity_bytes = cpu_capacity_bytes
        self.ssd_capacity_bytes = ssd_capacity_bytes
        self.calibration_id = calibration_id
        self._last: EngineSnapshot | None = None

    def build(
        self,
        *,
        inflight_sessions: set[str],
        now: float,
        context_versions: dict[str, int],
    ) -> EngineSnapshot:
        caches = []
        for session_id in self.index.known_sessions():
            if session_id in context_versions:
                self.index.set_context_version(session_id, context_versions[session_id])
            entry = self.index.session_entry(
                session_id,
                evictable=session_id not in inflight_sessions,
                now=now,
            )
            if entry is not None:
                caches.append(entry)

        used = self.index.resident_bytes()
        # Pending action reservations stay with the controller. These bytes
        # reflect observed prefix-cache occupancy within the configured budgets.
        revision = self._last.revision if self._last is not None else 0
        snapshot = EngineSnapshot(
            revision=revision,
            gpu_free_bytes=max(0, self.gpu_capacity_bytes - used['gpu']),
            cpu_free_bytes=max(0, self.cpu_capacity_bytes - used['cpu']),
            ssd_free_bytes=max(0, self.ssd_capacity_bytes - used['ssd']),
            caches=tuple(caches),
            calibration_id=self.calibration_id,
            gpu_capacity_bytes=self.gpu_capacity_bytes,
            cpu_capacity_bytes=self.cpu_capacity_bytes,
            ssd_capacity_bytes=self.ssd_capacity_bytes,
        )
        if snapshot != self._last:
            self._last = replace(snapshot, revision=revision + 1)
        return self._last
