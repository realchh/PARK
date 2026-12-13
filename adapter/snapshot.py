"""Build EngineSnapshot values from the KV index and adapter claim overlays."""
from __future__ import annotations

from .contract import BYTES_PER_TOKEN, CacheEntry, EngineSnapshot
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
        bytes_per_token: int = BYTES_PER_TOKEN,
        block_size: int = 16,
    ):
        self.index = index
        self.gpu_capacity_bytes = gpu_capacity_bytes
        self.cpu_capacity_bytes = cpu_capacity_bytes
        self.ssd_capacity_bytes = ssd_capacity_bytes
        self.calibration_id = calibration_id
        self.bytes_per_token = bytes_per_token
        self.block_size = block_size
        self.revision = 0
        self._last: EngineSnapshot | None = None

    @property
    def last(self) -> EngineSnapshot | None:
        return self._last

    def build(
        self,
        *,
        claimed_tiers: dict[str, frozenset[str]],
        inflight_sessions: set[str],
        reserved_action_ids: frozenset[str],
        now: float,
        context_versions: dict[str, int] | None = None,
    ) -> EngineSnapshot:
        caches: list[CacheEntry] = []
        used = {'gpu': 0, 'cpu': 0, 'ssd': 0}
        for session_id in self.index.known_sessions():
            claims = claimed_tiers.get(session_id)
            if claims is not None and not claims:
                continue
            if context_versions and session_id in context_versions:
                self.index.set_context_version(session_id, context_versions[session_id])
            entry = self.index.session_entry(
                session_id,
                claimed_tiers=claims,
                evictable=session_id not in inflight_sessions,
                now=now,
            )
            if entry is None:
                continue
            caches.append(entry)
            for tier in entry.tiers:
                used[tier] += entry.size_bytes

        bytes_per_block = self.bytes_per_token * self.block_size
        # Prefer capacity accounting from configured budgets; free = capacity − claimed.
        gpu_free = max(0, self.gpu_capacity_bytes - used['gpu'])
        cpu_free = max(0, self.cpu_capacity_bytes - used['cpu'])
        ssd_free = max(0, self.ssd_capacity_bytes - used['ssd'])

        self.revision += 1
        snapshot = EngineSnapshot(
            revision=self.revision,
            gpu_free_bytes=gpu_free,
            cpu_free_bytes=cpu_free,
            ssd_free_bytes=ssd_free,
            caches=tuple(caches),
            reserved_action_ids=frozenset(reserved_action_ids),
            calibration_id=self.calibration_id,
            gpu_capacity_bytes=self.gpu_capacity_bytes,
            cpu_capacity_bytes=self.cpu_capacity_bytes,
            ssd_capacity_bytes=self.ssd_capacity_bytes,
        )
        self._last = snapshot
        return snapshot
