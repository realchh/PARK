"""Decode and apply KV events with the installed vLLM wire types."""
from __future__ import annotations

import time

from .kv_index import KvEventIndex, MEDIUM_GPU


class KvEventSubscriber:
    def __init__(
        self,
        index: KvEventIndex,
        *,
        endpoint: str = 'tcp://127.0.0.1:5557',
        topic: str = 'kv-events',
        probe_session: str | None = None,
    ):
        self.index = index
        self.endpoint = endpoint
        self.topic = topic
        self.probe_session = probe_session
        self.saw_session_event = False
        self._socket = None
        self._decoder = None
        self._last_sequence = None

    def start(self) -> None:
        import zmq
        from msgspec.msgpack import Decoder
        from vllm.distributed.kv_events import KVEventBatch

        self._decoder = Decoder(type=KVEventBatch)
        self._socket = zmq.Context.instance().socket(zmq.SUB)
        self._socket.setsockopt(zmq.RCVHWM, 100_000)
        self._socket.subscribe(self.topic.encode())
        self._socket.connect(self.endpoint)

    def close(self) -> None:
        if self._socket is not None:
            self._socket.close(0)
            self._socket = None

    def poll(self, max_batches: int = 64) -> bool:
        """Drain KV messages on the control-loop thread."""
        if self._socket is None or self._decoder is None:
            raise RuntimeError('KV subscriber has not started')
        import zmq

        changed = False
        for _ in range(max_batches):
            try:
                topic, seq, payload = self._socket.recv_multipart(flags=zmq.NOBLOCK)
            except zmq.Again:
                break
            if topic != self.topic.encode():
                continue
            sequence = int.from_bytes(seq, 'big')
            if self._last_sequence is not None and sequence != self._last_sequence + 1:
                raise RuntimeError(f'KV event sequence gap: {self._last_sequence} -> {sequence}')
            self._last_sequence = sequence
            batch = self._decoder.decode(payload)
            changed |= self.index.apply_batch(batch.events, ts=time.monotonic())
            if not self.saw_session_event:
                session_id = self.probe_session
                gpu_session = any(
                    (session_id is None or getattr(event, 'session_id', None) == session_id)
                    and getattr(event, 'session_id', None)
                    and (getattr(event, 'medium', None) or MEDIUM_GPU) == MEDIUM_GPU
                    and getattr(event, 'block_size', 0) > 0
                    for event in batch.events
                )
                self.saw_session_event = gpu_session
            if self.probe_session is not None:
                # Probe blocks count against occupancy, but have no PARK policy session.
                self.index.drop_session(self.probe_session)
        return changed
