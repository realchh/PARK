"""ZMQ subscriber for vLLM --kv-events-config (new engine publisher)."""
from __future__ import annotations

from typing import Any, Callable

from .kv_index import KvEventIndex


class KvEventSubscriber:
    """Non-blocking drain of KVEventBatch messages into a KvEventIndex.

    Requires `zmq` and either `vllm` (preferred decoder) or a msgspec fallback.
    """

    def __init__(
        self,
        index: KvEventIndex,
        *,
        endpoint: str = 'tcp://127.0.0.1:5557',
        topic: str = 'kv-events',
    ):
        self.index = index
        self.endpoint = endpoint
        self.topic = topic
        self._ctx = None
        self._socket = None
        self._decoder = None

    def start(self) -> None:
        import zmq
        from msgspec.msgpack import Decoder

        try:
            from vllm.distributed.kv_events import KVEventBatch
        except ImportError:
            # Minimal local mirror when vllm is not on PYTHONPATH at import time.
            import msgspec

            class _Batch(msgspec.Struct, array_like=True, omit_defaults=True, gc=False):
                ts: float
                events: list[Any]

            KVEventBatch = _Batch  # type: ignore

        self._ctx = zmq.Context.instance()
        self._socket = self._ctx.socket(zmq.SUB)
        self._socket.setsockopt(zmq.RCVHWM, 100_000)
        self._socket.connect(self.endpoint)
        self._socket.subscribe(self.topic.encode() if isinstance(self.topic, str) else self.topic)
        self._decoder = Decoder(type=KVEventBatch)

    def close(self) -> None:
        if self._socket is not None:
            self._socket.close(0)
            self._socket = None

    def poll(self, max_batches: int = 64) -> bool:
        """Drain available batches. Returns True if the index changed."""
        if self._socket is None or self._decoder is None:
            raise RuntimeError('KvEventSubscriber.start() not called')
        import zmq

        changed = False
        for _ in range(max_batches):
            try:
                parts = self._socket.recv_multipart(flags=zmq.NOBLOCK)
            except zmq.Again:
                break
            if len(parts) < 3:
                continue
            batch = self._decoder.decode(parts[2])
            events = getattr(batch, 'events', ())
            ts = getattr(batch, 'ts', None)
            changed |= self.index.apply_batch(events, ts=ts)
        return changed
