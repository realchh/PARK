"""Run the PARK ↔ vLLM adapter process (new vLLM / OffloadingConnector).

Example:
  python -m adapter \\
    --controller http://127.0.0.1:8765 \\
    --vllm http://127.0.0.1:8000/v1/completions \\
    --kv-events tcp://127.0.0.1:5557 \\
    --gpu-bytes $((8*1024**3)) --cpu-bytes $((16*1024**3)) \\
    --calibration-id legacy-native-16k:deadbeef \\
    --listen 127.0.0.1:8010
"""
from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys
import threading

from .actions import ActionExecutor
from .controller_client import ControllerClient
from .engine import EngineProxy
from .eviction import EvictionMailbox
from .kv_index import KvEventIndex
from .kv_subscriber import KvEventSubscriber
from .loop import ControlLoop
from .snapshot import SnapshotBuilder


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--controller', default='http://127.0.0.1:8765')
    p.add_argument('--vllm', default='http://127.0.0.1:8000/v1/completions')
    p.add_argument('--kv-events', default='tcp://127.0.0.1:5557')
    p.add_argument('--kv-topic', default='kv-events')
    p.add_argument('--probe-session', help='Require a GPU KV event for this startup probe before replay.')
    p.add_argument('--listen', default='127.0.0.1:8010', help='Proxy bind host:port')
    p.add_argument('--gpu-bytes', type=int, required=True)
    p.add_argument('--cpu-bytes', type=int, required=True)
    p.add_argument('--ssd-bytes', type=int, default=0)
    p.add_argument('--calibration-id', required=True)
    p.add_argument('--model', default=None)
    p.add_argument('--max-model-len', type=int)
    p.add_argument('--eviction-mailbox', type=Path, help='Private directory shared with the PARK scheduler.')
    p.add_argument('--stream-id', default='engine:run-1')
    p.add_argument('--enable-kv-hints', action='store_true',
                   help='Allow retain/release via KV hints (needs Route B / engine support)')
    p.add_argument('--poll-ms', type=int, default=50)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    host, port_s = args.listen.rsplit(':', 1)
    port = int(port_s)

    client = ControllerClient(args.controller)
    status = client.status()
    if status.get('calibration_id') and status['calibration_id'] != args.calibration_id:
        print(json.dumps({
            'error': 'calibration_id mismatch',
            'controller': status.get('calibration_id'),
            'adapter': args.calibration_id,
        }), file=sys.stderr)
        return 2

    index = KvEventIndex()
    engine = EngineProxy(args.vllm, model=args.model, max_model_len=args.max_model_len,
                         enable_kv_hints=args.enable_kv_hints)
    snapshots = SnapshotBuilder(
        index,
        gpu_capacity_bytes=args.gpu_bytes,
        cpu_capacity_bytes=args.cpu_bytes,
        ssd_capacity_bytes=args.ssd_bytes,
        calibration_id=args.calibration_id,
    )
    eviction = EvictionMailbox(args.eviction_mailbox) if args.eviction_mailbox else None
    executor = ActionExecutor(index, engine, eviction=eviction)
    loop = ControlLoop(client, engine, index, snapshots, executor, stream_id=args.stream_id)

    subscriber = KvEventSubscriber(
        index, endpoint=args.kv_events, topic=args.kv_topic, probe_session=args.probe_session,
    )
    stop = threading.Event()
    subscribed = threading.Event()
    ready = threading.Event()
    failed = threading.Event()

    def background():
        try:
            subscriber.start()
            subscribed.set()
            while not stop.is_set():
                loop.poll_kv_events(subscriber)
                if subscriber.saw_session_event:
                    ready.set()
                stop.wait(args.poll_ms / 1000.0)
        except Exception as exc:
            failed.set()
            print(json.dumps({'error': f'KV control loop failed: {exc}'}), file=sys.stderr, flush=True)
        finally:
            subscriber.close()

    worker = threading.Thread(target=background, name='park-adapter-loop', daemon=True)

    class Handler(BaseHTTPRequestHandler):
        def _reply(self, status, body):
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path not in ('/health', '/ready'):
                self.send_error(404)
                return
            healthy = subscribed.is_set() and not failed.is_set()
            is_ready = healthy and ready.is_set()
            ok = is_ready if self.path == '/ready' else healthy
            self._reply(200 if ok else 503, {'healthy': healthy, 'ready': is_ready})

        def do_POST(self):
            if self.path not in ('/v1/completions', '/v1/completions/'):
                self.send_error(404)
                return
            if failed.is_set() or not subscribed.is_set() or (args.probe_session and not ready.is_set()):
                self._reply(503, {'error': 'KV control loop is unavailable'})
                return
            length = int(self.headers.get('Content-Length', '0'))
            raw = self.rfile.read(length)
            try:
                body = json.loads(raw)
                if body.get('stream') is True:
                    self._stream_completion(body)
                    return
                reply = loop.handle_completion(body)
            except Exception as exc:
                self._reply(500, {'error': str(exc)})
                return
            self._reply(200, reply)

        def _stream_completion(self, body):
            started = False
            try:
                with loop.stream_completion(body) as frames:
                    self.send_response(200)
                    self.send_header('Content-Type', 'text/event-stream')
                    self.send_header('Connection', 'close')
                    started = True
                    self.end_headers()
                    for frame in frames:
                        self.wfile.write(frame)
                        self.wfile.flush()
            except Exception as exc:
                if not started:
                    raise
                # After response headers have been sent, the client detects
                # the truncated stream via the missing [DONE] frame.
                print(json.dumps({'stream_error': str(exc)}), file=sys.stderr, flush=True)
            finally:
                self.close_connection = True

        def log_message(self, format, *args):
            pass

    print(json.dumps({
        'adapter': 'park-vllm',
        'listen': f'http://{host}:{port}/v1/completions',
        'controller': args.controller,
        'vllm': args.vllm,
        'kv_events': args.kv_events,
        'calibration_id': args.calibration_id,
        'engine': 'new-vllm-offloading',
    }), flush=True)

    try:
        with ThreadingHTTPServer((host, port), Handler) as server:
            worker.start()
            server.serve_forever(poll_interval=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        if worker.ident is not None:
            worker.join()
        executor.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
