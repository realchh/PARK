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
import sys
import threading
import time

from .actions import ActionExecutor
from .controller_client import ControllerClient
from .engine import EngineProxy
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
    p.add_argument('--listen', default='127.0.0.1:8010', help='Proxy bind host:port')
    p.add_argument('--gpu-bytes', type=int, required=True)
    p.add_argument('--cpu-bytes', type=int, required=True)
    p.add_argument('--ssd-bytes', type=int, default=0)
    p.add_argument('--calibration-id', required=True)
    p.add_argument('--model', default=None)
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
    engine = EngineProxy(args.vllm, model=args.model, enable_kv_hints=args.enable_kv_hints)
    snapshots = SnapshotBuilder(
        index,
        gpu_capacity_bytes=args.gpu_bytes,
        cpu_capacity_bytes=args.cpu_bytes,
        ssd_capacity_bytes=args.ssd_bytes,
        calibration_id=args.calibration_id,
    )
    executor = ActionExecutor(index, engine)
    loop = ControlLoop(client, engine, index, snapshots, executor, stream_id=args.stream_id)

    subscriber = KvEventSubscriber(index, endpoint=args.kv_events, topic=args.kv_topic)
    try:
        subscriber.start()
    except Exception as exc:
        print(json.dumps({'warning': f'KV subscriber not started: {exc}'}), flush=True)
        subscriber = None

    stop = threading.Event()

    def background():
        while not stop.is_set():
            changed = False
            if subscriber is not None:
                try:
                    changed = subscriber.poll()
                except Exception as exc:
                    print(json.dumps({'kv_poll_error': str(exc)}), flush=True)
            if changed:
                loop.on_kv_index_changed()
            else:
                loop.tick()
            time.sleep(args.poll_ms / 1000.0)

    worker = threading.Thread(target=background, name='park-adapter-loop', daemon=True)
    worker.start()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path not in ('/v1/completions', '/v1/completions/'):
                self.send_error(404)
                return
            length = int(self.headers.get('Content-Length', '0'))
            raw = self.rfile.read(length)
            try:
                body = json.loads(raw)
                reply = loop.handle_completion(body)
                data = json.dumps(reply).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            except Exception as exc:
                err = json.dumps({'error': str(exc)}).encode()
                self.send_response(500)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(err)))
                self.end_headers()
                self.wfile.write(err)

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
            server.serve_forever(poll_interval=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        if subscriber is not None:
            subscriber.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
