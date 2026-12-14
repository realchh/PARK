"""Loopback-only prototype controller endpoint for emitter/adapter integration.

Run python3 -m park.receiver --run-id my-run. No inference or fake cache is
created here: the engine adapter must report snapshots and execute proposals.
"""
import argparse
from dataclasses import asdict
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import sys

from .controller import Controller
from .emitter_adapter import EmitterAdapter
from .types import ActionResult, CacheEntry, EngineSnapshot, SessionEvent


def decode_snapshot(payload):
    if not isinstance(payload, dict):
        raise ValueError('Snapshot must be a JSON object.')
    fields = dict(payload)
    fields['caches'] = tuple(CacheEntry(**c) for c in fields.get('caches', ()))
    return EngineSnapshot(**fields)


class Router:
    """Transport-independent routing, tested without opening a network socket."""
    def __init__(self, controller, run_id, context_at=None):
        self.controller = controller
        self.emitter = EmitterAdapter(run_id, controller.clock, context_at)

    def dispatch(self, method, path, payload=None):
        c = self.controller
        if method == 'GET' and path == '/status':
            return {'calibration_id': c.calibration_id,
                    'calibration_profile': getattr(c.costs, 'profile', None),
                    'model_revision': getattr(c.costs, 'revision', None),
                    'max_calibrated_tokens': getattr(c.costs, 'max_tokens', None),
                    'engine_snapshot_revision': c.snapshot.revision if c.snapshot else None,
                    'gpu_cache_held_bytes': (c.snapshot.gpu_capacity_bytes - c.snapshot.gpu_free_bytes
                                             if c.snapshot and c.snapshot.gpu_capacity_bytes is not None else None),
                    'pending_actions': len(c.pending_actions), 'stats': dict(c.stats)}
        if method == 'GET' and path == '/engine/snapshot':
            entries = c.snapshot.caches if c.snapshot is not None else ()
            return {'caches': [{**asdict(entry), 'tiers': sorted(entry.tiers)} for entry in entries]}
        if method == 'GET' and path == '/actions':
            return {'actions': [asdict(a) for a in c.unaccepted_actions]}
        if method != 'POST' or not isinstance(payload, dict):
            raise ValueError('Unknown endpoint or invalid JSON object.')
        if path == '/events':
            actions = c.handle(self.emitter.event(payload))
        elif path == '/engine/events':
            if payload.get('kind') not in ('request_started', 'request_finished', 'reset'):
                raise ValueError('Engine events must be request lifecycle or context resets.')
            actions = c.handle(SessionEvent(**payload))
        elif path == '/engine/snapshot':
            actions = c.observe(decode_snapshot(payload))
        elif path == '/engine/results':
            result = dict(payload)
            snapshot = result.pop('snapshot', None)
            actions = c.complete(ActionResult(**result), decode_snapshot(snapshot) if snapshot is not None else None)
        elif path == '/engine/pressure':
            pressure = dict(payload)
            if pressure.get('snapshot') is not None:
                pressure['snapshot'] = decode_snapshot(pressure['snapshot'])
            actions = c.pressure(**pressure)
        else:
            raise ValueError('Unknown controller endpoint.')
        return {'actions': [asdict(a) for a in actions]}


class ControllerServer(HTTPServer):
    def __init__(self, address, router):
        self.router = router
        super().__init__(address, Handler)

    def service_actions(self):
        # Timers continue while HTTP is idle; issued actions remain pollable until accepted.
        self.router.controller.tick()


class Handler(BaseHTTPRequestHandler):
    timeout = 5  # StreamRequestHandler applies this before reading the request line.

    def _reply(self, status, value):
        data = json.dumps(value).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        try:
            self._reply(200, self.server.router.dispatch('GET', self.path))
        except (ValueError, TypeError, KeyError) as exc:
            self._reply(400, {'error': str(exc)})

    def do_POST(self):
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 < length <= 1024**2:
                raise ValueError('JSON body must contain 1 through 1048576 bytes.')
            payload = json.loads(self.rfile.read(length))
            result = self.server.router.dispatch('POST', self.path, payload)
        except (ValueError, TypeError, KeyError, TimeoutError) as exc:
            self._reply(400, {'error': str(exc)})
            return
        self._reply(200, result)

    def log_message(self, format, *args):
        pass


def main(argv=None):
    # Use the same validated cost curves as logical replay.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'benchmarks'))
    from replay_events import Costs, PROFILES

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-id', required=True, help='Unique namespace for this emitter run.')
    p.add_argument('--port', type=int, default=8765)
    p.add_argument('--calibration-root', type=Path, default=Path('results'),
                   help='Directory containing characterization results.')
    p.add_argument('--profile', choices=PROFILES, default='legacy')
    p.add_argument('--max-prefix-tokens', type=int,
                   help='Reject startup when the planned replay cap exceeds the measured curve.')
    a = p.parse_args(argv)
    if not 0 <= a.port <= 65535:
        p.error('Port must be between zero and 65535.')
    try:
        costs = Costs(a.calibration_root, a.profile)
    except (OSError, ValueError) as exc:
        p.error(f'Could not load calibration profile {a.profile}: {exc}')
    if a.max_prefix_tokens is not None and not 0 < a.max_prefix_tokens <= costs.max_tokens:
        p.error(f'Profile {a.profile} supports at most {costs.max_tokens:,} prefix tokens.')
    profile_id = 'legacy-native-16k' if a.profile == 'legacy' else a.profile
    digest = hashlib.sha256(json.dumps(costs.sources, sort_keys=True).encode()).hexdigest()[:16]
    identity = f'{profile_id}:{digest}'
    controller = Controller(costs, calibration_id=identity)
    router = Router(controller, a.run_id)
    with ControllerServer(('127.0.0.1', a.port), router) as server:
        print(json.dumps({'url': f'http://127.0.0.1:{server.server_port}/events',
                          'run_id': a.run_id, 'calibration_id': identity,
                          'calibration_profile': a.profile,
                          'max_calibrated_tokens': costs.max_tokens,
                          'mode': 'signals accepted; engine feedback/execution must be provided by adapter'}), flush=True)
        try:
            server.serve_forever(poll_interval=.1)
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
