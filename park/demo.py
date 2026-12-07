"""Run with python3 -m park.demo. Illustrative costs, no model or GPU work."""
from .controller import Controller
from .fake_backend import FakeBackend, ManualClock
from .policy import HeuristicConfig
from .types import CacheEntry, SessionEvent


class DemoCosts:
    def get(self, name, tokens):
        return tokens * {'cpu': .1, 'disk': .5}[name]


def main():
    clock = ManualClock()
    backend = FakeBackend(gpu_bytes=2**20, cpu_bytes=2**20,
                          caches=[CacheEntry('session-1', 0, 'prefix-1', 100, 2**20, frozenset({'gpu'}))])
    controller = Controller(DemoCosts(), HeuristicConfig(holding_price=0), clock)
    controller.observe(backend.snapshot())

    def finish(actions):
        while actions:
            action = actions.pop(0)
            print(action.kind, action.session_id, action.source, '->', action.target, action.reason)
            result, snapshot = backend.accept(action)
            actions += controller.complete(result, snapshot)
            if result.status == 'accepted':
                print('  accepted; source retained, destination reserved')
                result, snapshot = backend.finish(action.action_id)
                actions += controller.complete(result, snapshot)

    clock.advance(1)
    finish(controller.handle(SessionEvent('session-1', 0, 1, clock(), 'away')))
    clock.advance(1)
    finish(controller.handle(SessionEvent('session-1', 0, 2, clock(), 'typing')))
    print('Final resident tiers:', backend.snapshot().caches[0].tiers)
    print('These are fake transfers with illustrative costs, not performance measurements.')


if __name__ == '__main__':
    main()
