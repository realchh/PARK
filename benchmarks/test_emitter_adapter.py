"""Compatibility with the actual upstream emit_events.message envelope."""
import unittest

from park import Controller, EngineSnapshot, HeuristicConfig
from park.emitter_adapter import EmitterAdapter
from park.fake_backend import ManualClock


class Costs:
    def get(self, name, tokens):
        return tokens * .1


class EmitterAdapterTests(unittest.TestCase):
    def setUp(self):
        self.clock = ManualClock(50)
        self.adapter = EmitterAdapter('run-1', self.clock)
        self.body = dict(seq=3, session_id='a', kind='typing', category='activity',
                         trace_time=21359400., sent_at=1800000000.)

    def test_trace_and_wall_clocks_do_not_become_engine_timestamps(self):
        event = self.adapter.event(self.body)
        self.assertEqual(event.timestamp, 50)
        self.assertEqual(event.context_version, 0)
        self.assertEqual(event.stream_id, 'emitter:run-1')
        controller = Controller(Costs(), HeuristicConfig(holding_price=0), self.clock)
        controller.observe(EngineSnapshot(0, 100, 100, 0))
        self.assertEqual(controller.handle(event), [])  # No invented cache from a signal.
        self.assertEqual(controller.session_state('a')['activity'], 'typing')

    def test_context_resolver_is_explicit(self):
        adapter = EmitterAdapter('run-1', self.clock, lambda sid, t: 2 if t >= 200 else 0)
        self.assertEqual(adapter.event(self.body).context_version, 2)
        self.assertEqual(adapter.event({**self.body, 'trace_time': 100}).context_version, 0)

    def test_reject_oracle_fields_and_malformed_envelopes(self):
        for changes in [dict(signal_truth='correct'), dict(category='lifecycle'),
                        dict(seq=-1), dict(trace_time=float('nan')), dict(provider_cached_tokens=100)]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.adapter.event({**self.body, **changes})

    def test_upstream_emitter_envelope_when_available(self):
        try:
            from emit_events import Signal, message
        except ImportError:
            self.skipTest('Emitter is on upstream main until branch integration is approved.')
        body = message(2, Signal(10., 'a', 'typing'))
        body['sent_at'] = 100.
        event = self.adapter.event(body)
        self.assertEqual((event.session_id, event.sequence, event.kind), ('a', 2, 'typing'))


if __name__ == '__main__':
    unittest.main()
