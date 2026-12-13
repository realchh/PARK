from dataclasses import replace
import unittest

from replay_events import Config, Event, Replay
from stress_latency import SCENARIOS, Scenario, perturb
from park import Controller, EngineSnapshot, HeuristicConfig, ParkHeuristic, SessionEvent
from park.fake_backend import ManualClock
from test_controller import Costs, cache
from test_replay import TinyCosts


def session(sid, start, row):
    return [Event(start, 'request', sid, row, 100, 0, 100), Event(start + 5, 'agent_tool', sid, row + 1),
            Event(start + 20, 'awaiting', sid, row + 2), Event(start + 40, 'typing', sid, row + 3),
            Event(start + 60, 'request', sid, row + 4, 100, 0, 100, 100), Event(start + 61, 'away', sid, row + 5),
            Event(start + 200, 'closed', sid, row + 6)]


EVENTS = sorted(session('a', 0, 0) + session('b', 1, 10), key=lambda e: (e.time, e.row))
REQUESTS = [e for e in EVENTS if e.kind == 'request']


class LatencyTests(unittest.TestCase):
    def test_clean_scenario_is_identity(self):
        altered, counts = perturb(EVENTS, Scenario('clean'), 0)
        self.assertEqual(altered, EVENTS)
        self.assertEqual(counts['original_signals'], 10)
        self.assertEqual(sum(v for k, v in counts.items() if k != 'original_signals'), 0)

    def test_every_scenario_preserves_requests_and_window(self):
        for scenario in SCENARIOS:
            for seed in (1, 2):
                altered, _ = perturb(EVENTS, scenario, seed)
                self.assertEqual([e for e in altered if e.kind == 'request'], REQUESTS, scenario.name)
                self.assertTrue(all(EVENTS[0].time <= e.time <= EVENTS[-1].time for e in altered), scenario.name)
                self.assertEqual(altered, sorted(altered, key=lambda e: (e.time, e.row)), scenario.name)

    def test_fixed_delay_discards_hints_that_reach_their_request(self):
        altered, counts = perturb(EVENTS, Scenario('typing_30s', delay_s=30., delayed=('typing',)), 0)
        self.assertNotIn('typing', [e.kind for e in altered])  # 40 + 30 >= 60 for both sessions.
        self.assertEqual(counts['too_late'], 2)
        altered, counts = perturb(EVENTS, Scenario('typing_10s', delay_s=10., delayed=('typing',)), 0)
        self.assertEqual([e.time for e in altered if e.kind == 'typing'], [50, 51])
        self.assertEqual((counts['delayed'], counts['too_late']), (2, 0))

    def test_deliver_late_keeps_hint_after_its_request(self):
        altered, counts = perturb(EVENTS, Scenario('late', delay_s=30., delayed=('typing',), late='deliver'), 0)
        self.assertEqual([e.time for e in altered if e.kind == 'typing'], [70, 71])
        self.assertEqual(counts['late_delivered'], 2)

    def test_signal_past_the_window_never_arrives(self):
        altered, counts = perturb(EVENTS, Scenario('closed_1s', delay_s=1., delayed=('closed',)), 0)
        self.assertEqual([e.sid for e in altered if e.kind == 'closed'], ['a'])  # a's arrives at the window end; b's would be after it.
        self.assertEqual(counts['too_late'], 1)

    def test_overtaken_signal_is_counted_and_dropped_only_when_asked(self):
        # Awaiting is delayed past typing, so it arrives after a newer signal from its session.
        accept = Scenario('reorder', delay_s=25., delayed=('awaiting',))
        altered, counts = perturb(EVENTS, accept, 0)
        self.assertEqual([e.kind for e in altered if e.sid == 'a'][:5],
                         ['request', 'agent_tool', 'typing', 'awaiting', 'request'])
        self.assertEqual((counts['reordered'], counts['dropped_stale']), (2, 0))
        altered, counts = perturb(EVENTS, replace(accept, stale='drop'), 0)
        self.assertNotIn('awaiting', [e.kind for e in altered])
        self.assertEqual((counts['reordered'], counts['dropped_stale']), (2, 2))

    def test_ablation_removes_only_unkept_signals(self):
        altered, counts = perturb(EVENTS, Scenario('only_typing', kept=('typing', 'closed')), 0)
        self.assertEqual({e.kind for e in altered}, {'request', 'typing', 'closed'})
        self.assertEqual(counts['removed'], 6)

    def test_jitter_is_seeded(self):
        scenario = Scenario('jitter', jitter='exponential', jitter_s=5.)
        self.assertEqual(perturb(EVENTS, scenario, 7), perturb(EVENTS, scenario, 7))
        self.assertNotEqual(perturb(EVENTS, scenario, 7)[0], perturb(EVENTS, scenario, 8)[0])

    def test_invalid_scenarios_are_rejected(self):
        for bad in (dict(jitter='normal'), dict(delay_s=-1.), dict(stale='keep'), dict(kept=('request',))):
            with self.assertRaises(ValueError):
                Scenario('bad', **bad)


class TriageTests(unittest.TestCase):
    def resolve(self, rule, activity, activity_at, lifecycle, lifecycle_at, now=100):
        return ParkHeuristic(HeuristicConfig(triage=rule)).triage(activity, activity_at, lifecycle, lifecycle_at, now)

    def test_latest_keeps_newest_and_ties_go_to_lifecycle(self):
        self.assertEqual(self.resolve('latest', 'typing', 10, 'awaiting', 20), ('awaiting', 20))
        self.assertEqual(self.resolve('latest', 'typing', 20, 'awaiting', 10), ('typing', 20))
        self.assertEqual(self.resolve('latest', 'away', 20, 'agent_tool', 20), ('agent_tool', 20))

    def test_priority_overrides_only_listed_pairs(self):
        self.assertEqual(self.resolve('priority', 'typing', 10, 'awaiting', 20), ('typing', 10))
        self.assertEqual(self.resolve('priority', 'away', 10, 'awaiting', 20), ('away', 10))
        self.assertEqual(self.resolve('priority', 'away', 20, 'agent_tool', 10), ('agent_tool', 10))
        self.assertEqual(self.resolve('priority', 'typing', 10, 'agent_tool', 20), ('agent_tool', 20))

    def test_combine_keeps_higher_decayed_probability(self):
        self.assertEqual(self.resolve('combine', 'away', 20, 'agent_tool', 10), ('agent_tool', 10))
        self.assertEqual(self.resolve('combine', 'typing', 10, 'awaiting', 20), ('typing', 10))

    def test_newer_request_or_close_always_wins(self):
        for rule in ('priority', 'combine'):
            self.assertEqual(self.resolve(rule, 'typing', 10, 'request_started', 20), ('idle', 20))
            self.assertEqual(self.resolve(rule, 'typing', 10, 'closed', 20), ('closed', 20))
            self.assertEqual(self.resolve(rule, 'typing', 30, 'request', 20), ('typing', 30))

    def test_tool_loop_keeps_agent_tool_through_the_tool_result_request(self):
        h = ParkHeuristic(HeuristicConfig(triage='tool_loop'))
        self.assertEqual(h.tool_round('agent_tool', 'request_started'), 'agent_tool')
        self.assertEqual(h.tool_round('agent_tool', 'reset'), 'reset')
        self.assertEqual(h.tool_round('awaiting', 'request'), 'request')
        self.assertEqual(ParkHeuristic().tool_round('agent_tool', 'request'), 'request')
        self.assertEqual(h.triage('typing', 10, 'awaiting', 20, 100), ('awaiting', 20))  # Otherwise latest.

    def test_replay_tool_loop_survives_request(self):
        events = [Event(0, 'request', 'a', 0, 100, 0, 100), Event(10, 'agent_tool', 'a', 1),
                  Event(10, 'request', 'a', 2, 100, 0, 100, 100), Event(15, 'awaiting', 'a', 3),
                  Event(20, 'request', 'a', 4, 100, 0, 100, 100)]
        for rule, expected in (('latest', ('idle', 10)), ('tool_loop', ('agent_tool', 10))):
            run = Replay(TinyCosts(), Config(gpu_mib=10, triage=rule), 'park')
            run.run(events[:3])
            self.assertEqual((run.cache['a'].state, run.cache['a'].signal_at), expected, rule)
        run = Replay(TinyCosts(), Config(gpu_mib=10, triage='tool_loop'), 'park')
        run.run(events)
        self.assertEqual(run.cache['a'].state, 'idle')  # Awaiting ended the loop before the last request.

    def test_controller_tool_loop_is_independent_of_arrival_order(self):
        def final_state(rule, kinds):
            clock = ManualClock()
            controller = Controller(Costs(), HeuristicConfig(holding_price=0, triage=rule), clock)
            controller.observe(EngineSnapshot(0, 100, 100, 0, (cache(),)))
            for sequence, (kind, stream) in enumerate(kinds, 1):
                controller.handle(SessionEvent('a', 0, sequence, clock(), kind, stream,
                                               'r1' if kind.startswith('request') else None))
                clock.advance(1)
            return controller._sessions['a'].policy_state
        hint_first = [('agent_tool', 'emitter'), ('request_started', 'engine'), ('request_finished', 'engine')]
        hint_second = [('request_started', 'engine'), ('agent_tool', 'emitter'), ('request_finished', 'engine')]
        self.assertEqual({final_state('latest', k) for k in (hint_first, hint_second)}, {'idle'})
        self.assertEqual({final_state('tool_loop', k) for k in (hint_first, hint_second)}, {'agent_tool'})

    def test_unknown_rule_is_rejected(self):
        with self.assertRaises(ValueError):
            HeuristicConfig(triage='newest')

    def test_replay_applies_rule_to_both_channels(self):
        events = [Event(0, 'request', 'a', 0, 100, 0, 100), Event(10, 'typing', 'a', 1),
                  Event(20, 'awaiting', 'a', 2)]
        states = {}
        for rule in ('latest', 'priority'):
            run = Replay(TinyCosts(), Config(gpu_mib=10, triage=rule), 'park')
            run.run(events)
            states[rule] = (run.cache['a'].state, run.cache['a'].signal_at)
        self.assertEqual(states, {'latest': ('awaiting', 20), 'priority': ('typing', 10)})

    def test_controller_applies_rule_to_both_channels(self):
        states = {}
        for rule in ('latest', 'priority'):
            clock = ManualClock()
            controller = Controller(Costs(), HeuristicConfig(holding_price=0, triage=rule), clock)
            controller.observe(EngineSnapshot(0, 100, 100, 0, (cache(),)))
            controller.handle(SessionEvent('a', 0, 1, clock(), 'typing', 'activity'))
            clock.advance(5)
            controller.handle(SessionEvent('a', 0, 1, clock(), 'awaiting', 'lifecycle'))
            session = controller._sessions['a']
            states[rule] = (session.policy_state, session.signal_at)
        self.assertEqual(states, {'latest': ('awaiting', 5), 'priority': ('typing', 0)})


if __name__ == '__main__':
    unittest.main()
