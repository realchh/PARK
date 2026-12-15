"""Controller safety and race checks; no model/torch/vLLM required."""
from dataclasses import replace
import math
import unittest

from park import ActionResult, CacheEntry, Controller, EngineSnapshot, HeuristicConfig, ParkHeuristic, SessionEvent
from park.fake_backend import FakeBackend, ManualClock


class Costs:
    def get(self, name, tokens):
        if not 0 <= tokens <= 1000:
            raise ValueError('No extrapolation.')
        return tokens * {'cpu': .1, 'disk': .5}[name]


def cache(sid='a', tier='cpu', version=0, evictable=True):
    return CacheEntry(sid, version, f'{sid}-{version}', 100, 100, frozenset({tier}), evictable)


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.clock = ManualClock()
        self.controller = Controller(Costs(), HeuristicConfig(holding_price=0), self.clock,
                                     action_timeout_s=10)

    def event(self, kind, sid='a', sequence=1, version=0, stream='activity'):
        return SessionEvent(sid, version, sequence, self.clock(), kind, stream,
                            'request-1' if kind in ('request_started', 'request_finished') else None)

    def test_extracted_heuristic_matches_original_equations(self):
        h = ParkHeuristic()
        for state, p in [('typing', .9), ('away', .03), ('awaiting', .28), ('agent_tool', .7), ('idle', .13)]:
            expected = p * math.exp(-10 / 180)
            self.assertEqual(h.probability(state, 20, 30), expected)
            self.assertEqual(h.should_prefetch(state, 20, 30, 100, 5),
                             expected * 100 > .18 * 100 + .0005 * 5 * 30)
            self.assertEqual(h.should_demote(state, 20, 30, 100, 5),
                             state == 'away' or expected * 100 < .0005 * 5 * 30)

    def test_issue_and_accept_do_not_imply_prefetch_completed(self):
        b = FakeBackend(gpu_bytes=100, cpu_bytes=100, caches=[cache()])
        self.controller.observe(b.snapshot())
        actions = self.controller.handle(self.event('typing'))
        self.assertEqual(len(actions), 1)
        action = actions[0]
        self.assertEqual(action.kind, 'prefetch')
        self.assertEqual(b.snapshot().caches[0].tiers, {'cpu'})
        self.assertEqual(self.controller.available_bytes('gpu'), 0)
        result, snapshot = b.accept(action)
        self.controller.complete(result, snapshot)
        self.assertEqual(self.controller.available_bytes('gpu'), 0)  # Not double-charged.
        self.assertEqual(self.controller.snapshot.caches[0].tiers, {'cpu'})
        result, snapshot = b.finish(action.action_id)
        self.assertEqual(self.controller.complete(result, snapshot), [])
        self.assertEqual(self.controller.snapshot.caches[0].tiers, {'cpu', 'gpu'})
        self.assertEqual(self.controller.pending_actions, ())

    def test_adapter_capabilities_skip_unsupported_actions_across_snapshots(self):
        self.controller = Controller(Costs(), HeuristicConfig(holding_price=0), self.clock,
                                     supported_actions={('prefetch', 'ssd'), ('cancel', None)})
        caches = (cache('closed', 'ssd'), cache('idle', 'gpu'), cache('a', 'ssd'))
        self.assertEqual(self.controller.observe(EngineSnapshot(1, 100, 100, 100, caches)), [])
        self.assertEqual(self.controller.handle(self.event('closed', sid='closed')), [])
        self.clock.advance(9)
        self.assertEqual(self.controller.observe(EngineSnapshot(2, 100, 100, 100, caches)), [])
        prefetch, = self.controller.handle(self.event('typing'))
        self.assertEqual((prefetch.kind, prefetch.source), ('prefetch', 'ssd'))
        cancel, = self.controller.handle(self.event('away', sequence=2))
        self.assertEqual(cancel.cancels_action_id, prefetch.action_id)
        self.assertEqual(set(self.controller.stats), {'issued_prefetch', 'issued_cancel'})

    def test_first_signal_can_predate_initial_snapshot_observation(self):
        self.clock.advance(100)
        self.controller.observe(EngineSnapshot(0, 100, 100, 0, (cache(),)))
        typing = replace(self.event('typing'), timestamp=99)
        prefetch, = self.controller.handle(typing)
        self.assertEqual((prefetch.kind, prefetch.session_id), ('prefetch', 'a'))
        self.assertEqual(self.controller.session_state('a')['signal_at'], 99)

        older_hint = replace(self.event('awaiting', stream='lifecycle'), timestamp=98)
        self.assertEqual(self.controller.handle(older_hint), [])
        self.assertEqual(self.controller.session_state('a')['policy_state'], 'typing')

    def test_reset_timestamp_still_guards_new_context_signal_order(self):
        self.controller.handle(self.event('idle'))
        self.clock.advance(100)
        self.controller.handle(self.event('reset', version=1, stream='engine'))
        self.controller.observe(EngineSnapshot(0, 100, 100, 0, (cache(version=1),)))

        older_typing = replace(self.event('typing', version=1), timestamp=99)
        self.assertEqual(self.controller.handle(older_typing), [])
        state = self.controller.session_state('a')
        self.assertEqual((state['policy_state'], state['signal_at']), ('idle', 100))

        prefetch, = self.controller.handle(self.event('typing', version=1, sequence=2))
        self.assertEqual((prefetch.kind, prefetch.context_version), ('prefetch', 1))

    def test_duplicate_out_of_order_and_future_signals(self):
        self.controller.observe(EngineSnapshot(0, 100, 100, 0, (cache(),)))
        e = self.event('typing', sequence=2)
        self.controller.handle(e)
        self.assertEqual(self.controller.handle(e), [])
        self.assertEqual(self.controller.handle(self.event('away', sequence=1)), [])
        self.assertEqual(self.controller.session_state('a')['activity'], 'typing')
        with self.assertRaises(ValueError):
            self.controller.handle(replace(e, sequence=3, timestamp=10))
        self.assertEqual(len(self.controller.pending_actions), 1)

    def test_stale_close_cannot_release_prefix_after_typing_then_idle(self):
        self.controller.observe(EngineSnapshot(0, 0, 100, 0, (cache(tier='gpu'),)))
        self.clock.advance(5)
        self.assertEqual(self.controller.handle(self.event('typing')), [])
        self.clock.advance(1)
        self.assertEqual(self.controller.handle(self.event('idle', sequence=2)), [])
        state = self.controller.session_state('a')

        stale_close = replace(self.event('closed', stream='lifecycle'), timestamp=4)
        self.assertEqual(self.controller.handle(stale_close), [])
        self.assertEqual(self.controller.session_state('a'), state)
        self.assertEqual(self.controller.pending_actions, ())
        self.assertEqual(self.controller.stats['stale_events'], 1)

        release, = self.controller.handle(self.event('closed', sequence=2, stream='lifecycle'))
        self.assertEqual((release.kind, release.source), ('release', None))

    def test_stale_close_cannot_cancel_accepted_prefetch(self):
        backend = FakeBackend(gpu_bytes=100, cpu_bytes=100, caches=[cache()])
        self.controller.observe(backend.snapshot())
        self.clock.advance(5)
        prefetch, = self.controller.handle(self.event('typing'))
        result, snapshot = backend.accept(prefetch)
        self.controller.complete(result, snapshot)

        stale_close = replace(self.event('closed', stream='lifecycle'), timestamp=4)
        self.assertEqual(self.controller.handle(stale_close), [])
        self.assertEqual(self.controller.pending_actions, (prefetch,))
        self.assertEqual(self.controller.available_bytes('gpu'), 0)
        result, snapshot = backend.finish(prefetch.action_id)
        self.assertEqual(self.controller.complete(result, snapshot), [])
        self.assertEqual(self.controller.snapshot.caches[0].tiers, {'cpu', 'gpu'})

    def test_stale_close_preserves_typing_intent_behind_gpu_pressure(self):
        backend = FakeBackend(gpu_bytes=100, cpu_bytes=100, caches=[cache()])
        self.controller.observe(backend.snapshot())
        self.assertEqual(self.controller.pressure('gpu', 100), [])
        self.clock.advance(5)
        self.assertEqual(self.controller.handle(self.event('typing')), [])

        stale_close = replace(self.event('closed', stream='lifecycle'), timestamp=4)
        self.assertEqual(self.controller.handle(stale_close), [])
        prefetch, = self.controller.pressure('gpu', 0)
        self.assertEqual((prefetch.kind, prefetch.session_id), ('prefetch', 'a'))

    def test_lifecycle_does_not_erase_activity_and_active_cache_is_protected(self):
        b = FakeBackend(gpu_bytes=100, cpu_bytes=100, caches=[cache(tier='gpu')])
        self.controller.observe(b.snapshot())
        self.controller.handle(self.event('typing'))
        self.controller.handle(self.event('request_started', stream='engine'))
        self.assertEqual(self.controller.handle(self.event('away', sequence=2)), [])
        self.assertEqual(self.controller.session_state('a')['lifecycle'], 'request_started')
        self.assertEqual(self.controller.session_state('a')['activity'], 'away')
        self.assertEqual(self.controller.pressure('gpu', 100), [])
        self.assertEqual(self.controller.handle(self.event('closed', sequence=2, stream='engine')), [])
        actions = self.controller.handle(self.event('request_finished', sequence=3, stream='engine'))
        self.assertEqual(actions[0].kind, 'demote' if actions[0].reason == 'gpu_pressure' else 'release')

    def test_pressure_waits_for_victim_completion_before_prefetch(self):
        b = FakeBackend(gpu_bytes=100, cpu_bytes=200,
                        caches=[cache(), cache('victim', 'gpu')])
        self.controller.observe(b.snapshot())
        action, = self.controller.handle(self.event('typing'))
        self.assertEqual((action.kind, action.session_id), ('demote', 'victim'))
        self.assertEqual(self.controller.available_bytes('gpu'), 0)
        result, snap = b.accept(action)
        self.controller.complete(result, snap)
        result, snap = b.finish(action.action_id)
        prefetch, = self.controller.complete(result, snap)
        self.assertEqual((prefetch.kind, prefetch.session_id), ('prefetch', 'a'))
        self.assertEqual(self.controller.available_bytes('gpu'), 0)

    def test_competing_prefetch_keeps_first_reservation_and_resident_on_tie(self):
        backend = FakeBackend(gpu_bytes=100, cpu_bytes=200, caches=[cache(), cache('b')])
        self.controller.observe(backend.snapshot())
        first, = self.controller.handle(self.event('typing', sid='b'))
        self.assertEqual(self.controller.handle(self.event('typing')), [])
        self.assertEqual(self.controller.unaccepted_actions, (first,))

        result, snap = backend.accept(first)
        self.controller.complete(result, snap)
        self.assertEqual(self.controller.tick(), [])
        self.assertEqual(self.controller.available_bytes('gpu'), 0)
        result, snap = backend.finish(first.action_id)
        self.assertEqual(self.controller.complete(result, snap), [])
        self.assertEqual(backend.caches['b', 0].tiers, {'cpu', 'gpu'})
        self.assertEqual(backend.caches['a', 0].tiers, {'cpu'})
        self.assertEqual(self.controller.pending_actions, ())

    def test_higher_priority_prefetch_waits_for_transfer_before_demoting_resident(self):
        backend = FakeBackend(gpu_bytes=100, cpu_bytes=200, caches=[cache(), cache('b')])
        self.controller.observe(backend.snapshot())
        first, = self.controller.handle(self.event('typing'))
        result, snap = backend.accept(first)
        self.controller.complete(result, snap)
        self.clock.advance(1)
        self.assertEqual(self.controller.handle(self.event('typing', sid='b')), [])

        result, snap = backend.finish(first.action_id)
        demote, = self.controller.complete(result, snap)
        self.assertEqual((demote.kind, demote.session_id), ('demote', 'a'))
        result, snap = backend.accept(demote)
        self.controller.complete(result, snap)
        result, snap = backend.finish(demote.action_id)
        second, = self.controller.complete(result, snap)
        self.assertEqual((second.kind, second.session_id), ('prefetch', 'b'))
        result, snap = backend.accept(second)
        self.controller.complete(result, snap)
        result, snap = backend.finish(second.action_id)
        self.assertEqual(self.controller.complete(result, snap), [])
        self.assertEqual(backend.caches['b', 0].tiers, {'cpu', 'gpu'})

    def test_foreground_pressure_can_still_cancel_background_prefetch(self):
        backend = FakeBackend(gpu_bytes=100, cpu_bytes=100, caches=[cache()])
        self.controller.observe(backend.snapshot())
        prefetch, = self.controller.handle(self.event('typing'))
        result, snap = backend.accept(prefetch)
        self.controller.complete(result, snap)
        cancel, = self.controller.pressure('gpu', 100)
        self.assertEqual((cancel.kind, cancel.cancels_action_id), ('cancel', prefetch.action_id))
        self.assertEqual(self.controller.available_bytes('gpu'), 0)

    def test_cancellation_does_not_refund_until_backend_confirms(self):
        b = FakeBackend(gpu_bytes=100, cpu_bytes=100, caches=[cache()])
        self.controller.observe(b.snapshot())
        prefetch, = self.controller.handle(self.event('typing'))
        result, snap = b.accept(prefetch)
        self.controller.complete(result, snap)
        cancel, = self.controller.handle(self.event('away', sequence=2))
        self.assertEqual(cancel.cancels_action_id, prefetch.action_id)
        self.assertEqual(self.controller.available_bytes('gpu'), 0)
        result, snap = b.accept(cancel)
        self.controller.complete(result, snap)
        result, snap = b.finish(cancel.action_id)
        self.controller.complete(result, snap)
        self.assertEqual(self.controller.available_bytes('gpu'), 100)
        self.assertEqual(self.controller.complete(ActionResult(prefetch.action_id, 'completed'), snap), [])

    def test_reset_and_old_completion_cannot_resurrect_new_context(self):
        b = FakeBackend(gpu_bytes=100, cpu_bytes=100, caches=[cache()])
        self.controller.observe(b.snapshot())
        prefetch, = self.controller.handle(self.event('typing'))
        result, snap = b.accept(prefetch)
        self.controller.complete(result, snap)
        cancel, = self.controller.handle(self.event('reset', sequence=0, version=1))
        # Original transfer wins the race. It is still explicitly the old context.
        result, snap = b.finish(prefetch.action_id)
        self.controller.complete(result, snap)
        self.assertEqual(self.controller.session_state('a')['context_version'], 1)
        self.assertTrue(all(c.context_version == 0 for c in self.controller.snapshot.caches))
        result, snap = b.accept(cancel)
        self.controller.complete(result, snap)
        result, snap = b.finish(cancel.action_id)
        release, = self.controller.complete(result, snap)
        self.assertEqual((release.kind, release.context_version), ('release', 0))
        self.assertEqual(self.controller.handle(self.event('typing', sequence=9, version=0)), [])

    def test_engine_ref_protection_and_failed_demote_keep_source(self):
        b = FakeBackend(gpu_bytes=100, cpu_bytes=100, caches=[cache(tier='gpu')])
        self.controller.observe(b.snapshot())
        action, = self.controller.handle(self.event('away'))
        result, snap = b.accept(action)
        self.controller.complete(result, snap)
        b.caches['a', 0] = replace(b.caches['a', 0], evictable=False)
        b.revision += 1
        result, snap = b.finish(action.action_id)
        self.assertEqual(result.status, 'rejected')
        self.assertEqual(self.controller.complete(result, snap), [])
        self.assertEqual(self.controller.snapshot.caches[0].tiers, {'gpu'})

    def test_timeout_requests_cancel_but_keeps_destination_reservation(self):
        self.controller.observe(EngineSnapshot(0, 100, 100, 0, (cache(),)))
        transfer, = self.controller.handle(self.event('typing'))
        self.clock.advance(11)
        cancel, = self.controller.tick()
        self.assertEqual(cancel.kind, 'cancel')
        self.assertEqual(self.controller.available_bytes('gpu'), 0)
        self.assertIn(transfer, self.controller.pending_actions)

    def test_release_timeout_requests_cancellation_without_refunding_gpu(self):
        self.controller.observe(EngineSnapshot(0, 0, 0, 0, (cache(tier='gpu'),)))
        release, = self.controller.pressure('gpu', 100)
        self.assertEqual(release.kind, 'release')
        self.clock.advance(9)
        self.assertEqual(self.controller.tick(), [])
        self.assertEqual(self.controller.next_deadline(), 10)
        self.clock.advance(2)
        cancel, = self.controller.tick()
        self.assertEqual((cancel.kind, cancel.reason, cancel.cancels_action_id),
                         ('cancel', 'action_timeout', release.action_id))
        self.assertEqual(self.controller.available_bytes('gpu'), 0)
        self.assertIn(release, self.controller.pending_actions)

    def test_scheduler_demotion_uses_an_existing_ssd_replica(self):
        controller = Controller(Costs(), HeuristicConfig(holding_price=0), self.clock,
                                gpu_demotion_requires_backing=True)
        entry = replace(cache(tier='gpu'), tiers=frozenset({'gpu', 'ssd'}))
        controller.observe(EngineSnapshot(0, 0, 100, 0, (entry,)))
        demote, = controller.pressure('gpu', 100)
        self.assertEqual((demote.kind, demote.source, demote.target), ('demote', 'gpu', 'ssd'))

    def test_idle_timer_emits_retain_and_explicit_release_fallback(self):
        self.controller.observe(EngineSnapshot(0, 0, 0, 0, (cache(tier='gpu'),)))
        self.clock.advance(8)
        action, = self.controller.tick()
        self.assertEqual(action.kind, 'retain')
        self.assertEqual(action.lease_until, 38)
        self.controller.complete(ActionResult(action.action_id, 'completed'), self.controller.snapshot)
        action, = self.controller.handle(self.event('away'))
        self.assertEqual(action.kind, 'release')

    def test_stale_snapshot_and_inconsistent_completion_cannot_free_reservation(self):
        self.controller.observe(EngineSnapshot(2, 100, 100, 0, (cache(),)))
        action, = self.controller.handle(self.event('typing'))
        self.assertEqual(self.controller.observe(EngineSnapshot(1, 100, 100, 0, (cache(),))), [])
        self.assertEqual(self.controller.complete(ActionResult(action.action_id, 'completed'),
                                                 EngineSnapshot(1, 100, 100, 0, (cache(),))), [])
        with self.assertRaises(ValueError):
            self.controller.complete(ActionResult(action.action_id, 'completed'), self.controller.snapshot)
        self.assertEqual(self.controller.available_bytes('gpu'), 0)
        self.assertIn(action, self.controller.pending_actions)

    def test_input_validation_and_no_future_oracle_fields(self):
        with self.assertRaises(TypeError):
            SessionEvent('a', 0, 1, 0, 'typing', signal_truth='correct')
        for kwargs in [dict(sequence=-1), dict(timestamp=float('nan')), dict(kind='future_request')]:
            values = dict(session_id='a', context_version=0, sequence=1, timestamp=0, kind='typing')
            values.update(kwargs)
            with self.assertRaises(ValueError):
                SessionEvent(**values)
        with self.assertRaises(ValueError):
            HeuristicConfig(typing_probability=1.1)

    def test_overlapping_requests_and_reset_keep_old_request_protected(self):
        self.controller.observe(EngineSnapshot(0, 0, 100, 0, (cache(tier='gpu'),)))
        self.controller.handle(self.event('request_started', stream='engine'))
        self.controller.handle(replace(self.event('request_started', sequence=2, stream='engine'),
                                       request_id='request-2'))
        self.controller.handle(self.event('request_finished', sequence=3, stream='engine'))
        self.assertTrue(self.controller.session_state('a')['active'])
        self.assertEqual(self.controller.handle(self.event('reset', version=1, sequence=0)), [])
        self.assertEqual(self.controller.pressure('gpu', 100), [])
        actions = self.controller.handle(replace(self.event('request_finished', sequence=4, stream='engine'),
                                                request_id='request-2'))
        self.assertEqual(len(actions), 1)
        self.assertEqual((actions[0].kind, actions[0].context_version), ('release', 0))
        self.assertEqual(self.controller.session_state('a')['context_version'], 1)

    def test_rejected_action_is_not_retried_on_each_tick(self):
        snapshot = EngineSnapshot(0, 100, 100, 0, (cache(),))
        self.controller.observe(snapshot)
        action, = self.controller.handle(self.event('typing'))
        self.assertEqual(self.controller.complete(ActionResult(action.action_id, 'rejected'), snapshot), [])
        self.assertEqual(self.controller.tick(), [])
        self.assertEqual(self.controller.available_bytes('gpu'), 100)

    def test_costs_and_engine_configuration_are_checked_before_mutating_snapshot(self):
        with self.assertRaisesRegex(ValueError, 'identity mismatch'):
            self.controller.observe(EngineSnapshot(0, 100, 100, 0, (cache(),), calibration_id='yarn'))
        self.assertIsNone(self.controller.snapshot)
        with self.assertRaisesRegex(ValueError, 'extrapolation'):
            self.controller.observe(EngineSnapshot(0, 100, 100, 0, (replace(cache(), tokens=1001),)))
        self.assertIsNone(self.controller.snapshot)
        self.assertEqual(self.controller.pending_actions, ())

    def test_ssd_pressure_releases_only_ssd_claim_not_gpu_copy(self):
        c = replace(cache(), tiers=frozenset({'gpu', 'ssd'}))
        b = FakeBackend(gpu_bytes=100, cpu_bytes=0, ssd_bytes=100, caches=[c])
        self.controller.observe(b.snapshot())
        action, = self.controller.pressure('ssd', 100)
        self.assertEqual((action.kind, action.source), ('release', 'ssd'))
        result, snap = b.accept(action)
        self.controller.complete(result, snap)
        result, snap = b.finish(action.action_id)
        self.controller.complete(result, snap)
        self.assertEqual(self.controller.snapshot.caches[0].tiers, {'gpu'})

    def test_gpu_demotion_preserves_destination_holds(self):
        for cpu_free, ssd_free, tiers, target in (
            (100, 200, {'gpu'}, 'ssd'),
            (200, 100, {'gpu'}, 'cpu'),
            (100, 100, {'gpu'}, None),
            (100, 100, {'gpu', 'cpu'}, 'cpu'),
            (100, 100, {'gpu', 'ssd'}, 'ssd'),
        ):
            with self.subTest(cpu_free=cpu_free, ssd_free=ssd_free, tiers=tiers):
                controller = Controller(Costs(), HeuristicConfig(holding_price=0), self.clock)
                entry = replace(cache(tier='gpu'), tiers=frozenset(tiers))
                controller.observe(EngineSnapshot(0, 0, cpu_free, ssd_free, (entry,)))
                self.assertEqual(controller.pressure('cpu', 100), [])
                self.assertEqual(controller.pressure('ssd', 100), [])
                action, = controller.handle(self.event('away'))
                self.assertEqual((action.kind, action.source, action.target),
                                 ('demote' if target else 'release', 'gpu', target))
                self.assertGreaterEqual(controller.available_bytes('cpu'), 100)
                self.assertGreaterEqual(controller.available_bytes('ssd'), 100)

    def test_cpu_demotion_preserves_ssd_hold(self):
        for ssd_free, tiers, target in (
            (100, {'cpu'}, None),
            (200, {'cpu'}, 'ssd'),
            (100, {'cpu', 'ssd'}, 'ssd'),
        ):
            with self.subTest(ssd_free=ssd_free, tiers=tiers):
                controller = Controller(Costs(), HeuristicConfig(holding_price=0), self.clock)
                entry = replace(cache(), tiers=frozenset(tiers))
                controller.observe(EngineSnapshot(0, 0, 0, ssd_free, (entry,)))
                self.assertEqual(controller.pressure('ssd', 100), [])
                action, = controller.pressure('cpu', 100)
                self.assertEqual((action.kind, action.source, action.target),
                                 ('demote' if target else 'release', 'cpu', target))
                self.assertGreaterEqual(controller.available_bytes('ssd'), 100)

    def test_gpu_demotion_accounts_for_pending_destination_reservations_and_hold(self):
        self.controller.observe(EngineSnapshot(0, 0, 200, 0,
                                              (cache(tier='gpu'), cache('b', 'gpu'))))
        self.assertEqual(self.controller.pressure('cpu', 100), [])
        first, = self.controller.handle(self.event('away'))
        self.assertEqual((first.kind, first.target), ('demote', 'cpu'))
        second, = self.controller.handle(self.event('away', sid='b'))
        self.assertEqual((second.kind, second.source), ('release', 'gpu'))
        self.assertEqual(self.controller.available_bytes('cpu'), 100)

    def test_gpu_pressure_spills_to_ssd_and_releases_an_oversized_prefix(self):
        gib = 2**30
        backend = FakeBackend(gpu_bytes=8 * gib, cpu_bytes=4 * gib, ssd_bytes=4 * gib,
                              caches=[
                                  replace(cache('a', 'gpu'), size_bytes=3 * gib),
                                  replace(cache('b', 'gpu'), size_bytes=5 * gib),
                                  replace(cache('host', 'cpu'), size_bytes=4 * gib),
                              ])
        self.controller.observe(backend.snapshot())

        spill, = self.controller.pressure('gpu', 8 * gib)
        self.assertEqual((spill.kind, spill.session_id, spill.source, spill.target),
                         ('demote', 'a', 'gpu', 'ssd'))
        result, snap = backend.accept(spill)
        self.assertEqual(result.status, 'accepted')
        self.assertEqual(self.controller.complete(result, snap), [])
        self.assertEqual(snap.gpu_free_bytes, 0)

        result, snap = backend.finish(spill.action_id)
        self.assertEqual(snap.ssd_free_bytes, gib)
        release, = self.controller.complete(result, snap)
        self.assertEqual((release.kind, release.session_id, release.source, release.reason),
                         ('release', 'b', 'gpu', 'gpu_pressure_no_backing_capacity'))
        result, snap = backend.accept(release)
        self.assertEqual(result.status, 'accepted')
        self.assertEqual(self.controller.complete(result, snap), [])
        result, snap = backend.finish(release.action_id)
        self.assertEqual(self.controller.complete(result, snap), [])
        self.assertEqual({entry.session_id: entry.tiers for entry in snap.caches},
                         {'a': {'ssd'}, 'host': {'cpu'}})

        # A missing prefix offers no restore. The engine would need to recompute it.
        self.assertEqual(self.controller.pressure('gpu', 0), [])
        self.assertEqual(self.controller.handle(self.event('typing', sid='b')), [])
        restore, = self.controller.handle(self.event('typing', sid='a'))
        self.assertEqual((restore.kind, restore.session_id, restore.source, restore.target),
                         ('prefetch', 'a', 'ssd', 'gpu'))
        result, snap = backend.accept(restore)
        self.assertEqual(result.status, 'accepted')
        self.assertEqual(self.controller.complete(result, snap), [])
        result, snap = backend.finish(restore.action_id)
        self.assertEqual(self.controller.complete(result, snap), [])
        self.assertEqual({entry.session_id: entry.tiers for entry in snap.caches},
                         {'a': {'ssd', 'gpu'}, 'host': {'cpu'}})

    def test_controller_restarts_use_distinct_action_namespaces(self):
        other = Controller(Costs(), HeuristicConfig(holding_price=0), self.clock)
        snap = EngineSnapshot(0, 100, 100, 0, (cache(),))
        self.controller.observe(snap)
        other.observe(snap)
        a, = self.controller.handle(self.event('typing'))
        b, = other.handle(self.event('typing'))
        self.assertNotEqual(a.action_id, b.action_id)

    def test_shared_cache_release_does_not_invent_freed_physical_capacity(self):
        # Two session claims share physical blocks. Engine free bytes stay zero
        # when just the first claim is released.
        a, b = cache(tier='gpu'), cache('b', 'gpu')
        self.controller.observe(EngineSnapshot(0, 0, 0, 0, (a, b)))
        first, = self.controller.pressure('gpu', 100)
        self.assertEqual(first.session_id, 'a')
        second, = self.controller.complete(ActionResult(first.action_id, 'completed'),
                                          EngineSnapshot(1, 0, 0, 0, (b,)))
        self.assertEqual(second.session_id, 'b')
        self.assertEqual(self.controller.available_bytes('gpu'), 0)

    def test_late_engine_start_still_protects_request_after_newer_lifecycle_hint(self):
        self.controller.observe(EngineSnapshot(0, 0, 100, 0, (cache(tier='gpu'),)))
        self.clock.advance(5)
        self.controller.handle(self.event('awaiting', stream='agent'))
        event = replace(self.event('request_started', stream='engine'), timestamp=4)
        self.controller.handle(event)
        self.assertTrue(self.controller.session_state('a')['active'])
        self.assertEqual(self.controller.pressure('gpu', 100), [])
        self.assertEqual(self.controller.session_state('a')['lifecycle'], 'awaiting')

    def test_core_import_has_no_ml_dependency(self):
        import subprocess
        import sys
        from pathlib import Path
        subprocess.run([sys.executable, '-c',
                        "import park, sys; assert 'torch' not in sys.modules; assert 'vllm' not in sys.modules"],
                       cwd=Path(__file__).resolve().parents[1], check=True)

    def test_foreground_capacity_is_not_reused_by_background_prefetch_until_cleared(self):
        b = FakeBackend(gpu_bytes=100, cpu_bytes=200, caches=[cache(), cache('v', 'gpu')])
        self.controller.observe(b.snapshot())
        demote, = self.controller.pressure('gpu', 100)
        self.assertEqual(self.controller.handle(self.event('typing')), [])
        result, snap = b.accept(demote)
        self.controller.complete(result, snap)
        self.assertEqual(self.controller.observe(snap), [])
        result, snap = b.finish(demote.action_id)
        self.assertEqual(self.controller.complete(result, snap), [])
        prefetch, = self.controller.pressure('gpu', 0)
        self.assertEqual((prefetch.kind, prefetch.session_id), ('prefetch', 'a'))

    def test_pressure_does_not_evict_extra_victims_while_first_move_is_pending(self):
        b = FakeBackend(gpu_bytes=200, cpu_bytes=200, caches=[cache('a', 'gpu'), cache('b', 'gpu')])
        self.controller.observe(b.snapshot())
        demote, = self.controller.pressure('gpu', 100)
        result, snap = b.accept(demote)
        self.controller.complete(result, snap)
        self.assertEqual(self.controller.observe(snap), [])
        self.assertEqual(len(self.controller.pending_actions), 1)

    def test_pressure_tries_next_victim_after_rejected_demotion(self):
        backend = FakeBackend(gpu_bytes=300, cpu_bytes=300,
                              caches=[cache(sid, 'gpu') for sid in ('a', 'b', 'c')])
        snapshot = backend.snapshot()
        self.controller.observe(snapshot)
        first, = self.controller.pressure('gpu', 100)
        self.assertEqual((first.kind, first.session_id), ('demote', 'a'))

        second, = self.controller.complete(ActionResult(first.action_id, 'rejected'), snapshot)
        self.assertEqual((second.kind, second.session_id), ('demote', 'b'))
        self.assertEqual(self.controller.tick(), [])
        self.assertEqual(self.controller.pending_actions, (second,))
        self.assertEqual(self.controller.available_bytes('gpu'), 0)

        result, snapshot = backend.accept(second)
        self.controller.complete(result, snapshot)
        result, snapshot = backend.finish(second.action_id)
        self.assertEqual(self.controller.complete(result, snapshot), [])
        self.assertEqual(self.controller.available_bytes('gpu'), 100)

    def test_pressure_tries_next_victim_after_rejected_prefetch_cancellation(self):
        backend = FakeBackend(gpu_bytes=200, cpu_bytes=200, caches=[cache(), cache('b', 'gpu')])
        self.controller.observe(backend.snapshot())
        prefetch, = self.controller.handle(self.event('typing'))
        result, snapshot = backend.accept(prefetch)
        self.controller.complete(result, snapshot)
        self.assertEqual(self.controller.handle(self.event('typing', sid='b')), [])
        cancel, = self.controller.pressure('gpu', 100)
        self.assertEqual((cancel.kind, cancel.cancels_action_id), ('cancel', prefetch.action_id))

        demote, = self.controller.complete(ActionResult(cancel.action_id, 'rejected'), snapshot)
        self.assertEqual((demote.kind, demote.session_id), ('demote', 'b'))
        self.assertEqual(self.controller.pending_actions, (prefetch, demote))

    def test_oversized_prefetch_does_not_evict_useful_gpu_residents(self):
        victim = replace(cache('v', 'gpu'), tokens=50, size_bytes=50)
        b = FakeBackend(gpu_bytes=50, cpu_bytes=100, caches=[cache(), victim])
        self.controller.observe(b.snapshot())
        self.assertEqual(self.controller.handle(self.event('typing')), [])
        self.assertEqual(self.controller.pending_actions, ())
        self.assertEqual(self.controller.stats['oversize_capacity_requests'], 1)
        with self.assertRaises(ValueError):
            self.controller.pressure('gpu', 100)

    def test_cache_key_extent_cannot_change_silently(self):
        self.controller.observe(EngineSnapshot(0, 100, 100, 0, (cache(),)))
        with self.assertRaisesRegex(ValueError, 'immutable cache_key'):
            self.controller.observe(EngineSnapshot(1, 100, 100, 0, (replace(cache(), tokens=50),)))
        self.assertEqual(self.controller.snapshot.revision, 0)

    def test_admission_snapshot_and_pressure_clear_are_atomic_for_prefetch(self):
        b = FakeBackend(gpu_bytes=100, cpu_bytes=100, caches=[cache()])
        self.controller.observe(b.snapshot())
        self.controller.pressure('gpu', 100)
        self.assertEqual(self.controller.handle(self.event('typing')), [])
        b.caches['demand', 0] = cache('demand', 'gpu', evictable=False)
        b.revision += 1
        self.assertEqual(self.controller.pressure('gpu', 0, snapshot=b.snapshot()), [])
        self.assertEqual(self.controller.available_bytes('gpu'), 0)
        self.assertEqual(self.controller.pending_actions, ())


if __name__ == '__main__':
    unittest.main()
