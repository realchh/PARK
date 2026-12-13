import csv
import json
import tempfile
from pathlib import Path
import unittest

from replay_events import Config, Costs, Event, Replay, prepare
from replay_calibration import extended_points
from stress_typing import Scenario, measure, perturb


class TinyCosts:
    mib_per_token = .01

    def get(self, name, tokens):
        return tokens*{'cpu':.1,'disk':.5,'demote':.1,'write':.2,'recompute':1}[name]


class ReplayTests(unittest.TestCase):
    def test_stress_summary_distinguishes_ssd_restore_from_lost_prefix_recompute(self):
        events = [Event(0, 'request', 'a', 0, 100, 0, 100), Event(1, 'away', 'a', 1),
                  Event(2, 'request', 'a', 2, 100, 0, 100, 100),
                  Event(3, 'closed', 'a', 3), Event(4, 'request', 'a', 4, 100, 0, 100, 100)]
        result = measure(events, TinyCosts(), Config(gpu_mib=1, cpu_mib=0, ssd_mib=1),
                         'park', (0, 4))
        self.assertEqual(result['restore_ssd_requests'], 1)
        self.assertEqual(result['recompute_lost_prefix_requests'], 1)
        self.assertEqual(result['restore_ssd_total_ms'], 50)
        self.assertEqual(result['recompute_lost_prefix_total_ms'], 100)
        self.assertEqual(result['total_extra_recovery_ms'], 150)

    def test_extended_profiles_keep_contexts_and_measured_bounds_separate(self):
        root = Path(__file__).resolve().parents[1] / 'results'
        legacy, native, yarn = (Costs(root, profile) for profile in ('legacy', 'native', 'yarn-128k'))
        self.assertEqual((legacy.max_tokens, native.max_tokens, yarn.max_tokens), (16384, 32512, 130816))
        self.assertEqual(native.get('cpu', 4096), legacy.get('cpu', 4096))
        self.assertTrue(all(n.startswith('extended-full-01') for n in yarn.sources))
        self.assertEqual(yarn.first_measured_tokens['cpu'], 16384)
        self.assertAlmostEqual(yarn.get('cpu', 8192), yarn.get('cpu', 16384) / 2)
        self.assertEqual(yarn.origin_interpolations['cpu'], 1)
        with self.assertRaisesRegex(ValueError, 'no extrapolation'):
            yarn.get('recompute', 130817)

    def test_extended_loader_rejects_wrong_context_metadata(self):
        source = Path(__file__).resolve().parents[1] / 'results' / 'extended-full-01'
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            suite = root / source.name
            job = 'yarn-128k-16384-inference'
            (suite / job).mkdir(parents=True)
            (suite / 'metadata.json').write_bytes((source / 'metadata.json').read_bytes())
            meta = json.loads((source / job / 'metadata.json').read_text())
            meta['arguments']['context'] = 'native'
            (suite / job / 'metadata.json').write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, 'Context or prefix mismatch'):
                extended_points(root, 'yarn-128k')

    def test_typing_expiry_demotes_unused_ready_cache_and_never_expires_a_later_request(self):
        events = [Event(0, 'request', 'a', 0, 100, 0, 100), Event(1, 'away', 'a', 1),
                  Event(2, 'typing', 'a', 2), Event(4, 'request', 'a', 3, 100, 0, 100, 100),
                  Event(5, 'away', 'a', 4), Event(6, 'typing', 'a', 5),
                  Event(6.1, 'request', 'a', 6, 100, 0, 100, 100),
                  Event(8, 'request', 'a', 7, 100, 0, 100, 100)]
        config = Config(gpu_mib=2, cpu_mib=2, holding_price=0, typing_expiry_s=1)
        replay = Replay(TinyCosts(), config, 'park').run(events)
        self.assertEqual([r['prefix_outcome'] for r in replay.requests[1:]],
                         ['restore_cpu', 'gpu_hit', 'gpu_hit'])
        self.assertEqual(replay.metrics['prefetch_wasted'], 1)
        self.assertEqual(replay.counts['wasted_ready_prefetch_mib'], 1.)

    def test_discard_while_in_flight_releases_reservation_and_ignores_stale_completion(self):
        events = [Event(0, 'request', 'a', 0, 100, 0, 100), Event(1, 'away', 'a', 1),
                  Event(2, 'typing', 'a', 2), Event(2.001, 'typing_discarded', 'a', 3),
                  Event(3, 'request', 'a', 4, 100, 0, 100, 100)]
        replay = Replay(TinyCosts(), Config(gpu_mib=1, cpu_mib=1, holding_price=0), 'park').run(events)
        self.assertEqual(replay.requests[-1]['prefix_outcome'], 'restore_cpu')
        self.assertAlmostEqual(replay.prefetch_gpu_mib_seconds, .001)
        self.assertEqual(replay.counts['cancelled_prefetch_payload_mib'], 1.)
        self.assertEqual(replay.counts['wasted_ready_prefetch_mib'], 0.)

    def test_perturbation_preserves_requests_and_other_signals(self):
        events = [Event(0, 'request', 'a', 0, 100, 0, 100), Event(1, 'away', 'a', 1),
                  Event(70, 'typing', 'a', 2), Event(75, 'request', 'a', 3, 100, 0, 100, 100)]
        altered, counts = perturb(events, Scenario('mixed', delay_s=10, extra_fraction=1,
                                                   report_discard=True), 11)
        self.assertEqual((counts['too_late'], counts['injected'], counts['discard_events']), (1, 1, 1))
        self.assertEqual([e for e in altered if e.kind in ('request', 'away')],
                         [events[0], events[1], events[-1]])
        self.assertGreaterEqual(events[-1].time - altered[2].time, 60)
        self.assertAlmostEqual(altered[3].time - altered[2].time, 2)

    def test_curves_interpolate_but_do_not_extrapolate(self):
        c=Costs.__new__(Costs)
        from collections import Counter
        c.curves={}
        c.calls=Counter()
        c.origin_interpolations=Counter()
        c.add('cpu',{1024:10.,4096:40.})
        self.assertEqual(c.get('cpu',512),5.)
        self.assertEqual(c.get('cpu',2048),20.)
        self.assertEqual(c.origin_interpolations['cpu'],1)
        with self.assertRaises(ValueError):c.get('cpu',4097)

    def test_prefetch_hides_restore_and_accounts_for_double_residency(self):
        # Away demotes a; typing starts a 10 ms CPU restore before a returns.
        events=[Event(0,'request','a',0,100,0,100,0,100),
                Event(1,'away','a',1),Event(2,'typing','a',2),
                Event(2.1,'request','a',3,110,0,110,100,10)]
        cfg=Config(gpu_mib=2,cpu_mib=2,ssd_mib=2,holding_price=0)
        p=Replay(TinyCosts(),cfg,'park').run(events)
        self.assertEqual(p.requests[-1]['extra_recovery_proxy_ms'],0)
        self.assertEqual(p.metrics['prefetch_launched'],1)
        self.assertEqual(p.metrics['prefetch_used'],1)
        # CPU copy exists until 2.01, GPU reservation begins at 2.0.
        self.assertAlmostEqual(p.area['cpu'],1.01,places=6)
        self.assertGreater(p.area['gpu'],1.)

    def test_request_during_prefetch_waits_only_remaining_delay(self):
        events=[Event(0,'request','a',0,100,0,100), Event(1,'away','a',1),
                Event(2,'typing','a',2), Event(2.005,'request','a',3,100,0,100,100)]
        r=Replay(TinyCosts(),Config(gpu_mib=2,cpu_mib=2,holding_price=0),'park').run(events)
        self.assertAlmostEqual(r.requests[-1]['extra_recovery_proxy_ms'],5.,places=6)
        self.assertEqual(r.metrics['prefetch_used'],1)
        self.assertEqual(r.metrics['prefetch_wasted'],0)

    def test_ttl_fires_without_an_external_signal_and_shared_close_deletes(self):
        events=[Event(0,'request','a',0,100,0,100), Event(10,'request','a',1,100,0,100,100),
                Event(11,'closed','a',2),Event(12,'request','a',3,100,0,100,100)]
        r=Replay(TinyCosts(),Config(gpu_mib=2,cpu_mib=2,ttl_s=2),'ttl').run(events)
        self.assertEqual(r.requests[1]['prefix_outcome'],'restore_cpu')
        self.assertEqual(r.requests[2]['prefix_outcome'],'recompute_lost_prefix')
        self.assertAlmostEqual(r.area['gpu'],3.)

    def test_capacity_pressure_and_cancellation_keep_budgets(self):
        events=[Event(0,'request','a',0,100,0,100),Event(1,'away','a',1),
                Event(2,'typing','a',2),Event(2.001,'request','b',3,100,0,100),
                Event(3,'request','a',4,100,0,100,100)]
        r=Replay(TinyCosts(),Config(gpu_mib=1,cpu_mib=1,ssd_mib=1,holding_price=0),'park').run(events)
        self.assertLessEqual(r.metrics['gpu_peak_mib'],1.)
        self.assertLessEqual(r.metrics['cpu_peak_mib'],1.)
        self.assertGreaterEqual(r.metrics['prefetch_wasted'],1)
        self.assertEqual(r.metrics['requests'],3)

    def test_adapter_keeps_whole_sessions_and_invalidates_shrinks(self):
        columns=['time','kind','sid','append_tokens','input_tokens','output_tokens','cache_tokens','shrinks_to']
        rows=[]
        for i in range(5):
            sid=str(i)
            size=10000 if i==4 else 100
            rows.extend([[i*10,'request',sid,size,size-10,10,size,''],
                         [i*10+1,'request',sid,0,40,10,50,40]])
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'events.csv'
            with p.open('w',newline='') as f:
                w=csv.writer(f);w.writerow(columns);w.writerows(rows)
            ev,train,test,manifest=prepare(p,1024,200,42,.5)
        self.assertEqual(manifest['eligible_sessions'],4)
        self.assertEqual(len(ev),8)
        self.assertNotIn('4',train|test)
        for e in ev:
            if e.invalidation:
                self.assertEqual(e.reusable_tokens,0)
                self.assertEqual(e.new_input_tokens,e.input_tokens)
        self.assertEqual(train & test,set())

    def test_demand_source_cannot_be_evicted_while_making_gpu_room(self):
        events=[Event(0,'request','a',0,100,0,100),Event(2,'request','b',1,100,0,100),
                Event(2.5,'request','a',2,100,0,100,100),
                Event(2.6,'request','b',3,100,0,100,100)]
        r=Replay(TinyCosts(),Config(gpu_mib=1,cpu_mib=1,ssd_mib=0,ttl_s=1),'ttl').run(events)
        self.assertEqual(r.requests[2]['prefix_outcome'],'restore_cpu')
        # With no staging room for b, it is deleted rather than evicting a's restore source.
        self.assertEqual(r.requests[3]['prefix_outcome'],'recompute_lost_prefix')
        self.assertEqual(r.requests[3]['extra_recovery_proxy_ms'],100)


if __name__=='__main__':unittest.main()
