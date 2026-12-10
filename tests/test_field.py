import unittest

from echopairs.field.contracts import case, generate
from echopairs.field.service import audit, benchmark, block_scale, capture_quality, compare_captures, compare_numeric_after_repack, provenance, relation_history, replay


class TestField(unittest.TestCase):
    def test_local_random_replay_and_repacking(self):
        outcome = replay(69, 41, 10)
        self.assertTrue(outcome['equal'])
        self.assertEqual(outcome['runs'], 10)
        self.assertEqual(outcome['disagreements'], [])
        self.assertEqual(outcome, replay(69, 41, 10))
        self.assertNotEqual(generate(5, 91), generate(5, 92))

    def test_numeric_plans_remain_when_physical_cells_increase(self):
        result = compare_numeric_after_repack(dict(case(), batch_size=1))
        self.assertTrue(result['equal'])
        self.assertEqual(result['original'], result['repacked'])
        self.assertEqual(result['logical_clips'], 5)
        self.assertEqual(result['physical_frames'], 40)

    def test_real_benchmarks_measure_loss_and_memory(self):
        profiling = benchmark(31, 21, 2)
        self.assertEqual(profiling['observations'], 31)
        self.assertGreater(profiling['peak_bytes'], 0)
        self.assertGreater(profiling['p95_ms'], 0)
        self.assertGreater(profiling['observations_per_second'], 0)
        self.assertGreater(profiling['result']['negative_count'], 0)
        spread = block_scale(15, 21, 1)
        self.assertEqual(spread['sizes'], [15, 30])
        self.assertEqual(spread['large']['observations'], 30)

    def test_audit_output_has_witness_station_and_evidence(self):
        output = audit(case())
        self.assertEqual(output['witness_sources'], {'ridge': 1})
        self.assertEqual(output['group_sizes'], [2, 1, 1, 1])
        self.assertEqual(output['capture']['witnessed'], ['ridge-hard'])
        excluded = output['eligibility']['scope']['excluded']
        self.assertEqual(excluded['positive_alias'], ['interval-alias'])

    def test_comparison_detects_evidence_change_without_new_rows(self):
        old = case()
        old['links'][0]['observed'] = 5
        change = compare_captures({'before': old, 'after': case()})
        self.assertEqual(change['observations'], {'added': [], 'removed': [], 'revised': []})
        self.assertEqual(change['evidence_change']['changed'], ['interval-alias'])
        self.assertGreater(change['first']['diagnostics']['loss'], change['second']['diagnostics']['loss'])

    def test_station_and_alias_history_are_independent(self):
        plan = dict(case(), **{'from':'interval', 'to':'interval-alias'})
        evidence = provenance(plan)
        self.assertEqual(evidence['path']['path'], ['interval', 'interval-alias'])
        self.assertEqual(evidence['cross_station'][0]['stations'], ['deck', 'shore'])
        source = capture_quality(plan)
        self.assertEqual(source['stations']['ridge']['clip_count'], 1)
        self.assertEqual(source['equivalence_sizes'][-1], {'size': 2, 'components': 1})
        history = relation_history(dict(plan, cutoffs=[4, 3], clips=['interval-alias']))
        self.assertEqual([record['accepted_edges'] for record in history], [0, 1])

    def test_empty_sizing_is_refused(self):
        for args in ((0, 11, 2), (13, 11, 0), (20, 11, 151)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                replay(*args)
        with self.assertRaises(ValueError):
            block_scale(21000, 11, 2)
