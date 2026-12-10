import copy
import unittest

from echopairs.field.contracts import case
from echopairs.plans.contracts import restore
from echopairs.plans.service import candidate_effects, compare_subsets, compose, dry_run_payload, evaluate_curve, prepare, schedules, score_margins, select, timeline


class TestPlans(unittest.TestCase):
    def setUp(self):
        self.payload = case()

    def test_licensed_alias_does_not_enter_denominator(self):
        result = prepare(self.payload)
        scope = result['scope']
        self.assertEqual(scope['excluded'], {'positive_alias': ['interval-alias']})
        self.assertEqual(result['diagnostics']['keys'], ['ridge-hard', 'marina-easy'])
        self.assertLess(result['diagnostics']['loss'], 0.4)
        self.assertEqual(scope['positive']['score'], 2)
        self.assertEqual(restore(scope).checksum, result['checksum'])

    def test_scope_unchanged_by_physical_repacking(self):
        original = prepare(case(cut=1, padding=4))
        prepared = case(cut=5, padding=2)
        prepared['observations']['samples'].reverse()
        compared = prepare(prepared)
        self.assertEqual(original['checksum'], compared['checksum'])
        self.assertEqual(original['diagnostics'], compared['diagnostics'])
        self.assertEqual(original['scope'], compared['scope'])

    def test_no_illegal_duplicate_candidate_choices(self):
        scope = compose(self.payload)
        selected = select(scope, ['marina-easy','ridge-hard','marina-easy'])
        self.assertEqual([row.key for row in selected], ['ridge-hard', 'marina-easy'])
        for malformed in ('ridge-hard', [None], ['interval-alias']):
            with self.subTest(malformed=malformed), self.assertRaises(ValueError):
                select(scope, malformed)

    def test_evidence_varying_cutoff_changes_pool_and_loss(self):
        changes = timeline(dict(self.payload, cutoffs=[4, 3, 4]))
        self.assertEqual([stage['cutoff'] for stage in changes], [3, 4])
        before, after = changes
        self.assertEqual(before['candidates'][0], 'interval-alias')
        self.assertEqual(after['candidates'][0], 'ridge-hard')
        self.assertGreater(before['loss'], 2)
        self.assertLess(after['loss'], 0.4)

    def test_subsets_make_training_tradeoff_visible(self):
        left = ['marina-easy']
        right = ['ridge-hard']
        observed = compare_subsets(dict(self.payload, left=left, right=right))
        self.assertEqual(observed['entering'], right)
        self.assertEqual(observed['leaving'], left)
        self.assertEqual(observed['shared'], [])
        self.assertGreater(observed['after']['loss'], observed['before']['loss'])
        explained = candidate_effects(self.payload)
        self.assertEqual(explained['items'][0]['candidate'], 'ridge-hard')

    def test_quality_floor_drops_candidate_after_qualification(self):
        payload = copy.deepcopy(self.payload)
        payload['observations']['samples'][1]['rows'][0]['quality'] = .5
        payload['schedule'] = {'quality_floor': 0.75}
        result = dry_run_payload(dict(payload, candidates=['marina-easy', 'ridge-hard']))
        self.assertEqual([row['id'] for row in result['subset']], ['ridge-hard', 'marina-easy'])
        self.assertEqual(result['diagnostics']['keys'], ['marina-easy'])
        self.assertEqual(result['diagnostics']['negative_count'], 1)

    def test_gain_sweep_and_margins_have_ranked_ids(self):
        data = schedules(dict(self.payload, schedules=[None, {'temperature': 2}]))
        self.assertEqual(data[0]['keys'], data[1]['keys'])
        self.assertGreater(data[1]['loss'], data[0]['loss'])
        curve = evaluate_curve(dict(self.payload, points=[0, 1, 2]))['curve']
        self.assertGreater(curve[0]['loss'], curve[-1]['loss'])
        margins = score_margins(self.payload)['margins']
        self.assertEqual([item['score_margin'] for item in margins], [1, 4])
