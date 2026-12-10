import math
import unittest

from echopairs.objective.contracts import Candidate
from echopairs.objective.service import compare_scores, contrast_schedules, gain_curve, independent_witness, interpret, marginal_effects


class TestObjective(unittest.TestCase):
    def setUp(self):
        self.positive = Candidate('gold', 2.0, 1.0, 'dock', False)
        self.ridge = Candidate('ridge', 1.0, 1.0, 'hill', True)
        self.marina = Candidate('marina', -2.0, 1.0, 'pier', False)

    def test_log_partition_handles_large_scores(self):
        very_large = Candidate('gold', 1e7, 1.0, 'dock', False)
        bad = Candidate('harder', 1e7 + 2, 1.0, 'hill', True)
        proof = interpret(very_large, [bad])
        self.assertTrue(math.isfinite(proof['loss']))
        self.assertAlmostEqual(proof['loss'], math.log1p(math.exp(2.0)))
        self.assertAlmostEqual(proof['probability'], 1 / (1 + math.exp(2)))

    def test_empty_and_zero_quality_do_not_create_training_signal(self):
        muted = Candidate('silence', 1.0, 0.0, 'hill', True)
        expected = {'loss': None, 'gain_gradient': None, 'negative_count': 0, 'probability': None, 'keys': []}
        self.assertEqual(interpret(self.positive, []), expected)
        self.assertEqual(interpret(self.positive, [muted]), expected)
        self.assertEqual(interpret(self.positive, [self.ridge], {'quality_floor': 1.0}), expected)

    def test_objective_respects_sample_weight(self):
        hard = Candidate('hard', 1.0, 3.0, 'hill', True)
        evidence = interpret(self.positive, [hard])
        denominator = math.exp(2) + 3 * math.exp(1)
        self.assertAlmostEqual(evidence['probability'], math.exp(2) / denominator)
        self.assertAlmostEqual(evidence['loss'], -math.log(evidence['probability']))
        self.assertEqual(evidence['keys'], ['hard'])

    def test_analytic_gradient_matches_finite_difference(self):
        settings = {'temperature': 0.7, 'gain': 1.3}
        actual = interpret(self.positive, [self.marina, self.ridge], settings)
        epsilon = 0.000001
        bottom = interpret(self.positive, [self.ridge, self.marina], dict(settings, gain=1.3 - epsilon))
        top = interpret(self.positive, [self.ridge, self.marina], dict(settings, gain=1.3 + epsilon))
        self.assertAlmostEqual((top['loss'] - bottom['loss']) / (2 * epsilon), actual['gain_gradient'], places=7)
        self.assertLess(actual['gain_gradient'], 0.0)

    def test_witness_requires_own_eligibility(self):
        result = independent_witness(self.positive, self.ridge)
        self.assertEqual(result['margin'], 1.0)
        self.assertTrue(result['passes'])
        self.assertAlmostEqual(result['log_loss'], math.log1p(math.exp(-1)))
        with self.assertRaisesRegex(ValueError, 'eligible'):
            independent_witness(self.positive, self.marina)

    def test_hard_negative_has_greater_marginal_loss(self):
        result = marginal_effects(self.positive, [self.ridge, self.marina])
        hard, easy = result['items']
        self.assertGreater(hard['denominator_share'], easy['denominator_share'])
        self.assertGreater(hard['lost_signal'], easy['lost_signal'])
        self.assertAlmostEqual(hard['loss_without'], interpret(self.positive, [self.marina])['loss'])
        self.assertEqual(result['with_all']['negative_count'], 2)

    def test_gain_and_temperature_change_numeric_not_sample_identity(self):
        selections = contrast_schedules(self.positive, [self.ridge], [{'gain': -1}, {'temperature': 2}, None])
        self.assertEqual([row['keys'] for row in selections], [['ridge']] * 3)
        self.assertGreater(selections[0]['loss'], selections[1]['loss'])
        self.assertGreater(selections[1]['loss'], selections[2]['loss'])
        self.assertTrue(compare_scores(self.positive, [self.ridge])[0]['positive_wins'])
        self.assertGreater(gain_curve(self.positive, [self.ridge], [0])[0]['loss'], selections[2]['loss'])
