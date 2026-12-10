import copy
import unittest

from echopairs.field.contracts import case, generate
from echopairs.observations.service import deltas, microbatches, norm_report, pair, profile, read_batch, station_quality


class TestObservations(unittest.TestCase):
    def setUp(self):
        self.plan = case()
        self.records = self.plan['observations']

    def test_nonfinite_padding_is_ignored_before_shape_validation(self):
        for batch in self.records['samples']:
            for index, bit in enumerate(batch['mask']):
                if bit == '0':
                    batch['rows'][index] = {'vector': [float('inf'), [0]]}
        dimensions, records, metrics = read_batch(self.records)
        self.assertEqual(dimensions, 2)
        self.assertEqual(len(records), 5)
        self.assertEqual(metrics['padding_by_rank'], {'rank-0000': 1, 'rank-0001': 2})

    def test_all_masked_batch_has_its_own_capture_counts(self):
        result = profile({'width': 2, 'samples': [{'rank': 'r0', 'mask': '000', 'rows': ['', {}, None]}]})
        self.assertEqual(result['entries'], 0)
        self.assertEqual(result['masked'], 3)
        self.assertEqual(result['valid_by_rank'], {'r0': 0})
        self.assertEqual(result['witnessed'], [])
        self.assertEqual(result['stations'], {})

    def test_tail_microbatch_is_included(self):
        generated = generate(7, 11)
        chunks = list(microbatches(generated, 4, 8))
        self.assertEqual([part['mask'].count('1') for part in chunks], [4, 4, 1])
        self.assertEqual([len(part['mask']) for part in chunks], [8, 8, 8])
        recovered = read_batch({'width': 4, 'samples': chunks})[1]
        self.assertEqual(set(recovered), {row.key for row in generated})

    def test_idempotent_worker_replay_and_conflicting_embeddings(self):
        original = copy.deepcopy(self.records['samples'][0])
        original['rank'] = 'another-rank'
        self.records['samples'].append(original)
        self.assertEqual(profile(self.records)['entries'], 5)
        original['rows'][0]['vector'][0] = 8.0
        with self.assertRaisesRegex(ValueError, 'conflicting features'):
            read_batch(self.records)

    def test_pair_validation_and_positive_weights(self):
        _, by_key, _ = read_batch(self.records)
        anchor, positive = pair(self.plan['pair'], by_key)
        self.assertEqual(anchor.vec, (1.0, 0.0))
        self.assertEqual(positive.vec, (2.0, 0.0))
        for body in ({'anchor': 'unknown', 'positive': 'interval'}, {'anchor': 'interval', 'positive': 'interval'}):
            with self.subTest(body=body), self.assertRaises(ValueError):
                pair(body, by_key)

    def test_reference_capture_tracks_real_deltas(self):
        other = copy.deepcopy(self.records)
        other['samples'][0]['rows'][0]['vector'][1] = 3.0
        other['samples'][1]['mask'] = '1000'
        change = deltas(self.records, other)
        self.assertEqual(change['added'], [])
        self.assertEqual(change['removed'], ['marina-easy'])
        self.assertEqual(change['revised'], ['radio-call'])
        self.assertEqual(profile(other)['witnessed'], ['ridge-hard'])

    def test_station_quality_and_embedding_norm_are_independent(self):
        ridge = station_quality(self.records)['ridge']
        self.assertEqual(ridge, {'quality_total': 1.0, 'quality_mean': 1.0, 'clip_count': 1, 'disabled': 0})
        norms = norm_report(self.records)
        self.assertEqual(norms['zero_norm'], [])
        self.assertEqual(norms['mean_norm']['deck'], 1.5)
        self.assertEqual(norms['mean_norm']['shore'], 4.0)
