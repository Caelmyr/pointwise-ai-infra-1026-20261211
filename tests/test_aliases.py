import unittest

from echopairs.aliases.service import component_sizes, compare_evidence, relation_transitions, resolve, station_overlap, why_related
from echopairs.field.contracts import case
from echopairs.observations.service import read_batch


class TestAliases(unittest.TestCase):
    def setUp(self):
        self.plan = case()
        self.rows = read_batch(self.plan['observations'])[1]
        self.links = self.plan['links']

    def test_future_approval_does_not_leak(self):
        early = resolve(self.rows, self.links, 3)
        ready = resolve(self.rows, self.links, 4)
        self.assertEqual(early['ignored'], {'later': 1})
        self.assertEqual(early['clip_family']['interval-alias'], 'interval-alias')
        self.assertEqual(ready['clip_family']['interval-alias'], 'interval')
        self.assertEqual(ready['groups']['interval'], ('interval', 'interval-alias'))

    def test_transitive_relation_with_known_clip_only(self):
        more = dict(self.links[0], b='ridge-hard', a='interval-alias')
        result = why_related(self.rows, [more, *self.links], 4, 'interval', 'ridge-hard')
        self.assertTrue(result['linked'])
        self.assertEqual(result['path'], ['interval', 'interval-alias', 'ridge-hard'])
        with self.assertRaises(KeyError):
            why_related(self.rows, [more], 4, 'missing', 'interval')

    def test_disputed_pair_remains_apart(self):
        deny = dict(self.links[0], reviewer='field-audit', approved=False)
        a = resolve(self.rows, self.links + [deny], 4)
        b = resolve(self.rows, [deny] + self.links, 4)
        self.assertEqual(a, b)
        self.assertEqual(a['eligible_links'], [])
        self.assertEqual(a['ignored'], {'disapproved': 1, 'disputed': 1})
        self.assertNotEqual(a['clip_family']['interval'], a['clip_family']['interval-alias'])

    def test_latest_reviewer_revision_replaces_earlier_proof(self):
        late = dict(self.links[0], observed=6, approved=False)
        timeline = relation_transitions(self.rows, [late, *self.links], [6, 4, 3], ['interval-alias'])
        self.assertEqual([point['cutoff'] for point in timeline], [3, 4, 6])
        self.assertEqual([point['families']['interval-alias'] for point in timeline], ['interval-alias','interval','interval-alias'])
        self.assertEqual([point['accepted_edges'] for point in timeline], [0, 1, 0])

    def test_same_tick_conflict_is_explicit(self):
        conflict = dict(self.links[0], approved=False)
        for events in ([*self.links, conflict], [conflict, *self.links]):
            with self.subTest(events=events), self.assertRaisesRegex(ValueError, 'same-tick'):
                resolve(self.rows, events, 4)

    def test_station_crossing_evidence(self):
        result = station_overlap(self.rows, self.links, 4)
        self.assertEqual(result, [{'family': 'interval', 'member_count': 2, 'stations': ['deck', 'shore']}])
        sizes = component_sizes(self.rows, self.links, 4)
        self.assertEqual(sizes, [{'size': 1, 'components': 3}, {'size': 2, 'components': 1}])

    def test_evidence_comparison_reports_labels_that_move(self):
        old = [dict(self.links[0], observed=9)]
        activity = compare_evidence(self.rows, old, self.links, 4)
        self.assertEqual(activity['changed'], ['interval-alias'])
        self.assertEqual(activity['edge_count_delta'], 1)
        self.assertEqual(len(activity['first']), 5)
        self.assertEqual(len(activity['second']), 4)
