from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from echopairs.field.contracts import case
from echopairs.interface.routes import Terminal


class TestRadioRound(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.database = Path(directory.name) / 'radio-desk.db'
        self.desk = Terminal(self.database)
        self.plan = dict(case(), name='handoff-19')
        self.cycle = 'harbor-language'

    def apply(self, route, body, status=200):
        actual, data = self.desk.request('POST', route, body)
        self.assertEqual(actual, status, data)
        return data

    def read(self, route, status=200):
        actual, data = self.desk.request('GET', route, {})
        self.assertEqual(actual, status, data)
        return data

    def test_rank_microbatch_layout_has_no_effect_on_stored_preparation(self):
        baseline = self.apply('/plan', self.plan)
        repeated = dict(case(cut=1, padding=2), name='handoff-19')
        repeated['observations']['samples'].reverse()
        for block in repeated['observations']['samples']:
            for index, bit in enumerate(block['mask']):
                if bit == '0':
                    block['rows'][index] = {'id': 'poison', 'vector': ['bogus']}
        replay = self.apply('/plan', repeated)
        self.assertEqual(replay, baseline)
        events = self.read('/events?cycle=' + self.cycle)
        self.assertEqual(events, [])
        self.assertEqual(self.read('/model?cycle=' + self.cycle)['step'], 0)
        planned = self.read('/plan?name=handoff-19')
        self.assertEqual(planned['checksum'], baseline['checksum'])
        self.assertEqual(planned['scope']['candidate_pool'][0]['id'], 'ridge-hard')

    def test_evidence_can_appear_at_the_cutoff_without_reembedding(self):
        before = deepcopy(self.plan)
        before['links'][0]['observed'] = 5
        out = self.apply('/compare', {'before': before, 'after': self.plan})
        self.assertEqual(out['observations'], {'added': [], 'removed': [], 'revised': []})
        old, new = out['first'], out['second']
        self.assertEqual(old['scope']['positive'], new['scope']['positive'])
        self.assertEqual(old['scope']['candidate_pool'][0]['id'], 'interval-alias')
        self.assertEqual(new['scope']['candidate_pool'][0]['id'], 'ridge-hard')
        self.assertGreater(old['diagnostics']['loss'], 2)
        self.assertLess(new['diagnostics']['loss'], 1)
        self.assertNotEqual(old['checksum'], new['checksum'])
        self.assertEqual(new['scope']['excluded']['positive_alias'], ['interval-alias'])

    def test_quality_cutoff_can_leave_valid_scope_without_training_signal(self):
        restricted = dict(self.plan, schedule={'quality_floor': 1.0})
        preparation = self.apply('/preview', restricted)
        self.assertEqual(len(preparation['scope']['candidate_pool']), 2)
        self.assertEqual(preparation['diagnostics']['negative_count'], 0)
        self.assertIsNone(preparation['diagnostics']['gain_gradient'])
        self.apply('/plan', restricted)
        error = self.apply('/training', {'name': 'handoff-19', 'candidates': ['ridge-hard']}, 400)
        self.assertIn('eligible negative', error['detail'])
        self.assertEqual(self.read('/model?cycle=' + self.cycle)['step'], 0)
        report = self.read('/scoreboard?cycle=' + self.cycle)
        self.assertEqual(report['training_count'], 0)
        self.assertEqual(report['witness_count'], 0)
        self.assertIsNone(report['maximum_margin'])

    def test_ordered_training_rounds_keep_a_persisted_parameter(self):
        self.apply('/plan', self.plan)
        a = self.apply('/training', {'name': 'handoff-19', 'candidates': ['marina-easy']})
        self.assertEqual(a['current']['step'], 1)
        alternate = dict(self.plan, name='handoff-20')
        self.apply('/plan', alternate)
        b = self.apply('/training', {'name': 'handoff-20', 'candidates': ['ridge-hard']})
        self.assertEqual(b['before'], a['current'])
        self.assertEqual(b['current']['step'], 2)
        self.assertGreater(b['current']['gain'], a['current']['gain'])
        self.desk = Terminal(self.database)
        report = self.read('/events/compare?first=1&second=2')
        self.assertEqual(report['step_delta'], 1)
        self.assertGreater(report['gain_delta'], 0)
        self.assertEqual(report['overlap'], [])
        self.assertEqual(self.read('/event?serial=1'), a)
        self.assertEqual(self.read('/model?cycle=' + self.cycle), b['current'])

    def test_equal_scope_distinct_cycles_have_independent_gain(self):
        self.apply('/plan', self.plan)
        position = dict(self.plan, cycle='second-harbor', name='other-19')
        self.apply('/plan', position)
        trained = self.apply('/training', {'name': 'handoff-19', 'candidates': ['ridge-hard']})
        alternative = self.apply('/witness', {'name': 'other-19', 'candidates': ['ridge-hard']})
        self.assertNotEqual(trained['current']['cycle'], alternative['current']['cycle'])
        self.assertEqual(alternative['current']['gain'], 1)
        self.assertEqual(alternative['current']['step'], 0)
        self.assertEqual(self.read('/events?cycle=second-harbor'), [alternative])
        self.assertEqual(self.read('/events?cycle=harbor-language'), [trained])
        report = self.read('/events/compare?first=1&second=2', 400)
        self.assertIn('distinct cycles', report['detail'])

    def test_provenance_reports_disapproval_from_other_station(self):
        changed = dict(self.plan)
        changed['links'] = [*changed['links'], dict(changed['links'][0], approved=False, reviewer='dock-audit')]
        context = self.apply('/audit', changed)
        self.assertEqual(context['evidence']['ignored'], {'disapproved': 1, 'disputed': 1})
        self.assertEqual(context['evidence']['eligible_links'], [])
        result = self.apply('/provenance', dict(changed, **{'from': 'interval', 'to': 'interval-alias'}))
        self.assertFalse(result['path']['linked'])
        self.assertEqual(result['path']['path'], [])
        exposure = self.apply('/capture-quality', changed)
        self.assertEqual(exposure['equivalence_sizes'], [{'size': 1, 'components': 5}])
        self.assertEqual(exposure['stations']['ridge']['quality_total'], 1)
        scope = self.apply('/preview', changed)['scope']
        self.assertEqual(scope['candidate_pool'][0]['id'], 'interval-alias')
        self.assertEqual(scope['candidate_pool'][0]['score'], 4)

    def test_training_and_witness_record_use_distinct_loss_semantics(self):
        self.apply('/plan', self.plan)
        dry = self.apply('/dry-run', dict(self.plan, candidates=['marina-easy']))
        used = dry['diagnostics']
        self.assertEqual(used['keys'], ['marina-easy'])
        actual = self.apply('/training', {'name': 'handoff-19', 'candidates': ['marina-easy']})
        seen = self.apply('/witness', {'name': 'handoff-19', 'candidates': ['ridge-hard']})
        self.assertAlmostEqual(used['loss'], actual['metrics']['loss'])
        self.assertEqual(seen['metrics']['margin'], actual['current']['gain'])
        self.assertTrue(seen['metrics']['passes'])
        self.assertEqual(seen['before']['step'], 1)
        self.assertEqual(seen['current']['step'], 1)
        listed = self.read('/plan-events?name=handoff-19&limit=2')
        self.assertEqual([row['event']['action'] for row in listed], ['witness', 'train'])
        self.assertEqual(listed[1]['event']['used'], ['marina-easy'])

    def test_bulk_evidence_calendar_exposes_cutoff_before_apply(self):
        before = self.apply('/timeline', dict(self.plan, cutoffs=[6, 3, 4]))
        self.assertEqual([row['cutoff'] for row in before], [3, 4, 6])
        self.assertEqual(before[0]['candidates'], ['interval-alias', 'ridge-hard', 'marina-easy'])
        self.assertEqual(before[1]['candidates'], before[2]['candidates'])
        self.assertEqual(before[1]['loss'], before[2]['loss'])
        labels = self.apply('/relation-history', dict(self.plan, cutoffs=[6, 3, 4], clips=['interval-alias']))
        self.assertEqual([row['accepted_edges'] for row in labels], [0, 1, 1])
        self.assertEqual(labels[1]['changed'], ['interval-alias'])
        self.assertEqual(labels[2]['changed'], [])
        self.assertEqual(self.read('/plans?cycle=' + self.cycle), [])
        self.assertEqual(self.read('/model?cycle=' + self.cycle, 404)['status'], 'unknown')

    def test_more_confident_candidates_have_lower_witness_loss(self):
        self.apply('/plan', self.plan)
        seen = self.apply('/witness', {'name': 'handoff-19', 'candidates': ['ridge-hard']})
        training = self.apply('/training', {'name': 'handoff-19', 'candidates': ['marina-easy'], 'rate': 1.0})
        after = self.apply('/witness', {'name': 'handoff-19', 'candidates': ['ridge-hard']})
        self.assertGreater(training['current']['gain'], seen['current']['gain'])
        self.assertGreater(after['metrics']['margin'], seen['metrics']['margin'])
        self.assertLess(after['metrics']['log_loss'], seen['metrics']['log_loss'])
        self.assertEqual(after['current']['step'], 1)
        output = self.read('/scoreboard?cycle=' + self.cycle)
        self.assertEqual(output['training_count'], 1)
        self.assertEqual(output['maximum_margin'], after['metrics']['margin'])
        self.assertEqual(output['minimum_margin'], seen['metrics']['margin'])

    def test_marginal_and_gain_reports_use_valid_candidate_subset(self):
        effects = self.apply('/marginals', self.plan)
        names = [row['candidate'] for row in effects['items']]
        self.assertEqual(names, ['ridge-hard', 'marina-easy'])
        self.assertGreater(effects['items'][0]['lost_signal'], effects['items'][1]['lost_signal'])
        hard = self.apply('/gain-curve', dict(self.plan, candidates=['ridge-hard'], points=[-1, 0, 1]))
        self.assertEqual(hard['cycle'], self.cycle)
        curve = hard['curve']
        self.assertEqual([row['gain'] for row in curve], [-1, 0, 1])
        self.assertGreater(curve[0]['loss'], curve[1]['loss'])
        self.assertGreater(curve[1]['loss'], curve[2]['loss'])
        self.assertGreater(curve[1]['gradient'], curve[0]['gradient'])

    def test_a_later_cutoff_keeps_previous_stored_scope_readable(self):
        early = dict(self.plan, cutoff=3, name='early-pass')
        late = dict(self.plan, cutoff=4, name='late-pass')
        a = self.apply('/plan', early)
        b = self.apply('/plan', late)
        self.assertNotEqual(a['checksum'], b['checksum'])
        self.assertEqual(a['scope']['candidate_pool'][0]['id'], 'interval-alias')
        self.assertEqual(b['scope']['candidate_pool'][0]['id'], 'ridge-hard')
        self.desk = Terminal(self.database)
        self.assertEqual(self.read('/plan?name=early-pass'), a)
        self.assertEqual(self.read('/plan?name=late-pass'), b)
        expected = [{'plan': 'early-pass', 'checksum': a['checksum']}, {'plan': 'late-pass', 'checksum': b['checksum']}]
        self.assertEqual(self.read('/plans?cycle=harbor-language'), expected)
        self.assertEqual(self.read('/model?cycle=harbor-language')['gain'], 1.0)

    def test_rate_control_does_not_change_prepared_candidates(self):
        self.apply('/plan', self.plan)
        run = {'name': 'handoff-19', 'candidates': ['ridge-hard'], 'rate': 0}
        result = self.apply('/training', run)
        self.assertGreater(result['metrics']['loss'], 0)
        self.assertEqual(result['current']['gain'], result['before']['gain'])
        self.assertEqual(result['current']['step'], 1)
        self.assertEqual(result['used'], ['ridge-hard'])
        self.assertEqual(self.read('/scoreboard?cycle=harbor-language')['training_gain_change'], 0.0)
