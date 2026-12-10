import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from io import StringIO

from echopairs.__main__ import main
from echopairs.aliases.service import resolve
from echopairs.interface.routes import Terminal
from echopairs.observations.service import read_batch
from echopairs.plans.service import prepare

FIXTURES = Path(__file__).resolve().parents[1] / 'fixtures'


def fixture(name):
    return json.loads((FIXTURES / name).read_text(encoding='utf-8'))


def poison_padding(plan):
    """Return a copy whose masked-out padding cells carry hostile garbage."""
    plan = json.loads(json.dumps(plan))
    for block in plan['observations']['samples']:
        for index, bit in enumerate(block['mask']):
            if bit == '0':
                block['rows'][index] = {'id': 'poison-padding', 'vector': ['bogus', 'x']}
    return plan


class TestPreparationParity(unittest.TestCase):
    def test_relay_and_split_are_one_preparation(self):
        relay = prepare(fixture('relay-plan.json'))
        split = prepare(fixture('split-plan.json'))
        self.assertEqual(relay['checksum'], split['checksum'])
        self.assertEqual(relay['scope'], split['scope'])
        self.assertEqual(relay['diagnostics'], split['diagnostics'])
        scope = relay['scope']
        self.assertEqual(
            [c['id'] for c in scope['candidate_pool']],
            ['ridge-hard', 'marina-easy'],
        )
        self.assertEqual(
            [(c['id'], c['score'], c['weight'], c['witnessed'])
             for c in scope['candidate_pool']],
            [('ridge-hard', 1.0, 1.0, True), ('marina-easy', -2.0, 1.0, False)],
        )
        self.assertEqual(scope['positive']['id'], 'interval')
        self.assertEqual(scope['positive']['score'], 2.0)
        self.assertEqual(scope['excluded'], {'positive_alias': ['interval-alias']})
        diag = relay['diagnostics']
        self.assertEqual(diag['keys'], ['ridge-hard', 'marina-easy'])
        self.assertEqual(diag['negative_count'], 2)
        self.assertAlmostEqual(diag['loss'], 0.3265626412674705, places=12)
        self.assertAlmostEqual(diag['gain_gradient'], -0.3182394765873996, places=12)

    def test_rank_order_and_dirty_padding_do_not_change_candidate_or_loss(self):
        relay = fixture('relay-plan.json')
        reordered = json.loads(json.dumps(relay))
        reordered['observations']['samples'].reverse()
        self.assertEqual(prepare(reordered), prepare(relay))
        self.assertEqual(prepare(poison_padding(relay)), prepare(relay))
        split_poison = poison_padding(fixture('split-plan.json'))
        self.assertEqual(prepare(split_poison)['checksum'], prepare(relay)['checksum'])
        # The poisoned cells live behind zero mask bits and are never read.
        _, rows, metrics = read_batch(poison_padding(relay)['observations'])
        self.assertNotIn('poison-padding', rows)
        self.assertEqual(set(rows), {
            'radio-call', 'interval', 'interval-alias', 'ridge-hard', 'marina-easy',
        })
        self.assertEqual(metrics['padding_by_rank'], {'rank-0000': 1, 'rank-0001': 2})

    def test_valid_resubmission_under_same_plan_name_is_idempotent_authorization(self):
        with tempfile.TemporaryDirectory() as work:
            desk = Terminal(Path(work) / 'desk.db')
            relay = fixture('relay-plan.json')
            first_code, first = desk.request('POST', '/plan', relay)
            self.assertEqual(first_code, 200, first)
            second_code, second = desk.request('POST', '/plan', relay)
            self.assertEqual(second_code, 200, second)
            self.assertEqual(second, first)
            split_code, split_reg = desk.request('POST', '/plan', fixture('split-plan.json'))
            self.assertEqual(split_code, 200, split_reg)
            self.assertEqual(split_reg['checksum'], first['checksum'])
            read_code, stored = desk.request('GET', '/plan?name=relay-cohort', {})
            self.assertEqual(read_code, 200, stored)
            self.assertEqual(stored['checksum'], first['checksum'])
            # A genuinely different preparation under the same name is refused.
            foreign = fixture('early-link.json')
            clash_code, clash = desk.request('POST', '/plan', foreign)
            self.assertEqual(clash_code, 400, clash)
            self.assertIn('different preparation', clash['detail'])

    def test_early_link_future_evidence_is_distinguished_in_preview(self):
        relay = fixture('relay-plan.json')
        early = fixture('early-link.json')
        relay_out = prepare(relay)
        early_out = prepare(early)
        self.assertNotEqual(early_out['checksum'], relay_out['checksum'])
        self.assertEqual(
            [c['id'] for c in early_out['scope']['candidate_pool']],
            ['interval-alias', 'ridge-hard', 'marina-easy'],
        )
        top = early_out['scope']['candidate_pool'][0]
        self.assertEqual((top['id'], top['score']), ('interval-alias', 4.0))
        self.assertEqual(early_out['scope']['excluded'], {})
        self.assertGreater(early_out['diagnostics']['loss'], 2.0)
        self.assertLess(relay_out['diagnostics']['loss'], 0.4)

        def evidence(plan):
            _, rows, _ = read_batch(plan['observations'])
            return resolve(rows, plan['links'], plan['cutoff'])

        compliant = evidence(relay)
        future = evidence(early)
        self.assertEqual(compliant['ignored'], {})
        self.assertEqual(len(compliant['eligible_links']), 1)
        self.assertEqual(future['ignored'], {'later': 1})
        self.assertEqual(future['eligible_links'], [])
        # Same acoustic observations: only the evidence tick changed.
        self.assertEqual(
            [c['vector'] for c in early['observations']['samples'][0]['rows'] if c],
            [c['vector'] for c in relay['observations']['samples'][0]['rows'] if c],
        )


class TestAllocationRule(unittest.TestCase):
    def setUp(self):
        self.work = tempfile.TemporaryDirectory()
        self.addCleanup(self.work.cleanup)
        self.db = Path(self.work.name) / 'chain.db'
        self.desk = Terminal(self.db)
        code, plan = self.desk.request('POST', '/plan', fixture('relay-plan.json'))
        self.assertEqual(code, 200, plan)

    def allocate(self, body):
        code, doc = self.desk.request('POST', '/allocation', body)
        self.assertEqual(code, 200, doc)
        return doc

    def test_witness_first_gives_single_witness_to_review_and_ordinary_to_training(self):
        doc = self.allocate({'name': 'relay-cohort', 'policy': 'witness-first'})
        self.assertEqual(doc['round'], 'relay-cohort')
        self.assertEqual(doc['checksum'], prepare(fixture('relay-plan.json'))['checksum'])
        self.assertEqual(doc['assignments'], {'ridge-hard': 'witness', 'marina-easy': 'train'})
        ridge = next(s for s in doc['samples'] if s['id'] == 'ridge-hard')
        marina = next(s for s in doc['samples'] if s['id'] == 'marina-easy')
        self.assertTrue(ridge['witnessed'] and ridge['witness_eligible'])
        self.assertEqual(ridge['route'], 'witness')
        self.assertEqual(ridge['score'], 1.0)
        self.assertFalse(marina['witnessed'] and marina['witness_eligible'])
        self.assertEqual(marina['route'], 'train')
        self.assertEqual(doc['routes']['training']['samples'], ['marina-easy'])
        self.assertEqual(doc['routes']['witness']['samples'], ['ridge-hard'])
        planned_train = doc['routes']['training']['planned_metrics']
        self.assertAlmostEqual(planned_train['loss'], 0.01814992791780978, places=12)
        self.assertAlmostEqual(planned_train['gain_gradient'], -0.07194483984836622, places=12)
        planned_witness = doc['routes']['witness']['planned_metrics']
        self.assertEqual(planned_witness['margin'], 1.0)
        self.assertTrue(planned_witness['passes'])
        self.assertTrue(all(check['ok'] for check in doc['routes']['training']['checks']))
        self.assertTrue(all(check['ok'] for check in doc['routes']['witness']['checks']))
        self.assertEqual(doc['excluded'], {'positive_alias': ['interval-alias']})

    def test_allocation_before_registration_is_unknown(self):
        fresh = Terminal(Path(self.work.name) / 'unregistered.db')
        code, data = fresh.request('POST', '/allocation', {'name': 'ghost'})
        self.assertEqual(code, 404, data)
        code, data = fresh.request('POST', '/training', {
            'name': 'ghost', 'round': 'ghost', 'candidates': ['ridge-hard'],
        })
        self.assertEqual(code, 404, data)

    def test_round_authorization_is_stable_and_policy_change_conflicts(self):
        first = self.allocate({'name': 'relay-cohort'})
        again = self.allocate({'name': 'relay-cohort'})
        self.assertEqual(again, first)
        code, clash = self.desk.request('POST', '/allocation', {
            'name': 'relay-cohort', 'policy': 'training-first',
        })
        self.assertEqual(code, 409, clash)
        self.assertIn('already allocated', clash['detail'])
        # A distinct round over the same registered evidence may choose the
        # other policy; preparation evidence itself is unchanged.
        other = self.allocate({'name': 'relay-cohort', 'round': 'hard-round',
                               'policy': 'training-first'})
        self.assertEqual(other['policy'], 'training-first')
        self.assertEqual(other['checksum'], first['checksum'])
        listed_code, rounds = self.desk.request('GET', '/rounds?cycle=harbor-language', {})
        self.assertEqual(listed_code, 200, rounds)
        self.assertEqual({row['round'] for row in rounds}, {'relay-cohort', 'hard-round'})

    def test_bad_policy_is_rejected(self):
        code, data = self.desk.request('POST', '/allocation', {
            'name': 'relay-cohort', 'policy': 'last-one-wins',
        })
        self.assertEqual(code, 400, data)

    def test_allocation_accepts_a_raw_plan_document_and_binds_stored_evidence(self):
        fresh = Terminal(Path(self.work.name) / 'direct.db')
        body = dict(fixture('relay-plan.json'), policy='witness-first')
        code, alloc = fresh.request('POST', '/allocation', body)
        self.assertEqual(code, 200, alloc)
        self.assertEqual(alloc['checksum'], prepare(fixture('relay-plan.json'))['checksum'])
        code, stored = fresh.request('GET', '/plan?name=relay-cohort', {})
        self.assertEqual(code, 200, stored)
        self.assertEqual(stored['checksum'], alloc['checksum'])


class TestSingleWitnessRoundChain(unittest.TestCase):
    def setUp(self):
        self.work = tempfile.TemporaryDirectory()
        self.addCleanup(self.work.cleanup)
        self.db = Path(self.work.name) / 'chain.db'
        self.desk = Terminal(self.db)
        code, plan = self.desk.request('POST', '/plan', fixture('relay-plan.json'))
        self.assertEqual(code, 200, plan)
        code, alloc = self.desk.request('POST', '/allocation', {
            'name': 'relay-cohort', 'policy': 'witness-first',
        })
        self.assertEqual(code, 200, alloc)
        # The provided action fixtures keep their exact candidate semantics:
        # harbor-train.json selects the ordinary marina-easy negative;
        # ridge-witness.json names the single independently witnessed ridge-hard.
        self.train_request = dict(
            fixture('harbor-train.json'),
            round='relay-cohort', idempotency_key='train-marina-relay-0001',
        )
        self.witness_request = dict(
            fixture('ridge-witness.json'),
            round='relay-cohort', idempotency_key='witness-ridge-relay-0001',
        )

    def post(self, desk, route, body):
        code, data = desk.request('POST', route, body)
        return code, data

    def test_allocation_training_witness_restart_replay_and_cross_entry_guard(self):
        # 1) Training consumes the ordinary valid negative; the witnessed
        #    hard sample stays reserved for independent review.
        code, trained = self.post(self.desk, '/training', self.train_request)
        self.assertEqual(code, 200, trained)
        self.assertEqual(trained['round'], 'relay-cohort')
        self.assertEqual(trained['used'], ['marina-easy'])
        self.assertEqual(trained['before'], {'cycle': 'harbor-language', 'step': 0, 'gain': 1.0})
        self.assertEqual(trained['current']['step'], 1)
        self.assertAlmostEqual(trained['current']['gain'], 1.0071944839848366, places=14)
        self.assertAlmostEqual(trained['metrics']['loss'], 0.01814992791780978, places=12)

        # 2) Independent witness signs the single human-witnessed sample.
        code, seen = self.post(self.desk, '/witness', self.witness_request)
        self.assertEqual(code, 200, seen)
        self.assertEqual(seen['used'], ['ridge-hard'])
        self.assertTrue(seen['metrics']['passes'])
        # Margin is evaluated under the model the training just updated.
        self.assertAlmostEqual(seen['metrics']['margin'], trained['current']['gain'], places=14)
        self.assertEqual(seen['current'], trained['current'])
        self.assertEqual(seen['current']['step'], 1)

        code, model = self.desk.request('GET', '/model?cycle=harbor-language', {})
        self.assertEqual(code, 200, model)
        self.assertEqual(model, trained['current'])

        # 3) Queryable round state records both ends and the sample claims.
        code, view = self.desk.request('GET', '/allocation?round=relay-cohort', {})
        self.assertEqual(code, 200, view)
        state = view['state']
        self.assertEqual(
            state['claims'],
            [{'sample': 'ridge-hard', 'route': 'witness', 'serial': 2}],
        )
        self.assertEqual(state['routes']['train']['status'], 'recorded')
        self.assertEqual(state['routes']['witness']['status'], 'recorded')
        self.assertEqual(state['routes']['train']['impact']['used_samples'], ['marina-easy'])
        self.assertEqual(state['routes']['witness']['impact']['used_samples'], ['ridge-hard'])
        self.assertEqual(state['routes']['train']['event_serials'], [1])
        self.assertEqual(state['routes']['witness']['event_serials'], [2])
        self.assertAlmostEqual(
            state['routes']['train']['impact']['gain_delta'],
            trained['current']['gain'] - 1.0, places=14,
        )

        code, events = self.desk.request('GET', '/events?cycle=harbor-language', {})
        self.assertEqual(code, 200, events)
        self.assertEqual([event['action'] for event in events], ['witness', 'train'])

        # 4) Process restart: a fresh desk/connection re-sends the original
        #    training with its delivery key and reads back the same receipt.
        restarted = Terminal(self.db)
        code, replay = self.post(restarted, '/training', self.train_request)
        self.assertEqual(code, 200, replay)
        self.assertTrue(replay['replayed'])
        self.assertEqual(replay['delivery_serial'], 1)
        original = {k: v for k, v in replay.items() if k not in ('replayed', 'delivery_serial')}
        self.assertEqual(original, trained)

        code, replay_witness = self.post(restarted, '/witness', self.witness_request)
        self.assertEqual(code, 200, replay_witness)
        self.assertTrue(replay_witness['replayed'])
        self.assertEqual(
            {k: v for k, v in replay_witness.items() if k not in ('replayed', 'delivery_serial')},
            seen,
        )

        code, model_after = restarted.request('GET', '/model?cycle=harbor-language', {})
        self.assertEqual(model_after, trained['current'])
        code, events_after = restarted.request('GET', '/events?cycle=harbor-language', {})
        self.assertEqual(len(events_after), 2)

        # 5) The other entry (training) tries to claim the witness-occupied
        #    sample after restart -> conflict, no model/history duplication.
        cross_train = dict(
            self.train_request, idempotency_key='cross-claim-ridge-from-train',
            candidates=['ridge-hard'],
        )
        code, denied = self.post(restarted, '/training', cross_train)
        self.assertEqual(code, 409, denied)
        self.assertIn('allocated to the witness route', denied['detail'])

        # A fresh witness delivery for the same claimed sample is also refused.
        repeat_witness = dict(
            self.witness_request, idempotency_key='witness-ridge-repeat-0002',
        )
        code, denied_witness = self.post(restarted, '/witness', repeat_witness)
        self.assertEqual(code, 409, denied_witness)
        self.assertIn('already registered', denied_witness['detail'])

        code, model_final = restarted.request('GET', '/model?cycle=harbor-language', {})
        self.assertEqual(model_final, trained['current'])
        code, events_final = restarted.request('GET', '/events?cycle=harbor-language', {})
        self.assertEqual(len(events_final), 2)
        code, usage = restarted.request('GET', '/usage?cycle=harbor-language', {})
        self.assertEqual(usage['actions'], {'train': 1, 'witness': 1})
        uses = {(row['sample'], row['action']): row['count'] for row in usage['uses']}
        self.assertEqual(uses[('ridge-hard', 'witness')], 1)
        self.assertEqual(uses[('marina-easy', 'train')], 1)

        # Denial attempts are queryable and explain the non-selection.
        code, final_view = restarted.request('GET', '/allocation?round=relay-cohort', {})
        self.assertEqual(code, 200, final_view)
        attempts = final_view['state']['attempts']
        self.assertEqual([(a['action'], a['outcome']) for a in attempts],
                         [('train', 'denied'), ('witness', 'denied')])
        self.assertTrue(all('ridge-hard' in a['reason'] for a in attempts))
        self.assertEqual(
            final_view['state']['claims'],
            [{'sample': 'ridge-hard', 'route': 'witness', 'serial': 2}],
        )

    def test_cli_restart_resend_reads_back_original_confirmation(self):
        code, trained = self.post(self.desk, '/training', self.train_request)
        self.assertEqual(code, 200, trained)
        retry_file = Path(self.work.name) / 'retry-training.json'
        retry_file.write_text(json.dumps(self.train_request), encoding='utf-8')
        with patch('sys.stdout', new_callable=StringIO) as stream:
            exit_code = main([
                '--journal', str(self.db), 'request', 'POST', '/training', str(retry_file),
            ])
        self.assertEqual(exit_code, 0)
        replay = json.loads(stream.getvalue())
        self.assertTrue(replay['replayed'])
        self.assertEqual(
            {k: v for k, v in replay.items() if k not in ('replayed', 'delivery_serial')},
            trained,
        )
        with patch('sys.stdout', new_callable=StringIO) as stream:
            exit_code = main(['--journal', str(self.db), 'request', 'GET',
                              '/model?cycle=harbor-language'])
        self.assertEqual(exit_code, 0)
        model = json.loads(stream.getvalue())
        self.assertEqual(model['step'], 1)
        self.assertEqual(model['gain'], trained['current']['gain'])


class TestTrainingFirstBranch(unittest.TestCase):
    def setUp(self):
        self.work = tempfile.TemporaryDirectory()
        self.addCleanup(self.work.cleanup)
        self.db = Path(self.work.name) / 'hard.db'
        self.desk = Terminal(self.db)
        code, plan = self.desk.request('POST', '/plan', fixture('relay-plan.json'))
        self.assertEqual(code, 200, plan)

    def test_hard_witness_goes_to_training_and_review_route_is_starved(self):
        code, alloc = self.desk.request('POST', '/allocation', {
            'name': 'relay-cohort', 'round': 'training-first-round',
            'policy': 'training-first',
        })
        self.assertEqual(code, 200, alloc)
        self.assertEqual(alloc['assignments']['ridge-hard'], 'train')
        self.assertEqual(alloc['routes']['witness']['samples'], [])
        self.assertEqual(alloc['routes']['witness']['status'], 'unavailable')
        self.assertIn('assigned to training', alloc['routes']['witness']['unavailable_reason'])
        self.assertIn('ridge-hard', alloc['routes']['training']['samples'])

        train_body = dict(
            fixture('ridge-witness.json'),
            round='training-first-round', idempotency_key='train-ridge-hard-0001',
        )
        code, trained = self.desk.request('POST', '/training', train_body)
        self.assertEqual(code, 200, trained)
        self.assertEqual(trained['used'], ['ridge-hard'])
        self.assertEqual(trained['current']['step'], 1)
        self.assertAlmostEqual(trained['current']['gain'], 1.0268941421369995, places=14)
        self.assertAlmostEqual(trained['metrics']['loss'], 0.31326168751822286, places=12)

        # The review entry cannot sign the training-registered witness.
        witness_body = {
            'name': 'relay-cohort', 'round': 'training-first-round',
            'idempotency_key': 'witness-ridge-cross-0001', 'candidates': ['ridge-hard'],
        }
        code, denied = self.desk.request('POST', '/witness', witness_body)
        self.assertEqual(code, 409, denied)
        self.assertIn('allocated to the train route', denied['detail'])

        # Restart and replay the original hard-negative training once.
        restarted = Terminal(self.db)
        code, replay = restarted.request('POST', '/training', train_body)
        self.assertEqual(code, 200, replay)
        self.assertTrue(replay['replayed'])
        code, model = restarted.request('GET', '/model?cycle=harbor-language', {})
        self.assertEqual(model['step'], 1)
        self.assertAlmostEqual(model['gain'], 1.0268941421369995, places=14)
        code, events = restarted.request('GET', '/events?cycle=harbor-language', {})
        self.assertEqual(len(events), 1)
        code, view = restarted.request('GET', '/allocation?round=training-first-round', {})
        self.assertEqual(view['state']['routes']['train']['status'], 'recorded')
        self.assertEqual(view['state']['routes']['witness']['status'], 'unavailable')
        self.assertEqual(
            view['state']['claims'],
            [{'sample': 'ridge-hard', 'route': 'train', 'serial': 1}],
        )


class TestMultiWitnessOrdinaryCase(unittest.TestCase):
    def setUp(self):
        self.work = tempfile.TemporaryDirectory()
        self.addCleanup(self.work.cleanup)
        self.db = Path(self.work.name) / 'multi.db'
        self.desk = Terminal(self.db)
        code, plan = self.desk.request('POST', '/plan', fixture('multi-witness-plan.json'))
        self.assertEqual(code, 200, plan)

    def test_extra_qualified_witness_lets_routes_use_distinct_samples(self):
        code, alloc = self.desk.request('POST', '/allocation', {
            'name': 'relay-cohort', 'policy': 'witness-first',
        })
        self.assertEqual(code, 200, alloc)
        self.assertEqual(alloc['assignments']['ridge-hard'], 'witness')
        self.assertEqual(alloc['assignments']['ridge-second'], 'train')
        self.assertEqual(alloc['assignments']['marina-easy'], 'train')

        code, trained = self.desk.request('POST', '/training', {
            'name': 'relay-cohort', 'round': 'relay-cohort',
            'idempotency_key': 'train-ridge-second-1', 'candidates': ['ridge-second'],
        })
        self.assertEqual(code, 200, trained)
        self.assertEqual(trained['used'], ['ridge-second'])
        self.assertEqual(trained['current']['step'], 1)

        code, seen = self.desk.request('POST', '/witness', {
            'name': 'relay-cohort', 'round': 'relay-cohort',
            'idempotency_key': 'witness-ridge-hard-1', 'candidates': ['ridge-hard'],
        })
        self.assertEqual(code, 200, seen)
        self.assertTrue(seen['metrics']['passes'])

        code, view = self.desk.request('GET', '/allocation?round=relay-cohort', {})
        claims = {(c['sample']): c['route'] for c in view['state']['claims']}
        self.assertEqual(claims, {'ridge-hard': 'witness', 'ridge-second': 'train'})
        self.assertEqual(view['state']['routes']['train']['impact']['used_samples'], ['ridge-second'])
        self.assertEqual(view['state']['routes']['witness']['impact']['used_samples'], ['ridge-hard'])

        # Cross-route claims are still rejected for each witnessed sample.
        code, cross_witness_second = self.desk.request('POST', '/witness', {
            'name': 'relay-cohort', 'round': 'relay-cohort',
            'idempotency_key': 'witness-second-cross', 'candidates': ['ridge-second'],
        })
        self.assertEqual(code, 409, cross_witness_second)
        code, cross_train_hard = self.desk.request('POST', '/training', {
            'name': 'relay-cohort', 'round': 'relay-cohort',
            'idempotency_key': 'train-hard-cross', 'candidates': ['ridge-hard'],
        })
        self.assertEqual(code, 409, cross_train_hard)
        code, events = self.desk.request('GET', '/events?cycle=harbor-language', {})
        self.assertEqual(len(events), 2)


class TestLegacyAndIdempotencyEdges(unittest.TestCase):
    def setUp(self):
        self.work = tempfile.TemporaryDirectory()
        self.addCleanup(self.work.cleanup)
        self.db = Path(self.work.name) / 'legacy.db'
        self.desk = Terminal(self.db)
        code, plan = self.desk.request('POST', '/plan', fixture('relay-plan.json'))
        self.assertEqual(code, 200, plan)

    def test_requests_without_round_keep_legacy_repeat_semantics(self):
        code, trained = self.desk.request('POST', '/training', {
            'name': 'relay-cohort', 'candidates': ['marina-easy'],
        })
        self.assertEqual(code, 200, trained)
        code, first = self.desk.request('POST', '/witness', {
            'name': 'relay-cohort', 'candidates': ['ridge-hard'],
        })
        self.assertEqual(code, 200, first)
        code, second = self.desk.request('POST', '/witness', {
            'name': 'relay-cohort', 'candidates': ['ridge-hard'],
        })
        self.assertEqual(code, 200, second)
        code, model = self.desk.request('GET', '/model?cycle=harbor-language', {})
        self.assertEqual(model['step'], 1)
        code, events = self.desk.request('GET', '/events?cycle=harbor-language', {})
        self.assertEqual(len(events), 3)

    def test_idempotency_key_reused_with_other_request_conflicts(self):
        body = {
            'name': 'relay-cohort',
            'idempotency_key': 'shared-key', 'candidates': ['marina-easy'],
        }
        code, first = self.desk.request('POST', '/training', body)
        self.assertEqual(code, 200, first)
        changed = dict(body, candidates=['ridge-hard'])
        code, clash = self.desk.request('POST', '/training', changed)
        self.assertEqual(code, 409, clash)
        self.assertIn('already used', clash['detail'])
        code, model = self.desk.request('GET', '/model?cycle=harbor-language', {})
        self.assertEqual(model['step'], 1)
        code, events = self.desk.request('GET', '/events?cycle=harbor-language', {})
        self.assertEqual(len(events), 1)

    def test_round_request_unknown_plan_still_404(self):
        code, data = self.desk.request('POST', '/training', {
            'name': 'missing-plan', 'round': 'r1', 'candidates': ['marina-easy'],
        })
        self.assertEqual(code, 404, data)


if __name__ == '__main__':
    unittest.main()
