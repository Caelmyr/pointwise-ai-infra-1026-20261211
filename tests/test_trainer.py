from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile
import unittest

from echopairs.field.contracts import case
from echopairs.trainer.service import Trainer


class TestTrainer(unittest.TestCase):
    def setUp(self):
        self.conn = sqlite3.connect(':memory:')
        self.addCleanup(self.conn.close)
        self.trainer = Trainer(self.conn)
        self.plan = dict(case(), name='field-pass')
        self.cycle = self.plan['cycle']

    def test_register_rejects_other_content_under_same_name(self):
        first = self.trainer.register(self.plan)
        same = self.trainer.register(self.plan)
        self.assertEqual(same, first)
        self.assertEqual(self.trainer.main('field-pass'), first)
        with self.assertRaisesRegex(ValueError, 'different preparation'):
            self.trainer.register(dict(self.plan, cutoff=3))
        self.assertEqual(len(self.trainer.list(self.cycle)), 1)

    def test_actual_training_updates_parameter_and_history(self):
        self.trainer.register(self.plan)
        result = self.trainer.execute('train', {'name': 'field-pass', 'candidates': ['ridge-hard'], 'rate': 0.2})
        self.assertEqual(result['before']['step'], 0)
        self.assertEqual(result['current']['step'], 1)
        self.assertGreater(result['current']['gain'], 1)
        self.assertAlmostEqual(result['current']['gain'], 1 - 0.2 * result['metrics']['gain_gradient'])
        self.assertEqual(self.trainer.history(self.cycle), [result])

    def test_independent_witness_does_not_train(self):
        self.trainer.register(self.plan)
        result = self.trainer.execute('witness', {'name': 'field-pass', 'candidates': ['ridge-hard']})
        self.assertTrue(result['metrics']['passes'])
        self.assertEqual(result['metrics']['margin'], 1)
        self.assertEqual(result['before'], result['current'])
        self.assertEqual(self.trainer.state(self.cycle)['gain'], 1)
        self.assertEqual(self.trainer.history(self.cycle, 1), [result])

    def test_invalid_action_keeps_database_unmodified(self):
        self.trainer.register(self.plan)
        for action, sample in [('witness', 'marina-easy'), ('train', 'interval-alias')]:
            with self.subTest(action=action, sample=sample), self.assertRaises(ValueError):
                self.trainer.execute(action, {'name': 'field-pass', 'candidates': [sample]})
        self.assertEqual(self.trainer.state(self.cycle)['step'], 0)
        self.assertEqual(self.trainer.history(self.cycle), [])

    def test_durable_tower_across_process_connections(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / 'state.db'
            with closing(sqlite3.connect(path)) as db:
                first = Trainer(db)
                first.register(self.plan)
                trained = first.execute('train', {'name': 'field-pass', 'candidates': ['marina-easy']})
            with closing(sqlite3.connect(path)) as db:
                restarted = Trainer(db)
                self.assertEqual(restarted.state(self.cycle), trained['current'])
                self.assertEqual(restarted.plan_events('field-pass', 2)[0]['event'], trained)

    def test_training_and_witness_visible_through_separate_counters(self):
        self.trainer.register(self.plan)
        train = {'name': 'field-pass', 'candidates': ['marina-easy']}
        witness = {'name': 'field-pass', 'candidates': ['ridge-hard']}
        used = self.trainer.execute('train', train)
        seen = self.trainer.execute('witness', witness)
        totals = self.trainer.scoreboard(self.cycle)
        self.assertEqual(totals['training_count'], 1)
        self.assertEqual(totals['witness_count'], 1)
        self.assertEqual(totals['passing_witnesses'], 1)
        self.assertEqual(self.trainer.activity_index(self.cycle, 10)['actions'], {'train': 1, 'witness': 1})
        self.assertEqual(self.trainer.compare_stages(1, 2)['overlap'], [])
        self.assertEqual(self.trainer.event(1), used)
        self.assertEqual(self.trainer.event(2), seen)

    def test_database_rejecting_event_rolls_back_numeric_step(self):
        self.trainer.register(self.plan)
        self.conn.execute("CREATE TRIGGER freeze_activity BEFORE INSERT ON activity BEGIN SELECT RAISE(ABORT, 'book locked'); END")
        with self.assertRaisesRegex(sqlite3.IntegrityError, 'book locked'):
            self.trainer.execute('train', {'name': 'field-pass', 'candidates': ['ridge-hard']})
        self.assertEqual(self.trainer.state(self.cycle)['step'], 0)
        self.assertEqual(self.trainer.state(self.cycle)['gain'], 1.0)
        self.assertEqual(self.trainer.history(self.cycle), [])
