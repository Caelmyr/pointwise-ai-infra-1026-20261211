from io import BytesIO, StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from echopairs.__main__ import main
from echopairs.field.contracts import case
from echopairs.interface.contracts import from_wire, header_pairs, outbound
from echopairs.interface.routes import Terminal


class TestInterface(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / 'radio.db'
        self.server = Terminal(self.path)
        self.plan = dict(case(), name='turn-5')

    def post(self, path, body, status=200):
        result, data = self.server.request('POST', path, body)
        self.assertEqual(result, status, data)
        return data

    def get(self, path, status=200):
        result, data = self.server.request('GET', path, {})
        self.assertEqual(result, status, data)
        return data

    def test_health_inventory_and_wrong_method(self):
        self.assertEqual(self.get('/healthz'), {'status': 'ok'})
        operations = self.get('/routes')
        self.assertIn('POST /training', operations)
        self.assertIn('POST /witness', operations)
        self.assertIn('GET /model', operations)
        failed = self.get('/training', 405)
        self.assertEqual(dict(header_pairs(405, failed, outbound(failed)))['Allow'], 'POST')

    def test_bounded_json_header_and_body(self):
        raw = outbound({'capture': '无线电'})
        self.assertEqual(from_wire(BytesIO(raw), str(len(raw))), {'capture': '无线电'})
        self.assertEqual(dict(header_pairs(200, {}, raw))['Content-Length'], str(len(raw)))
        for size in ('40000','-1','zero','130000000'):
            with self.subTest(size=size), self.assertRaises(ValueError):
                from_wire(BytesIO(raw), size)
        broken = self.post('/preview', [], 400)
        self.assertIn('object', broken['detail'])

    def test_preview_and_publish_use_canonical_evidence(self):
        preview = self.post('/preview', self.plan)
        registered = self.post('/plan', self.plan)
        self.assertEqual(preview['checksum'], registered['checksum'])
        self.assertEqual(preview['scope'], registered['scope'])
        self.assertEqual(self.get('/plan?name=turn-5'), registered)
        listed = self.get('/plans?cycle=harbor-language')
        self.assertEqual(listed, [{'plan': 'turn-5', 'checksum': preview['checksum']}])

    def test_train_witness_and_query_actual_uses(self):
        self.post('/plan', self.plan)
        training = self.post('/training', {'name': 'turn-5', 'candidates': ['marina-easy']})
        witness = self.post('/witness', {'name': 'turn-5', 'candidates': ['ridge-hard']})
        receipt = self.get('/events?cycle=harbor-language')
        self.assertEqual(receipt, [witness, training])
        self.assertEqual(witness['current'], training['current'])
        history = self.get('/usage?cycle=harbor-language')
        self.assertEqual(history['actions'], {'train': 1, 'witness': 1})
        self.assertEqual(self.get('/histogram?cycle=harbor-language'), [{'batches': 1, 'negative_count': 1}])

    def test_source_partitions_can_be_compared_without_training(self):
        output = self.post('/repack', dict(self.plan, batch_size=2))
        self.assertTrue(output['equal'])
        self.assertEqual(output['physical_frames'], 24)
        report = self.post('/layout', self.plan)
        self.assertIn('links', report['array_fields'])
        self.assertIn('observations', report['fields'])
        self.assertGreater(report['bytes'], 100)
        self.assertEqual(self.get('/model?cycle=harbor-language', 404)['status'], 'unknown')

    def test_cli_persists_and_queries_independent_step(self):
        with patch('sys.stdout', new_callable=StringIO) as stream:
            self.assertEqual(main(['--journal', str(self.path), 'demo']), 0)
            initial = json.loads(stream.getvalue())
        with patch('sys.stdout', new_callable=StringIO) as stream:
            self.assertEqual(main(['--journal', str(self.path), 'request', 'GET', '/model?cycle=harbor-language']), 0)
            saved = json.loads(stream.getvalue())
        self.assertEqual(initial['model'], saved)
        self.assertEqual(saved['step'], 1)
        self.assertGreater(saved['gain'], 1.0)

    def test_source_alias_error_never_enters_event_feed(self):
        self.post('/plan', self.plan)
        rejected = self.post('/training', {'name': 'turn-5', 'candidates': ['interval-alias']}, 400)
        self.assertIn('ineligible', rejected['detail'])
        self.assertEqual(self.get('/events?cycle=harbor-language'), [])
        invalid_query = self.get('/events?cycle=harbor-language&limit=1&limit=2', 400)
        self.assertEqual(invalid_query['status'], 'invalid')
        self.assertEqual(self.get('/model?cycle=harbor-language')['step'], 0)
