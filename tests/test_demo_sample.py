"""Preset demo timing/isolation and actual CPU exports; no model inference."""
from contextlib import contextmanager
import json
import shutil
from pathlib import Path
import tempfile
import threading
import time
import unittest

from apps.backend.server import make_server
from scripts.prepare_demo_sample import prepare
from services.demo_sample import DemoSampleService, ENGINE
from services.media.probe import probe
from services.model_adapter.adapter import MockAdapter
from tests.test_media import validate_contract
from tests.test_startup_offline import request


class NeverPredict(MockAdapter):
    available = False
    calls = 0

    def predict(self, request):
        self.calls += 1
        raise AssertionError('The configured model must never receive a preset sample')


@contextmanager
def serve(root, assets, delay=.05):
    adapter = NeverPredict()
    server = make_server(port=0, runtime=root, adapter=adapter, sample_assets=assets)
    server.demo_sample.delay = delay
    server.RequestHandlerClass.log_message = lambda *args: None
    thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
    try:
        yield f'http://127.0.0.1:{server.server_port}', server, adapter
    finally:
        server.shutdown(); server.server_close(); thread.join(3)


def wait_for(base, path):
    for _ in range(250):
        _, item = request(base, path)
        if item['status'] in ('succeeded', 'failed'): return item
        time.sleep(.02)
    raise AssertionError('Timed out waiting for preset demo/export')


class DemoSampleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.assets = Path(cls.directory.name)/'assets'
        cls.manifest = prepare(cls.assets)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def test_preset_runs_without_upload_or_configured_model_and_exports_both_ratios(self):
        with tempfile.TemporaryDirectory() as directory, serve(directory, self.assets) as (base, server, model):
            status, info = request(base, '/api/v1/demo-sample')
            self.assertEqual(status, 200); validate_contract('demo-sample', info)
            self.assertTrue(info['available']); sample_id = info['sample']['sample_id']
            self.assertEqual(request(base, '/ready')[0], 503)
            self.assertEqual(request(base, '/api/v1/demo-sample/source', headers={'Range': 'bytes=0-15'})[0], 206)
            for ratio in [[9, 16], [16, 9]]:
                body = {'api_version': '1', 'sample_id': sample_id, 'target_ratio': ratio}
                validate_contract('demo-sample-request', body)
                key = str(ratio)
                status, task = request(base, '/api/v1/demo-sample/tasks', body, {'Idempotency-Key': key})
                self.assertEqual(status, 202); self.assertEqual(task['status'], 'queued'); validate_contract('task', task)
                task_path = '/sample/api/v1/tasks/'+task['task_id']
                task = wait_for(base, task_path)
                self.assertEqual(task['status'], 'succeeded', task)
                self.assertEqual(task['engine'], ENGINE); self.assertTrue(task['mock'])
                self.assertEqual(task['result'], self.manifest['results'][':'.join(map(str, ratio))])
                self.assertEqual(request(base, '/api/v1/demo-sample/tasks', body, {'Idempotency-Key': key})[1]['task_id'], task['task_id'])
                _, plan = request(base, task_path+'/preview'); validate_contract('preview', plan)
                self.assertEqual(len(plan['segments']), 3)
                for format in ('jsonl', 'mp4'):
                    _, item = request(base, '/sample/api/v1/exports', {'api_version': '1', 'task_id': task['task_id'], 'format': format})
                    item = wait_for(base, '/sample/api/v1/exports/'+item['export_id'])
                    self.assertEqual(item['status'], 'succeeded', item); self.assertTrue(item['mock'])
                    status, content = request(base, '/sample'+item['artifact']['url'])
                    self.assertEqual(status, 200)
                    if format == 'jsonl':
                        result = json.loads(content); self.assertEqual(result['engine'], ENGINE); self.assertTrue(result['mock'])
                    else:
                        output = Path(directory)/('check-'+str(ratio[0])+'.mp4'); output.write_bytes(content)
                        metadata = probe(output)
                        self.assertEqual(metadata['frame_count'], len(plan['frame_crops']))
                        self.assertTrue(metadata['has_audio'])
                        self.assertEqual([metadata['width'], metadata['height']], [plan['output']['width'], plan['output']['height']])
            self.assertEqual(model.calls, 0)
            with server.store.connect() as db:
                self.assertEqual(db.execute('SELECT count(*) FROM tasks').fetchone()[0], 0)
                self.assertEqual(db.execute('SELECT count(*) FROM uploads').fetchone()[0], 0)
            self.assertEqual(request(base, '/api/v1/demo-sample', headers={'Origin': 'https://other.example'})[0], 403)
            self.assertEqual(request(base, '/api/v1/demo-sample/tasks', {**body, 'sample_id': '0'*32})[0], 400)

    def test_missing_sample_and_stopping_during_wait_are_explicit(self):
        with tempfile.TemporaryDirectory() as directory:
            with serve(Path(directory)/'missing', Path(directory)/'no-assets') as (base, _, _):
                info = request(base, '/api/v1/demo-sample')[1]; validate_contract('demo-sample', info)
                self.assertFalse(info['available']); self.assertEqual(request(base, '/')[0], 200)
                self.assertEqual(request(base, '/api/v1/demo-sample/tasks', {})[0], 503)
            damaged = Path(directory)/'damaged-assets'; damaged.mkdir()
            shutil.copyfile(self.assets/'source.mp4', damaged/'source.mp4')
            data = json.loads((self.assets/'manifest.json').read_text(encoding='utf-8'))
            data['metadata']['fps_num'] = 0
            (damaged/'manifest.json').write_text(json.dumps(data), encoding='utf-8')
            unavailable = DemoSampleService(Path(directory)/'damaged-runtime', damaged)
            self.assertFalse(unavailable.descriptor()['available'])
            unavailable.close()
            service = DemoSampleService(Path(directory)/'stopping', self.assets, delay=10)
            store, _, worker = service.get_context()
            task, _ = store.create_task({'api_version': '1', 'upload_id': self.manifest['sample_id'], 'target_ratio': [9, 16]}, worker.adapter)
            for _ in range(50):
                if store.get_task(task['task_id'])['status'] == 'running': break
                time.sleep(.01)
            started = time.monotonic(); service.close()
            self.assertLess(time.monotonic()-started, 1)
            self.assertEqual(store.get_task(task['task_id'])['error']['code'], 'worker_interrupted')


if __name__ == '__main__': unittest.main()
