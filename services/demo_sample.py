"""A local, explicitly labelled preset demo. Never loads an inference model."""
from copy import deepcopy
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import threading
from urllib.parse import urlsplit

from services.history import local_id
from services.media.http import send_file
from services.media.plan import make_plan
from services.media.probe import MediaError, digest_file
from services.media.service import MediaService
from services.model_adapter.adapter import AdapterError, MockAdapter, validate_request, validate_result
from services.task_service.store import TaskError, TaskStore
from services.task_service.worker import TaskWorker

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ASSETS = ROOT/'runtime/demo-sample'
ENGINE = 'preset-demo-v1'


def load_assets(root):
    root = Path(root)
    source = root/'source.mp4'
    data = json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    if (data['api_version'] != '1' or not re.fullmatch(r'[a-f0-9]{64}', data['sha256'])
            or data['sample_id'] != data['sha256'][:32] or digest_file(source) != data['sha256']):
        raise ValueError('Demo source differs from its fixed manifest')
    for ratio in ([9, 16], [16, 9]):
        result = data['results'][':'.join(map(str, ratio))]
        validate_result(result, {'api_version': '1', 'video_id': data['sample_id'], 'video_path': str(source), 'target_ratio': ratio})
        if result['engine'] != ENGINE or result['mock'] is not True:
            raise ValueError('Demo results must stay explicitly synthetic')
        make_plan(result, data['metadata'])
    return data


class PresetAdapter(MockAdapter):
    engine = ENGINE

    def __init__(self, assets, *, delay=10):
        self.assets, self.delay = deepcopy(assets), delay
        self.identity = ENGINE+':'+assets['sha256']
        self.stopping = threading.Event()

    def predict(self, request):
        validate_request(request)
        if request['video_id'] != self.assets['sample_id']:
            raise AdapterError('invalid_request', 'The preset demo accepts only its fixed video')
        key = ':'.join(map(str, request['target_ratio']))
        if key not in self.assets['results']:
            raise AdapterError('invalid_request', 'Select one of the two demo ratios')
        if self.stopping.wait(self.delay):
            raise AdapterError('worker_interrupted', 'The preset demonstration was stopped', True)
        return deepcopy(self.assets['results'][key])

    def close(self):
        self.stopping.set()


class DemoSampleService:
    def __init__(self, runtime, assets=DEFAULT_ASSETS, *, delay=10):
        self.root, self.assets_root = Path(runtime).resolve(), Path(assets).resolve()
        self.history_id = local_id(self.root)
        self.delay, self.lock, self.context = delay, threading.RLock(), None
        self.closed = False
        self.assets = None
        try:
            self.assets = load_assets(self.assets_root)
        except (OSError, ValueError, KeyError, TypeError, ArithmeticError, MediaError):
            pass  # A missing optional sample cannot prevent normal page startup.

    def descriptor(self):
        sample = None
        if self.assets:
            sample = {'sample_id': self.assets['sample_id'], 'history_id': self.history_id,
                      'title': self.assets['title'], 'filename': '默认示例视频.mp4',
                      'description': '预设三段高光，仅演示操作流程，不调用 AI 模型。',
                      'source_url': '/api/v1/demo-sample/source', 'metadata': self.assets['metadata'],
                      'demo_seconds': 10, 'mock': True}
        return {'api_version': '1', 'available': bool(sample), 'sample': sample}

    def get_context(self):
        with self.lock:
            if self.closed:
                raise TaskError(503, 'sample_unavailable', '示例演示服务已停止。')
            if not self.assets:
                raise TaskError(503, 'sample_unavailable', '默认示例视频尚未准备，可先选择本机视频。')
            if self.context is None:
                store = TaskStore(self.root)
                source = self.assets_root/'source.mp4'
                upload_id = self.assets['sample_id']
                target = store.uploads/(upload_id+'.mp4')
                if not target.exists():
                    try: os.link(source, target)
                    except OSError: shutil.copyfile(source, target)
                if digest_file(target) != self.assets['sha256']:
                    raise TaskError(409, 'source_changed', '本机示例视频已改变，请重新准备示例。')
                with store.connect() as db:
                    existing = db.execute('SELECT upload_id FROM uploads WHERE upload_id=?', (upload_id,)).fetchone()
                if not existing:
                    store.add_upload(upload_id, '默认示例视频.mp4', target, target.stat().st_size, self.assets['sha256'])
                media = MediaService(store, allow_mock=True)
                adapter = PresetAdapter(self.assets, delay=self.delay)
                worker = TaskWorker(store, adapter, media)
                worker.start()
                self.context = (store, media, worker)
            return self.context

    def handle(self, handler):
        path, method = urlsplit(handler.path).path, handler.command
        control = path in ('/api/v1/demo-sample', '/api/v1/demo-sample/source', '/api/v1/demo-sample/tasks')
        if not control and not path.startswith('/sample/api/v1/'):
            return False
        host = handler.headers.get('Host', '')
        if host not in (f'127.0.0.1:{handler.server.server_port}', f'localhost:{handler.server.server_port}') or handler.headers.get('Origin', 'http://'+host) != 'http://'+host:
            handler.error(403, 'origin_not_allowed', 'Only local same-origin demo requests are allowed')
            return True
        try:
            if path == '/api/v1/demo-sample' and method == 'GET':
                handler.respond(200, self.descriptor()); return True
            if path == '/api/v1/demo-sample/source' and method == 'GET':
                if not self.assets:
                    raise TaskError(503, 'sample_unavailable', '默认示例视频尚未准备。')
                source = self.assets_root/'source.mp4'
                if digest_file(source) != self.assets['sha256']:
                    raise TaskError(409, 'source_changed', '默认示例视频与预设结果不匹配。')
                send_file(handler, source, 'video/mp4', self.assets['sha256']); return True
            store, media, worker = self.get_context()
            if path == '/api/v1/demo-sample/tasks' and method == 'POST':
                body = handler.read_json()
                if (not isinstance(body, dict) or set(body) != {'api_version', 'sample_id', 'target_ratio'}
                        or body['api_version'] != '1' or body['sample_id'] != self.assets['sample_id']
                        or body['target_ratio'] not in ([9, 16], [16, 9])):
                    raise TaskError(400, 'invalid_request', '请选择默认示例和支持的画幅。')
                item, created = store.create_task({'api_version': '1', 'upload_id': body['sample_id'], 'target_ratio': body['target_ratio']}, worker.adapter, handler.headers.get('Idempotency-Key'))
                handler.respond(202 if created else 200, item); return True
            route = path.removeprefix('/sample')
            match = re.fullmatch(r'/api/v1/tasks/([a-f0-9]{32})(?:/(source|preview|result|cancel))?', route)
            if match:
                task_id, action = match.groups()
                if not action and method == 'GET': handler.respond(200, store.get_task(task_id))
                elif action == 'cancel' and method == 'POST': handler.respond(200, store.cancel(task_id))
                elif action == 'result' and method == 'GET':
                    task = store.get_task(task_id)
                    if task['status'] != 'succeeded': raise TaskError(409, 'result_not_available', '请等待示例演示完成。')
                    handler.respond(200, task['result'])
                elif action == 'source' and method == 'GET':
                    _, upload, source = media.source(task_id)
                    send_file(handler, source, 'video/mp4', upload['sha256'])
                elif action == 'preview' and method in ('GET', 'POST'):
                    edits = None
                    if method == 'POST':
                        body = handler.read_json()
                        if not isinstance(body, dict) or set(body) != {'api_version', 'segments'} or body['api_version'] != '1' or not isinstance(body['segments'], list):
                            raise TaskError(400, 'invalid_request', '请提交完整的 v1 片段调整。')
                        edits = body['segments']
                    handler.respond(200, media.preview(task_id, edits))
                else: raise TaskError(405, 'method_not_allowed', 'Unsupported demo operation')
            elif route == '/api/v1/exports' and method == 'POST':
                item, created = media.create(handler.read_json(), handler.headers.get('Idempotency-Key'))
                handler.respond(202 if created else 200, item)
            else:
                match = re.fullmatch(r'/api/v1/exports/([a-f0-9]{32})(?:/(file))?', route)
                if not match or method != 'GET': raise TaskError(404, 'not_found', 'Unknown demo route')
                if not match[2]: handler.respond(200, media.get(match[1]))
                else:
                    file, item = media.artifact_path(match[1])
                    send_file(handler, file, 'video/mp4' if item['format'] == 'mp4' else 'application/x-ndjson', item['artifact']['sha256'])
        except TaskError as error:
            handler.error(error.status, error.code, str(error))
        except MediaError as error:
            handler.error(422, error.code, str(error))
        except (OSError, ValueError, KeyError, TypeError, ArithmeticError, sqlite3.Error):
            handler.error(503, 'sample_unavailable', '示例文件暂不可用，请检查本机示例资料。')
        return True

    def close(self):
        with self.lock:
            self.closed = True
            context = self.context
        if context: context[2].close()
