"""Durable local copies of completed v1 results; never loads or runs a model."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import threading
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

from services.media.http import send_file
from services.media.plan import make_plan
from services.media.probe import MediaError, digest_file
from services.media.service import MediaService
from services.model_adapter.adapter import validate_result
from services.model_adapter.command import UnavailableAdapter
from services.task_service.store import TaskError, TaskStore, now
from services.task_service.worker import TaskWorker

ID = r'[a-f0-9]{32}'
ORIGIN = r'[a-f0-9]{64}'


def local_id(root):
    return hashlib.sha256(('local:'+str(Path(root).resolve())).encode()).hexdigest()


@contextmanager
def read_database(path):
    connection = sqlite3.connect(Path(path).resolve().as_uri()+'?mode=ro', uri=True, timeout=3)
    connection.row_factory = sqlite3.Row
    try:
        yield connection
    finally:
        connection.close()


class StoredMedia(MediaService):
    def preview(self, task_id, edits=None):
        snapshot = self.store.root/'snapshots'/f'{task_id}.json'
        if not snapshot.exists():
            return super().preview(task_id, edits)
        saved = json.loads(snapshot.read_text(encoding='utf-8'))
        if not saved.get('metadata'):
            return super().preview(task_id, edits)
        task = self.store.get_task(task_id)
        plan = make_plan(task['result'], saved['metadata'], edits)
        return {**plan, 'source_sha256': saved['source_sha256'], 'source_url': f'/api/v1/tasks/{task_id}/source'}


class HistoryContext:
    def __init__(self, root):
        self.lock = threading.RLock()
        self.store = TaskStore(root)
        self.media = StoredMedia(self.store, allow_mock=True)
        self.worker = TaskWorker(self.store, UnavailableAdapter(), self.media)
        self.worker.start()  # The only enqueued work here is CPU media export.

    def import_task(self, task, filename, preview=None):
        fields = {'api_version', 'task_id', 'video_id', 'target_ratio', 'status', 'progress', 'engine', 'mock', 'created_at', 'updated_at', 'result', 'error'}
        if (not isinstance(task, dict) or set(task) != fields or task.get('api_version') != '1'
                or not re.fullmatch(ID, str(task.get('task_id', ''))) or task.get('status') != 'succeeded'
                or task.get('progress') != {'stage': 'completed', 'percent': 100} or task.get('error') is not None
                or any(not isinstance(task.get(key), str) or not task[key] for key in ('created_at', 'updated_at'))
                or not isinstance(filename, str) or not 1 <= len(filename) <= 255):
            raise TaskError(400, 'invalid_history', '只能保存已经完成的预测结果。')
        result = task.get('result')
        request = {'api_version': '1', 'video_id': task.get('video_id'), 'video_path': 'local-history', 'target_ratio': task.get('target_ratio')}
        try:
            validate_result(result, request)
            if result['engine'] != task['engine'] or result['mock'] != task['mock']:
                raise ValueError('Inconsistent result identity')
        except (KeyError, TypeError, ValueError):
            raise TaskError(400, 'invalid_history', '历史结果必须是完整、匹配的 v1 预测对象。') from None
        timestamp = now()
        with self.store.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            old = db.execute('SELECT result FROM tasks WHERE task_id=?', (task['task_id'],)).fetchone()
            encoded = json.dumps(result, sort_keys=True)
            if old and json.dumps(json.loads(old['result']), sort_keys=True) != encoded:
                raise TaskError(409, 'history_conflict', '该历史记录已有不同的预测结果，不会覆盖。')
            db.execute("INSERT OR IGNORE INTO tasks VALUES (?,?,?,?,?,'succeeded',?,NULL,?,?,NULL)",
                       (task['task_id'], json.dumps(request), 'stored-result', task['engine'], int(task['mock']), encoded,
                        task.get('created_at') or timestamp, task.get('updated_at') or timestamp))
            db.execute('CREATE TABLE IF NOT EXISTS history_names (task_id TEXT PRIMARY KEY, filename TEXT NOT NULL)')
            db.execute('INSERT OR REPLACE INTO history_names VALUES (?,?)', (task['task_id'], str(filename)[:255]))
        if preview is not None:
            try:
                metadata = preview['metadata']
                make_plan(result, metadata)
                sha = preview['source_sha256']
                if not isinstance(sha, str) or not re.fullmatch(ORIGIN, sha):
                    raise ValueError('Missing source fingerprint')
            except (KeyError, ValueError, TypeError, ZeroDivisionError, MediaError):
                raise TaskError(400, 'invalid_history', '预览元数据不完整，原预测结果仍已保留。') from None
            folder = self.store.root/'snapshots'; folder.mkdir(exist_ok=True)
            temporary = folder/(uuid4().hex+'.tmp')
            temporary.write_text(json.dumps({'metadata': metadata, 'source_sha256': sha}), encoding='utf-8')
            temporary.replace(folder/(task['task_id']+'.json'))

    def source_path(self, upload_id, filename):
        suffix = Path(filename).suffix.lower()
        if suffix not in {'.mp4', '.mov', '.webm', '.mkv', '.avi'}:
            raise TaskError(400, 'invalid_history', '请选择原始视频文件。')
        return self.store.uploads/(hashlib.sha256(upload_id.encode()).hexdigest()+suffix)

    def store_source(self, upload_id, filename, source, size, digest):
        with self.lock:
            return self._store_source(upload_id, filename, source, size, digest)

    def _store_source(self, upload_id, filename, source, size, digest):
        with self.store.connect() as db:
            old = db.execute('SELECT * FROM uploads WHERE upload_id=?', (upload_id,)).fetchone()
            for task in db.execute('SELECT task_id,request FROM tasks'):
                if json.loads(task['request'])['video_id'] != upload_id: continue
                metadata = self.store.root/'snapshots'/(task['task_id']+'.json')
                if metadata.is_file() and json.loads(metadata.read_text(encoding='utf-8'))['source_sha256'] != digest:
                    raise TaskError(409, 'source_changed', '所选视频与已保存的原视频摘要不同。')
        if old and old['sha256'] != digest:
            raise TaskError(409, 'source_changed', '所选视频与本机存档的原视频不一致。')
        destination = self.source_path(upload_id, filename)
        if source.resolve() != destination.resolve() and (not destination.exists() or digest_file(destination) != digest):
            temporary = destination.with_name(uuid4().hex+destination.suffix)
            try:
                os.link(source, temporary)
            except OSError:
                shutil.copyfile(source, temporary)
            temporary.replace(destination)
        if not old:
            self.store.add_upload(upload_id, filename, destination, size, digest)
        elif not Path(old['path']).is_file():
            with self.store.connect() as db:
                db.execute('UPDATE uploads SET path=? WHERE upload_id=?', (str(destination), upload_id))

    def close(self):
        self.worker.close()


class HistoryService:
    def __init__(self, root, local_runtime, search_roots=()):
        self.root = Path(root).resolve(); self.root.mkdir(parents=True, exist_ok=True)
        self.local_runtime = Path(local_runtime).resolve()
        self.local_id = local_id(self.local_runtime)
        self.search_roots = [self.local_runtime, *(Path(p).resolve() for p in search_roots)]
        self.lock, self.contexts, self.locals = threading.RLock(), {}, {}
        self.closed = False

    def discover(self):
        with self.lock:
            for root in self.search_roots:
                if not root.exists(): continue
                for database in root.rglob('tasks.sqlite3'):
                    if database.resolve().is_relative_to(self.root): continue
                    self.locals[local_id(database.parent)] = database.parent.resolve()

    def context(self, origin, task_id=None):
        if not re.fullmatch(ORIGIN, origin):
            raise TaskError(400, 'invalid_history', '无效的存档标识。')
        with self.lock:
            if self.closed: raise TaskError(503, 'history_unavailable', '本机历史服务正在停止。')
            if task_id and origin not in self.locals:
                self.discover()  # A preset-demo runtime may have appeared after page startup.
            if origin not in self.contexts:
                self.contexts[origin] = HistoryContext(self.root/origin)
            context = self.contexts[origin]
            original = self.locals.get(origin)
            if original and task_id and (original/'tasks.sqlite3').is_file():
                with read_database(original/'tasks.sqlite3') as db:
                    row = db.execute("SELECT * FROM tasks WHERE task_id=? AND status='succeeded'", (task_id,)).fetchone()
                    if row:
                        task = TaskStore.public(row)
                        upload = db.execute('SELECT * FROM uploads WHERE upload_id=?', (task['video_id'],)).fetchone()
                        filename = upload['filename'] if upload else 'video.mp4'
                        if upload:
                            source = Path(upload['path']).resolve()
                            if source.is_file() and source.is_relative_to(original):
                                context.store_source(upload['upload_id'], filename, source, upload['size_bytes'], upload['sha256'])
                        context.import_task(task, filename)
                        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                        if 'exports' in tables:
                            for export in db.execute("SELECT * FROM exports WHERE status='succeeded'"):
                                if json.loads(export['request'])['task_id'] != task_id or not re.fullmatch(ID, export['export_id']): continue
                                artifact = json.loads(export['artifact'])
                                format = json.loads(export['request'])['format']
                                if format not in ('mp4', 'jsonl'): continue
                                file = original/'exports'/export['export_id']/('artifact.'+format)
                                target = context.store.root/'exports'/export['export_id']/('artifact.'+format)
                                if not file.is_file() or digest_file(file) != artifact['sha256']: continue
                                target.parent.mkdir(exist_ok=True)
                                if not target.exists():
                                    try: os.link(file, target)
                                    except OSError: shutil.copyfile(file, target)
                                with context.store.connect() as copied:
                                    copied.execute('INSERT OR IGNORE INTO exports VALUES (?,?,?,?,?,?,?,?,?)', tuple(export))
            return context

    def listing(self):
        self.discover()
        records = {}
        databases = [(origin, root/'tasks.sqlite3', False) for origin, root in self.locals.items()]
        databases += [(p.parent.name, p, True) for p in self.root.glob('*/tasks.sqlite3')]
        for origin, database, archived in databases:
            try:
                with read_database(database) as db:
                    tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                    for row in db.execute("SELECT task_id,request,engine,mock,status,created_at FROM tasks WHERE status='succeeded' ORDER BY created_at DESC LIMIT 100"):
                        task_request = json.loads(row['request'])
                        upload = db.execute('SELECT * FROM uploads WHERE upload_id=?', (task_request['video_id'],)).fetchone()
                        name = db.execute('SELECT filename FROM history_names WHERE task_id=?', (row['task_id'],)).fetchone() if 'history_names' in tables else None
                        record = {'id': row['task_id'], 'uploadId': task_request['video_id'], 'fileName': upload['filename'] if upload else name['filename'] if name else '历史视频',
                                  'ratio': task_request['target_ratio'], 'status': row['status'], 'created': row['created_at'], 'engine': row['engine'], 'mock': bool(row['mock']),
                                  'historyId': origin, 'execution': 'debug' if row['mock'] else 'cloud', 'sourceAvailable': bool(upload and Path(upload['path']).is_file())}
                        records[(origin, row['task_id'])] = record
            except (sqlite3.Error, ValueError, KeyError, OSError):
                continue  # A missing/corrupt optional old runtime cannot hide other records.
        return {'api_version': '1', 'local_history_id': self.local_id, 'records': sorted(records.values(), key=lambda r: r['created'], reverse=True)[:100]}

    def upload(self, handler, origin, query):
        fields = parse_qs(query)
        upload_id = fields.get('upload_id', [''])[0]
        filename = fields.get('filename', [''])[0].replace('\\', '/').rsplit('/', 1)[-1]
        expected = fields.get('sha256', [''])[0]
        if not 1 <= len(upload_id) <= 256 or not filename or len(filename) > 255 or (expected and not re.fullmatch(ORIGIN, expected)):
            raise TaskError(400, 'invalid_history', '原视频标识或摘要无效。')
        context = self.context(origin)
        context.source_path(upload_id, filename)
        size = handler.content_length(512*1024*1024)
        temporary = context.store.uploads/(uuid4().hex+'.partial')
        digest, remaining = hashlib.sha256(), size
        try:
            handler.connection.settimeout(30)
            with temporary.open('xb') as output:
                while remaining:
                    chunk = handler.rfile.read(min(remaining, 1024*1024))
                    if not chunk: raise TaskError(400, 'incomplete_upload', '原视频上传未完成。')
                    digest.update(chunk); output.write(chunk); remaining -= len(chunk)
            sha = digest.hexdigest()
            if expected and sha != expected: raise TaskError(409, 'source_changed', '所选文件不是记录对应的原视频。')
            context.store_source(upload_id, filename, temporary, size, sha)
        finally:
            temporary.unlink(missing_ok=True)
        return {'api_version': '1', 'upload_id': upload_id, 'filename': filename, 'size_bytes': size, 'sha256': sha, 'created_at': now()}

    def handle(self, handler):
        parsed = urlsplit(handler.path)
        path, method = parsed.path, handler.command
        if path == '/api/v1/history' and method == 'GET':
            handler.respond(200, self.listing()); return True
        control = re.fullmatch('/api/v1/history/('+ORIGIN+')/(uploads|snapshot)', path)
        route = re.fullmatch('/history/('+ORIGIN+')(/api/v1/.*)', path)
        if not control and not route: return False
        try:
            if control:
                if method != 'POST': raise TaskError(405, 'method_not_allowed', 'Use POST')
                origin, action = control.groups()
                if action == 'uploads':
                    handler.respond(201, self.upload(handler, origin, parsed.query))
                else:
                    try:
                        body = json.loads(handler.rfile.read(handler.content_length(32*1024*1024)))
                        if not isinstance(body, dict) or body.get('api_version') != '1' or set(body) - {'api_version', 'task', 'filename', 'preview'}:
                            raise ValueError('Invalid snapshot request')
                        context = self.context(origin, body['task']['task_id'])
                        context.import_task(body['task'], body['filename'], body.get('preview'))
                    except (KeyError, TypeError, ValueError):
                        raise TaskError(400, 'invalid_history', '历史结果格式无效。') from None
                    with context.store.connect() as db:
                        upload = db.execute('SELECT path FROM uploads WHERE upload_id=?', (body['task']['video_id'],)).fetchone()
                    handler.respond(200, {'api_version': '1', 'history_id': origin, 'task_id': body['task']['task_id'], 'source_available': bool(upload and Path(upload['path']).is_file())})
                return True
            origin, resource = route.groups()
            match = re.fullmatch('/api/v1/tasks/('+ID+')(?:/(source|preview|result|result-file))?', resource)
            if match:
                task_id, action = match.groups()
                context = self.context(origin, task_id)
                if not action and method == 'GET': handler.respond(200, context.store.get_task(task_id))
                elif action == 'result' and method == 'GET': handler.respond(200, context.store.get_task(task_id)['result'])
                elif action == 'result-file' and method == 'GET':
                    data = (json.dumps(context.store.get_task(task_id)['result'], ensure_ascii=False)+'\n').encode()
                    handler.send_response(200); handler.send_header('Content-Type', 'application/x-ndjson'); handler.send_header('Content-Length', str(len(data))); handler.end_headers(); handler.wfile.write(data)
                elif action == 'source' and method == 'GET':
                    _, upload, source = context.media.source(task_id)
                    mime = 'video/webm' if source.suffix == '.webm' else 'video/mp4'
                    send_file(handler, source, mime, upload['sha256'])
                elif action == 'preview' and method in ('GET', 'POST'):
                    edits = None
                    if method == 'POST':
                        payload = handler.read_json()
                        if not isinstance(payload, dict) or set(payload) != {'api_version', 'segments'} or payload['api_version'] != '1' or not isinstance(payload['segments'], list):
                            raise TaskError(400, 'invalid_request', '请提交完整的 v1 片段调整。')
                        edits = payload['segments']
                    handler.respond(200, context.media.preview(task_id, edits))
                else: raise TaskError(405, 'method_not_allowed', '历史结果不能重新预测或取消。')
            elif resource == '/api/v1/exports' and method == 'POST':
                context = self.context(origin)
                item, created = context.media.create(handler.read_json(), handler.headers.get('Idempotency-Key'))
                handler.respond(202 if created else 200, item)
            else:
                match = re.fullmatch('/api/v1/exports/('+ID+')(?:/(file))?', resource)
                if not match or method != 'GET': raise TaskError(404, 'not_found', 'Unknown history route')
                context = self.context(origin)
                if not match[2]: handler.respond(200, context.media.get(match[1]))
                else:
                    file, item = context.media.artifact_path(match[1])
                    send_file(handler, file, 'video/mp4' if item['format'] == 'mp4' else 'application/x-ndjson', item['artifact']['sha256'])
        except TaskError as error:
            handler.error(error.status, error.code, str(error))
        except MediaError as error:
            handler.error(422, error.code, str(error))
        except (OSError, sqlite3.Error):
            handler.error(503, 'history_unavailable', '本机历史文件暂不可用，请检查存档目录。')
        return True

    def close(self):
        with self.lock:
            self.closed = True
            contexts = list(self.contexts.values())
        for context in contexts: context.close()
