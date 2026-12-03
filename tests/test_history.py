"""Completed local results must survive missing models, servers and browser records."""
from pathlib import Path
import hashlib
import json
import subprocess
import tempfile
import threading
import time
import unittest

from scripts.start_demo import RemoteConnection, load_profile, make_server
from services.history import HistoryService
from services.media.service import MediaService
from services.media.probe import binary, probe
from services.model_adapter.adapter import MockAdapter
from services.task_service.store import TaskStore
from tests.test_startup_offline import request
from tests.test_media import validate_contract


class HistoryTests(unittest.TestCase):
    def test_saved_real_result_can_preview_and_export_on_cpu_without_a_model(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root/'fixture.mp4'
            subprocess.run([binary('ffmpeg'), '-v', 'error', '-f', 'lavfi', '-i', 'testsrc2=size=320x180:rate=10:duration=2', '-c:v', 'libx264', '-threads', '1', '-pix_fmt', 'yuv420p', str(source)], check=True, timeout=20)
            content = source.read_bytes(); sha = hashlib.sha256(content).hexdigest()
            profile = load_profile(); connection = RemoteConnection(profile)
            server = make_server({**profile, 'local_port': 0}, connection, runtime=root/'local')
            thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
            base = f'http://127.0.0.1:{server.server_port}'
            origin, task_id, video_id = 'a'*64, '1'*32, '2'*32
            result = {'api_version': '1', 'video_id': video_id, 'target_ratio': [16, 9], 'engine': 'saved-real-fixture', 'mock': False,
                      'predictions': [{'frame': frame, 'bboxes': [0, 0, 160]} for frame in [2, 3, 4, 5, 12, 13, 14, 15]]}
            task = {'api_version': '1', 'task_id': task_id, 'video_id': video_id, 'target_ratio': [16, 9], 'status': 'succeeded', 'engine': result['engine'], 'mock': False,
                    'progress': {'stage': 'completed', 'percent': 100}, 'result': result, 'error': None,
                    'created_at': '2026-12-03T00:00:00Z', 'updated_at': '2026-12-03T00:00:00Z'}
            prefix = '/history/'+origin
            try:
                self.assertEqual(request(base, f'/api/v1/history/{origin}/uploads?upload_id={video_id}&filename=fixture.mp4&sha256={sha}', content)[0], 201)
                snapshot = {'api_version': '1', 'filename': 'fixture.mp4', 'task': task}
                validate_contract('history-snapshot-request', snapshot)
                status, saved = request(base, f'/api/v1/history/{origin}/snapshot', snapshot)
                self.assertEqual(status, 200); validate_contract('history-snapshot', saved)
                validate_contract('history-list', request(base, '/api/v1/history')[1])
                validate_contract('deployment', request(base, '/api/v1/deployment')[1])
                invalid = {**snapshot, 'task': {**task, 'api_version': '2'}}
                self.assertEqual(request(base, f'/api/v1/history/{origin}/snapshot', invalid)[0], 400)
                self.assertEqual(request(base, prefix+'/api/v1/tasks/'+task_id)[1]['result'], result)
                status, plan = request(base, prefix+'/api/v1/tasks/'+task_id+'/preview')
                self.assertEqual(status, 200); self.assertEqual(len(plan['segments']), 2)
                self.assertEqual(request(base, f'/api/v1/history/{origin}/snapshot', {'api_version': '1', 'filename': 'fixture.mp4', 'task': task, 'preview': plan})[0], 200)
                self.assertEqual(request(base, prefix+'/api/v1/tasks/'+task_id+'/preview', [1, 2])[0], 400)
                self.assertEqual(request(base, prefix+'/api/v1/tasks/'+task_id+'/preview', {'api_version': '1', 'segments': plan['segments'], 'extra': True})[0], 400)
                for format in ['mp4', 'jsonl']:
                    _, export = request(base, prefix+'/api/v1/exports', {'api_version': '1', 'task_id': task_id, 'format': format, 'segments': plan['segments']})
                    for _ in range(150):
                        _, export = request(base, prefix+'/api/v1/exports/'+export['export_id'])
                        if export['status'] in ['succeeded', 'failed']: break
                        time.sleep(.05)
                    self.assertEqual(export['status'], 'succeeded', export)
                    status, data = request(base, prefix+export['artifact']['url'])
                    self.assertEqual(status, 200)
                    self.assertFalse(export['mock'])
                    if format == 'mp4':
                        final = root/'offline.mp4'; final.write_bytes(data)
                        metadata = probe(final); self.assertEqual(metadata['frame_count'], 8)
                        self.assertEqual([metadata['width'], metadata['height']], [160, 90])
                    else:
                        exported = json.loads(data); self.assertEqual(exported['video_id'], video_id); self.assertEqual(len(exported['predictions']), 8)
                self.assertEqual(request(base, '/api/v1/model')[1]['available'], False)
                self.assertEqual(request(base, prefix+'/api/v1/tasks', {'api_version': '1'})[0], 404)
                self.assertEqual(request(base, f'/api/v1/history/{origin}/uploads?upload_id={video_id}&filename=fixture.mp4&sha256={sha}', b'wrong file')[0], 409)
                # Server must enforce the saved fingerprint even if the client omits it.
                self.assertEqual(request(base, f'/api/v1/history/{origin}/uploads?upload_id={video_id}&filename=fixture.mp4', b'wrong file')[0], 409)
                changed = {**task, 'result': {**result, 'predictions': []}}
                self.assertEqual(request(base, f'/api/v1/history/{origin}/snapshot', {'api_version': '1', 'filename': 'fixture.mp4', 'task': changed})[0], 409)
                for archived_source in (root/'local/history'/origin/'uploads').glob('*.mp4'):
                    archived_source.unlink()  # Temporary test archive only.
                self.assertFalse(request(base, '/api/v1/history')[1]['records'][0]['sourceAvailable'])
                self.assertEqual(request(base, prefix+'/api/v1/tasks/'+task_id+'/preview')[0], 200)
                self.assertEqual(json.loads(request(base, prefix+'/api/v1/tasks/'+task_id+'/result-file')[1]), result)
                self.assertEqual(request(base, prefix+export['artifact']['url'])[0], 200, 'An existing artifact must remain downloadable without its source')
            finally:
                connection.close(); server.shutdown(); server.server_close(); thread.join(3)

    def test_local_result_and_existing_export_survive_original_files_unavailable(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = TaskStore(root/'original')
            video = original.uploads/'fixture.mp4'
            subprocess.run([binary('ffmpeg'), '-v', 'error', '-f', 'lavfi', '-i', 'testsrc2=size=320x180:rate=10:duration=1', '-c:v', 'libx264', '-threads', '1', '-pix_fmt', 'yuv420p', str(video)], check=True, timeout=20)
            content = video.read_bytes()
            upload = original.add_upload('4'*32, 'old-local.mp4', video, len(content), hashlib.sha256(content).hexdigest())
            task, _ = original.create_task({'api_version': '1', 'upload_id': upload['upload_id'], 'target_ratio': [16, 9]}, MockAdapter())
            original.claim()
            result = {'api_version': '1', 'video_id': upload['upload_id'], 'target_ratio': [16, 9], 'engine': 'mock-v1', 'mock': True,
                      'predictions': [{'frame': frame, 'bboxes': [0, 0, 160]} for frame in [2, 3, 4]]}
            original.finish(task['task_id'], result=result)
            media = MediaService(original, allow_mock=True)
            export, _ = media.create({'api_version': '1', 'task_id': task['task_id'], 'format': 'mp4'})
            media.run_once()
            artifact, _ = media.artifact_path(export['export_id']); artifact_bytes = artifact.read_bytes()
            service = HistoryService(root/'archive', original.root)
            try:
                record = service.listing()['records'][0]
                context = service.context(record['historyId'], task['task_id'])
                self.assertEqual(context.store.get_task(task['task_id'])['result'], result)
            finally:
                service.close(); media.close()
            # Remove only these temporary fixture files, never an application runtime.
            original.database.unlink(); video.unlink(); artifact.unlink()
            service = HistoryService(root/'archive', original.root)
            try:
                record = service.listing()['records'][0]
                context = service.context(record['historyId'], task['task_id'])
                self.assertTrue(record['sourceAvailable'])
                self.assertEqual(context.media.source(task['task_id'])[2].read_bytes(), content)
                saved, item = context.media.artifact_path(export['export_id'])
                self.assertEqual(saved.read_bytes(), artifact_bytes)
                self.assertEqual(item['status'], 'succeeded')
                self.assertEqual(context.store.get_task(task['task_id'])['result'], result)
            finally:
                service.close()

    def test_completed_local_task_is_discoverable_without_remote_or_browser_storage(self):
        with tempfile.TemporaryDirectory() as directory:
            profile = load_profile()
            connection = RemoteConnection(profile)
            server = make_server({**profile, 'local_port': 0}, connection, runtime=Path(directory)/'local')
            thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
            base = f'http://127.0.0.1:{server.server_port}'
            try:
                _, upload = request(base, '/demo/api/v1/uploads?filename=old-local.mp4', b'fixture-source')
                _, task = request(base, '/demo/api/v1/tasks', {'api_version': '1', 'upload_id': upload['upload_id'], 'target_ratio': [16, 9]})
                for _ in range(50):
                    _, task = request(base, '/demo/api/v1/tasks/'+task['task_id'])
                    if task['status'] == 'succeeded': break
                    time.sleep(.02)
                self.assertEqual(task['status'], 'succeeded')
                status, listing = request(base, '/api/v1/history')
                self.assertEqual(status, 200, 'Completed local results must not depend on the remote inference connection')
                record = next(item for item in listing['records'] if item['id'] == task['task_id'])
                self.assertEqual(record['fileName'], 'old-local.mp4')
                self.assertTrue(record['sourceAvailable'])
                prefix = '/history/'+record['historyId']
                self.assertEqual(request(base, prefix+'/api/v1/tasks/'+task['task_id'])[1]['result'], task['result'])
                self.assertEqual(request(base, prefix+'/api/v1/tasks/'+task['task_id']+'/source'), (200, b'fixture-source'))
            finally:
                connection.close(); server.shutdown(); server.server_close(); thread.join(3)


if __name__ == '__main__': unittest.main()
