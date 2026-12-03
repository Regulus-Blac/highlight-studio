"""Real local HTTP/SSH regression; temporary credentials, no GPU or remote account."""
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import paramiko
from jsonschema import Draft202012Validator
from referencing import Registry, Resource
from scripts.remote_settings import CONFIG_FIELDS, PasswordProcess, server_id
from scripts.ssh_http_relay import serve
from scripts.start_demo import RemoteConnection, load_profile, make_server
from tests.test_startup_offline import request

ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def ssh_fixture(upstream_port):
    key = paramiko.RSAKey.generate(2048)
    listener = socket.socket(); listener.bind(('127.0.0.1', 0)); listener.listen(10); listener.settimeout(.2)
    stopped, transports, commands, authentications = threading.Event(), [], [], []

    class Auth(paramiko.ServerInterface):
        def __init__(self): self.executed = threading.Event()
        def get_allowed_auths(self, username): return 'password'
        def check_auth_password(self, username, password):
            authentications.append(username)
            return paramiko.AUTH_SUCCESSFUL if (username, password) == ('fixture', 'fixture-password') else paramiko.AUTH_FAILED
        def check_channel_request(self, kind, chanid):
            return paramiko.OPEN_SUCCEEDED if kind == 'session' else paramiko.OPEN_FAILED_ADMINISTRATIVELY_PROHIBITED
        def check_channel_exec_request(self, channel, command):
            commands.append(command.decode()); self.executed.set(); return True

    def session(sock):
        transport = paramiko.Transport(sock); transports.append(transport)
        try:
            transport.add_server_key(key); auth = Auth(); transport.start_server(server=auth)
            channel = transport.accept(8)
            if channel and auth.executed.wait(8):
                with channel.makefile('rb') as source, channel.makefile('wb') as target:
                    serve(upstream_port, source, target)
        except (OSError, EOFError, paramiko.SSHException):
            pass
        finally:
            transport.close()

    def accept():
        while not stopped.is_set():
            try: sock, _ = listener.accept()
            except socket.timeout: continue
            except OSError: break
            threading.Thread(target=session, args=(sock,), daemon=True).start()

    thread = threading.Thread(target=accept, daemon=True); thread.start()
    try:
        yield listener.getsockname()[1], commands, authentications
    finally:
        stopped.set(); listener.close()
        for transport in transports: transport.close()
        thread.join(2)


@contextmanager
def configured_gateway(directory):
    connection = RemoteConnection(load_profile(), saved_config_path=Path(directory)/'connection.json')
    server = make_server({**load_profile(), 'local_port': 0}, connection, runtime=Path(directory)/'media')
    thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
    try:
        yield f'http://127.0.0.1:{server.server_port}', connection
    finally:
        connection.close(); server.shutdown(); server.server_close(); thread.join(3)


def payload(connection, **fields):
    settings = connection.settings()
    return {**settings, 'config': {**settings['config'], **fields}}


def settled(connection):
    connection.thread.join(12)
    assert not connection.thread.is_alive(), 'Connection must finish within its timeout'


class RemoteConfigTests(unittest.TestCase):
    def test_offline_settings_persist_without_password_and_restart_needs_password(self):
        with tempfile.TemporaryDirectory() as directory, configured_gateway(directory) as (base, connection):
            schema = json.loads((ROOT/'contracts/remote-config.schema.json').read_text())
            Draft202012Validator(schema).validate(request(base, '/api/v1/remote-config')[1])
            body = payload(connection, host='offline.example', auth_mode='password')
            body['password'] = 'fixture-password'
            registry = Registry().with_resource('remote-config.schema.json', Resource.from_contents(schema))
            request_schema = json.loads((ROOT/'contracts/remote-config-request.schema.json').read_text())
            Draft202012Validator(request_schema, registry=registry).validate(body)
            with patch.object(connection, '_start_process', side_effect=OSError('Intentionally offline')):
                self.assertEqual(request(base, '/api/v1/remote-config', body)[0], 200)
                settled(connection)
            Draft202012Validator(json.loads((ROOT/'contracts/deployment.schema.json').read_text())).validate(connection.descriptor())
            self.assertNotEqual(connection.descriptor()['server_id'], connection.descriptor()['legacy_server_id'])
            persisted = Path(directory)/'connection.json'
            self.assertNotIn('password', json.loads(persisted.read_text()))
            self.assertNotIn('fixture-password', persisted.read_text())
            self.assertNotIn('fixture-password', json.dumps(request(base, '/api/v1/remote-config')[1]))
            original_revision = connection.settings()['revision']
            unsaved = payload(connection, host='unsaved.example'); unsaved['password'] = 'fixture-password'
            with patch('scripts.start_demo.write_config', side_effect=OSError('Read-only runtime')):
                self.assertEqual(request(base, '/api/v1/remote-config', unsaved)[0], 500)
            self.assertEqual(connection.settings()['revision'], original_revision)
            self.assertEqual(request(base, '/api/v1/remote-config')[1]['config']['host'], 'offline.example')
            self.assertEqual(request(base, '/')[0], 200)
            restarted = RemoteConnection(load_profile(persisted), saved_config_path=persisted)
            try:
                restarted.connect(); settled(restarted)
                self.assertEqual(restarted.issue['code'], 'password_required')
                self.assertIsNone(restarted.password)
            finally: restarted.close()

    def test_validation_revision_origin_and_active_transfer_protect_configuration(self):
        with tempfile.TemporaryDirectory() as directory, configured_gateway(directory) as (base, connection):
            for fields in ({'host': '-oProxyCommand=bad'}, {'ssh_port': True}, {'remote_root': '/root\nwrong'}, {'remote_python': 'python'}, {'auth_mode': 'other'}):
                with self.subTest(fields=fields):
                    self.assertEqual(request(base, '/api/v1/remote-config', payload(connection, **fields))[0], 400)
            bad = payload(connection); bad['command'] = 'anything'
            self.assertEqual(request(base, '/api/v1/remote-config', bad)[0], 400)
            bad = payload(connection); bad['revision'] = '0'*64
            self.assertEqual(request(base, '/api/v1/remote-config', bad)[0], 409)
            self.assertEqual(request(base, '/api/v1/remote-config', payload(connection), {'Origin': 'https://other.example'})[0], 403)
            with connection.transfer_lock:
                self.assertEqual(request(base, '/api/v1/remote-config', payload(connection))[0], 409)
            self.assertFalse((Path(directory)/'connection.json').exists())

    def test_replaced_attempt_cannot_overwrite_the_new_connection_state(self):
        with tempfile.TemporaryDirectory() as directory, configured_gateway(directory) as (base, connection):
            entered, release = threading.Event(), threading.Event()
            processes = []
            def start(profile, *args):
                if profile['host'] == 'slow.example':
                    entered.set(); release.wait(3)
                    process = subprocess.Popen([sys.executable, '-u', '-c', 'import time;print("HIGHLIGHT_RELAY_READY",flush=True);time.sleep(20)'], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
                    processes.append(process); return process
                raise OSError('Offline second server')
            with patch.object(connection, '_start_process', side_effect=start):
                self.assertEqual(request(base, '/api/v1/remote-config', payload(connection, host='slow.example'))[0], 200)
                self.assertTrue(entered.wait(1)); old_thread = connection.thread
                old_id = server_id(connection.profile)
                self.assertEqual(request(base, '/api/v1/remote-config', payload(connection, host='new.example'))[0], 200)
                settled(connection); release.set(); old_thread.join(4)
                self.assertEqual(connection.profile['host'], 'new.example')
                self.assertEqual(connection.status(), 'unavailable')
                self.assertTrue(all(p.poll() is not None for p in processes))
                self.assertEqual(request(base, '/remote/'+old_id+'/api/v1/tasks/'+'a'*32)[0], 409)
                self.assertEqual(request(base, '/demo/ready')[0], 200)

    def test_real_password_ssh_host_confirmation_and_pinned_http_relay(self):
        class Upstream(BaseHTTPRequestHandler):
            def do_GET(self):
                binary = self.path == '/api/v1/fixture-bytes'
                data = bytes(range(256))*1024 if binary else json.dumps({'fixture_remote': True}).encode()
                partial = binary and self.headers.get('Range') == 'bytes=-16'
                if partial: data = data[-16:]
                self.send_response(206 if partial else 200); self.send_header('Content-Type', 'application/octet-stream' if binary else 'application/json'); self.send_header('Content-Length', str(len(data))); self.end_headers(); self.wfile.write(data)
            def do_POST(self):
                data = self.rfile.read(int(self.headers['Content-Length']))
                self.send_response(201); self.send_header('Content-Type', 'application/octet-stream'); self.send_header('Content-Length', str(len(data))); self.end_headers(); self.wfile.write(data)
            def log_message(self, *args): pass
        upstream = ThreadingHTTPServer(('127.0.0.1', 0), Upstream)
        worker = threading.Thread(target=upstream.serve_forever, daemon=True); worker.start()
        try:
            with tempfile.TemporaryDirectory() as directory, ssh_fixture(upstream.server_port) as (port, commands, authentications), configured_gateway(directory) as (base, connection):
                known = Path(directory)/'known_hosts'
                factory = lambda profile, password, command, fingerprint: PasswordProcess(profile, password, command, fingerprint, known_hosts=known)
                with patch('scripts.start_demo.PasswordProcess', side_effect=factory):
                    body = payload(connection, host='127.0.0.1', ssh_port=port, user='fixture', auth_mode='password')
                    body['password'] = 'fixture-password'
                    self.assertEqual(request(base, '/api/v1/remote-config', body)[0], 200); settled(connection)
                    self.assertEqual(connection.issue['code'], 'host_confirmation_required')
                    self.assertEqual(authentications, [], 'Host identity must be confirmed before sending a password')
                    body = payload(connection); body['trust_fingerprint'] = connection.issue['fingerprint']
                    self.assertEqual(request(base, '/api/v1/remote-config', body)[0], 200); settled(connection)
                    self.assertEqual(connection.status(), 'connected')
                    self.assertEqual(authentications, ['fixture'])
                    self.assertTrue(known.exists()); self.assertTrue(commands)
                    self.assertEqual(request(base, '/remote/'+server_id(connection.profile)+'/api/v1/model')[1], {'fixture_remote': True})
                    path = '/remote/'+server_id(connection.profile)+'/api/v1/fixture-bytes'
                    binary = bytes(range(256))*1024
                    self.assertEqual(request(base, path), (200, binary))
                    self.assertEqual(request(base, path, headers={'Range': 'bytes=-16'}), (206, binary[-16:]))
                    self.assertEqual(request(base, path, binary), (201, binary))
                    self.assertTrue(request(base, '/demo/api/v1/model')[1]['mock'])
                    body = payload(connection); body['password'] = 'wrong-password'
                    self.assertEqual(request(base, '/api/v1/remote-config', body)[0], 200); settled(connection)
                    self.assertEqual(connection.issue['code'], 'authentication_failed')
                    self.assertIsNone(connection.password)
                    self.assertNotIn('wrong-password', json.dumps(connection.descriptor()))
                    self.assertNotIn('fixture-password', (Path(directory)/'connection.json').read_text())
                    # A changed key must never fall through to password authentication.
                    prior_authentications = len(authentications)
                    other_key = paramiko.RSAKey.generate(2048)
                    known.write_text(f'[127.0.0.1]:{port} {other_key.get_name()} {other_key.get_base64()}\n')
                    body = payload(connection); body['password'] = 'fixture-password'
                    self.assertEqual(request(base, '/api/v1/remote-config', body)[0], 200); settled(connection)
                    self.assertEqual(connection.issue['code'], 'host_key_changed')
                    self.assertEqual(len(authentications), prior_authentications)
        finally:
            upstream.shutdown(); upstream.server_close(); worker.join(3)


if __name__ == '__main__': unittest.main()
