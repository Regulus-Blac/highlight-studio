"""Start the local test page immediately; connect the saved remote in the background."""
import argparse
import base64
import json
import os
from pathlib import Path
import queue
import re
import shlex
import shutil
import subprocess
import sys
import threading
import webbrowser

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from apps.backend.server import make_server as make_local_server
from services.model_adapter.adapter import MockAdapter
from services.media.probe import MediaError, binary
from services.task_service.store import TaskError
from services.history import HistoryService
from scripts.remote_settings import (CONFIG_FIELDS, ConnectionIssue, PasswordProcess,
                                     public_config, revision, server_id, write_config)

try:
    from .ssh_http_relay import drain_response
except ImportError:
    from ssh_http_relay import drain_response

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / 'config' / 'demo.json'
ASSETS = {'/': ('index.html', 'text/html; charset=utf-8'),
          '/assets/app.js': ('app.js', 'text/javascript; charset=utf-8'),
          '/assets/styles.css': ('styles.css', 'text/css; charset=utf-8')}


def load_profile(path=DEFAULT_CONFIG):
    return validate_profile(json.loads(Path(path).read_text(encoding='utf-8-sig')))


def validate_profile(profile):
    if not isinstance(profile, dict):
        raise ValueError('Connection configuration must be an object')
    for field in ('host', 'user'):
        if not isinstance(profile.get(field), str) or len(profile[field]) > (253 if field == 'host' else 128) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*', profile[field]):
            raise ValueError('Invalid connection field: ' + field)
    for field in ('ssh_port', 'remote_port', 'local_port'):
        if type(profile.get(field)) is not int or not 1 <= profile[field] <= 65535:
            raise ValueError('Invalid connection port: ' + field)
    for field in ('remote_root', 'remote_python'):
        value = profile.get(field)
        if not isinstance(value, str) or len(value) > 4096 or not value.startswith('/') or any(ord(char) < 32 for char in value):
            raise ValueError('Invalid remote path: ' + field)
    if profile.get('auth_mode', 'key') not in ('key', 'password'):
        raise ValueError('Invalid authentication mode')
    alias = profile.get('ssh_alias')
    if alias is not None and (not isinstance(alias, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*', alias)):
        raise ValueError('Invalid SSH alias')
    return profile


def find_ssh():
    if os.name == 'nt':
        for executable in ('C:/Program Files/OpenSSH/ssh.exe', 'C:/Windows/System32/OpenSSH/ssh.exe'):
            if Path(executable).is_file():
                return executable
    executable = shutil.which('ssh')
    if not executable:
        raise RuntimeError('Please install OpenSSH before starting the demo')
    return executable


def ssh_target(profile, executable):
    alias = profile.get('ssh_alias')
    if alias:
        result = subprocess.run([executable, '-G', alias], capture_output=True, text=True, timeout=10, check=True)
        settings = dict(line.split(None, 1) for line in result.stdout.splitlines() if ' ' in line)
        if settings.get('hostname') != alias:
            actual = (settings.get('hostname'), settings.get('user'), settings.get('port'))
            expected = (profile['host'], profile['user'], str(profile['ssh_port']))
            if actual != expected:
                raise ValueError('The saved SSH alias differs from config/demo.json; update the saved configuration')
            return [alias]
    return ['-p', str(profile['ssh_port']), '-l', profile['user'], profile['host']]


def remote_command(profile):
    return (f"cd {shlex.quote(profile['remote_root'])} && bash app/scripts/demo_service.sh real 1>&2 && "
            f"exec {shlex.quote(profile['remote_python'])} -u app/scripts/ssh_http_relay.py --port {profile['remote_port']}")


def stop_process(process):
    if process is None:
        return
    if process.poll() is None:
        process.terminate()
    try:
        process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
    for stream in (process.stdin, process.stdout):
        if stream:
            stream.close()


class RemoteConnection:
    def __init__(self, profile, *, config_path=None, saved_config_path=None, process=None, startup_timeout=240, local_demo=True):
        self.profile, self.config_path = profile, config_path
        self.saved_config_path = Path(saved_config_path) if saved_config_path else None
        self.process, self.startup_timeout = process, startup_timeout
        self.local_demo = local_demo
        self.lock, self.transfer_lock = threading.RLock(), threading.Lock()
        self.closed, self.thread = threading.Event(), None
        self._status = 'connected' if process else 'unavailable'
        self.generation, self.password, self.fingerprint, self.issue = 0, None, None, None
        self.legacy_server_id = server_id(load_profile(config_path) if config_path else profile)

    def status(self):
        with self.lock:
            if self._status == 'connected' and (not self.process or self.process.poll() is not None):
                self._status = 'unavailable'
            return self._status

    def descriptor(self):
        result = {'location': 'remote', 'mode': 'real', 'transport': 'ssh'}
        if self.local_demo:
            with self.lock:
                result.update(connection=self.status(), local_demo=True, server_id=server_id(self.profile),
                              legacy_server_id=self.legacy_server_id,
                              remote_config=self.saved_config_path is not None, connection_error=self.issue)
        return result

    def settings(self):
        with self.lock:
            return {'api_version': '1', 'config': public_config(self.profile), 'revision': revision(self.profile)}

    def apply(self, payload):
        if not self.saved_config_path:
            raise TaskError(404, 'not_found', '此启动方式不支持修改连接，请使用 Start-Demo 启动。')
        if not isinstance(payload, dict) or set(payload) - {'api_version', 'config', 'revision', 'password', 'trust_fingerprint'} or payload.get('api_version') != '1':
            raise TaskError(400, 'invalid_request', '服务器配置格式无效。')
        fields = payload.get('config')
        if not isinstance(fields, dict) or set(fields) != set(CONFIG_FIELDS):
            raise TaskError(400, 'invalid_request', '请完整填写服务器连接信息。')
        password = payload.get('password')
        if password is not None and (not isinstance(password, str) or len(password) > 4096):
            raise TaskError(400, 'invalid_request', '密码格式无效。')
        trust = payload.get('trust_fingerprint')
        if trust is not None and not isinstance(trust, str):
            raise TaskError(400, 'invalid_request', '主机确认格式无效。')
        if not self.transfer_lock.acquire(blocking=False):
            raise TaskError(409, 'connection_busy', '正在传输文件，请完成后再更换服务器。')
        try:
            with self.lock:
                if payload.get('revision') != revision(self.profile):
                    raise TaskError(409, 'configuration_changed', '配置已在其他页面更新，请重新读取后再保存。')
                profile = {**self.profile, **fields}
                if (profile['host'], profile['user'], profile['ssh_port']) != (self.profile['host'], self.profile['user'], self.profile['ssh_port']):
                    profile.pop('ssh_alias', None)
                    if self.config_path:
                        defaults = load_profile(self.config_path)
                        if all(profile[field] == defaults[field] for field in ('host', 'user', 'ssh_port')) and defaults.get('ssh_alias'):
                            profile['ssh_alias'] = defaults['ssh_alias']
                try:
                    validate_profile(profile)
                except ValueError:
                    raise TaskError(400, 'invalid_request', '请检查地址、端口、用户名及高级设置中的绝对路径。') from None
                if trust and (not self.issue or trust != self.issue.get('fingerprint') or server_id(profile) != server_id(self.profile)):
                    raise TaskError(400, 'invalid_request', '主机确认信息已失效，请重新连接。')
                if profile['auth_mode'] == 'password' and not password:
                    if profile == self.profile and self.password:
                        password = self.password
                    else:
                        raise TaskError(400, 'password_required', '请输入本次连接使用的密码。')
                write_config(self.saved_config_path, profile)
                self.profile, self.password, self.fingerprint = profile, password if profile['auth_mode'] == 'password' else None, trust
                self._restart()
            return self.settings()
        finally:
            self.transfer_lock.release()

    def connect(self):
        with self.lock:
            if self.status() == 'connected' or self.closed.is_set() or self.thread and self.thread.is_alive():
                return
            path = self.saved_config_path if self.saved_config_path and self.saved_config_path.exists() else self.config_path
            if path:
                try:
                    profile = load_profile(path)
                    profile['local_port'] = self.profile['local_port']
                    self.profile = profile
                except (ValueError, OSError):
                    self.issue = {'code': 'invalid_configuration', 'message': '保存的服务器配置无法读取，请在设置中重新保存。'}
                    return
            self._restart()

    def _restart(self):
        previous, self.process = self.process, None
        self.generation += 1
        self.issue = None
        self._status = 'connecting'
        stop_process(previous)
        args = (self.generation, dict(self.profile), self.password, self.fingerprint)
        self.thread = threading.Thread(target=self._connect, args=args, name='demo-remote-connect', daemon=True)
        self.thread.start()

    def _start_process(self, profile=None, password=None, fingerprint=None):
        profile = profile or self.profile
        if profile.get('auth_mode') == 'password':
            if not password:
                raise ConnectionIssue('password_required', '请输入密码后连接。密码不会在重启后保留。')
            return PasswordProcess(profile, password, remote_command(profile), fingerprint)
        ssh = find_ssh()
        command = [ssh, '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8',
                   '-o', 'ServerAliveInterval=20', '-o', 'ServerAliveCountMax=3',
                   *ssh_target(profile, ssh), remote_command(profile)]
        return subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def _connect(self, generation=None, profile=None, password=None, fingerprint=None):
        generation = self.generation if generation is None else generation
        process, connected, issue = None, False, None
        try:
            process = self._start_process(profile, password, fingerprint)
            with self.lock:
                if self.closed.is_set() or generation != self.generation:
                    return
                self.process = process
            ready = queue.Queue()
            def read_marker():
                try:
                    ready.put(process.stdout.readline(65537))
                except (OSError, ValueError, EOFError):
                    ready.put(b'')
            threading.Thread(target=read_marker, daemon=True).start()
            marker = ready.get(timeout=self.startup_timeout).strip()
            if marker != b'HIGHLIGHT_RELAY_READY' or process.poll() is not None:
                raise ConnectionIssue('remote_start_failed', '远程服务未就绪。请检查登录方式、部署目录和服务器运行状态。')
            with self.lock:
                if not self.closed.is_set() and generation == self.generation:
                    self._status, connected = 'connected', True
        except ConnectionIssue as error:
            issue = error.detail
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError, queue.Empty):
            issue = {'code': 'connection_failed', 'message': '暂时无法连接服务器，请检查地址、端口、认证和服务器状态后重试。'}
        finally:
            if not connected:
                with self.lock:
                    if generation == self.generation:
                        if self.process is process:
                            self.process = None
                        self._status, self.issue = 'unavailable', issue
                        if issue and issue['code'] == 'authentication_failed':
                            self.password = None
                stop_process(process)
                if issue and generation == self.generation:
                    print('Remote connection unavailable: '+issue['code']+'. Local page remains available.', file=sys.stderr, flush=True)

    def invalidate(self, process):
        with self.lock:
            if self.process is process:
                self.process, self._status = None, 'unavailable'
        stop_process(process)

    def close(self):
        self.closed.set()
        with self.lock:
            self.generation += 1
            process, self.process = self.process, None
            self._status, self.password, self.fingerprint = 'unavailable', None, None
        stop_process(process)
        if self.thread:
            self.thread.join(timeout=5)


def demo_adapter():
    # Media simulation is optional; missing CPU tools must not block the page.
    try:
        from PIL import Image  # noqa: F401
        from services.model_adapter.development import SyntheticMediaAdapter
        binary('ffmpeg'); binary('ffprobe')
        return SyntheticMediaAdapter()
    except (ImportError, OSError, MediaError):
        return MockAdapter()


def make_server(profile, process, *, runtime=None, adapter=None, history_roots=()):
    connection = process if isinstance(process, RemoteConnection) else RemoteConnection(profile, process=process, local_demo=False)
    server = make_local_server(port=profile['local_port'], runtime=runtime or ROOT/'runtime/gpu-demo/local',
                               adapter=adapter or MockAdapter(), allow_mock_media=True)
    base = server.RequestHandlerClass
    history = HistoryService(server.store.root/'history', server.store.root, history_roots)
    original_close = server.server_close
    def close_with_history():
        history.close()
        original_close()
    server.server_close = close_with_history

    class Handler(base):
        def handle_request(self):
            origin = f'http://127.0.0.1:{self.server.server_port}'
            if self.headers.get('Host') != origin.removeprefix('http://') or self.headers.get('Origin', origin) != origin:
                self.error(403, 'origin_not_allowed', 'Only same-origin requests are allowed')
                return
            if connection.local_demo and history.handle(self):
                return
            if connection.local_demo and self.path.startswith(('/api/v1/demo-sample', '/sample/api/v1/')):
                method = getattr(super(), 'do_'+self.command, None)
                if method: method()
                else: self.error(405, 'method_not_allowed', 'Use GET or POST')
                return
            if self.path == '/api/v1/remote-config' and connection.local_demo:
                if not connection.saved_config_path:
                    self.error(404, 'not_found', 'Use Start-Demo to configure the remote')
                    return
                try:
                    if self.command == 'GET':
                        self.respond(200, connection.settings())
                    elif self.command == 'POST':
                        self.respond(200, connection.apply(self.read_json()))
                    else:
                        self.error(405, 'method_not_allowed', 'Use GET or POST')
                except TaskError as error:
                    self.error(error.status, error.code, str(error))
                except OSError:
                    self.error(500, 'configuration_save_failed', '无法保存本机配置，请检查运行目录的写入权限。')
                return
            pinned = re.fullmatch(r'/remote/([a-f0-9]{64})(/.*)', self.path)
            if pinned:
                if pinned[1] != server_id(connection.profile):
                    self.error(409, 'configuration_changed', '当前连接已更换，请回到原服务器后查看该任务。')
                    return
                self.path = pinned[2]
            if self.path.startswith('/demo/') and connection.local_demo:
                self.path = self.path[len('/demo'):]
                method = getattr(super(), 'do_'+self.command, None)
                if method:
                    method()
                else:
                    self.error(405, 'method_not_allowed', 'Method is unavailable')
                return
            if self.command == 'GET' and (self.path in ASSETS or self.path == '/health'):
                super().do_GET()
                return
            if self.command == 'GET' and self.path == '/api/v1/deployment':
                descriptor = connection.descriptor()
                if connection.local_demo:
                    descriptor.update(local_history=True, local_history_id=history.local_id)
                self.respond(200, descriptor)
                return
            if self.command == 'POST' and self.path == '/api/v1/deployment' and connection.local_demo:
                try:
                    if self.read_json() != {}:
                        raise ValueError('Reconnect accepts an empty object only')
                except (ValueError, TaskError):
                    self.error(400, 'invalid_request', 'Reconnect accepts an empty JSON object')
                    return
                connection.connect()
                self.respond(200, connection.descriptor())
                return
            if connection.status() != 'connected':
                if self.command == 'GET' and self.path == '/api/v1/model':
                    self.respond(200, {'api_version': '1', 'engine': 'remote-unavailable', 'mock': False,
                                       'available': False, 'prediction_api_version': '1'})
                elif self.command == 'GET' and self.path == '/ready':
                    self.respond(503, {'ready': False, 'engine': 'remote-unavailable', 'mock': False})
                else:
                    self.error(503, 'remote_unavailable', 'Remote server is not connected; local demo remains available')
                return
            try:
                length = int(self.headers.get('Content-Length', '0'))
            except ValueError:
                self.send_error(400)
                return
            if not 0 <= length <= 512 * 1024 * 1024:
                self.send_error(413)
                return
            with connection.transfer_lock:
                if pinned and pinned[1] != server_id(connection.profile):
                    self.error(409, 'configuration_changed', '当前连接已更换，请刷新后重试。')
                    return
                process = connection.process
                responded = False
                try:
                    if process is None or process.poll() is not None:
                        self.error(503, 'remote_unavailable', 'Remote server is not connected')
                        return
                    head = {'method': self.command, 'path': self.path, 'headers': dict(self.headers), 'length': length}
                    process.stdin.write((json.dumps(head) + '\n').encode())
                    remaining = length
                    while remaining:
                        chunk = self.rfile.read(min(remaining, 49152))
                        if not chunk:
                            raise EOFError('Upload interrupted')
                        process.stdin.write(base64.b64encode(chunk) + b'\n')
                        remaining -= len(chunk)
                    process.stdin.flush()
                    response = json.loads(process.stdout.readline(65537))
                    disconnected = False
                    try:
                        self.send_response(response['status'])
                        for key, value in response['headers'].items():
                            self.send_header(key, value)
                        self.end_headers()
                        responded = True
                    except OSError:
                        disconnected = True
                    drain_response(process.stdout, None if disconnected else self.wfile, response['length'])
                except Exception as error:
                    connection.invalidate(process)
                    if not responded:
                        self.error(503, 'remote_unavailable', 'Remote connection ended; local demo remains available')
                    self.close_connection = True
                    print(f'Remote connection interrupted ({type(error).__name__}). Local page remains available.', flush=True)

        do_GET = do_POST = do_PUT = do_DELETE = do_OPTIONS = handle_request

    server.RequestHandlerClass = Handler
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--no-browser', action='store_true')
    parser.add_argument('--runtime', type=Path, default=ROOT/'runtime/gpu-demo/local', help='Separate local demonstration data')
    args = parser.parse_args()
    saved_config = args.runtime/'connection.json'
    defaults = load_profile(args.config)
    profile = load_profile(saved_config) if saved_config.exists() else defaults
    profile['local_port'] = defaults['local_port']
    connection = RemoteConnection(profile, config_path=args.config, saved_config_path=saved_config)
    server = None
    try:
        server = make_server(profile, connection, runtime=args.runtime, adapter=demo_adapter(), history_roots=[ROOT/'runtime'])
        connection.connect()
        address = f"http://127.0.0.1:{profile['local_port']}"
        print('Ready: ' + address, flush=True)
        if not args.no_browser:
            webbrowser.open(address)
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if server:
            server.server_close()
        connection.close()


if __name__ == '__main__':
    main()
