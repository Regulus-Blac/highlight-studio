"""Local connection settings and a password SSH stream; no model dependencies."""
import base64
import hashlib
import json
import os
from pathlib import Path
import tempfile

CONFIG_FIELDS = ('host', 'ssh_port', 'user', 'auth_mode', 'remote_root', 'remote_python')


def server_id(profile):
    target = {name: profile[name] for name in ('host', 'ssh_port', 'user', 'remote_root', 'remote_port')}
    target['host'] = target['host'].lower()
    return hashlib.sha256(json.dumps(target, sort_keys=True).encode()).hexdigest()


def revision(profile):
    return hashlib.sha256(json.dumps(public_config(profile), sort_keys=True).encode()).hexdigest()


def public_config(profile):
    return {field: profile.get(field, 'key' if field == 'auth_mode' else None) for field in CONFIG_FIELDS}


def write_config(path, profile):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Explicit allowlist: passwords, host approval and browser data never reach disk.
    data = {key: value for key, value in profile.items() if key in (*CONFIG_FIELDS, 'ssh_alias', 'local_port', 'remote_port')}
    fd, temporary = tempfile.mkstemp(prefix='.connection-', suffix='.json', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2)
            stream.write('\n')
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


class ConnectionIssue(RuntimeError):
    def __init__(self, code, message, fingerprint=None):
        super().__init__(message)
        self.detail = {'code': code, 'message': message}
        if fingerprint:
            self.detail['fingerprint'] = fingerprint


class PasswordProcess:
    """Expose the same stdin/stdout lifecycle as the existing OpenSSH relay."""
    def __init__(self, profile, password, command, fingerprint=None, *, known_hosts=None):
        try:
            import paramiko
        except ImportError:
            raise ConnectionIssue('ssh_dependency_missing', '缺少连接组件，请安装 requirements-demo.txt 后重启。') from None
        self.client = paramiko.SSHClient()
        self.channel = None
        known_hosts = Path(known_hosts) if known_hosts else Path.home()/'.ssh/known_hosts'
        self.client.load_system_host_keys()
        if known_hosts.exists():
            self.client.load_host_keys(str(known_hosts))

        class ConfirmedHost(paramiko.MissingHostKeyPolicy):
            def missing_host_key(policy, client, hostname, key):
                digest = 'SHA256:' + base64.b64encode(hashlib.sha256(key.asbytes()).digest()).decode().rstrip('=')
                if fingerprint != digest:
                    raise ConnectionIssue('host_confirmation_required', '首次连接此服务器，请核对并确认主机指纹。', digest)
                known_hosts.parent.mkdir(parents=True, exist_ok=True)
                client.get_host_keys().add(hostname, key.get_name(), key)
                client.save_host_keys(str(known_hosts))

        self.client.set_missing_host_key_policy(ConfirmedHost())
        try:
            self.client.connect(profile['host'], port=profile['ssh_port'], username=profile['user'],
                                password=password, look_for_keys=False, allow_agent=False,
                                timeout=8, auth_timeout=8, banner_timeout=8)
            transport = self.client.get_transport()
            transport.set_keepalive(20)
            self.channel = transport.open_session(timeout=8)
            # Remote startup logs use a separate, bounded stream, never relay stdout.
            self.channel.exec_command(command)
            self.stdin = self.channel.makefile_stdin('wb')
            self.stdout = self.channel.makefile('rb')
            self.stderr = self.channel.makefile_stderr('rb')
            import threading
            def drain_errors():
                try:
                    while self.stderr.read(4096):
                        pass
                except (OSError, EOFError):
                    pass
            threading.Thread(target=drain_errors, daemon=True).start()
        except paramiko.BadHostKeyException:
            self.client.close()
            raise ConnectionIssue('host_key_changed', '服务器指纹与已信任记录不同，请先核实服务器身份。') from None
        except paramiko.AuthenticationException:
            self.client.close()
            raise ConnectionIssue('authentication_failed', '登录失败，请检查用户名和密码。') from None
        except paramiko.SSHException:
            self.client.close()
            raise ConnectionIssue('ssh_connection_failed', '服务器连接中断或不支持当前登录方式，请检查后重试。') from None
        except BaseException:
            self.client.close()
            raise

    def poll(self):
        transport = self.client.get_transport()
        return 0 if self.channel.closed or not transport or not transport.is_active() else None

    def terminate(self):
        self.channel.close()
        self.client.close()
        self.stderr.close()

    kill = terminate

    def wait(self, timeout=None):
        if self.poll() is None:
            import subprocess
            raise subprocess.TimeoutExpired('SSH relay', timeout)
        self.client.close()
        self.stderr.close()
        return 0
