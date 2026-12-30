"""Fixed SSH routes from the operator workstation to one robot's loopback services."""
from base64 import b64encode
from hashlib import sha256
from http.client import HTTPResponse, HTTPException
from ipaddress import IPv4Address, IPv4Network
import json
import re

import paramiko

PRIVATE = tuple(map(IPv4Network, ('10.0.0.0/8', '172.16.0.0/12', '192.168.0.0/16')))
VISION = 8766
RUNTIME = 1024
# Fixed command. Old versions only preview. Web standby also waits for an
# independent neutral posture and an explicit dashboard start. Neither arms.
PREVIEW = ('cd /home/arduino/project/camera/TrackingFollow || exit 1; '
           'set --; if grep -Fq -- "--web-standby" follow.py; then set -- --web-standby; fi; '
           'if grep -Fq -- "--yaw-sign" follow.py; then set -- "$@" --yaw-sign 1; fi; '
           'exec /opt/mozi_venv/bin/python -B follow.py "$@" --camera-backend mozi '
           '--camera 1 --rotate 270 --half-res --port 8766 >/dev/null 2>&1')


class Untrusted(ValueError):
    def __init__(self, fingerprint):
        super().__init__('首次连接，请对照机器人 SSH 主机指纹')
        self.fingerprint = fingerprint


class HostChanged(ValueError):
    pass


class PinnedHost(paramiko.MissingHostKeyPolicy):
    def __init__(self, expected):
        self.expected = expected

    def missing_host_key(self, client, hostname, key):
        fingerprint = 'SHA256:' + b64encode(sha256(key.asbytes()).digest()).decode().rstrip('=')
        if not self.expected:
            raise Untrusted(fingerprint)
        if fingerprint != self.expected:
            raise HostChanged('主机指纹不匹配，已拒绝连接')


def validate(ip, username):
    try:
        addr = IPv4Address(ip)
        if not any(addr in network for network in PRIVATE) or addr.packed[-1] in (0, 255):
            raise ValueError
    except ValueError:
        raise ValueError('请输入局域网 IPv4 地址，例如 192.168.110.144') from None
    if not re.fullmatch(r'[a-z_][a-z0-9_-]{0,31}', username):
        raise ValueError('SSH 用户名无效')


class NotListening(ValueError):
    """The SSH server could not open the remote loopback port."""


class RobotLink:
    simulated = False
    preview = None

    def __init__(self, ip, username='arduino', password='', fingerprint=''):
        validate(ip, username)
        if not password:
            raise ValueError('请输入本次连接的 SSH 密码')
        self.ip = ip
        self.client = paramiko.SSHClient()
        try:
            self.client.load_system_host_keys()
            self.client.set_missing_host_key_policy(PinnedHost(fingerprint))
            self.client.connect(ip, username=username, password=password,
                                allow_agent=False, look_for_keys=False,
                                timeout=4, banner_timeout=4, auth_timeout=5, channel_timeout=2)
            self.transport = self.client.get_transport()
            self.transport.set_keepalive(8)
        except Exception as exc:
            self.client.close()
            if isinstance(exc, Untrusted):
                raise
            if isinstance(exc, (paramiko.BadHostKeyException, HostChanged)):
                raise ValueError('主机指纹已变更，请核对设备后再连接') from None
            if isinstance(exc, paramiko.AuthenticationException) or 'authentication methods' in str(exc):
                raise ValueError('SSH 登录失败，请检查用户名或本次密码') from None
            raise ValueError('无法建立 SSH 连接，请检查 IP、网络和设备的 SSH 服务') from None

    def connected(self):
        return self.transport.is_active() and self.transport.is_authenticated()

    def _request(self, port, path, data=None):
        # Read HTTP directly on the channel. No local listeners, proxy settings or redirects.
        host = f'127.0.0.1:{port}'
        body = b'' if data is None else json.dumps(data, allow_nan=False).encode()
        headers = [f'{"GET" if data is None else "POST"} {path} HTTP/1.1',
                   'Host: '+host, 'Connection: close']
        if data is not None:
            headers.extend(['Origin: http://'+host, 'X-Follow-Request: control',
                            'Content-Type: application/json', f'Content-Length: {len(body)}'])
        try:
            with self.transport.open_channel('direct-tcpip', ('127.0.0.1', port),
                                             ('127.0.0.1', 0), timeout=1.5) as channel:
                channel.settimeout(1.5)
                channel.sendall(('\r\n'.join(headers)+'\r\n\r\n').encode()+body)
                with HTTPResponse(channel) as response:
                    response.begin()
                    if response.status != 200:
                        if path in ('/api/mode', '/api/follow/takeover') and response.status in (400,409,422):
                            refusal = json.loads(response.read(4096))
                            if isinstance(refusal,dict) and isinstance(refusal.get('detail'),str):
                                raise ValueError('板端拒绝操作 · '+refusal['detail'][:240])
                        if path == '/follow/control' and response.status == 409:
                            refusal = json.loads(response.read(4096))
                            if isinstance(refusal, dict) and isinstance(refusal.get('message'), str):
                                raise ValueError('跟随服务拒绝操作 · '+refusal['message'][:240])
                        raise ValueError(f'{port} 返回 HTTP {response.status}，请检查设备状态')
                    if path == '/events':
                        line = response.readline(131073)
                        if not line.startswith(b'data:') or len(line) > 131072:
                            raise ValueError('视觉服务尚未提供有效状态')
                        raw = line[5:]
                    elif path == '/live.jpg?tracking=1':
                        raw = response.read(4*1024*1024 + 1)
                        if len(raw) > 4*1024*1024 or not raw.startswith(b'\xff\xd8') or not raw.endswith(b'\xff\xd9'):
                            raise ValueError('相机未返回有效 JPEG')
                        meta = response.getheader('X-Tracking', '{}')
                        if len(meta) > 8192:
                            raise ValueError('识别数据过大')
                        info = json.loads(meta)
                        if not isinstance(info, dict):
                            raise ValueError('识别数据格式错误')
                        keep = ('size','frame','status','phase','source','event','score','track_ms',
                                'ms','box','raw_box','preview_box','boxes','wave_points','wave_swings',
                                'wave_gap_reset','wave_required','wave_span','detection_threshold','track_threshold')
                        return raw, {k:info[k] for k in keep if k in info}
                    else:
                        raw = response.read(524289)
                        if len(raw) > 524288:
                            raise ValueError('设备响应过大')
                    result = json.loads(raw)
                    if not isinstance(result, dict):
                        raise ValueError('设备状态格式不兼容')
                    return result
        except paramiko.ChannelException as exc:
            if exc.code == 2:
                raise NotListening(f'端口 {port} 未连接') from None
            raise ValueError('SSH 通道被拒绝，请检查 TCP 转发权限') from None
        except (OSError, EOFError, HTTPException, paramiko.SSHException):
            raise ValueError(f'端口 {port} 响应超时或连接中断') from None
        except (UnicodeError, json.JSONDecodeError, RecursionError):
            raise ValueError(f'端口 {port} 返回无效数据') from None

    def status(self):
        return self._request(RUNTIME, '/api/status')

    def takeover(self):
        result = self._request(RUNTIME, '/api/follow/takeover', {})
        if result.get('velocity_owner') != 'reserved':
            raise ValueError('运控尚未确认接管')

    def power(self, mode):
        if mode not in ('neutral','disarmed'):
            raise ValueError('只允许默认姿态或卸力')
        reply = self._request(RUNTIME, '/api/mode', {'mode':mode})
        if reply.get('mode') != mode:
            raise ValueError('板端未确认模式，请核对实际状态')

    def event(self):
        return self._request(VISION, '/events')

    def image(self):
        return self._request(VISION, '/live.jpg?tracking=1')

    def control(self, action, value):
        if action not in ('select', 'start', 'stop'):
            raise ValueError('无效的跟随操作')
        body = {'action': action}
        if action != 'stop':
            body['value'] = value
        self._request(VISION, '/follow/control', body)

    def owns_preview(self):
        return self.preview is not None and not self.preview.exit_status_ready()

    def launch(self):
        if self.owns_preview():
            raise ValueError('预览已启动')
        try:
            channel = self.transport.open_session(timeout=2)
            self.preview = channel
            channel.settimeout(2)
            channel.get_pty()
            channel.exec_command(PREVIEW)
        except (OSError, EOFError, paramiko.SSHException):
            if self.preview is not None:
                self.preview.close()
            raise ValueError('无法启动视觉，请检查板端环境和权限') from None

    def end_preview(self):
        if not self.owns_preview():
            raise ValueError('只能关闭本次连接启动的视觉预览')
        try:
            self.preview.sendall(b'\x03')  # Ctrl+C only on this preview's private PTY.
        except (OSError, EOFError, paramiko.SSHException):
            raise ValueError('关闭视觉的结果未知，请检查设备') from None

    def close(self):
        self.client.close()
