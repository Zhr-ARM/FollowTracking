"""Loopback dashboard and optional workstation device routes."""
import json
from pathlib import Path
import re

WEB = Path(__file__).resolve().parents[1] / 'web'
PAGES = {
    '/': ('dashboard.html', 'text/html'),
    '/dashboard.css': ('dashboard.css', 'text/css'),
    '/dashboard.js': ('dashboard.js', 'text/javascript'),
    '/devices.js': ('devices.js', 'text/javascript'),
    '/devices.css': ('devices.css', 'text/css'),
    '/vision': ('follow.html', 'text/html'),
    '/predict': ('follow.html', 'text/html'),
}


def serve_asset(handler, route, devices=None):
    file, mime = PAGES[route]
    payload = (WEB/file).read_bytes()
    if devices and route == '/':
        payload = payload.replace(b'<body>', b'<body data-devices>')
    handler.send(200, mime+'; charset=utf-8', payload)


def reply(handler, code, **data):
    handler.send(code, 'application/json; charset=utf-8', json.dumps(data, allow_nan=False).encode())


def local(handler, write=False):
    host = handler.headers.get('Host', '')
    origin = handler.headers.get('Origin')
    return (re.fullmatch(r'(?:127\.0\.0\.1|localhost)(?::[0-9]{1,5})?', host)
            and (origin in ('http://'+host, 'https://'+host) or not write and origin is None)
            and handler.headers.get('X-Follow-Request') == 'control')


def device_read(handler, route, devices):
    if not devices or route not in ('/device/status', '/device/live.jpg'):
        return reply(handler, 404, message='设备管理未启用')
    if not local(handler):
        return reply(handler, 403, message='仅接受本机同源请求')
    if route == '/device/status':
        return reply(handler, 200, **devices.snapshot())
    try:
        image, meta = devices.image(handler.headers.get('X-Device-Token'))
        if len(json.dumps(meta, allow_nan=False)) > 8192:
            raise ValueError('识别数据过大')
    except ValueError as exc:
        return reply(handler, 409, message=str(exc))
    handler.send(200, 'image/jpeg', image, meta)


def change(handler, session, devices=None):
    remote = devices and handler.path == '/device/control'
    if not remote and handler.path != '/follow/control':
        return reply(handler, 404, message='未知接口')
    if not local(handler, write=True) or handler.headers.get_content_type() != 'application/json':
        return reply(handler, 403, message='仅接受本机同源控制台请求')
    try:
        n = int(handler.headers.get('Content-Length', '0'))
        if not 0 < n <= (2048 if remote else 512):
            raise ValueError
        handler.connection.settimeout(2)
        data = json.loads(handler.rfile.read(n))
        if (not isinstance(data, dict) or 'action' not in data
                or not all(isinstance(v, str) for v in data.values())):
            raise ValueError
        allowed = {'action', 'value'}
        if remote:
            allowed = ({'action', 'ip', 'username', 'password', 'fingerprint'}
                       if data['action'] == 'connect' else {'action', 'token', 'value'})
        if set(data) - allowed:
            raise ValueError
    except (ValueError, OSError, RecursionError):
        return reply(handler, 400, message='无效请求')
    try:
        if remote:
            devices.change(data)
        else:
            if devices and devices.snapshot().get('simulated') and data['action'] in ('select','start'):
                raise ValueError('正在设备演练，请使用设备管理区')
            session.change(data['action'], data.get('value'))
    except ValueError as exc:
        extra = {'fingerprint': exc.fingerprint} if hasattr(exc, 'fingerprint') else {}
        return reply(handler, 409, message=str(exc), **extra)
    reply(handler, 200, message='已受理')
