"""Add the Mozi UI and the guarded control endpoint to the base dashboard."""
import json
from importlib.util import find_spec
from pathlib import Path
from vision_follow_me.dashboard.server import Dashboard, local, read_request, reply

WEB = Path(__file__).resolve().parent / 'web'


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
    if remote:
        from debug.devices import device_fields
        data = read_request(handler, limit=2048, fields=device_fields)
    else:
        data = read_request(handler)
    if data is None:
        return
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


class MotionDashboard(Dashboard):
    has_motion = True

    def __init__(self):
        self.simulation = find_spec('debug') is not None and find_spec('debug.simulation') is not None
        self.slots = {name: (WEB/(name+'.html')).read_text(encoding='utf8')
                      for name in ('scenes','buttons','commands','history','events')}
        self.slots['scripts'] = '<script src="/motion.js" defer></script>'
        self.slots['height'] = '控制采用'
        self.assets = {'/motion.js': (WEB/'motion.js', 'text/javascript')}


    def get(self, handler, route, output):
        if route.startswith('/device/'):
            device_read(handler, route, output.devices)
            return True
        if self.simulation and route in ('/sim', '/sim/data'):
            from debug.simulation.simulation import serve
            serve(handler)
            return True
        if output.devices is not None and route in ('/', '/devices.js', '/devices.css'):
            from debug.devices import device_assets
            return device_assets(self, handler, route)
        return super().get(handler, route, output)

    def post(self, handler, output):
        return change(handler, output.session, output.devices)
