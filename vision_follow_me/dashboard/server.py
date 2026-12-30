"""Shared dashboard and vision-only routes."""
import json
from ..config import timing as tm
from pathlib import Path
import re

WEB = Path(__file__).resolve().parent / 'web'
PAGES = {
    '/': ('dashboard.html', 'text/html'),
    '/dashboard.css': ('dashboard.css', 'text/css'),
    '/dashboard.js': ('dashboard.js', 'text/javascript'),
    '/vision': ('follow.html', 'text/html'),
    '/predict': ('follow.html', 'text/html'),
}

def reply(handler, code, **data):
    handler.send(code, 'application/json; charset=utf-8', json.dumps(data, allow_nan=False).encode())


def local(handler, write=False):
    host = handler.headers.get('Host', '')
    origin = handler.headers.get('Origin')
    address, port = handler.server.server_address
    if address == '127.0.0.1':
        # The VS Code or SSH port on the operator's computer can differ.
        allowed = re.fullmatch(r'(?:127\.0\.0\.1|localhost)(?::[0-9]{1,5})?', host)
    else:
        allowed = host == f'{address}:{port}'
    return (allowed
            and (origin in ('http://'+host, 'https://'+host) or not write and origin is None)
            and handler.headers.get('X-Follow-Request') == 'control')



def read_request(handler, *, limit=512, fields=None):
    if not local(handler, write=True) or handler.headers.get_content_type() != 'application/json':
        reply(handler, 403, message='仅接受当前控制台的同源请求')
        return None
    try:
        n = int(handler.headers.get('Content-Length', '0'))
        if not 0 < n <= limit:
            raise ValueError
        handler.connection.settimeout(2)
        data = json.loads(handler.rfile.read(n))
        if (not isinstance(data, dict) or 'action' not in data
                or not all(isinstance(v, str) for v in data.values())):
            raise ValueError
        allowed = fields(data['action']) if fields else {'action', 'value'}
        if set(data) - allowed:
            raise ValueError
    except (ValueError, OSError, RecursionError):
        reply(handler, 400, message='无效请求')
        return None
    return data


class Dashboard:
    """A visual dashboard has no motion or device routes."""
    slots = dict(height='水平偏差',
                 scripts='<link rel="stylesheet" href="/vision.css"><script src="/vision.js" defer></script>',
                 history=(WEB/'trend.html').read_text(encoding='utf8'))
    assets = {'/vision.js': (WEB/'vision.js', 'text/javascript'),
              '/vision.css': (WEB/'vision.css', 'text/css')}
    simulation = False
    has_motion = False

    def serve_asset(self, handler, route):
        if route in self.assets:
            path, mime = self.assets[route]
        else:
            file, mime = PAGES[route]
            path = WEB / file
        if mime == 'text/html':
            html = path.read_text(encoding='utf8')
            if not self.simulation:
                html = re.sub(r'<a [^>]*href="/sim"[^>]*>.*?</a>', '', html)
            html = re.sub(r'<!--slot:(\w+)-->', lambda match: self.slots.get(match[1], ''), html)
            payload = html.encode()
        else:
            payload = path.read_bytes()
        handler.send(200, mime+'; charset=utf-8', payload)

    def get(self, handler, route, output):
        if route == '/capabilities':
            reply(handler, 200, vision=True, motion=self.has_motion, devices=output.devices is not None,
                  simulation=self.simulation)
            return True
        if route in PAGES or route in self.assets:
            self.serve_asset(handler, route)
            return True
        return False

    def post(self, handler, output):
        if handler.path != '/vision/control':
            return reply(handler, 404, message='未知接口')
        data = read_request(handler)
        if data is None:
            return
        try:
            output.session.change(data['action'], data.get('value'))
        except ValueError as exc:
            return reply(handler, 409, message=str(exc))
        reply(handler, 200, message='已受理')


def three_view(base, output):
    dashboard = getattr(output, 'dashboard', None) or Dashboard()

    class ThreeView(base):
        def put(self, key, frame, data):
            # Leave both source images untouched. JPEG is cached by frame in Preview.
            super().put(key, frame, data)
            output.image(key,frame.number)

        def tracking_jpeg(self):
            # Use the actual detection frame before acquisition, then the tracked
            # camera frame. A box from another timestamp would drift on motion.
            live = self.get('live')
            if live is None:
                return None
            frame, status = live
            if status.get('status') == 'lost':
                kf = output.current(control=True)
                if kf['valid'] and kf['size'] == (frame.image.shape[1], frame.image.shape[0]):
                    payload, meta = self.jpeg('live')
                    if meta.get('frame') == frame.number:
                        return payload, dict(meta, source='kf', event='kf-bridge', status='tracking',
                                             box=kf['pred_box'], raw_box=None, score=None)
            candidate = self.get('yolo')
            if (not any(status.get(k) for k in ('preview_box','box','raw_box'))
                    and status.get('status') != 'tracking' and candidate and candidate[1].get('boxes')
                    and candidate[0].number <= frame.number
                    and frame.time-candidate[1].get('ready_time', candidate[0].time) < 1.0):
                payload, meta = self.jpeg('yolo')
                if meta.get('boxes') and meta['frame'] <= frame.number:
                    return payload, dict(meta, boxes=meta['boxes'][:20], status=status['status'],
                                         event=status.get('event'), source='detection')
            payload, meta = self.jpeg('live')
            return payload, dict(meta, source='tracker')

        def handler(self):
            preview = self
            original = super().handler()
            class Handler(original):
                def end_headers(self):
                    self.send_header('X-Frame-Options', 'DENY')
                    self.send_header('X-Content-Type-Options', 'nosniff')
                    super().end_headers()

                def do_POST(self):
                    dashboard.post(self, output)

                def do_GET(self):
                    route = self.path.partition('?')[0]
                    if self.path == '/live.jpg?tracking=1':
                        result = preview.tracking_jpeg()
                        if result is None:
                            return self.send(503, 'text/plain', b'Waiting for camera')
                        return self.send(200, 'image/jpeg', *result)
                    if dashboard.get(self, route, output):
                        return
                    if route == '/classic':
                        self.path = '/'
                        return super().do_GET()
                    if route == '/predict.json':
                        return self.send(200,'application/json',json.dumps(
                            output.current(),allow_nan=False).encode())
                    if route not in ('/events','/kf.ndjson'):
                        return super().do_GET()
                    try:
                        self.send_response(200)
                        web = route == '/events'
                        self.send_header('Content-Type','text/event-stream; charset=utf-8' if web else 'application/x-ndjson')
                        self.send_header('Cache-Control','no-cache, no-transform')
                        self.send_header('X-Accel-Buffering','no')
                        self.send_header('Connection','close')
                        self.end_headers()
                        self.connection.settimeout(tm.WEB_TIMEOUT)
                        seq=0
                        while not output.closed.is_set():
                            data=output.next_packet(seq,web)
                            if data is None:
                                if web:
                                    self.wfile.write(b': idle\n\n')
                                    self.wfile.flush()
                                continue
                            seq=data['seq']
                            pkt=json.dumps(data,separators=(',',':'),allow_nan=False)
                            self.wfile.write((('data: '+pkt+'\n\n') if web else pkt+'\n').encode())
                            self.wfile.flush()
                            if web:
                                output.closed.wait(1./output.args.web_hz)
                    except OSError:
                        pass
                    finally:
                        self.close_connection = True
            return Handler
    return ThreeView
