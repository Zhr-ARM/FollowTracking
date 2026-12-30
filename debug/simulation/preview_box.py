"""仅用标准库演示目标框输入。没有相机和机器人连接。"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from motion_follow_me.controller.control import proposal

PAGE = (Path(__file__).resolve().parents[2] / 'vision_follow_me/dashboard/web/follow.html').read_text(encoding='utf-8')
PAGE = PAGE.replace('<body>', '<body class="demo">').encode()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        url = urlsplit(self.path)
        if url.path in ('/sim', '/sim/data'):
            from debug.simulation.simulation import serve
            return serve(self)
        if url.path == '/':
            body, mime = PAGE, 'text/html'
        elif url.path == '/sample':
            q = parse_qs(url.query)
            try:
                x = int(q['x'][0]) * 10
                h = int(q['h'][0]) * 8
                valid = q['valid'][0] == '1'
                if not (80 <= x <= 920 and 40 <= h <= 760):
                    return self.send_error(400)
            except (KeyError, ValueError):
                return self.send_error(400)
            b = [x-75,400-h/2,x+75,400+h/2]
            d = dict(valid=valid, state='predicted' if valid else 'lost', read_mono_s=0,
                     size=[1000,800], pred_ex_left=round(1-x/500,4), pred_height_ratio=h/800,
                     pred_box=b, raw_box=b, box=b, processing_ms=0, verify_age_ms=0)
            pkt = dict(valid=valid, state=d['state'], size=d['size'], cx=x, cy=400, pred_box=b,
                       ex_left=d['pred_ex_left'], height_ratio=h/800, advice=proposal(d),
                       backend='模拟框', images={}, live=False)
            body, mime = json.dumps(pkt).encode(), 'application/json'
        else:
            return self.send_error(404)
        self.send_response(200)
        self.send_header('Content-Type', mime+'; charset=utf-8')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == '__main__':
    with ThreadingHTTPServer(('127.0.0.1',8766), Handler) as server:
        print('闭环仿真  http://127.0.0.1:8766/sim\n模拟框演示  http://127.0.0.1:8766  Ctrl+C 退出', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
