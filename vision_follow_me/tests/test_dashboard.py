"""Vision-only dashboard and snapshot contract without camera or Mozi."""
import http.client
import io
import json
from http.server import ThreadingHTTPServer
from threading import Thread
from unittest import TestCase

from vision_follow_me import VisionPipeline
from vision_follow_me.dashboard.preview import Preview
from vision_follow_me.dashboard.server import three_view


class Standalone(TestCase):
    def setUp(self):
        self.output = VisionPipeline.from_args(['--no-wave'])
        self.output.sink = io.StringIO()
        self.addCleanup(self.output.close)
        preview = three_view(Preview, self.output)()
        self.server = ThreadingHTTPServer(('127.0.0.1', 0), preview.handler())
        self.addCleanup(self.server.server_close)
        Thread(target=self.server.serve_forever, args=(.02,), daemon=True).start()
        self.addCleanup(self.server.shutdown)

    def request(self, route, action=None):
        host = f'127.0.0.1:{self.server.server_port}'
        headers = {'Origin': 'http://' + host, 'X-Follow-Request': 'control',
                   'Content-Type': 'application/json'}
        conn = http.client.HTTPConnection(host, timeout=2)
        try:
            conn.request('POST' if action else 'GET', route,
                         json.dumps(action) if action else None, headers)
            reply = conn.getresponse()
            return reply.status, reply.read()
        finally:
            conn.close()

    def test_no_robot_routes_or_assets(self):
        page = self.request('/')[1]
        self.assertIn(b'/vision.js', page)
        self.assertNotIn(b'id="start"', page)
        self.assertNotIn(b'/motion.js', page)
        self.assertNotIn(b'/sim"', page)
        self.assertNotIn(b'<!--slot:', page)
        self.assertEqual(json.loads(self.request('/capabilities')[1]),
                         dict(vision=True, motion=False, simulation=False, devices=False))
        for path in ('/motion.js', '/devices.js', '/sim'):
            self.assertEqual(self.request(path)[0], 404)
        for path in ('/follow/control', '/device/control', '/api/command', '/api/mode'):
            self.assertEqual(self.request(path, dict(action='start'))[0], 404)
        self.assertEqual(self.request('/vision/control', dict(action='start'))[0], 409)

    def test_switch_resets_target(self):
        out = self.output
        self.assertFalse(out.get_target().valid)
        out.accept(dict(frame=10, valid=True, target_id=1, source='yolo',
                        read_mono_s=out.now(), processing_ms=3),
                   (5, 5, 45, 55), None, (100, 100), None)
        out.tick()
        target = out.get_target()
        self.assertTrue(target.valid)
        self.assertEqual((target.frame, target.height, target.error), (10, .5, .5))
        self.assertEqual(self.request('/vision/control', dict(action='tracking', value='wave'))[0], 200)
        self.assertEqual(out.switch_tracking(), 'wave')
        self.assertFalse(out.get_target().valid)
