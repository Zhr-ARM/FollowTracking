"""In-memory board, real worker threads and loopback web API. No hardware I/O."""
import http.client
import io
import json
from http.server import ThreadingHTTPServer
import threading
from time import monotonic, sleep
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import follow
import motion
from src.demo_board import DemoBoard
from src.gaits import registry
from src.session import FollowSession
from test_neutral import status


def make_output():
    args = SimpleNamespace(demo=True, live=False, neutral=False, predict_ms=500, gap_ms=1500,
                           sink=io.StringIO(), kf_hz=30, web_hz=10, camera_backend='local')
    output = follow.PredictionOutput(args)
    output.virtual = DemoBoard(output.session)
    return output


def observe(output):
    board = output.virtual.request('status')
    output.session.observe(board, monotonic(), monotonic(), registry(board['policies']))


class Session(unittest.TestCase):
    def setUp(self):
        self.out = make_output()
        self.s = self.out.session
        observe(self.out)

    def test_select_start_stop_and_latch(self):
        self.s.change('select', 'walk')
        with self.assertRaises(ValueError):
            self.s.change('start', 'default')
        self.s.change('start', 'walk')
        with self.assertRaises(ValueError):
            self.s.change('select', 'posture_loco')
        self.s.change('stop')
        self.assertEqual(self.s.intent(), (False, 'walk', True))
        with self.assertRaises(ValueError):
            self.s.change('start', 'walk')
        self.s.stopped('manual fault')
        with self.assertRaises(ValueError):
            self.s.change('start', 'walk')
        self.assertEqual(self.s.snapshot()['state'], 'FAULT')

    def test_ramp_is_default_only(self):
        for name in ('walk', None):
            s = status(mode='walk', active_velocity_policy=name, run=dict(ramped_command=[1,2,3]))
            self.s.observe(s, 0., 0., registry([]))
            self.assertEqual(self.s.snapshot()['board']['ramped'], None if name else [1,2,3])

    def test_preview_cannot_write(self):
        view = FollowSession(SimpleNamespace())
        for action in ('start','select','stop','scene'):
            with self.assertRaises(ValueError):
                view.change(action, 'walk')

    def test_unknown_policy_rejected_before_enable(self):
        with patch.object(motion, 'api', return_value=status(mode='disarmed', enabled=False)) as api:
            with self.assertRaises(ValueError):
                motion.ensure_neutral(live=True, policy='missing')
            api.assert_called_once_with('status')

    def test_http_permissions_and_routes(self):
        view = follow.three_view(follow.vision.Preview, self.out)()
        server = ThreadingHTTPServer(('127.0.0.1',0), view.handler())
        self.addCleanup(server.server_close)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        def request(path, action=None, origin=None):
            conn = http.client.HTTPConnection('127.0.0.1', server.server_port, timeout=2)
            try:
                if action:
                    conn.request('POST', path, json.dumps(action),
                                 {'Content-Type':'application/json','X-Follow-Request':'control',
                                  'Origin':origin or 'http://127.0.0.1:'+str(server.server_port)})
                else:
                    conn.request('GET', path)
                r = conn.getresponse()
                r.read()
                return r.status
            finally:
                conn.close()
        for path in ('/', '/dashboard.js', '/dashboard.css', '/predict', '/vision', '/classic',
                     '/sim', '/sim/data', '/predict.json'):
            self.assertEqual(request(path), 200, path)
        url = '/follow/control'
        payload = {'action':'select','value':'posture_loco'}
        self.assertEqual(request(url, payload, 'http://other.invalid'), 403)
        self.assertEqual(request(url, {'action':'command','vx':1}), 400)
        self.assertEqual(request('/api/command', payload), 404)
        # The mock has no status thread. Page requests above may exceed 250 ms on the board.
        observe(self.out)
        self.assertEqual(request(url, dict(payload, value='perceptive_loco')), 409)
        observe(self.out)
        self.assertEqual(request(url, payload), 200)
        self.assertEqual(self.s.selected, 'posture_loco')





class CameraStandby(unittest.TestCase):
    def setUp(self):
        self.out = make_output()
        self.out.session.standby = True
        observe(self.out)
        self.s = self.out.session

    def test_idle_delay_never_weakens_active_timeout(self):
        monitor = motion.StatusMonitor(self.s, self.out.virtual.request)
        sender = motion.MotionLoop(self.out, self.out.virtual.request, monitor)
        st = self.out.virtual.request('status')
        monitor.latest = monotonic()-1, st, registry(st['policies'])
        sender.tick(monotonic())
        self.s.change('start','default')
        with self.assertRaisesRegex(RuntimeError, '过期'):
            sender.tick(monotonic())

    def test_idle_read_recovers_but_refuses_start_until_fresh(self):
        resumed = threading.Event()
        def request(path):
            if not resumed.is_set():
                resumed.set()
                raise TimeoutError('cold camera')
            self.assertTrue(self.s.snapshot()['status_stale'])
            self.assertFalse(self.s.snapshot()['can_start'])
            monitor.done.set()
            return self.out.virtual.request(path)
        monitor = motion.StatusMonitor(self.s, request)
        monitor.run()
        self.assertIsInstance(monitor.latest, tuple)
        self.assertTrue(self.s.snapshot()['can_start'])

class Writer(unittest.TestCase):
    def setUp(self):
        self.out = make_output()
        self.s = self.out.session
        observe(self.out)
        self.s.change('select','decoupled_loco')
        self.s.change('start','decoupled_loco')
        self.posts = []
        self.monitor = motion.StatusMonitor(self.s, self.request)
        self.loop = motion.MotionLoop(self.out, self.request, self.monitor)
        self.frame = 0

    def request(self, path, body=None):
        if body is not None:
            self.posts.append((path, body))
        return self.out.virtual.request(path, body)

    def target(self):
        self.frame += 1
        obs = dict(state='tracking',valid=True,frame=self.frame,target_id=1,
                   read_mono_s=monotonic(),processing_ms=1)
        box = (400, 300, 600, 700)
        self.out.accept(obs, box, box, (1000,1000), None)

    def tick(self, **extra):
        self.target()
        st = dict(self.request('status'), **extra)
        self.monitor.latest = monotonic(), st, registry(st['policies'])
        self.loop.tick(monotonic())

    def walk(self):
        self.tick()
        self.tick()
        self.assertEqual(self.posts, [('mode', {'mode':'walk','policy':'decoupled_loco'})])
        self.tick()
        self.assertGreater(self.posts[-1][1]['vx'], 0)

    def test_mismatched_active_model_never_writes(self):
        self.walk()
        previous = list(self.posts)
        with self.assertRaises(RuntimeError):
            self.tick(active_velocity_policy='posture_loco')
        self.loop.park()
        self.assertEqual(self.posts, previous)

    def test_other_velocity_never_overwritten(self):
        self.walk()
        previous = list(self.posts)
        with self.assertRaises(RuntimeError):
            self.tick(input_fresh=True, requested_velocity=dict(vx=-1.,vy=0.,vtheta=0.))
        self.loop.park()
        self.assertEqual(self.posts, previous)

    def test_stale_status_stops_before_further_nonzero(self):
        self.walk()
        with self.assertRaisesRegex(RuntimeError, '过期'):
            self.loop.tick(monotonic()+.3)
        self.assertEqual(len(self.posts), 2)

    def test_parking_requires_expired_zero(self):
        self.walk()
        self.s.change('stop')
        with patch.object(motion, 'sleep'):
            with self.assertRaisesRegex(RuntimeError, '控制权'):
                self.loop.tick(monotonic())
        self.assertEqual(self.posts[-1], ('command', motion.ZERO))
        self.assertEqual(len(self.posts), 3)

    def test_monitor_delay_does_not_stall_sender(self):
        waiting, release = threading.Event(), threading.Event()
        def request(path, body=None):
            if path=='status' and len(self.posts)>=2 and not release.is_set():
                waiting.set()
                release.wait(.4)
            return self.request(path, body)
        messages = []
        def worker():
            try:
                motion.follow(self.out, request)
            except Exception as exc:
                messages.append(exc)
        t = threading.Thread(target=worker, daemon=True)
        t.start()
        try:
            deadline = monotonic()+2.
            while not waiting.is_set() and monotonic()<deadline:
                self.target()
                sleep(.01)
            self.assertTrue(waiting.is_set())
            n = len(self.posts)
            self.target()
            sleep(.105)
            self.assertGreater(len(self.posts), n)
            self.assertGreater(self.posts[-1][1]['vx'], 0)
        finally:
            release.set()
            self.out.closed.set()
            t.join(2.)
        self.assertFalse(t.is_alive())
        self.assertEqual(messages, [])
        self.assertEqual(self.posts[-2:], [('command', motion.ZERO),('mode', dict(mode='neutral'))])

    def test_stop_returns_after_fresh_readback_no_fixed_sleep(self):
        self.walk()
        self.s.change('stop')
        def confirm(endpoint, body=None):
            result = self.request(endpoint, body)
            if endpoint == 'status':
                result['input_fresh'] = False
            return result
        self.loop.request = confirm
        def release(_):
            now = monotonic()
            self.monitor.latest = now, confirm('status'), registry([])
        with patch.object(self.monitor, 'is_alive', return_value=True), patch.object(motion, 'sleep', side_effect=release) as pause:
            self.loop.tick(monotonic())
        self.assertEqual(pause.call_count, 1)
        self.assertEqual(self.posts[-2:], [('command', motion.ZERO), ('mode',dict(mode='neutral'))])

    def test_ambiguous_park_mode_is_never_retried(self):
        self.walk()
        self.s.change('stop')
        def timeout(endpoint, body=None):
            if endpoint=='mode':
                self.posts.append((endpoint, body))
                raise TimeoutError('neutral reply')
            result = self.request(endpoint, body)
            if endpoint=='status':
                result.update(input_fresh=False)
            return result
        self.loop.request = timeout
        with patch.object(motion, 'sleep'):
            with self.assertRaises(TimeoutError):
                self.loop.tick(monotonic())
            self.loop.park()
        self.assertEqual(self.posts[-2:], [('command', motion.ZERO),('mode', dict(mode='neutral'))])
        self.assertEqual(len(self.posts), 4)

    def test_control_deadline_and_worker_fault(self):
        self.walk()
        self.loop.last_tick = monotonic() - .35
        with self.assertRaisesRegex(RuntimeError, '运控周期超时'):
            self.tick()
        self.monitor.latest = TimeoutError('status timeout')
        with self.assertRaisesRegex(RuntimeError, '状态线程异常'):
            self.loop.tick(monotonic())
        self.assertEqual(len(self.posts), 2)

    def test_bad_imu_disables_motion(self):
        self.walk()
        with self.assertRaisesRegex(RuntimeError, 'IMU'):
            self.tick(imu_sample_fresh=False)
        self.assertEqual(len(self.posts), 2)

    def test_expiry_between_sample_and_send(self):
        self.walk()
        sample = dict(valid=True, frame=6, age_ms=490, size=(1000, 1000), raw_box=(0,0,100,400),
                      pred_height_ratio=.40, pred_ex_left=.19)
        now = monotonic()
        with patch.object(self.out, 'current', return_value=sample), patch.object(motion, 'monotonic', return_value=now+.015):
            self.loop.tick(now)
        self.assertEqual(self.posts[-1], ('command', motion.ZERO))
        self.assertEqual(self.s.snapshot()['state'], 'LOST')

    def test_stop_before_walk_then_restart_after_idle(self):
        self.tick()
        self.assertEqual(self.s.snapshot()['state'], 'WAIT_TARGET')
        self.s.change('stop')
        self.loop.tick(monotonic())
        self.assertEqual(self.posts, [])
        self.assertEqual(self.s.snapshot()['state'], 'IDLE')
        self.assertIsNone(self.loop.last_tick)
        self.s.change('start', 'decoupled_loco')
        later = monotonic()+10.
        with patch.object(motion, 'monotonic', return_value=later), \
                patch(__name__+'.monotonic', return_value=later), patch.object(follow, 'clock', return_value=later):
            self.tick()
        self.assertEqual(self.s.snapshot()['state'], 'WAIT_TARGET')
        self.assertEqual(self.posts, [])

    def test_disarm_preempts_cleanup(self):
        self.walk()
        with self.assertRaisesRegex(RuntimeError, '卸力'):
            self.tick(enabled=False)
        self.loop.park()
        self.assertEqual(len(self.posts), 2)
