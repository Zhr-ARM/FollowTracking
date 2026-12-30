"""不接通设备，模拟 2.4 FPS、输出拥塞、长时间丢帧与步态恢复。"""
import io
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from motion_follow_me.session import FollowSession
from motion_follow_me.controller.gaits import registry

from vision_follow_me.estimation.prediction import estimate
from motion_follow_me import follow
from vision_follow_me import pipeline as main_predict
from motion_follow_me.mozi import motion
from motion_follow_me.controller.control import command, proposal
from motion_follow_me.tests.test_neutral import status


class DirectControl(unittest.TestCase):
    def test_pd_uses_kf_velocity_without_ramp_or_history(self):
        d = dict(valid=True, size=(1000, 1000), raw_box=(200, 100, 600, 500),
                 pred_height_ratio=.4, pred_ex_left=.2, vx_px_s=100.)
        left = dict(vx=0., vy=0., vtheta=.13)
        self.assertEqual(command(d), left)
        self.assertEqual(proposal(d)['body'], left)
        self.assertEqual(proposal(d)['action'], '左转')
        self.assertEqual(command(dict(d, pred_ex_left=0)), dict(vx=.12, vy=0., vtheta=0.))
        right = dict(d, pred_ex_left=-.2, vx_px_s=-100.)
        self.assertEqual(command(right)['vtheta'], -.13)
        self.assertEqual(proposal(right)['action'], '右转')
        self.assertEqual(command(d), left)

    def test_lost_or_too_close(self):
        self.assertEqual(command(dict(valid=False)), motion.ZERO)
        d = dict(valid=True, size=(1000, 1000), raw_box=(100, 0, 500, 800),
                 pred_height_ratio=.6, pred_ex_left=.4)
        self.assertEqual(command(d), motion.ZERO)


class FollowLoop(unittest.TestCase):
    def simulate(self, blocked):
        # Drive one deterministic writer tick at a time. GET snapshots arrive
        # at half the command rate, independently from repeated visual frames.
        now = 10.
        cmds, modes = {}, []
        output = SimpleNamespace(closed=threading.Event(),
                                 session=FollowSession(SimpleNamespace(live=True, headless=True)))

        def api(path, body=None):
            if path == 'command':
                cmds[step] = body
            elif path == 'mode':
                modes.append(body['mode'])
            else:
                self.fail("GET in writer")
            return {}

        def current(control):
            if not step or blocked == 'vision' and 10 <= step < 90:
                return dict(valid=False, state='lost')
            return dict(valid=True, frame=step, age_ms=40, size=(1000, 1000),
                        raw_box=(100, 200, 420, 627), pred_height_ratio=.427, pred_ex_left=.48)

        output.get_target = lambda: motion.TargetState.read(current(True))
        monitor = motion.StatusMonitor(output.session, api)
        with patch.object(motion, 'monotonic', lambda: now):
            loop = motion.MotionLoop(output, api, monitor)
            for step in range(135):
                now += .05
                if step % 2 == 0:
                    s = status(mode=modes[-1] if modes else 'neutral',
                               input_fresh=bool(cmds), requested_velocity=cmds.get(step-1),
                               walk_ready=not (blocked == 'gait' and 10 <= step < 90))
                    # This GET started before any mode POST on the same tick.
                    monitor.latest = now-.001, s, registry([])
                loop.tick(now)
                if step == 1:
                    self.assertEqual(modes, [])  # first off-center frame
                if step == 2:
                    self.assertEqual(modes, ['walk'])

        self.assertEqual(modes, ['walk'])
        self.assertEqual(list(cmds), list(range(4, 135)))
        self.assertGreater(cmds[9]['vtheta'], 0)
        for step in range(10, 90):
            self.assertEqual(cmds[step], motion.ZERO)
        self.assertGreater(cmds[90]['vtheta'], 0)
        self.assertGreater(cmds[91]['vtheta'], 0)
        self.assertGreater(cmds[134]['vtheta'], 0)

    def test_long_vision_pause(self):
        self.simulate('vision')

    def test_gait_recovers(self):
        self.simulate('gait')


class Publishing(unittest.TestCase):
    def output(self, sink):
        return follow.PredictionOutput(SimpleNamespace(kf_hz=60, predict_ms=500,
            gap_ms=500, headless=True, sink=sink))

    def test_sparse_measurements(self):
        out = self.output(io.StringIO())
        kf = main_predict.OutputKalman(max_gap=out.gap)
        for i in range(10):
            t = i / 2.4
            b = kf.update((200+i,300,300,600),t,(1600,1200))
            v = [a[:2] for a in kf.axes] if kf.samples >= 2 else None
            obs = dict(state='tracking',valid=True,frame=i,target_id=1,processing_ms=80,
                       read_mono_s=t,received_at=t)
            out.accept(obs,b,b,(1200,1600),v)
            out.tick()
            self.assertTrue(estimate(out.sample,t+.41,.5)['valid'])
        self.assertEqual(kf.samples,10)
        self.assertTrue(estimate(out.sample, t+1.999, .5)['valid'])
        self.assertEqual(estimate(out.sample, t+2., .5)['state'], 'lost')

    def test_edge_and_small_box_after_long_gap(self):
        out = self.output(io.StringIO())
        b = (0, 920, 60, 1000)
        obs = dict(state='tracking', valid=True, frame=1, target_id=1,
                   processing_ms=20, read_mono_s=100, received_at=100, verify_age_ms=90000)
        for v in (None, [(30, -500), (960, 0), (60, 0), (80, 0)]):
            out.accept(obs, b, b, (1000, 1000), v)
            out.tick()
            d = estimate(out.sample, 100.1, .5)
            self.assertEqual(d['pred_box'], list(b))
            self.assertGreater(command(d)['vtheta'], 0)
            stale = estimate(out.sample, 107, 10)
            self.assertEqual(command(stale), motion.ZERO)

    def test_prediction_horizon_is_not_a_stop_timer(self):
        out = self.output(io.StringIO())
        b = (300, 300, 700, 700)
        obs = dict(state='tracking', valid=True, frame=2, target_id=1,
                   processing_ms=40, read_mono_s=10, received_at=10)
        out.accept(obs, b, b, (1000, 1000), [(500, 20), (500, 0), (400, 0), (400, 0)])
        out.tick()
        d = estimate(out.sample, 10.3, .1)
        self.assertGreater(d['pred_cx'], 500)
        self.assertGreater(command(d)['vx'], 0)

    def test_stalled_terminal(self):
        entered,release=threading.Event(),threading.Event()
        class SlowSink(io.StringIO):
            def write(self,text):
                entered.set()
                release.wait(2)
                return super().write(text)
        out=self.output(SlowSink())
        out.start()
        try:
            self.assertTrue(entered.wait(1))
            time.sleep(.3)
            self.assertGreater(out.current()['seq'], 6)
            self.assertEqual(out.written,0)
        finally:
            release.set()
            out.close()
