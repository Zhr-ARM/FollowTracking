"""不接通设备，模拟 2.4 FPS、输出拥塞、长时间丢帧与 ToF 阻挡。"""
import io
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from contextlib import redirect_stderr

import follow
import main_predict
import motion
from test_neutral import status


class FollowLoop(unittest.TestCase):
    def simulate(self, blocked):
        class Clock:
            step = 0
            def is_set(self):
                return self.step >= 135
            def wait(self, delay):
                self.step += 1
            def now(self):
                return self.step / 10 + (305 if self.step >= 100 else 0)

        clock = Clock()
        cmds, modes = {}, []
        output = SimpleNamespace(closed=clock)
        def api(path, body=None):
            if path == 'status':
                dist = .20 if blocked == 'tof' and 10 <= clock.step < 90 else .8
                tof = dict(valid=True, age_ms=5, sequence=clock.step, distances_m=[[dist]*8]*8)
                return status(mode=modes[-1] if modes else 'neutral', policy_state='running',
                              input_fresh=bool(cmds), requested_velocity=cmds.get(clock.step-1),
                              walk_ready=not (blocked == 'gait' and 10 <= clock.step < 90),
                              tof_8x8=tof)
            if path == 'command':
                cmds[clock.step] = body
            if path == 'mode':
                modes.append(body['mode'])
            return {}
        def current(control):
            if blocked == 'vision' and 10 <= clock.step < 90:
                return dict(valid=False, state='lost')
            b = (100, 200, 420, 627)
            return dict(valid=True, frame=clock.step, state='predicted',
                        read_mono_s=clock.now()-.04, size=(1000,1000),
                        raw_box=b,box=b,pred_box=b,pred_height_ratio=.427,
                        pred_ex_left=.48, processing_ms=30,verify_age_ms=300)
        output.current = current
        with patch.object(motion,'api',api), patch.object(motion,'monotonic',clock.now), \
             patch.object(motion,'park') as park, redirect_stderr(io.StringIO()):
            motion.follow(output)
            park.assert_called_once()
        self.assertEqual(modes,['walk'])
        self.assertLess(cmds[9]['vtheta'], 0)
        for step in range(10,90):
            self.assertEqual(cmds[step], motion.command(motion.STOP))
        self.assertLess(cmds[90]['vtheta'],0)
        self.assertLess(cmds[134]['vtheta'],0)

    def test_long_vision_pause(self):
        self.simulate('vision')

    def test_gait_recovers(self):
        self.simulate('gait')

    def test_long_tof_pause(self):
        self.simulate('tof')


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
                       read_mono_s=t)
            out.accept(obs,b,b,(1200,1600),v)
            self.assertTrue(follow.estimate(out.sample,t+.41,.5)['valid'])
        self.assertEqual(kf.samples,10)
        for age, source in [(.55,'held'),(follow.BOX_TIMEOUT+.01,'none')]:
            d=follow.estimate(out.sample,t+age,.5)
            self.assertFalse(d['valid'])
            self.assertEqual(follow.display_box(d,out.anchor,t+age,.5)[1],source)

    def test_edge_and_small_box_after_long_gap(self):
        out = self.output(io.StringIO())
        b = (0, 920, 60, 1000)
        obs = dict(state='tracking', valid=True, frame=1, target_id=1,
                   processing_ms=20, read_mono_s=100, verify_age_ms=90000)
        for v in (None, [(30, -500), (960, 0), (60, 0), (80, 0)]):
            out.accept(obs, b, b, (1000, 1000), v)
            d = follow.estimate(out.sample, 100.1, .5)
            self.assertEqual(d['pred_box'], list(b))
            self.assertLess(motion.plan(d, 100.1)[0][1], 0)
            stale = follow.estimate(out.sample, 107, 10)
            self.assertEqual(motion.plan(stale, 107)[0], motion.STOP)

    def test_prediction_horizon_is_not_a_stop_timer(self):
        out = self.output(io.StringIO())
        b = (300, 300, 700, 700)
        obs = dict(state='tracking', valid=True, frame=2, target_id=1,
                   processing_ms=40, read_mono_s=10)
        out.accept(obs, b, b, (1000, 1000), [(500, 20), (500, 0), (400, 0), (400, 0)])
        d = follow.estimate(out.sample, 10.3, .1)
        self.assertEqual(d['pred_box'], list(b))
        self.assertGreater(motion.plan(d, 10.3)[0][0], 0)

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

