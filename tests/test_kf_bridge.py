"""Visual continuity against the unmodified controller. No robot or camera."""
from concurrent.futures import Future
from contextlib import redirect_stdout, redirect_stderr
import io
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import follow
import main_predict as vision
from control import FollowController
from fusion_core import Observation, appearance, xyxy
from src.gaits import Gait, Velocity
from src.perception import TargetState, estimate
from test_follow_session import make_output


class Bridge(TestCase):
    def setUp(self):
        self.out = make_output()
        self.gait = Gait()
        self.ctrl = FollowController()
        self.size = (600, 800)
        self.box = (230, 220, 370, 580)
        self.motion = ((300, 20), (400, 0), (140, 0), (360, 0))

    def feed(self, number, stamp, good=True, **fields):
        obs = dict(frame=number, read_mono_s=stamp, target_id=1, processing_ms=30.,
                   state='tracking' if good else 'lost', valid=good, kf_miss=not good)
        obs.update(fields)
        box = self.box if good else None
        self.out.accept(obs, box, box, self.size, self.motion if good else None)

    def packet(self, now):
        with patch.object(follow, 'clock', return_value=now):
            d = self.out.current(control=True)
        self.assertEqual(d, estimate(self.out.sample, now, self.out.horizon))
        return d

    def step(self, now):
        return self.ctrl.step(TargetState.read(self.packet(now)), now, self.gait)

    def test_dropouts_keep_existing_lock_and_expire_from_measurement(self):
        self.feed(1, 9.9)
        self.assertEqual(self.step(9.93).limited, Velocity())
        self.feed(2, 10.)
        self.assertGreater(self.step(10.03).limited.vx, 0)
        for i in range(1, 5):
            self.feed(2+i, 10+i*.1, False)
            t = 10+i*.1+.025
            d = self.packet(t)
            self.assertEqual((d['frame'], d['state'], d['read_mono_s']), (2, 'coasting', 10.))
            self.assertGreater(self.step(t).limited.vx, 0)
            self.assertGreater(d['pred_cx'], 300)
            self.assertEqual(self.out.anchor[0], 10.)
        self.assertFalse(self.packet(10.5)['valid'])
        self.assertEqual(self.step(10.5).limited, Velocity())

    def test_coasting_does_not_fabricate_second_frame(self):
        self.feed(3, 10.)
        self.step(10.)
        self.feed(4, 10.1, False)
        self.assertEqual(self.step(10.2).limited, Velocity())
        self.feed(5, 10.25)
        self.assertGreater(self.step(10.26).limited.vx, 0)
        self.feed(6, 10.3, False)
        self.assertGreater(self.step(10.32).limited.vx, 0)
        self.feed(7, 10.36)
        self.assertGreater(self.step(10.39).limited.vx, 0)

    def test_blocked_samples_never_resume_from_cached_motion(self):
        for bad in [dict(blocked='id-conflict'), dict(blocked='id-unverified'),
                    dict(blocked='id-drift'), dict(blocked='box-jump'), dict(state='reset'),
                    dict(state='stopped'), dict(candidate_height=.8), dict(target_id=2),
                    dict(kf_miss=False), dict(target_id=None)]:
            self.feed(10, 10.)
            self.feed(11, 10.1, False, **bad)
            self.assertFalse(self.packet(10.12)['valid'], bad)
            self.feed(12, 10.2, False)
            self.assertFalse(self.packet(10.23)['valid'], bad)

    def test_outside_image_and_short_horizon(self):
        self.feed(3, 10.)
        self.feed(4, 10.1, False)
        self.out.horizon = .15
        self.assertFalse(self.packet(10.2)['valid'])
        self.out.horizon = .5
        self.motion = ((300, 4000), *self.motion[1:])
        self.feed(5, 11.)
        self.feed(6, 11.1, False)
        self.assertFalse(self.packet(11.2)['valid'])

    def test_no_motion_size_change_or_time_reversal(self):
        self.feed(1, 10.)
        self.feed(2, 9.95, False)
        self.assertFalse(self.packet(10.05)['valid'])
        self.feed(3, 11.)
        self.size = (900, 900)
        self.feed(4, 11.1, False)
        self.assertFalse(self.packet(11.2)['valid'])
        self.motion = None
        self.feed(5, 12.)
        self.feed(6, 12.1, False)
        self.assertFalse(self.packet(12.2)['valid'])

    def test_visual_overlay_uses_image_time_and_expires(self):
        self.feed(4, 10.)
        self.feed(5, 10.1, False)
        view = follow.three_view(vision.Preview, self.out)()
        frame = vision.Frame(5, 10.1, np.zeros((800, 600, 3), np.uint8))
        view.put('live', frame, dict(frame=5, status='lost'))
        with patch.object(follow, 'clock', return_value=10.3):
            meta = view.tracking_jpeg()[1]
            self.assertEqual(meta['source'], 'kf')
            self.assertEqual(meta['box'], self.packet(10.1)['pred_box'])
            self.assertIsNone(meta['raw_box'])
        with patch.object(follow, 'clock', return_value=10.5):
            self.assertEqual(view.tracking_jpeg()[1]['status'], 'lost')


class Filter(TestCase):
    def test_jitter_and_velocity(self):
        kf = vision.OutputKalman()
        positions, heights = [], []
        for n in range(80):
            sign = (-1)**n
            b = kf.update((230+5*sign, 220, 140, 360+12*sign), n*.10, (800, 600))
            if n > 10:
                positions.append((b[0]+b[2])/2-300)
                heights.append(b[3]-b[1]-360)
        self.assertLess(np.std(positions), 2.5)
        self.assertLess(np.std(heights), 4)
        for n in range(1, 13):
            b = kf.update((230+7*n, 220, 140, 360), (79+n)*.10, (800, 600))
        self.assertAlmostEqual((b[0]+b[2])/2, 384, delta=6)

    def test_one_scale_spike_and_weak_track_do_not_reinitialize_nano(self):
        out = make_output()
        image = np.full((800, 600, 3), 120, np.uint8)
        regular = (230, 220, 140, 360)
        spike = (205, 220, 190, 360)
        person = Observation(xyxy(regular), .95, appearance(image, xyxy(regular)))
        tracker = object()
        detections = Future()
        detections.set_result(([person], 31, {}))
        pending = Future()
        now, packets = [0.], []

        def read(_):
            now[0] += .1
            return image

        def consume(*data):
            out.accept(*data)
            packets.append(estimate(out.sample, now[0]+.02, .5))

        argv = ['main_predict.py', '--headless', '--no-wave', '--frames', '7']
        with patch('sys.argv', argv), patch.object(vision,'Detector'), \
                patch.object(vision,'monotonic',lambda: now[0]), \
                patch.object(vision,'capture',return_value=read), \
                patch.object(vision,'ThreadPoolExecutor') as pool, \
                patch.object(vision,'catch_up',return_value=(tracker,regular)) as init, \
                patch.object(vision,'tracked_box',side_effect=[
                    (regular,.9),(spike,.91),(regular,.9),(regular,.3),(regular,.9)]) as native, \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            pool.return_value.submit.side_effect = [detections, pending]
            vision.run(vision.parse_args(vision.argument_parser()), consume)
        self.assertEqual(init.call_count, 1)
        self.assertEqual(native.call_count, 5)
        self.assertTrue(all(c.args[0] is tracker for c in native.call_args_list))
        self.assertEqual([d['state'] for d in packets[2:]],
                         ['predicted','coasting','predicted','coasting','predicted'])
