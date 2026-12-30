"""Independent KF publisher and motion input. No robot or camera."""
from concurrent.futures import Future
from contextlib import redirect_stdout, redirect_stderr
import io
from threading import Event
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from motion_follow_me import follow
from vision_follow_me import pipeline as vision
from motion_follow_me.controller.control import FollowController
from vision_follow_me.tracking.matching import Observation, appearance, xyxy
from motion_follow_me.controller.gaits import Gait, Velocity
from vision_follow_me import TargetState
from tests.test_follow_session import make_output


class Bridge(TestCase):
    def setUp(self):
        self.out = make_output()
        self.gait = Gait()
        self.ctrl = FollowController()
        self.size = (600, 800)
        self.box = (230, 220, 370, 580)
        self.motion = ((300, 20), (400, 0), (140, 0), (360, 0))

    def feed(self, number, stamp, source='track', coords=None, capture=0.):
        frame = vision.Frame(number, capture, np.zeros((800, 600, 3), np.uint8))
        with patch.object(follow, 'clock', return_value=stamp):
            self.out.measure(source, frame, coords or self.box)

    def packet(self, now):
        with patch.object(follow, 'clock', return_value=now):
            _, d = self.out.tick()
        self.assertEqual(self.out.current(control=True), d)
        self.assertNotIn(d['state'], ('invalid', 'expired'))
        return d

    def step(self, now):
        return self.ctrl.step(TargetState.read(self.packet(now)), now, self.gait)

    def test_priority_both_orders_and_no_replay(self):
        for i, order in enumerate([('track','yolo'), ('yolo','track')]):
            for source in order:
                self.feed(i, 10.+i, source, self.box if source=='track' else (0,20,90,200))
            d = self.packet(10.+i)
            self.assertEqual((d['measurement'], d['raw_box']), ('track', self.box))
            self.assertEqual(self.packet(10.1+i)['state'], 'coasting')
            self.assertEqual(self.out.kf.samples, i+1)

    def test_yolo_timeout_stops_even_with_continuous_track(self):
        self.feed(1, 10., 'yolo')
        self.assertGreater(self.step(10.).limited.vx, 0.)
        for i in range(1, 7):
            self.feed(i+1, 10.+i)
            self.assertTrue(self.packet(10.+i)['valid'])
        self.feed(8, 16.999)
        self.assertTrue(self.packet(16.999)['valid'])
        decision = self.step(17.)
        self.assertEqual((decision.state, decision.limited), ('LOST', Velocity()))
        self.feed(9, 17.1)
        self.assertIsNone(self.packet(17.1)['pred_box'])
        self.feed(4, 17.2, 'yolo', capture=1.)
        self.assertGreater(self.step(17.2).limited.vx, 0.)

    def test_track_priority_keeps_exact_yolo_arrival_and_switch_resets_it(self):
        self.feed(1, 10., 'yolo')
        self.packet(10.)
        for n in range(11, 23):
            if n == 16:
                self.feed(2, 15.96875, 'yolo', capture=3.)
            self.feed(n, float(n))
            d = self.packet(float(n))
            self.assertEqual(d['measurement'], 'track')
            self.assertTrue(d['valid'])
        self.assertTrue(self.packet(22.968)['valid'])
        self.assertEqual(self.packet(22.96875)['state'], 'lost')
        self.out.session.pending_tracking = 'largest'
        self.out.switch_tracking()
        self.assertEqual(self.packet(23.1)['state'], 'waiting')
        self.feed(24, 23.2, 'yolo')
        self.assertTrue(self.packet(23.2)['valid'])

    def test_single_delayed_detection_and_no_camera_frames(self):
        self.assertEqual(self.packet(9.)['state'], 'waiting')
        self.feed(1, 10., 'yolo')
        d = self.packet(10.)
        self.assertEqual(d['measurement'], 'yolo')
        self.assertEqual(d['age_ms'], 10000)
        self.assertGreater(self.step(10.).limited.vx, 0.)
        for i in range(1, 40):
            d = self.packet(10.+i*.05)
            self.assertTrue(d['valid'])
            self.assertEqual(d['pred_box'], list(self.box))
        self.assertGreater(self.step(11.999).limited.vx, 0.)
        self.assertEqual(self.step(12.).state, 'LOST')
        self.assertIsNone(self.packet(12.)['pred_box'])
        self.feed(0, 12.5, 'yolo')
        self.assertGreater(self.step(12.5).limited.vx, 0.)
        self.assertEqual(self.out.kf.samples, 1)

    def test_misses_never_extend_or_shorten_silence(self):
        self.feed(9, 10.)
        self.packet(10.)
        for i in range(1, 20):
            self.out.accept(dict(valid=False, target_id=1, blocked='id-drift'), None,
                            None, self.size, None)
            self.assertTrue(self.packet(10.+i*.1)['valid'])
        self.assertEqual(self.packet(12.)['state'], 'lost')

    def test_older_yolo_frame_after_track_resets_silence(self):
        self.feed(20, 10., capture=9.9)
        self.packet(10.)
        self.feed(4, 11.9, 'yolo', (250,220,390,580), capture=2.)
        d = self.packet(11.9)
        self.assertEqual((d['frame'], d['measurement']), (4, 'yolo'))
        self.assertGreater(d['pred_cx'], 300)
        self.assertGreater(self.step(13.899).limited.vx, 0.)
        self.assertEqual(self.step(13.9).limited, Velocity())

    def test_prediction_edge_and_short_horizon(self):
        self.out.horizon = .15
        motion = ((300, 4000), *self.motion[1:])
        self.out.accept(dict(frame=1, target_id=1, valid=True, read_mono_s=1.,
                             received_at=10., processing_ms=0.), self.box, self.box, self.size, motion)
        d = self.packet(10.2)
        self.assertTrue(d['valid'])
        self.assertEqual(d['pred_box'][2], 600)
        self.assertEqual(self.packet(11.9)['pred_box'], d['pred_box'])

    def test_input_after_publish_waits_for_next_tick(self):
        self.feed(1, 10.)
        d = self.packet(10.)
        self.feed(2, 10.03)
        self.assertEqual(self.out.current(control=True), d)
        self.assertEqual(self.packet(10.05)['frame'], 2)

    def test_visual_overlay_uses_published_prediction(self):
        self.feed(4, 10.)
        self.packet(10.)
        d = self.packet(10.3)
        view = follow.three_view(vision.Preview, self.out)()
        frame = vision.Frame(5, 10.1, np.zeros((800, 600, 3), np.uint8))
        view.put('live', frame, dict(frame=5, status='lost'))
        meta = view.tracking_jpeg()[1]
        self.assertEqual(meta['source'], 'kf')
        self.assertEqual(meta['box'], d['pred_box'])
        self.assertIsNone(meta['raw_box'])
        self.packet(12.)
        self.assertEqual(view.tracking_jpeg()[1]['status'], 'lost')

    def test_detection_delivered_before_camera_or_replay(self):
        image = np.full((800, 600, 3), 120, np.uint8)
        person = Observation(self.box, .95, appearance(image, self.box))
        frame = vision.Frame(3, 1., image)
        with patch.object(vision, 'detect', return_value=([person], 3200., {})), \
                patch.object(follow, 'clock', return_value=10.):
            vision.detect_for_follow(None, frame, .4, None, None, self.out.measure)
        self.assertEqual(self.packet(10.1)['measurement'], 'yolo')
        self.assertEqual(self.packet(12.)['state'], 'lost')


    def test_publisher_and_matched_yolo_during_blocked_capture(self):
        image = np.full((800, 600, 3), 120, np.uint8)
        person = Observation(self.box, .95, appearance(image, self.box))
        blocked = Event()
        reads = 0

        def detect(*args):
            if not blocked.wait(1):
                raise AssertionError('camera never started the next read')
            return [person], 30., {}

        def read(_):
            nonlocal reads
            reads += 1
            if reads == 2:
                blocked.set()
                seq = 0
                seen = []
                for _ in range(12):
                    packet = self.out.next_packet(seq, False)
                    self.assertIsNotNone(packet)
                    seq = packet['seq']
                    if packet['valid']:
                        seen.append(packet)
                    if len(seen) == 3:
                        break
                self.assertEqual([p['frame'] for p in seen], [1]*3)
                self.assertEqual([p['measurement'] for p in seen], ['yolo']*3)
                self.assertEqual(seen[-1]['state'], 'coasting')
                self.assertEqual(self.out.kf.samples, 1)
            return image

        argv = ['main_predict.py', '--headless', '--no-wave', '--frames', '2']
        with patch('sys.argv', argv), patch.object(vision, 'Detector'), \
                patch.object(vision, 'capture', return_value=read), \
                patch.object(vision, 'detect', side_effect=detect), \
                patch.object(vision, 'catch_up', return_value=(None, None)), \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.out.start()
            try:
                vision.run(vision.parse_args(vision.argument_parser()), measure=self.out.measure)
                self.assertTrue(self.out.current(control=True)['valid'])
            finally:
                self.out.close()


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
            with patch.object(follow, 'clock', return_value=now[0]):
                out.accept(*data)
                packets.append(out.tick()[1])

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
