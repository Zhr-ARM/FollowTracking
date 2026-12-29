"""Synthetic, deterministic checks. No hardware, board API or model needed."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

import main_predict as vision
import fusion_core as core
from src import timing as tm
from src.cpu import pose_helper


class Gesture(unittest.TestCase):
    def setUp(self):
        g = vision.WaveGate.__new__(vision.WaveGate)
        g.stamp, g.previous = None, []
        g.span, g.window, g.max_gap = .25, 6., 1.5
        self.g = g

    def point(self, t, x, confidence=.9, y=70, shift=0):
        k = np.zeros((17, 3))
        k[5], k[6] = (80, 120, .9), (180, 120, .9)
        k[7], k[9] = (95, 100, .9), (x, y, confidence)
        k[:, 0] += shift
        return self.g.select([((shift, 0, 250+shift, 400), .9, k)], t)[1]

    def test_one_bad_wrist_is_not_a_measurement(self):
        self.point(0, 80)
        self.assertEqual(self.point(.4, 185, .22), 'wave-wait')
        self.assertEqual(self.point(.6, 110), 'wave-selected')
        self.assertEqual(self.g.debug['wave_points'], 2)

    def test_two_misses_or_old_samples_cannot_bridge(self):
        self.point(0, 80)
        self.point(.2, 120, .2)
        self.point(.4, 120, .2)
        self.assertEqual(self.point(.6, 120), 'wave-wait')
        self.point(1.3, 60, .2)
        self.assertEqual(self.point(2.2, 60), 'wave-wait')

    def test_lowered_hand_and_change_of_person_clear_points(self):
        self.point(0, 80)
        self.point(.2, 140, y=160)
        self.assertEqual(self.point(.5, 130), 'wave-wait')
        self.assertEqual(self.point(1., 60, shift=400), 'wave-wait')


class Identity(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((240, 320, 3), np.uint8)
        self.image[:] = (30, 40, 210)
        self.box = (30, 20, 90, 180)
        self.coords = core.xyxy(self.box)
        self.person = core.Observation(self.coords, .9, core.appearance(self.image, self.coords)).lock()
        self.other = core.Observation(self.coords, .99,
                                      core.appearance(self.image[:, :, ::-1], self.coords))

    def test_original_never_adapts(self):
        anchor = self.person.original.copy()
        near = core.Observation(self.coords, .95, core.appearance(self.image+12, self.coords))
        for _ in range(40):
            self.person.confirm(near, trusted=True)
        np.testing.assert_array_equal(self.person.original, anchor)
        self.assertFalse(self.person.original.flags.writeable)
        self.assertFalse(np.array_equal(self.person.feature, anchor))
        feature = self.person.feature.copy()
        self.person.confirm(self.other, trusted=True)
        np.testing.assert_array_equal(self.person.feature, feature)

    def test_same_location_wrong_clothes_rejected(self):
        self.assertIsNone(core.match_target([self.other], self.person, self.coords, self.image.shape))

    def test_same_colours_different_layout(self):
        a = np.zeros((32, 24, 3), np.uint8)
        a[3:9], a[9:15] = (255, 0, 0), (0, 255, 0)
        b = a.copy()
        b[3:9], b[9:15] = a[9:15], a[3:9]
        fa, fb = [core.appearance(i, (0, 0, 24, 32)) for i in (a, b)]
        np.testing.assert_array_equal(fa[:-36], fb[:-36])
        self.assertGreater(core.appearance_distance(fa, fb), .06)

    def test_similar_crossing_and_ambiguous_reentry(self):
        rival = core.Observation((72, 20, 162, 200), .9, self.person.feature)
        for hint in (None, self.coords):
            self.assertIsNone(core.match_target([self.person, rival], self.person, hint, self.image.shape))

    def test_geometry_and_verification(self):
        self.assertTrue(core.plausible(self.box, (39, 18, 94, 190)))
        for b in [(180, 20, 90, 180), (30, 20, 140, 180), (30, 20, 90, 105)]:
            self.assertFalse(core.plausible(self.box, b))
        self.assertFalse(core.plausible((30, 20, 55, 110), (30, 20, 50, 100), self.box))
        g = core.TrackGuard()
        g.confirmed(self.box, 0)
        g.check(self.person, vision.Frame(1, .4, self.image[:, :, ::-1]), self.box)
        self.assertEqual(g.blocked, 'id-drift')
        g.check(self.person, vision.Frame(2, .8, self.image), self.box)
        self.assertTrue(g.blocked)
        g.confirmed(self.box, .9)
        g.missed([], True)
        self.assertFalse(g.blocked)
        g.missed([], True)
        self.assertEqual(g.blocked, 'id-unverified')
        g.confirmed(self.box, 1.)
        g.missed([self.other], True)
        self.assertEqual(g.blocked, 'id-conflict')

    def test_quick_handoff_and_replay_fallback(self):
        start, mid, end = [vision.Frame(i, i*.15, self.image) for i in range(3)]
        good = self.box, .95
        with patch.object(core, 'start_tracker', side_effect=['direct', 'attempt', 'replay']) as init, \
                patch.object(core, 'tracked_box', side_effect=[good, (None, .2), good, good]) as update:
            self.assertEqual(core.catch_up(start, self.person, [mid], end, .7, wave=True)[0], 'direct')
            self.assertEqual(update.call_count, 1)
            self.assertIsNone(core.catch_up(start, self.person, [mid], end, .7, wave=True)[0])
            self.assertEqual(update.call_count, 2)
            end = vision.Frame(4, .6, self.image)
            self.assertEqual(core.catch_up(start, self.person, [mid], end, .7, wave=True)[0], 'replay')
            self.assertEqual(init.call_count, 3)


class Scheduling(unittest.TestCase):
    def test_auto_only_and_no_control_changes(self):
        a = SimpleNamespace(no_wave=False, camera_backend='mozi', video=None, auto_pose=True,
                            vision_cpus='auto', inference_cpus='auto', motion_cpus='auto',
                            cpu_plan=dict(vision=[0, 1], inference=[1]))
        self.assertEqual(pose_helper(a), [0])
        for k, v in [('no_wave', True), ('auto_pose', False), ('inference_cpus', '1'),
                     ('video', 'file'), ('cpu_plan', dict(vision=[0], inference=[0]))]:
            with patch.object(a, k, v):
                self.assertIsNone(pose_helper(a))
        self.assertEqual((tm.CONTROL_PERIOD, tm.KF_OUTPUT_HZ, tm.YOLO_LOCKED_INTERVAL), (.05, 20, 1.7))
        self.assertEqual((tm.STATUS_MAX_AGE, tm.OBS_MAX_AGE, tm.CONTROL_MAX_GAP), (.25, .5, .25))
