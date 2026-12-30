"""Deterministic perception, SI command, adapter and affinity checks."""
import argparse
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from motion_follow_me.controller.control import ACCEL, MAX_LINEAR, MAX_YAW, YAW_ACCEL, FollowController
from vision_follow_me.utils import cpu
from motion_follow_me.controller.gaits import Gait, Velocity, registry, select
from debug.simulation.demo_board import POLICIES, policy
from vision_follow_me.estimation.prediction import estimate
from vision_follow_me import TargetState
from motion_follow_me.config.timing import CONTROL_PERIOD


class Perception(unittest.TestCase):
    def test_validated_target_and_expiry(self):
        box = (0, 20, 400, 420)
        obs = dict(state='tracking', valid=True, frame=55, read_mono_s=10, received_at=10, source="track", processing_ms=5, target_id=1)
        sample = obs, box, box, (1000, 1000), None, 0
        d = estimate(sample, 10.08, .5)
        t = TargetState.read(d)
        self.assertAlmostEqual(t.height, .4)
        self.assertAlmostEqual(t.error, .6)
        self.assertTrue(TargetState.read(estimate(sample, 11.999, .5)).valid)
        self.assertFalse(TargetState.read(estimate(sample, 12., .5)).valid)
        self.assertTrue(TargetState.read(dict(d, age_ms=90000, raw_box=None)).valid)
        for bad in (dict(vx_px_s=float('nan')), dict(size=(0, 0)), dict(pred_ex_left=1.5)):
            self.assertFalse(TargetState.read(dict(d, **bad)).valid, bad)


class Controller(unittest.TestCase):
    def setUp(self):
        self.ctrl = FollowController()
        self.target = TargetState(True, 1, raw_height=.42, predicted_height=.44)
        self.now = 0.
        self.gait = Gait()

    def tick(self, **changes):
        self.now += CONTROL_PERIOD
        return self.ctrl.step(replace(self.target, **changes), self.now, self.gait)

    def test_first_kf_and_repeated_frames(self):
        for _ in range(4):
            self.assertGreater(self.tick().limited.vx, 0)
        d = self.tick(valid=False)
        self.assertEqual((d.state, d.limited), ('LOST', Velocity()))
        self.assertEqual(self.tick(frame=9).state, 'FOLLOWING')

    def test_reacquisition_accepts_delayed_detection(self):
        self.tick(frame=41)
        self.assertGreater(self.tick(frame=42).limited.vx, 0)
        self.assertEqual(self.tick(frame=43, valid=False).limited, Velocity())
        self.assertAlmostEqual(self.tick(frame=32, age_ms=12000).limited.vx, ACCEL*CONTROL_PERIOD)

    def test_turn_reversal_has_zero_crossing(self):
        self.tick(frame=1)
        speeds = [self.tick(frame=n, error=.21 if n < 10 else -.21).limited.vtheta for n in range(2, 24)]
        self.assertTrue(max(speeds)>0 and min(speeds)<0)
        self.assertIn(0., speeds)
        self.assertTrue(all(a*b>=0 and abs(a-b)<=YAW_ACCEL*CONTROL_PERIOD+1e-8
                            for a,b in zip(speeds,speeds[1:])))

    def test_blending_and_slew(self):
        v = self.tick().limited
        for frame in range(2, 35):
            d = self.tick(frame=frame, error=.20 if frame < 15 else -.20)
            self.assertGreater(d.limited.vx, 0)
            self.assertLessEqual(d.limited.vx, MAX_LINEAR)
            self.assertLessEqual(abs(d.limited.vtheta), MAX_YAW)
            self.assertLessEqual(abs(d.limited.vx-v.vx), ACCEL*CONTROL_PERIOD+1e-9)
            self.assertLessEqual(abs(d.limited.vtheta-v.vtheta), YAW_ACCEL*CONTROL_PERIOD+1e-9)
            self.assertGreater(d.desired.vtheta if frame < 15 else -d.desired.vtheta, 0.)
            v = d.limited
        self.assertEqual(self.tick(frame=36, predicted_height=.80, error=.7).limited, Velocity())

    def test_hold_uses_kf_height_and_hysteresis(self):
        self.tick()
        self.assertEqual(self.tick(frame=2, raw_height=.65, predicted_height=.57).state, 'FOLLOWING')
        self.assertEqual(self.tick(frame=3, predicted_height=.63).state, 'HOLDING')
        self.assertEqual(self.tick(frame=4, predicted_height=.58).state, 'HOLDING')
        self.assertEqual(self.tick(frame=4, predicted_height=.5799).state, 'FOLLOWING')
        self.assertEqual(self.tick(frame=5, predicted_height=.81).state, 'HOLDING')

    def test_startup_turn_waits_for_another_image_on_the_same_side(self):
        for sign in (-1, 1):
            self.ctrl.reset()
            for frame in (10, 10, 9, 10):
                d = self.tick(frame=frame, error=.5*sign)
                self.assertEqual(d.limited, Velocity())
            d = self.tick(frame=11, error=.5*sign)
            self.assertEqual(d.state, 'ALIGNING')
            self.assertAlmostEqual(d.desired.vtheta, .27*sign)
            self.assertGreater(d.limited.vtheta*sign, 0.)

    def test_startup_outlier_does_not_latch_turn_or_alignment(self):
        self.tick(frame=10, error=.6)
        d = self.tick(frame=11, error=.08)
        self.assertGreater(d.limited.vx, 0.)
        self.assertEqual(d.limited.vtheta, 0.)
        self.ctrl.reset()
        self.assertEqual(self.tick(frame=12, error=.2).limited.vtheta, 0.)
        self.assertEqual(self.tick(frame=13, error=-.2).limited.vtheta, 0.)
        self.assertAlmostEqual(self.tick(frame=14, error=-.2).desired.vtheta, -.1512)
        self.assertEqual(self.tick(frame=15, valid=False).limited, Velocity())

    def test_startup_accel_only_until_first_speed_is_reached(self):
        d = self.tick(predicted_height=.35)
        self.assertAlmostEqual(d.limited.vx, .25*CONTROL_PERIOD)
        for _ in range(31):
            d = self.tick(predicted_height=.35)
        self.assertAlmostEqual(d.limited.vx, .40)
        d = self.tick(predicted_height=.428)
        self.assertAlmostEqual(d.limited.vx, .39)
        for _ in range(12):
            d = self.tick(predicted_height=.428)
        self.assertAlmostEqual(self.tick(predicted_height=.35).limited.vx, .29)
        self.assertEqual(self.tick(predicted_height=.60).limited, Velocity())
        self.assertAlmostEqual(self.tick(predicted_height=.579).limited.vx, .25*CONTROL_PERIOD)

    def test_alignment_and_sign_configuration(self):
        self.tick()
        d = self.tick(frame=2, error=.4)
        self.assertEqual((d.state, d.limited.vx), ('ALIGNING', 0.))
        self.assertGreater(d.desired.vtheta, .2)
        self.assertEqual(self.tick(frame=3, error=.31).state, 'ALIGNING')
        self.assertEqual(self.tick(frame=4, error=.24).state, 'FOLLOWING')
        self.assertEqual(self.tick(frame=5, error=.2, rate=-10).desired.vtheta, 0.)

    def test_left_and_right_from_pixels_through_each_adapter(self):
        gaits = registry(POLICIES + [policy('teleop_loco_gripper', (-.35, .45), .25, 1.1),
                                    policy('teleop_pose_gripper', (-.35, .55), .25, 1.1)])
        for name, gait in gaits.items():
            if gait.unavailable:
                continue
            for cx, sign in ((220, 1), (780, -1), (500, 0)):
                with self.subTest(gait=name, cx=cx):
                    ctrl = FollowController()
                    box = (cx-80, 300, cx+80, 700)
                    for frame in (1, 2, 3):
                        now = frame * CONTROL_PERIOD
                        obs = dict(state='tracking', valid=True, frame=frame, read_mono_s=now, received_at=now, source="track",
                                   processing_ms=1, target_id=1)
                        packet = estimate((obs, box, box, (1000, 1000), None, 0), now, .5)
                        decision = ctrl.step(TargetState.read(packet), now, gait)
                    command = gait.normalize(decision.limited)
                    for yaw in (decision.desired.vtheta, decision.limited.vtheta, command['vtheta']):
                        if sign:
                            self.assertGreater(yaw * sign, 0)
                        else:
                            self.assertEqual(yaw, 0)
                    self.assertEqual(command['vy'], 0)
                    self.assertEqual(command['vx'] > 0, sign == 0)

    def test_mirrored_camera_can_override_default(self):
        self.ctrl = FollowController(yaw_sign=-1)
        self.tick()
        self.assertLess(self.tick(frame=2, error=.4).desired.vtheta, 0.)


class Adapter(unittest.TestCase):
    def test_distinguish_named_walk(self):
        gaits = registry(POLICIES)
        self.assertEqual(gaits['default'].mode(), dict(mode='walk'))
        self.assertEqual(gaits['walk'].mode(), dict(mode='walk', policy='walk'))
        v = Velocity(.06, -.02, .2)
        self.assertEqual(select(gaits, 'decoupled_loco').normalize(v),
                         dict(vx=.15, vy=-.10, vtheta=.20))
        self.assertEqual(gaits['posture_loco'].normalize(Velocity(-.14, 1., -.2)),
                         dict(vx=-.5, vy=1., vtheta=-.25))

    def test_unsuitable_and_malformed_are_disabled(self):
        items = [dict(name='decoupled_loco', role='velocity', command_limits={}),
                 dict(name='dance', role='playback'), dict(name='loco_reach', role='velocity')]
        for name in ('missing', 'dance', 'loco_reach', 'decoupled_loco'):
            with self.assertRaises(ValueError):
                select(registry(items), name)
        with self.assertRaises(ValueError):
            Gait().normalize(Velocity(float('nan')))


class CpuPlan(unittest.TestCase):
    def test_auto_and_explicit(self):
        args = SimpleNamespace(vision_cpus='auto', inference_cpus='auto', motion_cpus='auto',
                               camera_backend='mozi', video=None, threads=1, yolo_threads=1,
                               pose_threads=1, yolo_nice=1)
        parser = argparse.ArgumentParser()
        with patch('vision_follow_me.utils.cpu.sys.platform', 'linux'), patch('vision_follow_me.utils.cpu.os.sched_setaffinity', create=True) as pin, \
                patch('vision_follow_me.utils.cpu.os.sched_getaffinity', create=True,
                      side_effect=[{0,1,2,3}, {0,1}, {0,1,2,3}]), \
                patch('vision_follow_me.utils.cpu.Path.iterdir', return_value=[]):
            cpu.configure_cpus(parser, args)
            self.assertEqual(args.cpu_plan, dict(vision=[0,1], inference=[1], motion=[0]))
            pin.assert_called_once_with(0, [0,1])
            args.video = 'test.avi'
            cpu.configure_cpus(parser, args)
            self.assertEqual(args.cpu_plan, dict(vision=None, inference=None, motion=None))
        for bad in ('0,5', '0,,2', '-1', 'xx'):
            with self.assertRaises(ValueError):
                cpu.choose(bad, set(range(4)), None)
        self.assertEqual(cpu.choose('2,1', {1,2}, None), [1,2])
