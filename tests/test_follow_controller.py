"""Deterministic perception, SI command, adapter and affinity checks."""
import argparse
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from control import ACCEL, MAX_LINEAR, MAX_YAW, YAW_ACCEL, FollowController
from src import cpu
from src.gaits import Gait, Velocity, registry, select
from src.demo_board import POLICIES, policy
from src.perception import TargetState, estimate
from src.timing import CONTROL_PERIOD


class Perception(unittest.TestCase):
    def test_validated_target_and_expiry(self):
        box = (0, 20, 400, 420)
        obs = dict(state='tracking', valid=True, frame=55, read_mono_s=10, processing_ms=5, target_id=1)
        sample = obs, box, box, (1000, 1000), None, 0
        d = estimate(sample, 10.08, .5)
        t = TargetState.read(d)
        self.assertAlmostEqual(t.height, .4)
        self.assertAlmostEqual(t.error, .6)
        self.assertFalse(TargetState.read(estimate(sample, 10.5, .5)).valid)
        self.assertFalse(TargetState.read(estimate(sample, 9., .5)).valid)
        for bad in (dict(age_ms=-1), dict(vx_px_s=float('nan')), dict(raw_box=(1, 1, 4, 1)),
                    dict(size=(0, 0)), dict(pred_ex_left=1.5), dict(age_ms=501), dict(raw_box=None)):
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

    def test_confirm_distinct_frames_and_loss(self):
        for _ in range(4):
            self.assertEqual(self.tick().state, 'WAIT_TARGET')
        self.assertGreater(self.tick(frame=2).limited.vx, 0)
        d = self.tick(valid=False)
        self.assertEqual((d.state, d.limited), ('LOST', Velocity()))
        self.assertEqual(self.tick(frame=9).state, 'LOST')
        self.assertEqual(self.tick(frame=10).state, 'FOLLOWING')

    def test_reacquisition_rejects_reordered_and_pre_loss_frames(self):
        self.tick(frame=41)
        self.assertGreater(self.tick(frame=42).limited.vx, 0)
        self.assertEqual(self.tick(frame=43, valid=False).limited, Velocity())
        for n in (41, 42, 43, 44, 44):
            self.assertEqual(self.tick(frame=n).limited, Velocity())
        self.assertAlmostEqual(self.tick(frame=45).limited.vx, ACCEL*CONTROL_PERIOD)
        self.assertEqual(self.tick(frame=42).state, 'LOST')

    def test_turn_reversal_has_zero_crossing(self):
        self.tick(frame=1)
        speeds = [self.tick(frame=n, error=.21 if n < 10 else -.21).limited.vtheta for n in range(2, 24)]
        self.assertTrue(max(speeds)>0 and min(speeds)<0)
        self.assertIn(0., speeds)
        self.assertTrue(all(a*b>=0 and abs(a-b)<=YAW_ACCEL*CONTROL_PERIOD+1e-8
                            for a,b in zip(speeds,speeds[1:])))

    def test_blending_and_slew(self):
        self.tick()
        v = Velocity()
        for frame in range(2, 35):
            d = self.tick(frame=frame, error=.20 if frame < 15 else -.20)
            self.assertGreater(d.limited.vx, 0)
            self.assertLessEqual(d.limited.vx, MAX_LINEAR)
            self.assertLessEqual(abs(d.limited.vtheta), MAX_YAW)
            self.assertLessEqual(abs(d.limited.vx-v.vx), ACCEL*CONTROL_PERIOD+1e-9)
            self.assertLessEqual(abs(d.limited.vtheta-v.vtheta), YAW_ACCEL*CONTROL_PERIOD+1e-9)
            self.assertGreater(d.desired.vtheta if frame < 15 else -d.desired.vtheta, 0.)
            v = d.limited
        self.assertEqual(self.tick(frame=36, raw_height=.80, error=.7).limited, Velocity())

    def test_hold_uses_larger_height_and_hysteresis(self):
        self.tick()
        self.assertEqual(self.tick(frame=2, raw_height=.65, predicted_height=.57).state, 'HOLDING')
        self.assertEqual(self.tick(frame=3, raw_height=.58).state, 'HOLDING')
        self.assertEqual(self.tick(frame=4, raw_height=.55).state, 'FOLLOWING')
        self.assertEqual(self.tick(frame=5, predicted_height=.81).state, 'HOLDING')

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
                        obs = dict(state='tracking', valid=True, frame=frame, read_mono_s=now,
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
        with patch('src.cpu.sys.platform', 'linux'), patch('src.cpu.os.sched_setaffinity', create=True) as pin, \
                patch('src.cpu.os.sched_getaffinity', create=True,
                      side_effect=[{0,1,2,3}, {0,1}, {0,1,2,3}]), \
                patch('src.cpu.Path.iterdir', return_value=[]):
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
