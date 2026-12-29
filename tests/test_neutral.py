"""不连接硬件。运行 python -m unittest discover -s tests。"""
import io
import sys
import unittest
from contextlib import redirect_stderr
from unittest.mock import patch, call

import follow
import main_predict
import motion


def status(**extra):
    s = dict(mode='neutral', enabled=True, walk_ready=True, healthy=True, fault='',
             hardware_ready=True, imu_ready=True, imu_sample_fresh=True, feedback_degraded=False,
             battery_min_v=7.9, battery_low_warn_v=7.2, servo_max_temp_c=33, servo_temp_warn_c=65,
             servo_errors=[], health_blockers=[], input_fresh=False, active_velocity_policy=None,
             projected_gravity=[0, 0, -1], runaway_needs_neutral=False, neutral_remaining_s=0.,
             walk_blockers=[])
    s.update(extra)
    return s


OFF = status(mode='disarmed', enabled=False, walk_ready=False,
             walk_blockers=['enter_neutral', 'mcu_not_enabled'])
RAMP = status(neutral_remaining_s=1.9, walk_ready=False, walk_blockers=['neutral_ramping'])
ENABLE = call('mode', {'mode': 'neutral'})


class Startup(unittest.TestCase):
    def setUp(self):
        self.t = 0.
        def advance(dt):
            self.t += dt
        for context in (patch.object(motion, 'sleep', advance),
                        patch.object(motion, 'monotonic', lambda: self.t),
                        patch.object(motion, 'HTTPConnection', side_effect=AssertionError('network')),
                        patch.object(motion, 'api'), redirect_stderr(io.StringIO())):
            context.__enter__()
            self.addCleanup(context.__exit__, None, None, None)
        self.api = motion.api

    def posts(self):
        return [c for c in self.api.call_args_list if c != call('status')]

    def test_wait_for_board_ramp(self):
        self.api.side_effect = [OFF, {}, RAMP, status(enabled=False), RAMP] + [status()]*8
        motion.ensure_neutral(live=True)
        self.assertEqual(self.posts(), [ENABLE])
        self.assertGreaterEqual(self.t, .6)

    def test_existing_neutral(self):
        self.api.return_value = status()
        motion.ensure_neutral(live=True)
        self.assertEqual(self.posts(), [])

    def test_stand_only_does_not_require_upright(self):
        tilted = dict(projected_gravity=[-.85, .15, -.5])
        self.api.side_effect = [dict(OFF, **tilted), {}, status(**tilted)]
        motion.ensure_neutral(live=False)
        self.assertEqual(self.posts(), [ENABLE])

    def test_bad_start(self):
        for bad in [dict(mode='walk'), dict(mode='hold'), dict(input_fresh=True),
                    dict(imu_sample_fresh=False), dict(servo_errors=['overload']),
                    dict(fault='fault'),
                    dict(battery_min_v=7.1), dict(servo_max_temp_c=70),
                    dict(active_velocity_policy='another'), dict(runaway_needs_neutral=True)]:
            with self.subTest(bad=bad):
                self.api.return_value = {**OFF, **bad}
                with self.assertRaises(RuntimeError):
                    motion.ensure_neutral(live=False)
                self.assertEqual(self.posts(), [])

    def test_historical_servo_warnings(self):
        history = [dict(id=23, seen=['encoder'], count=2, recent=[])]
        self.api.return_value = status(servo_errors=history)
        motion.ensure_neutral(live=True)
        self.assertEqual(self.posts(), [])

    def test_recent_servo_error(self):
        errors = [dict(id=23, seen=['encoder'], count=2, recent=[]),
                  dict(id=40, seen=['encoder'], count=2, recent=['encoder'])]
        self.api.return_value = {**OFF, 'servo_errors':errors}
        with self.assertRaisesRegex(RuntimeError, 'ID 40.*encoder'):
            motion.ensure_neutral(live=True)
        self.assertEqual(self.posts(), [])

    def test_detailed_start_failure(self):
        for s, msg in [(status(servo_errors=[dict(id=23, seen=['encoder'])]), '时效'),
                       (status(imu_sample_fresh=False), 'IMU 数据超时'),
                       (status(battery_min_v=7.0), '7.0 V'),
                       (status(servo_max_temp_c=70), '70 °C')]:
            with self.subTest(msg=msg), self.assertRaisesRegex(RuntimeError, msg):
                motion._check_start(s)

    def test_manual_disarm(self):
        self.api.side_effect = [OFF, {}, RAMP, OFF]
        with self.assertRaises(RuntimeError):
            motion.ensure_neutral(live=True)
        self.assertEqual(self.posts(), [ENABLE])

    def test_ambiguous_timeout_no_retry(self):
        self.api.side_effect = [OFF, TimeoutError()]
        with self.assertRaises(TimeoutError):
            motion.ensure_neutral(live=True)
        self.assertEqual(self.posts(), [ENABLE])

    def test_timeout(self):
        self.api.return_value = RAMP
        with self.assertRaisesRegex(RuntimeError, '超时'):
            motion.ensure_neutral(live=True)
        self.assertEqual(self.posts(), [])

    def cli(self, *opts):
        with patch.object(sys, 'argv', ['follow.py', '--camera-backend', 'mozi', *opts]), \
             patch.object(main_predict, 'prepare_models') as prepare, \
             patch.object(main_predict, 'run') as vision, patch.object(motion, 'run') as walk, \
             patch('signal.signal'):
            follow.main()
            self.assertEqual(prepare.call_count, int('--live' in opts or '--neutral' in opts))
            vision.assert_called_once()
            self.assertEqual(walk.call_count, int('--live' in opts))

    def test_preview(self):
        self.cli()
        self.api.assert_not_called()

    def test_stand_only(self):
        self.api.side_effect = [OFF, {}, RAMP] + [status(walk_ready=False)]*8
        self.cli('--neutral')
        self.assertEqual(self.posts(), [ENABLE])

    def test_live(self):
        self.api.side_effect = [OFF, {}, RAMP] + [status()]*8
        self.cli('--live')
        self.assertEqual(self.posts(), [ENABLE])

    def test_model_failure_before_enable(self):
        with patch.object(sys, 'argv', ['follow.py', '--camera-backend', 'mozi', '--live']), \
             patch.object(main_predict, 'prepare_models', side_effect=RuntimeError("bad model")), \
             patch('signal.signal'), self.assertRaisesRegex(SystemExit, 'bad model'):
            follow.main()
        self.api.assert_not_called()

    def test_invalid_arguments(self):
        for options in [('--neutral','--video','a'), ('--live','--neutral'),
                        ('--neutral','--camera','-1'), ('--live','--bad-option'),
                        ('--neutral','--camera-backend','local')]:
            with self.assertRaises(SystemExit):
                self.cli(*options)
        self.api.assert_not_called()

