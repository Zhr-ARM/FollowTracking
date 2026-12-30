"""Tracking telemetry and KF approach prediction without cameras or motors."""
import json
from contextlib import redirect_stderr
from dataclasses import replace
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from vision_follow_me import pipeline as vision
from motion_follow_me.controller.control import FollowController
from vision_follow_me.tracking.matching import Observation, appearance
from motion_follow_me.follow_log import FollowLog
from motion_follow_me.controller.gaits import Gait, Velocity
from vision_follow_me.estimation.prediction import estimate
from vision_follow_me import TargetState
from tests.test_follow_session import make_output, observe


class Trend(TestCase):
    def test_height_velocity_has_correct_units_and_decays_with_kf_size(self):
        obs = dict(frame=1, source='track', read_mono_s=10., received_at=10., processing_ms=0.)
        box = (200, 200, 400, 600)
        sample = obs, box, box, (600, 800), ((300,0), (400,0), (200,0), (400,-80)), None
        target = TargetState.read(estimate(sample, 10.))
        self.assertAlmostEqual(target.height_rate, -.1)
        self.assertAlmostEqual(estimate(sample, 10.18)['height_rate'], -.036788, places=5)
        self.assertEqual(estimate(sample, 10.3, .2)['height_rate'], 0.)
        self.assertFalse(TargetState.read(estimate(sample, 12.)).valid)

    def test_lookahead_cannot_change_turn_stop_or_policy_limits(self):
        def step(h, rate=0., **kw):
            ctrl = FollowController()
            ctrl.step(TargetState(True, predicted_height=.5), 0., Gait())
            return ctrl.step(TargetState(True, predicted_height=h, height_rate=rate, **kw), .05, Gait())
        base = step(.50)
        self.assertEqual(step(.50, .2), base)
        self.assertEqual(step(.50, -.02).desired, step(.493).desired)
        self.assertAlmostEqual(step(.50, -1.).desired.vx - base.desired.vx, .04)
        self.assertEqual(step(.35, -.15).desired, step(.35).desired)
        self.assertEqual(step(.60, -.2).limited, Velocity())
        self.assertEqual(step(.50, -.2, error=.42), step(.50, error=.42))
        slower = step(.50, -.2, error=.21)
        self.assertEqual(slower.desired.vtheta, step(.50, error=.21).desired.vtheta)
        self.assertLessEqual(slower.trend_vx, .020001)
        ctrl = FollowController()
        stop = TargetState(True, predicted_height=.60, height_rate=-.5)
        for h in (.60, .59, .58):
            self.assertEqual(ctrl.step(replace(stop, predicted_height=h), .1, Gait()).limited, Velocity())
        self.assertGreater(ctrl.step(replace(stop, predicted_height=.579), .15, Gait()).limited.vx, 0.)


class Recorder(TestCase):
    def test_rollover_overwrite_and_bounded_queue(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/'follow.jsonl'
            log = FollowLog(path, limit=2048)
            for n in range(500):
                log('test', frame=n)
            self.assertEqual(len(log.pending), 128)
            with log:
                log('end', frame=500)
            rows = [json.loads(line) for line in path.read_bytes().splitlines()]
            self.assertLessEqual(path.stat().st_size, 2048)
            self.assertGreater(rows[0]['frame'], 372)
            self.assertEqual([r['frame'] for r in rows], list(range(rows[0]['frame'], 501)))
            with FollowLog(path) as log:
                log('fresh')
            self.assertEqual(json.loads(path.read_bytes())['event'], 'fresh')

    def test_unwritable_log_disables_recording_only(self):
        with TemporaryDirectory() as folder, redirect_stderr(StringIO()) as warnings:
            path = Path(folder) / 'file'
            path.touch()
            with FollowLog(path / 'blocked') as log:
                log('start')
            self.assertIn('[log]', warnings.getvalue())
            self.assertFalse(log.writer.is_alive())

    def test_both_modes_record_detections_misses_kf_commands_and_stop(self):
        image = np.full((800, 600, 3), 120, np.uint8)
        box = (220, 200, 380, 600)
        person = Observation(box, .95, appearance(image, box))
        for mode in ('largest', 'wave'):
            with self.subTest(mode=mode), TemporaryDirectory() as folder:
                path = Path(folder)/'follow.jsonl'
                out = make_output()
                session = out.session
                session.tracking = mode
                with FollowLog(path) as log:
                    session.log = log
                    observe(out)
                    session.change('start', 'default')
                    observe(out)
                    frame = vision.Frame(10, 1., image)
                    with patch.object(vision, 'detect', side_effect=[([person], 12., {}), ([], 13., {})]):
                        for _ in range(2):
                            vision.detect_for_follow(None, frame, .4, person, box, out.measure,
                                                     mode == 'largest', session.trace)
                    out.start()
                    try:
                        self.assertTrue(out.next_packet(0, False)['valid'])
                        target = TargetState.read(out.current(control=True))
                        decision = FollowController().step(target, 1., Gait())
                        sent = Gait().normalize(decision.limited)
                        session.record(decision, target, sent, 1., 1.)
                        session.stopped()
                        session.trace('idle')
                    finally:
                        out.close()
                rows = [json.loads(line) for line in path.read_bytes().splitlines()]
                self.assertTrue(all(r['tracking'] == mode for r in rows))
                self.assertEqual([r['box'] for r in rows if r['event']=='yolo'], [list(box), None])
                by_event = {r['event']:r for r in rows}
                self.assertEqual(by_event['control']['sent'], sent)
                self.assertEqual(by_event['kf']['frame'], 10)
                self.assertIn('effective_velocity', by_event['board'])
                self.assertIn('stop', by_event)
                self.assertNotIn('idle', by_event)
