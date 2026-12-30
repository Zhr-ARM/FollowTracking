"""跟踪循环回归测试。使用可控的帧、检测结果和时钟，无需摄像头。"""
from concurrent.futures import Future
from contextlib import redirect_stdout, redirect_stderr
import io
import unittest
from unittest.mock import Mock, patch

import numpy as np

from vision_follow_me import pipeline as vision
from vision_follow_me.tracking.matching import Observation, appearance, match_target


class Tracking(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((80, 100, 3), dtype=np.uint8)
        self.rect = (10, 5, 20, 40)
        self.person = Observation((10, 5, 30, 45), .9, appearance(self.image, (10, 5, 30, 45)))

    def replay(self, tracks, detections, wave=False):
        # 让每次推理在下一帧完成，且耗时超过旧的检测超时。
        def submit(*_):
            future = Future()
            future.set_result(next(results))
            return future

        def read(_):
            nonlocal now
            now += 6.
            return next(frames)

        now = 0.
        frames = iter([self.image, None] + [self.image] * (len(detections)-1))
        results = iter(detections)
        samples = []
        argv = ['main_predict.py', '--headless', '--frames', str(len(detections)),
                '--locked-interval', '0', '--interval', '0']
        if not wave:
            argv.append('--no-wave')
        with patch('sys.argv', argv), patch.object(vision, 'Detector'), \
                patch.object(vision, 'monotonic', lambda: now), patch.object(vision, 'sleep'), \
                patch.object(vision, 'capture', return_value=read), \
                patch.object(vision, 'ThreadPoolExecutor') as pool, \
                patch.object(vision, 'WaveGate') as gate, \
                patch.object(vision, 'tracked_box', side_effect=tracks), \
                patch.object(vision, 'catch_up') as catch, \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            pool.return_value.submit.side_effect = submit
            gate.return_value.select.return_value = ((self.person.box, .9, None), 'wave-selected')
            catch.side_effect = ([(None, None)] if wave else []) + [(object(), self.rect)] * len(detections)
            args = vision.parse_args(vision.argument_parser())
            vision.run(args, lambda obs, *_: samples.append(obs))
        return samples

    def test_repeated_misses_and_weak_frames_keep_tracker(self):
        tracks = [(self.rect, .9)] * 4 + [(None, .2)] * 5 + [(self.rect, .9)]
        detections = [([self.person], 10, {})] + [([], 10, {})] * (len(tracks)+1)
        samples = self.replay(tracks, detections)
        self.assertEqual([s['valid'] for s in samples],
                         [False] + [True]*5 + [False]*5 + [True])
        self.assertTrue(all(s['target_id'] == 1 for s in samples[1:]))

    def test_wave_lock_survives_first_replay_failure(self):
        samples = self.replay([], [([], 5), ([self.person], 5, {}), ([], 5, {})], wave=True)
        self.assertEqual(samples[1]['target_id'], 1)
        self.assertFalse(samples[1]['valid'])
        self.assertTrue(samples[-1]['valid'])

    def test_match_after_reentry(self):
        other = Observation((5, 5, 25, 45), .95, appearance(self.image + 255, self.person.box))
        same = Observation((75, 5, 95, 45), .8, self.person.feature)
        self.assertIsNone(match_target([other], self.person, None, self.image.shape))
        self.assertIs(match_target([other, same], self.person, None, self.image.shape), same)

    def test_drift_suppresses_control_until_matching_detection(self):
        wrong = Observation(self.person.box, .99, appearance(self.image+255, self.person.box))
        tracks = [(self.rect, .94)] * 3
        detections = [([self.person], 10, {}), ([wrong], 10, {}), ([], 10, {}),
                      ([self.person], 10, {}), ([], 10, {})]
        samples = self.replay(tracks, detections)
        self.assertEqual([s['valid'] for s in samples], [False, True, False, False, True])
        self.assertEqual(samples[2]['state'], 'lost')
        self.assertIsNone(samples[2]['center_px'])


class LargestPerson(unittest.TestCase):
    def test_size_wins_over_score_previous_target_and_leftmost(self):
        frame = vision.Frame(1, 0., np.zeros((80, 100, 3), np.uint8))
        # Small high-confidence person, larger person, non-person and weak box.
        output = np.zeros((1, 84, 4), np.float32)
        output[0, :6, :] = np.array([[15,35,10,30,.99,0], [70,40,40,60,.65,0],
                                      [50,40,100,80,.7,.9], [50,40,90,70,.2,0]]).T
        detector = Mock(input_size=(100, 80))
        detector.infer.return_value = output
        send = Mock()
        old = Observation((10,20,20,50), .99, None)
        with patch.object(vision, 'appearance', side_effect=AssertionError('appearance')), \
                patch.object(vision, 'match_target', side_effect=AssertionError('match')):
            def infer():
                return vision.detect_for_follow(detector, frame, .4, old, old.box, send, True)[3]
            winner = infer()
            self.assertEqual(winner.box, (50,10,90,70))
            self.assertIsNone(winner.feature)
            send.assert_called_once_with('yolo', frame, winner.box)
            output[0, 2:4, 1] = (8, 20)
            self.assertEqual(infer().box, old.box)
            output.fill(0)
            self.assertIsNone(infer())
            self.assertEqual(send.call_count, 2)

    def test_turn_around_uses_track_without_template_or_pose(self):
        image = np.zeros((80, 100, 3), np.uint8)
        person = Observation((20,10,50,70), .8, None)
        detected = Future()
        detected.set_result(([person], 40., {}, person))
        tracker = Mock()
        tracker.update.return_value = (True, (20,10,30,60))
        tracker.getTrackingScore.return_value = .92
        send, trace = Mock(), Mock()
        argv = ['follow.py', '--headless', '--no-wave', '--frames', '4']
        with patch('sys.argv', argv), patch.object(vision, 'Detector'), \
                patch.object(vision, 'build_gate', side_effect=AssertionError('pose')), \
                patch.object(vision, 'capture', return_value=Mock(side_effect=[image,image,255-image,255-image])), \
                patch.object(vision, 'ThreadPoolExecutor') as pool, \
                patch('vision_follow_me.tracking.matching.start_tracker', return_value=tracker), \
                patch('vision_follow_me.tracking.matching.appearance', side_effect=AssertionError('appearance')), \
                patch('vision_follow_me.tracking.matching.TrackGuard.matches', side_effect=AssertionError('identity')), \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            pool.return_value.submit.side_effect = [detected, Future()]
            vision.run(vision.parse_args(vision.argument_parser()), measure=send, trace=trace)
        tracks = [c.kwargs for c in trace.call_args_list if c.args == ('nanotrack',)]
        self.assertEqual([r['accepted'] for r in tracks], [True, True])
        self.assertEqual(tracks[0]['box'], (20,10,50,70))
        self.assertEqual(tracks[0]['score'], .92)
        self.assertEqual([c.args[0] for c in send.call_args_list], ['track','track'])
        self.assertEqual(tracker.update.call_count, 3)
