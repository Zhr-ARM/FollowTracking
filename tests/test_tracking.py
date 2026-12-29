"""跟踪循环回归测试。使用可控的帧、检测结果和时钟，无需摄像头。"""
from concurrent.futures import Future
from contextlib import redirect_stdout, redirect_stderr
import io
import unittest
from unittest.mock import patch

import numpy as np

import main_predict as vision
from fusion_core import Observation, appearance, match_target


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
