"""Run both deployed actors through the same interface used by the dashboard."""
from math import isfinite
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from debug.simulation.demo_board import DemoBoard
from debug.simulation.demo_policy import GRIPPERS, load_grippers
from motion_follow_me.controller.gaits import Velocity, select
from motion_follow_me.session import FollowSession


class DemoGrippers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundles = load_grippers()
        if not cls.bundles:
            raise unittest.SkipTest('Optional local Mozi deployment unavailable')

    def setUp(self):
        self.session = FollowSession(SimpleNamespace(demo=True))
        self.board = DemoBoard(self.session, self.bundles)

    def test_switch_real_actors_and_clear_history(self):
        for name, dim in GRIPPERS.items():
            with self.subTest(policy=name):
                gait = select(self.board.profiles, name)
                bundle = self.bundles[name]
                self.assertLessEqual(bundle.golden_error, 1.e-6)
                self.assertEqual(gait.limits[0][1], .45 if dim == 472 else .55)
                self.board.request('mode', gait.mode())
                self.assertIsNone(self.board.request('status')['demo_onnx'])
                self.assertEqual(self.board.episode.move.supports_posture, dim == 496)
                for i in range(160):
                    self.board.request('command', gait.normalize(Velocity(.045, 0., -.11)))
                    self.board.advance()
                    if i == 24:
                        self.assertEqual(self.board.trace['steps'] > 0, dim == 472)
                status = self.board.request('status')
                self.assertTrue(status['healthy'], status['fault'])
                view = status['demo_onnx']
                self.assertEqual((view['inputs'], view['outputs']), (dim, 12))
                self.assertGreater(view['steps'], 40)
                self.assertTrue(isfinite(view['inference_ms']))
                self.assertAlmostEqual(view['ramped'][0], .045, places=5)
                self.assertAlmostEqual(view['ramped'][2], -.11, places=5)
                self.session.observe(status, 1., 1., self.board.profiles)
                self.assertEqual(self.session.snapshot()['board']['ramped'], view['ramped'])
                self.board.request('mode', {'mode':'neutral'})
                self.assertIsNone(self.board.episode)
                self.assertIsNone(self.board.request('status')['demo_onnx'])

    def test_inference_failure_is_visible(self):
        self.board.request('mode', select(self.board.profiles, 'teleop_loco_gripper').mode())
        with patch.object(self.board.episode, 'advance', side_effect=ValueError('invalid observation')):
            self.board.advance()
        status = self.board.request('status')
        self.assertFalse(status['healthy'])
        self.assertIn('invalid observation', status['fault'])
