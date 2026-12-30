"""Controller boundaries and model cache invalidation, with no camera or robot."""
import unittest

from vision_follow_me.estimation.prediction import estimate
from vision_follow_me import TargetState
from motion_follow_me.controller.gaits import AXES, registry


class Inputs(unittest.TestCase):
    def test_age_keeps_control_precision(self):
        obs = dict(frame=42, read_mono_s=0., received_at=0., source="track", processing_ms=1, valid=True, target_id=1, state='tracking')
        box = (10, 10, 30, 30)
        sample = obs, box, box, (60, 80), None, 15
        data = estimate(sample, 1.99996, .1)
        self.assertEqual(round(data['age_ms'], 1), 2000.)
        self.assertTrue(TargetState.read(data).valid)
        self.assertFalse(TargetState.read(estimate(sample, 2., .1)).valid)
        self.assertTrue(TargetState.read(dict(data, age_ms=90000)).valid)

    def test_velocity_cache_invalidates_in_place(self):
        limits = {axis: [-1., 1.] for axis in AXES}
        policies = [dict(role='velocity', name='walk', command_limits=limits)]
        first = registry(policies)
        self.assertIs(registry(policies), first)
        with self.assertRaises(TypeError):
            first['new'] = None
        limits['vx'][1] = .25
        self.assertNotEqual(first['walk'], registry(policies)['walk'])
        limits['vx'][1] = True
        self.assertTrue(registry(policies)['walk'].unavailable)
        policies[0]['role'] = 'pose'
        self.assertNotIn('walk', registry(policies))
