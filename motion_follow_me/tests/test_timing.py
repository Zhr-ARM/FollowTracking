import unittest

from motion_follow_me.config import timing as tm


class Timing(unittest.TestCase):
    def test_control_deadlines(self):
        self.assertEqual((tm.CONTROL_PERIOD, tm.STATUS_MAX_AGE, tm.CONTROL_MAX_GAP),
                         (.05, .25, .25))
