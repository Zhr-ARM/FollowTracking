"""Regression tests use synthetic frames and in-memory board transports only."""
from time import monotonic
import unittest
from unittest.mock import Mock
from importlib.util import find_spec

import numpy as np

import follow
import main_predict as vision
import motion
from src.demo_board import POLICIES, policy
from src.gaits import registry
if find_spec('paramiko'):
    from src.devices import Connection
    from src.robot_link import RobotLink
from test_follow_session import make_output
from test_neutral import status


class Preview(unittest.TestCase):
    def test_weak_box_is_drawable_but_not_usable(self):
        tracker = Mock()
        tracker.update.return_value = True, (10,5,20,40)
        tracker.getTrackingScore.return_value = .44
        image = np.zeros((80,100,3), dtype=np.uint8)
        actual, score, shown = vision.tracking_result(tracker,image,.70)
        self.assertIsNone(actual)
        self.assertEqual(shown, (10,5,30,45))
        self.assertEqual(score, .44)
        tracker.update.assert_called_once()
        tracker.getTrackingScore.return_value = .70
        self.assertIsNotNone(vision.tracking_result(tracker,image,.70)[0])
        tracker.update.return_value = False, (10,5,20,40)
        self.assertIsNone(vision.tracking_result(tracker,image,.70)[2])
        out = make_output()
        view = follow.three_view(vision.Preview,out)()
        view.put('yolo',vision.Frame(5,1.5,image),dict(frame=5,boxes=[[-1,5,5,10,20,.8]]))
        view.put('live',vision.Frame(6,1.6,image),dict(frame=6,preview_box=shown,status='lost'))
        self.assertEqual(view.tracking_jpeg()[1]['preview_box'],shown)
        self.assertEqual(view.tracking_jpeg()[1]['frame'],6)


class Prewalk(unittest.TestCase):
    def setUp(self):
        self.o = make_output()
        self.s = self.o.session
        self.s.standby = True
        self.board = self.o.virtual
        self.board.policies = POLICIES + [policy('teleop_loco_gripper',(-.35,.45),.25,1.1),
                                          policy('teleop_pose_gripper',(-.35,.55),.25,1.1)]
        self.board.profiles = registry(self.board.policies)
        self.send = Mock(side_effect=self.board.request)
        self.monitor = motion.StatusMonitor(self.s,self.board.request)
        self.loop = motion.MotionLoop(self.o,self.send,self.monitor)
        self.status()

    def status(self, age=0., **changes):
        data = dict(self.board.request('status'),**changes)
        stamp = monotonic()-age
        self.s.observe(data,stamp,monotonic(),self.board.profiles,motion.start_blocker(data))
        self.monitor.latest = stamp,data,self.board.profiles

    def tick(self, frame, age=0.):
        self.status(age)
        box = (400,300,600,700)
        self.o.accept(dict(frame=frame,state='tracking',target_id=1,valid=True,
                           processing_ms=2,read_mono_s=monotonic()),box,box,(1000,1000),None)
        self.loop.cycle(monotonic())

    def test_delay_before_walk_then_confirm_two_new_frames(self):
        self.s.change('start','default')
        self.tick(1)
        self.tick(2,.25331)
        self.assertEqual(self.s.snapshot()['state'],'WAIT_STATUS')
        self.tick(3)
        self.send.assert_not_called()
        self.tick(4)
        self.send.assert_called_once_with('mode',{'mode':'walk'})
        self.tick(5)
        writes = self.send.call_count
        with self.assertRaises(motion.StatusExpired):
            self.tick(6,.25331)
        self.assertEqual(self.send.call_count,writes)

    def test_persistent_expiry_requires_new_explicit_start(self):
        self.s.change('start','default')
        self.tick(1,.26)
        self.loop.waiting_since -= 1.1
        self.tick(2)
        self.tick(3)
        self.assertFalse(self.s.snapshot()['running'])
        self.assertIn('取消',self.s.snapshot()['reason'])
        self.send.assert_not_called()

    def test_stop_during_delay(self):
        self.s.change('start','default')
        self.tick(1,.26)
        self.s.change('stop')
        self.tick(2)
        self.assertFalse(self.s.snapshot()['running'])
        self.send.assert_not_called()

    def test_start_is_blocked_by_actual_health_guard(self):
        self.status(imu_sample_fresh=False)
        self.assertFalse(self.s.snapshot()['can_start'])
        with self.assertRaisesRegex(ValueError,'IMU'):
            self.s.change('start','default')

    def test_confirmed_disarm_drops_owner_without_park_or_rearm(self):
        self.s.change('start','default')
        self.tick(1)
        self.tick(2)
        self.tick(3)
        self.send.reset_mock()
        self.status(mode='disarmed',enabled=False,active_velocity_policy=None,input_fresh=False,walk_ready=False)
        self.loop.cycle(monotonic())
        self.loop.park()
        self.assertFalse(self.s.snapshot()['running'])
        self.assertFalse(self.s.snapshot()['can_start'])
        self.send.assert_not_called()

    def test_all_adapted_models_dispatch_and_readback(self):
        names = [name for name,p in self.board.profiles.items() if not p.unavailable]
        self.assertEqual(len(names),7)
        for name in names:
            with self.subTest(name=name):
                self.setUp()
                self.s.change('select',name)
                self.s.change('start',name)
                self.tick(10)
                self.tick(11)
                self.assertEqual(self.board.policy,None if name=='default' else name)
                self.tick(12)
                snap = self.s.snapshot()
                self.assertGreater(snap['sent']['vx'],0)
                self.assertEqual(snap['sent'],self.board.command)
                self.assertEqual(snap['sent']['vy'],0)


@unittest.skipUnless(find_spec('paramiko'), 'SSH dashboard tests run on the workstation')
class Device(unittest.TestCase):
    def setUp(self):
        self.link=Mock(simulated=False,ip='192.168.110.144')
        self.link.connected.return_value=True
        self.link.owns_preview.return_value=True
        self.data=status(mode='disarmed',enabled=False,walk_ready=False,policies=POLICIES)
        self.link.status.return_value=self.data
        self.m=dict(demo=False,standby=True,controllable=True,state='IDLE',running=False,
                    stopping=False,can_select=True,can_start=False,selected='default',
                    gaits=[p.describe() for p in registry(POLICIES).values()])
        self.link.event.return_value=dict(live=True,motion=self.m)
        self.c=Connection(self.link)
        self.c.refresh()

    def test_neutral_and_disarm_require_ip_and_feedback(self):
        self.assertTrue(self.c.snapshot()['can_neutral'])
        with self.assertRaises(ValueError):
            self.c.command('neutral','192.168.110.999')
        self.link.power.assert_not_called()
        self.c.command('neutral',self.link.ip)
        self.link.power.assert_called_once_with('neutral')
        self.assertFalse(self.c.snapshot()['can_start'])
        self.data.update(mode='neutral',enabled=True,walk_ready=True)
        self.c.refresh()
        self.assertEqual(self.c.snapshot()['pending'],'')
        self.assertFalse(self.c.snapshot()['can_neutral'])
        self.link.event.side_effect=ValueError('vision unavailable')
        self.c.refresh()
        self.c.command('disarm',self.link.ip)
        self.link.power.assert_called_with('disarmed')
        self.assertEqual(self.c.snapshot()['pending'],'disarm')
        self.data.update(mode='disarmed',enabled=False)
        self.c.refresh()
        self.assertEqual(self.c.snapshot()['pending'],'')
        self.link.control.assert_not_called()

    def test_no_arm_on_changed_imu_or_invalid_mode(self):
        self.data.update(imu_sample_fresh=False)
        with self.assertRaisesRegex(ValueError,'IMU'):
            self.c.command('neutral',self.link.ip)
        self.link.power.assert_not_called()
        link=RobotLink.__new__(RobotLink)
        link._request=Mock(return_value={'mode':'disarmed'})
        with self.assertRaises(ValueError):
            link.power('walk')
        link._request.assert_not_called()
        link.power('disarmed')
        link._request.assert_called_once_with(1024,'/api/mode',{'mode':'disarmed'})

    def test_fault_releases_preview_only_after_confirmed_disarm(self):
        self.c.may_run=True
        self.m.update(state='FAULT',reason='timeout',status_stale=True)
        self.link.event.return_value.update(motion_exited=True)
        self.data.update(mode='neutral',enabled=True)
        self.c.refresh()
        self.assertFalse(self.c.snapshot()['can_close'])
        self.assertTrue(self.c.snapshot()['can_disarm'])
        self.data.update(mode='disarmed',enabled=False)
        self.c.refresh()
        self.assertTrue(self.c.snapshot()['can_close'])
        self.assertFalse(self.c.snapshot()['can_start'])

    def test_signals_keep_sent_distinct_from_requested_zero(self):
        self.data.update(requested_velocity=motion.ZERO,effective_velocity=motion.ZERO)
        self.c.refresh()
        first=self.c.snapshot()
        self.assertIsNone(first['signals']['sent'])
        self.m.update(sent=motion.ZERO,sent_age_ms=18)
        self.c.refresh()
        self.assertEqual(self.c.snapshot()['signals']['sent'],motion.ZERO)
