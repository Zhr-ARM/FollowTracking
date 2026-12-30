"""Regression tests use synthetic frames and in-memory board transports only."""
from time import monotonic
import unittest
from unittest.mock import Mock
from importlib.util import find_spec

import numpy as np

from motion_follow_me import follow
from vision_follow_me import pipeline as vision
from motion_follow_me.mozi import motion
from debug.simulation.demo_board import POLICIES, policy
from motion_follow_me.controller.gaits import registry
if find_spec('paramiko'):
    from debug.devices.devices import Connection
    from debug.devices.robot_link import RobotLink
from tests.test_follow_session import make_output
from motion_follow_me.tests.test_neutral import status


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
        self.o.tick()
        self.loop.cycle(monotonic())

    def test_prestart_left_box_cannot_command_a_turn_on_its_own(self):
        box = (100, 300, 300, 700)
        self.o.accept(dict(frame=10, target_id=1, valid=True, processing_ms=1,
                           read_mono_s=monotonic()), box, box, (1000, 1000), None)
        self.o.tick()
        self.s.change('start', 'default')
        for _ in range(4):
            self.status()
            self.o.tick()
            self.loop.cycle(monotonic())
        self.send.assert_not_called()
        self.tick(11)
        self.send.assert_called_once_with('mode', {'mode': 'walk'})
        self.tick(12)
        self.assertGreater(self.send.call_args.args[1]['vx'], 0.)
        self.assertEqual(self.send.call_args.args[1]['vtheta'], 0.)

    def test_delay_before_walk_then_resume_on_kf(self):
        self.s.change('start','default')
        self.tick(2,.25331)
        self.assertEqual(self.s.snapshot()['state'],'WAIT_STATUS')
        self.send.assert_not_called()
        self.tick(4)
        self.send.assert_called_once_with('mode',{'mode':'walk'})
        self.tick(5)
        writes = self.send.call_count
        self.tick(6,.25331)
        self.assertEqual(self.send.call_count,writes)
        self.assertTrue(self.s.snapshot()['running'])
        self.assertEqual(self.s.snapshot()['state'],'WAIT_STATUS')
        self.tick(7)
        self.assertGreater(self.send.call_args.args[1]['vx'],0.)
        self.tick(8)
        self.assertGreater(self.send.call_args.args[1]['vx'],0.)

    def test_persistent_expiry_recovers_without_new_start(self):
        self.s.change('start','default')
        for n in range(1,40):
            self.tick(n,1.6)
        self.assertTrue(self.s.snapshot()['running'])
        self.send.assert_not_called()
        self.tick(40)
        self.send.assert_called_once_with('mode',{'mode':'walk'})

    def walk(self):
        self.s.change('start','default')
        self.tick(1)
        self.tick(2)
        self.tick(3)
        self.assertGreater(self.send.call_args.args[1]['vx'],0.)

    def test_late_command_applied_by_board_does_not_kill_session(self):
        self.walk()
        def delayed(endpoint,body=None):
            self.board.request(endpoint,body)
            raise TimeoutError('timed out')
        self.send.side_effect=delayed
        self.tick(4)
        self.assertTrue(self.s.snapshot()['running'])
        self.assertEqual(self.s.snapshot()['state'],'WAIT_STATUS')
        self.assertIn('速度请求超时',self.s.snapshot()['reason'])
        self.send.side_effect=self.board.request
        self.tick(5)
        self.assertGreater(self.send.call_args.args[1]['vx'],0.)
        self.tick(6)
        self.assertGreater(self.send.call_args.args[1]['vx'],0.)
        self.assertEqual(sum(c.args[0]=='mode' for c in self.send.call_args_list),1)

    def test_dropped_post_keeps_previous_ack_as_possible_readback(self):
        self.walk()
        last=self.board.command.copy()
        self.send.side_effect=TimeoutError('dropped')
        self.loop.controller.last=monotonic()-.05
        self.tick(4)
        self.assertNotEqual(self.send.call_args.args[1],last)
        self.assertEqual(self.board.command,last)
        self.send.side_effect=self.board.request
        self.tick(5)
        self.assertGreater(self.send.call_args.args[1]['vx'],0.)
        self.tick(6)
        self.assertGreater(self.send.call_args.args[1]['vx'],0.)

    def test_tagged_zero_during_timeout_and_recovery(self):
        self.walk()
        self.loop.follow_id='own'
        def tagged(path,body):
            self.assertEqual(body['follow_id'],'own')
            return self.board.request(path,{k:v for k,v in body.items() if k!='follow_id'})
        self.send.side_effect=tagged
        self.monitor.latest=motion.StatusExpired('板端状态请求超时')
        self.loop.cycle(monotonic())
        self.assertEqual(self.send.call_args.args,('command',dict(motion.ZERO, follow_id='own')))
        self.assertTrue(self.s.snapshot()['running'])
        self.tick(4)
        self.assertGreater(self.send.call_args.args[1]['vx'],0.)
        self.tick(5)
        self.assertGreater(self.send.call_args.args[1]['vx'],0.)
        self.status(velocity_owner='external')
        with self.assertRaisesRegex(RuntimeError,'控制权'):
            self.loop.cycle(monotonic())

    def test_unconfirmed_walk_uses_status_without_repeating_mode(self):
        self.s.change('start','default')
        def delayed(endpoint,body):
            self.board.request(endpoint,body)
            raise TimeoutError('response lost')
        self.loop.follow_id='own'
        self.send.side_effect=delayed
        self.status(velocity_owner='idle')
        box=(400,300,600,700)
        self.o.accept(dict(frame=2,state='tracking',target_id=1,valid=True,
                           processing_ms=2,read_mono_s=monotonic()),box,box,(1000,1000),None)
        self.o.tick()
        self.loop.cycle(monotonic())
        self.assertEqual(self.s.snapshot()['state'],'WAIT_STATUS')
        self.assertTrue(self.loop.entering)
        self.send.side_effect=lambda path,cmd:self.board.request(path,{k:cmd[k] for k in motion.ZERO})
        self.tick(3)
        self.assertGreater(self.send.call_args.args[1]['vx'],0.)
        self.tick(4)
        self.assertGreater(self.send.call_args.args[1]['vx'],0.)
        self.assertEqual(sum(c.args[0]=='mode' for c in self.send.call_args_list),1)

    def test_missed_control_tick_pauses_then_resumes_on_kf(self):
        self.walk()
        self.loop.last_tick=monotonic()-.4
        self.tick(4)
        self.assertEqual(self.s.snapshot()['state'],'WAIT_STATUS')
        self.tick(4)
        self.assertGreater(self.send.call_args.args[1]['vx'],0.)
        self.tick(5)
        self.assertGreater(self.send.call_args.args[1]['vx'],0.)
        self.tick(6)
        self.assertGreater(self.send.call_args.args[1]['vx'],0.)

    def test_status_timeout_keeps_live_monitor(self):
        self.s.standby=False
        self.s.change('start','default')
        def delayed(path):
            if not self.s.status_error:
                raise TimeoutError('timeout')
            self.monitor.done.set()
            return self.board.request(path)
        self.monitor.request=delayed
        self.monitor.run()
        self.assertIsInstance(self.monitor.latest,tuple)
        self.assertFalse(self.s.status_error)
        self.assertTrue(self.s.snapshot()['running'])

    def test_distance_curve_uses_kf_height_and_actual_gait_limits(self):
        for gait in self.board.profiles.values():
            if gait.unavailable:
                continue
            for error in (0., .21, -.21):
                with self.subTest(gait=gait.name, error=error):
                    def desired(height):
                        target = motion.TargetState(True, error=error, raw_height=.75, predicted_height=height)
                        return motion.FollowController().step(target, 0., gait).desired.vx

                    alignment = 1. if error == 0. else .5
                    for height in (.567, .57, .58, .599):
                        original = gait.follow_speed.forward((.60-height)/.10 * alignment)
                        self.assertAlmostEqual(desired(height), min(original, gait.limits[0][1]))
                    near, far = desired(.567), desired(.428)
                    expected = min(gait.follow_speed.forward(alignment) + .04*alignment, gait.limits[0][1])
                    self.assertAlmostEqual(far, expected)
                    self.assertGreater(far, near)
                    top = desired(.35)
                    self.assertGreaterEqual(top, far)
                    self.assertLessEqual(top, gait.limits[0][1] + 1e-9)
                    self.assertAlmostEqual(desired(.15), top)
                    self.assertAlmostEqual(desired(.389), (top+far)/2)
                    for t in (.1, .25, .5, .75, .9):
                        self.assertAlmostEqual(desired(.567 - .139*t), near + (far-near)*t)
                    self.assertEqual(desired(.60), 0.)

    def test_follow_profiles_ramp_then_brake(self):
        for name,cruise,maximum in [('default',.054,.40),('walk',.054,.40),
              ('decoupled_loco',.09,.40),('posture_loco',.24,.36),('posture_loco_deep',.24,.36),
              ('teleop_loco_gripper',.30,.45),('teleop_pose_gripper',.36,.55)]:
            with self.subTest(name=name):
                gait=motion.select(self.board.profiles,name)
                ctrl=motion.FollowController()
                profile=gait.follow_speed
                self.assertEqual(profile.forward(0.),0.)
                self.assertAlmostEqual(profile.forward(.30),cruise)
                self.assertLess(profile.forward(.01),cruise)
                prev=0.
                self.assertAlmostEqual(gait.describe()['follow_max_vx'],maximum)
                for n in range(1,42):
                    target=motion.TargetState(True,frame=n,raw_height=.39,predicted_height=.35)
                    d=ctrl.step(target,n*.05,gait)
                    self.assertLessEqual(abs(d.limited.vx-prev),profile.start_accel*.05+1e-8)
                    prev=d.limited.vx
                self.assertAlmostEqual(prev,maximum)
                self.assertAlmostEqual(gait.normalize(d.limited)['vx']*gait.limits[0][1],maximum,places=5)
                for target in [motion.TargetState(True,42,error=.5,predicted_height=.35),
                               motion.TargetState(True,43,predicted_height=.61),
                               motion.TargetState(False,44)]:
                    self.assertEqual(ctrl.step(target,2.2,gait).limited.vx,0.)

    def test_kf_survives_camera_gaps_until_loss(self):
        ctrl=motion.FollowController()
        gait=motion.select(self.board.profiles,'teleop_pose_gripper')
        def step(n,good=True,gap=326):
            t=motion.TargetState(good,n,predicted_height=.4,state='predicted' if good else 'lost',gap_ms=gap)
            return ctrl.step(t,.05*n,gait).limited.vx
        self.assertGreater(step(1),0.)
        self.assertGreater(step(2),0.)
        self.assertEqual(step(2,False),0.)
        self.assertGreater(step(3,gap=12000),0.)
        self.assertGreater(step(4,gap=0),0.)

    def test_actual_controller_inputs(self):
        self.s.change('start','default')
        self.tick(1)
        self.tick(2)
        self.tick(3)
        detail=self.s.snapshot()
        self.assertEqual((detail['frame'],detail['target_valid']),(3,True))
        self.assertAlmostEqual(detail['raw'],.4)
        self.assertEqual(detail['height'],max(detail['raw'],detail['predicted']))
        self.assertEqual((detail['error'],detail['rate'],detail['vx_px_s']),(0.,0.,0.))
        self.assertEqual(detail['normalized'],detail['sent'])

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

    def test_no_mode_write_when_preselected_limits_change(self):
        self.s.change('select', 'teleop_pose_gripper')
        self.s.change('start', 'teleop_pose_gripper')
        self.board.policies[-1]['command_limits']['vx'][1] = .32
        self.board.profiles = registry(self.board.policies)
        self.tick(11)
        self.send.assert_not_called()
        self.assertTrue(self.s.snapshot()['reselect'])
        self.assertFalse(self.s.snapshot()['can_start'])
        self.s.change('select', 'teleop_pose_gripper')
        self.status()
        self.assertTrue(self.s.snapshot()['can_start'])
        self.assertIsNone(self.s.snapshot()['sent'])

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
