"""Power recovery using in-memory status packets. No SSH or motor transport."""
from unittest import TestCase
from unittest.mock import Mock, call, patch

from debug.devices.devices import Connection, DeviceManager
from debug.devices.robot_link import NotListening
from motion_follow_me.config.timing import STATUS_MAX_AGE
from motion_follow_me.tests.test_neutral import status


class EnableReview(TestCase):
    def setUp(self):
        self.link = Mock(simulated=False, ip='192.0.2.44')
        self.link.connected.return_value = True
        self.link.owns_preview.return_value = False
        self.board = status(mode='disarmed', enabled=False, walk_ready=False, policies=[],
                            walk_blockers=['enter_neutral', 'mcu_not_enabled'])
        self.link.status.return_value = self.board
        self.motion = dict(standby=True, controllable=True, state='IDLE', running=False,
                           stopping=False, selected=None, gaits=[], can_select=False, can_start=False)
        self.link.event.return_value = dict(live=True, motion=self.motion)
        self.c = Connection(self.link)
        self.c.refresh()
        self.addCleanup(self.c.close)

    def read(self):
        self.c.refresh()
        return self.c.snapshot()

    def stopped(self):
        self.board.update(fault='Safety fault: mcu_fault',
                          fault_details=dict(blockers=['mcu_fault'], feedback_sequence=2752643,
                                             mcu_sample_us=1760010615,
                                             mcu_diagnostic=dict(fault_names=['host_watchdog'])))

    def calibration_timeout(self):
        self.board.update(fault='Calibration heartbeat expired',
                          calibration_acknowledged=False,
                          fault_details=dict(reason='Calibration heartbeat expired',mode='calibrate',
                                             calibration_heartbeat_age_ms=1512.2),
                          projected_gravity=[-.9,.1,-.35])

    def test_historical_calibration_stop_needs_only_manual_neutral(self):
        self.calibration_timeout()
        raw = dict(self.board)
        for _ in range(2):
            v = self.read()
            self.assertTrue(v['can_neutral'])
            self.assertFalse(v['can_start'] or v['confirm_disarm_id'] or v['neutral_reason'])
            self.assertEqual(v['board']['previous_stop'], raw['fault'])
            self.assertEqual(v['board']['fault'], '')
        self.link.power.assert_not_called()
        self.c.command('neutral', self.link.ip)
        self.link.power.assert_called_once_with('neutral')
        self.assertEqual(self.board, raw)
        self.assertEqual(self.read()['pending'], 'neutral')
        self.board.update(fault='', mode='neutral', enabled=True, neutral_remaining_s=0.)
        v = self.read()
        self.assertFalse(v['pending'] or v['board']['previous_stop'] or v['can_neutral'])
        self.link.power.assert_called_once_with('neutral')
        self.link.control.assert_not_called()

    def test_previous_calibration_stop_without_vision(self):
        self.calibration_timeout()
        self.link.event.side_effect = NotListening()
        self.assertTrue(self.read()['can_neutral'])
        self.c.command('neutral', self.link.ip)
        self.link.power.assert_called_once_with('neutral')
        self.link.control.assert_not_called()

    def test_only_completed_calibration_with_current_health_qualifies(self):
        self.calibration_timeout()
        self.assertTrue(self.read()['can_neutral'])
        for change in (dict(mode='calibrate'), dict(enabled=True),
                       dict(calibration_acknowledged=True), dict(calibration_acknowledged=None),
                       dict(healthy=False), dict(health_blockers=['mcu_fault']),
                       dict(fault='Emergency stop'), dict(fault='Safety fault: mcu_fault'),
                       dict(fault='Calibration heartbeat expired (other)'),
                       dict(imu_sample_fresh=False), dict(feedback_degraded=True),
                       dict(battery_min_v=6.5), dict(battery_low_warn_v=None),
                       dict(input_fresh=True),dict(service_pending={'id':7})):
            with self.subTest(change=change):
                self.link.status.return_value = dict(self.board, **change)
                self.assertFalse(self.read()['can_neutral'])
                with self.assertRaises(ValueError):
                    self.c.command('neutral', self.link.ip)
        self.link.power.assert_not_called()

    def test_active_fault_after_render_cancels_calibration_recovery(self):
        self.calibration_timeout()
        self.assertTrue(self.read()['can_neutral'])
        self.board.update(healthy=False,health_blockers=['feedback_timeout'])
        with self.assertRaisesRegex(ValueError,'feedback_timeout'):
            self.c.command('neutral', self.link.ip)
        self.link.power.assert_not_called()

    def test_one_action_reads_once_and_never_starts_motion(self):
        from threading import Barrier
        pair = Barrier(2, timeout=1)
        self.link.status.side_effect = lambda: (pair.wait(), self.board)[1]
        self.link.event.side_effect = lambda: (pair.wait(), dict(live=True, motion=self.motion))[1]
        self.link.reset_mock()
        self.c.command('neutral', self.link.ip)
        self.link.status.assert_called_once()
        self.link.event.assert_called_once()
        self.link.power.assert_called_once_with('neutral')
        with self.assertRaises(ValueError):
            self.c.command('neutral', self.link.ip)
        self.link.power.assert_called_once_with('neutral')
        self.link.control.assert_not_called()

    def test_neutral_reports_all_reasons_and_does_not_parse_gaits(self):
        self.board.update(battery_min_v=6.9, projected_gravity=[.9, .5, 0.], policies=[None])
        view = self.read()
        self.assertNotIn('机身未直立', view['neutral_reason'])
        self.assertIn('电压过低', view['neutral_reason'])
        self.assertFalse(view['can_neutral'] or view['can_start'])
        self.board.update(battery_min_v=7.8, projected_gravity=[0., 0., -1.])
        self.assertTrue(self.read()['can_neutral'])
        self.c.command('neutral', self.link.ip)
        self.link.power.assert_called_once_with('neutral')

    def test_tilted_neutral_is_allowed_but_walking_is_not(self):
        from motion_follow_me.mozi.motion import start_blocker
        self.board.update(projected_gravity=[-.84, .2, -.5])
        self.assertTrue(self.read()['can_neutral'])
        self.c.command('neutral', self.link.ip)
        self.link.power.assert_called_once_with('neutral')
        self.board.update(mode='neutral', enabled=True, walk_ready=True, walk_blockers=[])
        self.assertIn('机身未直立', start_blocker(self.board))

    def test_takeover_only_reserves_a_stationary_channel(self):
        self.board.update(mode='neutral', enabled=True, input_fresh=True,
                          velocity_owner='external',requested_velocity=dict(vx=.2,vy=0,vtheta=0))
        self.assertTrue(self.read()['can_takeover'])
        with self.assertRaises(ValueError):
            self.c.command('takeover', '192.0.2.40')
        self.c.command('takeover',self.link.ip)
        self.link.takeover.assert_called_once_with()
        self.link.power.assert_not_called()
        self.link.control.assert_not_called()
        self.board.update(velocity_owner='reserved',input_fresh=False)
        self.assertFalse(self.read()['pending'])
        for changes in (dict(mode='walk'),dict(mode='disarmed', enabled=False),
                        dict(joint_test={'id':2}), dict(service_pending='gains'),dict(held_joints=[3])):
            self.link.status.return_value = dict(self.board,velocity_owner='external',**changes)
            self.assertFalse(self.read()['can_takeover'])
        self.link.status.return_value = dict(self.board,velocity_owner='external')
        self.motion['running']=True
        self.assertFalse(self.read()['can_takeover'])

    def test_model_unavailable_does_not_disable_standing(self):
        del self.board['policies']
        view = self.read()
        self.assertFalse(view['can_select'] or view['can_start'])
        self.assertTrue(view['can_neutral'])
        self.c.command('neutral', self.link.ip)
        self.link.power.assert_called_once_with('neutral')
        self.link.control.assert_not_called()

    def test_read_only_review_even_with_vision_off(self):
        self.link.event.side_effect = NotListening()
        self.stopped()
        self.board.update(projected_gravity=[-.824, .144, -.547])
        manager = DeviceManager(None)
        manager.active = self.c
        for _ in range(2):
            manager.change(dict(token=self.c.token, action='refresh'))
            self.assertTrue(self.c.wake.is_set())
            view = self.read()
            self.assertIn('mcu_fault', view['neutral_reason'])
            self.assertIn('主机看门狗超时', view['neutral_reason'])
            self.assertNotIn('机身未直立', view['neutral_reason'])
            self.assertFalse(view['can_neutral'] or view['confirm_disarm_id'])
        self.link.power.assert_not_called()
        self.link.control.assert_not_called()

    def test_neutral_confirmation_does_not_require_walk_model(self):
        self.c.command('neutral', self.link.ip)
        self.board.update(mode='neutral', enabled=True, neutral_remaining_s=.2,
                          walk_blockers=['neutral_ramping', 'policy_missing'])
        self.assertEqual(self.read()['pending'], 'neutral')
        self.board.update(neutral_remaining_s=0., walk_blockers=['policy_missing'])
        view = self.read()
        self.assertFalse(view['pending'] or view['can_start'] or view['can_neutral'])
        self.assertEqual(view['note'], '已进入默认姿态，步态未就绪')
        self.link.power.assert_called_once_with('neutral')
        self.link.control.assert_not_called()

    def test_acknowledge_then_reread_then_separate_neutral(self):
        self.stopped()
        self.motion.update(state='FAULT', status_stale=True)
        self.link.event.return_value.update(motion_exited=True)
        self.c.may_run = True
        view = self.read()
        self.assertFalse(view['can_neutral'] or view['can_start'])
        self.assertTrue(view['confirm_disarm_id'])
        with self.assertRaises(ValueError):
            self.c.command('neutral', self.link.ip)
        self.link.power.assert_not_called()
        self.c.command('confirm_disarm', view['confirm_disarm_id'])
        self.link.power.assert_called_once_with('disarmed')
        self.assertEqual(self.read()['pending'], 'confirm_disarm')
        self.board['fault'] = ''
        view = self.read()
        self.assertFalse(view['pending'] or view['can_start'] or view['confirm_disarm_id'])
        self.assertTrue(view['can_neutral'])
        self.link.power.assert_called_once_with('disarmed')
        self.c.command('neutral', self.link.ip)
        self.assertEqual(self.link.power.call_args_list, [call('disarmed'), call('neutral')])
        self.link.control.assert_not_called()

    def test_active_or_unrecognized_fault_never_acknowledged(self):
        self.stopped()
        self.board.update(healthy=False, health_blockers=['joints_offline'])
        view = self.read()
        self.assertIn('joints_offline', view['neutral_reason'])
        self.assertFalse(view['can_neutral'] or view['confirm_disarm_id'])
        self.board.update(healthy=True, health_blockers=[], fault='Emergency stop')
        view = self.read()
        self.assertFalse(view['can_neutral'] or view['confirm_disarm_id'])
        self.link.power.assert_not_called()

    def test_bound_to_specific_stop_and_device(self):
        self.stopped()
        record = self.read()['confirm_disarm_id']
        self.assertTrue(record)
        for invalid in (self.link.ip, '', '192.0.2.22/' + record.split('/')[1]):
            with self.assertRaises(ValueError):
                self.c.command('confirm_disarm', invalid)
        self.board['fault_details']['feedback_sequence'] += 1
        with self.assertRaises(ValueError):
            self.c.command('confirm_disarm', record)
        self.link.power.assert_not_called()

    def test_new_fault_during_ramp_unlocks_review_without_auto_retry(self):
        self.c.command('neutral', self.link.ip)
        self.stopped()
        view = self.read()
        self.assertFalse(view['pending'] or view['can_neutral'])
        self.assertIn('mcu_fault', view['note'])
        self.board['fault'] = ''
        self.assertTrue(self.read()['can_neutral'])
        self.link.power.assert_called_once_with('neutral')

    def test_advisories_show_without_vetoing_neutral(self):
        self.board.update(servo_errors=[dict(id=43, recent=['encoder'])], servo_max_temp_c=66,
                          gyro_drift_warning=dict(drifting=True))
        view = self.read()
        self.assertTrue(view['can_neutral'])
        self.assertEqual(len(view['board']['warnings']), 3)
        self.c.command('neutral', self.link.ip)
        self.link.power.assert_called_once_with('neutral')

    def test_recheck_at_command_time(self):
        for changes in (dict(input_fresh=True), dict(input_fresh=None), dict(imu_sample_fresh=False),
                        dict(hardware_ready=False),
                        dict(health_blockers=['mcu_fault']), dict(fault='Emergency stop'),
                        dict(active_velocity_policy='walk'), dict(health_blockers=['joints_offline']),
                        dict(battery_min_v=6), dict(battery_min_v=7.2), dict(enabled=True)):
            with self.subTest(changes=changes):
                self.link.status.return_value = dict(self.board, **changes)
                with self.assertRaises(ValueError):
                    self.c.command('neutral', self.link.ip)
        self.link.power.assert_not_called()

    def test_controller_change_or_uncertainty_blocks_power(self):
        for changes in (dict(running=True), dict(stopping=True), dict(status_stale=True),
                        dict(state='FAULT'), dict(state='WAIT_TARGET'), dict(standby=False)):
            with self.subTest(changes=changes):
                self.link.event.return_value = dict(live=True, motion=dict(self.motion, **changes))
                with self.assertRaises(ValueError):
                    self.c.command('neutral', self.link.ip)
        self.link.event.side_effect = NotListening()
        self.c.may_run = True
        self.assertFalse(self.read()['can_neutral'])
        self.link.power.assert_not_called()

    def test_slow_status_during_confirmation(self):
        clock = [self.c.stamp]
        def slow_event():
            clock[0] += STATUS_MAX_AGE + .01
            return dict(live=True, motion=self.motion)
        self.link.event.side_effect = slow_event
        with patch('debug.devices.devices.monotonic', side_effect=lambda: clock[0]):
            with self.assertRaisesRegex(ValueError, '超时'):
                self.c.command('neutral', self.link.ip)
        self.link.power.assert_not_called()

    def test_stale_or_disconnected_no_command(self):
        self.c.stamp -= 4.
        self.assertFalse(self.c.snapshot()['can_neutral'])
        self.link.connected.return_value = False
        self.assertFalse(self.read()['can_neutral'])
        with self.assertRaises(ValueError):
            self.c.command('neutral', self.link.ip)
        self.link.power.assert_not_called()
