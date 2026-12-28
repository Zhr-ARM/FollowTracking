"""Power recovery using in-memory status packets. No SSH or motor transport."""
from unittest import TestCase
from unittest.mock import Mock, call, patch

from src.devices import Connection, DeviceManager
from src.robot_link import NotListening
from src.timing import STATUS_MAX_AGE
from test_neutral import status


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
            self.assertIn('机身未直立', view['neutral_reason'])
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

    def test_recheck_at_command_time(self):
        for changes in (dict(input_fresh=True), dict(input_fresh=None), dict(imu_sample_fresh=False),
                        dict(projected_gravity=[0, 0, -.91]), dict(hardware_ready=False),
                        dict(health_blockers=['mcu_fault']), dict(fault='Emergency stop'),
                        dict(active_velocity_policy='walk'), dict(servo_errors=[dict(id=4, recent=[2])]),
                        dict(battery_min_v=6), dict(servo_max_temp_c=77), dict(enabled=True)):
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
        with patch('src.devices.monotonic', side_effect=lambda: clock[0]):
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
