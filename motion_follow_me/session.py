"""Small locked exchange between web, status polling and the sole motion writer."""
from collections import deque
from math import ceil
from threading import Lock
from time import monotonic

from motion_follow_me.controller.control import FollowController, YAW_SIGN
from motion_follow_me.mozi.safety import robot_warnings, voltage_issue
from motion_follow_me.controller.gaits import DEFAULT, Gait, registry, select, velocity_free
from vision_follow_me import TargetState
from .config import timing as tm


def ms(seconds):
    return round(1000*seconds, 2)


def timings(values):
    if not values:
        return {}
    ordered = sorted(values)
    return dict(last=values[-1], p95=ordered[ceil(.95*len(values))-1],
                p99=ordered[ceil(.99*len(values))-1], maximum=ordered[-1])


class FollowSession:
    def __init__(self, args):
        self.lock = Lock()
        self.log = None
        self.demo = getattr(args, 'demo', False)
        self.live = getattr(args, 'live', False)
        self.standby = getattr(args, 'web_standby', False)
        self.controllable = self.live or self.demo or self.standby
        self.requested = self.live and (args.headless or getattr(args, 'auto_start', False))
        self.selected = getattr(args, 'policy', DEFAULT)
        self.yaw_sign = getattr(args, 'yaw_sign', YAW_SIGN)
        self.cpu = getattr(args, 'cpu_plan', {})
        self.gaits = registry([])
        self.selected_spec = None
        self.reselect = False
        self.started_spec = None
        self.preview = FollowController(self.yaw_sign)
        self.board = {}
        self.board_time = None
        self.status_error = False
        self.start_blocker = ''
        self.phase = 'IDLE'
        self.since = monotonic()
        self.reason = '等待启动' if self.controllable else '仅预览'
        self.stopping = self.failed = False
        self.detail = {}
        self.sent = self.sent_at = None
        self.pacing, self.gaps = deque(maxlen=200), deque(maxlen=200)
        self.last_tick = None
        self.events = deque(maxlen=12)
        self.scene = 'follow'
        self.tracking = 'largest' if getattr(args, 'no_wave', False) else 'wave'
        self.pending_tracking = None

    def trace(self, event, **data):
        # Preserve the last test while the dashboard sits idle after Stop.
        if self.log and (self.requested or self.stopping or not self.controllable or event == 'stop'):
            self.log(event, tracking=self.tracking, gait=self.selected, **data)

    def observe(self, status, started, ended, gaits, start_blocker=''):
        mode = status['mode']
        active = (status['active_velocity_policy'] or DEFAULT) if mode == 'walk' else None
        # run.ramped_command belongs to default_walk even when a named gait is active.
        ramp = status.get('run', {}).get('ramped_command') if active == DEFAULT else None
        demo_trace = status.get('demo_onnx') if self.demo else None
        if demo_trace and demo_trace['name'] == active:
            ramp = demo_trace['ramped']
        board = dict(mode=mode, active=active, ready=status['walk_ready'], demo_onnx=demo_trace,
                     blockers=status['walk_blockers'], enabled=status['enabled'],
                     requested=status.get('requested_velocity'), effective=status.get('effective_velocity'),
                     input_fresh=status['input_fresh'], available=velocity_free(status), ramped=ramp, rtt_ms=ms(ended-started),
                     warnings=robot_warnings(status),
                     battery=status.get('battery_min_v'), temperature=status.get('servo_max_temp_c'),
                     inference_ms=(demo_trace or {}).get('inference_ms', status.get('policy_inference_ms')))
        self.trace('board', mode=mode, active=active, effective_velocity=board['effective'],
                   requested=board['requested'], ramped=ramp, rtt_ms=board['rtt_ms'],
                   battery_v=board['battery'], temp_c=board['temperature'],
                   warnings=board['warnings'][:12], fault=status.get('fault'))
        with self.lock:
            self.board, self.board_time, self.gaits = board, started, gaits
            spec = gaits.get(self.selected)
            if self.selected_spec is None and spec and not spec.unavailable:
                self.selected_spec = spec
            self.reselect = self.selected_spec is not None and spec != self.selected_spec
            self.start_blocker = ('步态配置已改变，请重新预选模型' if self.reselect else start_blocker or voltage_issue(status))
            self.status_error = False

    def _idle(self, now):
        return (self.controllable and not self.failed and not self.stopping and not self.requested
                and self.phase == 'IDLE' and self.board_time is not None and not self.status_error
                and self.board.get('available') is True and now-self.board_time < tm.STATUS_MAX_AGE)

    def _can_start(self, now):
        spec = self.gaits.get(self.selected)
        return (self.pending_tracking is None and self._idle(now) and self.board['mode'] == 'neutral' and self.board['enabled'] is True
                and self.board['ready'] is True and not self.board['blockers'] and not self.start_blocker
                and spec is not None and not spec.unavailable)

    def _can_select(self, now):
        # No hardware action. Walking still requires the independent start gate.
        return self._idle(now) and (self.board['mode'] == 'neutral'
                                    or self.standby and self.board['mode'] == 'disarmed')

    def change(self, action, value=None):
        with self.lock:
            if action == 'tracking':
                if self.demo or value not in ('wave', 'largest'):
                    raise ValueError('不支持此追踪模式')
                if self.requested or self.stopping or self.failed or self.pending_tracking:
                    raise ValueError('请先停止跟随并等待模式切换完成')
                if self.tracking != value:
                    self.pending_tracking = value
                return
            if self.demo and action == 'scene' and value in ('follow','align','hold','lost','blocked'):
                self.scene = value
                return
            if not self.controllable or self.failed:
                raise ValueError('当前会话禁止操作')
            if action == 'stop':
                self.stopping = self.stopping or self.requested
                self.requested = False
                return
            if action == 'select':
                if not self._can_select(monotonic()):
                    raise ValueError('请等待待机且控制权空闲')
                self.selected_spec = select(self.gaits, value)
                self.selected = self.selected_spec.name
                if self.reselect:
                    self.reselect = False
                    self.start_blocker = '等待新模型状态回读'
                self.detail = {}
                self.sent = self.sent_at = self.last_tick = None
                self.pacing.clear()
                self.gaps.clear()
            elif action == 'start':
                if not self._can_start(monotonic()):
                    raise ValueError(self.start_blocker or '请等待站立待机、步态就绪且控制权空闲')
                if self.selected != value:
                    raise ValueError('预选模型已变化，请重新确认')
                self.started_spec = select(self.gaits, self.selected)
                self.requested = True
                self.trace('start')
            else:
                raise ValueError('未知操作')

    def intent(self):
        with self.lock:
            return self.requested, self.selected, self.stopping

    def _state(self, phase, reason, now):
        if phase != self.phase:
            self.since = now
            self.events.appendleft(dict(state=phase, reason=reason, at=round(now, 3)))
        self.phase, self.reason = phase, reason

    def stopped(self, error=None, *, reason='已停止跟随，等待启动'):
        with self.lock:
            self.trace('stop', reason=error or reason)
            self.requested = self.stopping = False
            self.started_spec = None
            self.failed = bool(error)
            self.detail = {}
            self.last_tick = None
            self._state('FAULT' if error else 'IDLE', error or reason, monotonic())

    def record(self, decision, target, body, now, sent_at=None):
        detail = dict(frame=target.frame if target.frame >= 0 and (target.valid or target.state) else None,
                      age_ms=target.age_ms if target.valid else None,
                      target_valid=target.valid, target_state=target.state,
                      rate=target.rate if target.valid else None, vx_px_s=target.vx_px_s if target.valid else None,
                      raw=target.raw_height if target.valid else None,
                      predicted=target.predicted_height if target.valid else None,
                      height=target.height if target.valid else None, error=target.error if target.valid else None,
                      desired=decision.desired.body(), limited=decision.limited.body(), normalized=body)
        self.trace('control', frame=detail['frame'], state=decision.state, reason=decision.reason,
                   error=detail['error'], height=detail['height'], trend_vx=round(decision.trend_vx, 5),
                   send_ms=ms(sent_at-now) if sent_at is not None else None,
                   desired=detail['desired'], limited=detail['limited'],
                   sent=body if sent_at is not None else None)
        with self.lock:
            if self.last_tick is not None:
                self.pacing.append(ms(now-self.last_tick))
            self.last_tick = now
            if sent_at is not None:
                if self.sent_at is not None:
                    self.gaps.append(ms(sent_at-self.sent_at))
                self.sent, self.sent_at = body, sent_at
            self.detail = detail
            self._state(decision.state, decision.reason, now)

    def reset_sender(self):
        with self.lock:
            self.sent = self.sent_at = None
            self.gaps.clear()
            self.pacing.clear()
            self.last_tick = None

    def preview_tick(self, estimate, now):
        target = TargetState.read(estimate)
        gait = Gait()
        decision = self.preview.step(target, now, gait)
        self.record(decision, target, gait.normalize(decision.limited), now)

    def snapshot(self):
        now = monotonic()
        with self.lock:
            return dict(state=self.phase, reason=self.reason, duration=round(now-self.since, 1),
                        tick=self.last_tick, **self.detail, selected=self.selected, running=self.requested,
                        stopping=self.stopping, controllable=self.controllable, can_start=self._can_start(now),
                        standby=self.standby, can_select=self._can_select(now), start_blocker=self.start_blocker,
                        reselect=self.reselect, tracking=self.tracking,
                        pending_tracking=self.pending_tracking,
                        demo=self.demo, scene=self.scene, yaw_sign=self.yaw_sign, cpu=self.cpu,
                        gaits=[g.describe() for g in self.gaits.values()], board=self.board,
                        status_stale=self.status_error or (self.board_time is not None and now-self.board_time >= tm.STATUS_MAX_AGE),
                        status_age_ms=None if self.board_time is None else ms(now-self.board_time),
                        sent=self.sent, sent_age_ms=None if self.sent_at is None else ms(now-self.sent_at),
                        cycle=timings(self.pacing), gap=timings(self.gaps), events=list(self.events))
