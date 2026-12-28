"""Mozi 工作台接口。启动进入 neutral，有移动需求时切 walk，按心跳下发最新指令。"""
from collections import deque
from threading import Event, Thread
from http.client import HTTPConnection, HTTPException
import json
import sys
from time import monotonic, sleep

from control import Decision, FollowController
from src.cpu import pin
from src.gaits import DEFAULT, Velocity, registry, select
from src.perception import TargetState
import src.timing as tm

ZERO = Velocity().body()


def api(endpoint, body=None):
    timeout = tm.COMMAND_TIMEOUT if endpoint == 'command' else tm.HTTP_TIMEOUT
    conn = HTTPConnection('127.0.0.1', 1024, timeout=timeout)
    try:
        data = None if body is None else json.dumps(body, allow_nan=False)
        conn.request('GET' if body is None else 'POST', '/api/' + endpoint, data,
                     {'Content-Type': 'application/json'})
        response = conn.getresponse()
        result = json.load(response)
        if response.status != 200:
            raise RuntimeError(f"{endpoint}: {result.get('detail', response.status)}")
        return result
    finally:
        conn.close()


def upright(s):
    return -1.01 <= s['projected_gravity'][2] < -.91


def check_robot(s):
    if not s['healthy'] or s['health_blockers'] or s['fault'] or s['runaway_needs_neutral'] or s['feedback_degraded']:
        raise RuntimeError(f"板端异常 {s['fault'] or s['health_blockers']}")
    if not s['imu_sample_fresh']:
        raise RuntimeError('IMU 数据超时')
    if s.get('run', {}).get('enabled'):
        raise RuntimeError('跑步模式已开启')
    if not upright(s):
        raise RuntimeError('机身未直立')
    v, temp = s['battery_min_v'], s['servo_max_temp_c']
    if v is None or not v > s['battery_low_warn_v']:
        raise RuntimeError(f'电压异常 {v} V')
    if temp is None or not temp < s['servo_temp_warn_c']:
        raise RuntimeError(f'舵机温度异常 {temp} °C')


def _check_start(s):
    check_robot(s)
    if s['input_fresh'] or s['active_velocity_policy'] is not None or any(
            s.get(k) for k in ('joint_test', 'posture_control', 'reach_control',
                               'upper_body_control', 'service_pending', 'held_joints')):
        raise RuntimeError('控制权已占用')
    for e in s['servo_errors']:
        if not isinstance(e, dict) or not isinstance(e.get('recent'), list):
            raise RuntimeError('无法确认舵机告警时效')
        if e['recent']:
            raise RuntimeError(f"舵机 ID {e['id']} 最近一秒告警 {e['recent']}")


def ensure_neutral(*, live, policy=DEFAULT):
    s = api('status')
    _check_start(s)
    if live:
        select(registry(s.get('policies', [])), policy)
    if s['mode'] == 'disarmed' and not s['enabled']:
        api('mode', {'mode': 'neutral'})
    elif s['mode'] != 'neutral':
        raise RuntimeError('机器人非空闲状态')
    deadline = monotonic() + tm.NEUTRAL_TIMEOUT
    while monotonic() < deadline:
        sleep(.2)
        s = api('status')
        if s['mode'] != 'neutral':
            raise RuntimeError('已退出 neutral')
        _check_start(s)
        if (s['enabled'] and not s['neutral_remaining_s'] and 'neutral_ramping' not in s['walk_blockers']
                and (not live or s['walk_ready'])):
            return
    raise RuntimeError(f"等待 neutral 超时 {s['walk_blockers']}")


class StatusExpired(RuntimeError):
    """No usable fresh status. Never authorizes a mode or velocity write."""


def start_blocker(s):
    if s['mode'] == 'disarmed':
        return '已卸力，可预选模型。请在板端确认使能并进入站立待机。'
    if s['mode'] != 'neutral' or not s['enabled']:
        return '等待机器人使能并进入 neutral 站立待机'
    try:
        _check_start(s)
    except RuntimeError as exc:
        return str(exc)
    if not s['walk_ready'] or s['walk_blockers']:
        return '步态未就绪 · '+(', '.join(s['walk_blockers']) or '等待板端确认')
    return ''


class StatusMonitor(Thread):
    """Exactly one status request in flight. Never hold a session lock over I/O."""
    def __init__(self, session, request):
        super().__init__(name='mozi-status', daemon=True)
        self.session, self.request = session, request
        self.done = Event()
        self.latest = None

    def run(self):
        try:
            pin(self.session.cpu.get('vision'))
            while not self.done.is_set():
                started = monotonic()
                try:
                    s = self.request('status')
                except (OSError, RuntimeError, ValueError, HTTPException) as exc:
                    if not self.session.standby:
                        raise
                    with self.session.lock:
                        if (self.session.requested or self.session.stopping) and not isinstance(exc, TimeoutError):
                            raise
                        self.session.status_error = True
                    self.latest = StatusExpired('板端状态请求超时') if isinstance(exc, TimeoutError) else exc
                    self.done.wait(tm.STATUS_PERIOD)
                    continue
                ended = monotonic()
                gaits = registry(s.get('policies', []))
                self.latest = started, s, gaits
                self.session.observe(s, started, ended, gaits, start_blocker(s))
                self.done.wait(max(.01, tm.STATUS_PERIOD-(monotonic()-started)))
        except Exception as exc:
            self.latest = exc

    def read(self, now):
        sample = self.latest
        if isinstance(sample, StatusExpired):
            raise sample
        if isinstance(sample, Exception):
            raise RuntimeError(f'状态线程异常 · {sample}') from sample
        if sample and now-sample[0] >= tm.STATUS_MAX_AGE:
            raise StatusExpired(f'板端状态已过期 · {(now-sample[0])*1000:.0f} ms')
        return sample


def owns(s, gait, commands):
    return (s['enabled'] and s['mode'] == 'walk' and s['active_velocity_policy'] == gait.policy
            and (not s['input_fresh'] or s['requested_velocity'] in commands))


class MotionLoop:
    """The only writer. Status polling is concurrent, no velocity queue or catch-up."""
    def __init__(self, output, request, monitor):
        self.output, self.session = output, output.session
        self.request, self.monitor = request, monitor
        self.controller = FollowController(self.session.yaw_sign)
        self.gait = None
        self.after = monotonic()
        self.history = deque(maxlen=16)
        self.last_tick = None
        self.lost_ownership = self.parking = False
        self.pending = None
        self.waiting_since = None

    def commands_during(self, started):
        # A GET can overlap multiple POSTs. Include the latest acknowledged
        # command preceding the read and all commands acknowledged during it.
        candidates = [] if self.pending is None else [self.pending]
        for at, body in reversed(self.history):
            candidates.append(body)
            if at < started:
                break
        return candidates

    def send(self, body):
        self.pending = body  # A timed-out request may still have been applied.
        self.request('command', body)
        self.pending = None
        at = monotonic()
        self.history.append((at, body))
        return at

    def park(self):
        if self.gait is None or self.lost_ownership or self.parking:
            return
        # Never retry an ambiguous mode switch from the finally block.
        self.parking = True
        # Stop on our next tick, without waiting for a potentially slow GET.
        # A newly observed different owner must never be overridden.
        sample = self.monitor.latest
        if isinstance(sample, tuple) and sample[0] >= self.after:
            if not owns(sample[1], self.gait, self.commands_during(sample[0])):
                self.lost_ownership = True
                raise RuntimeError('停车时控制权已切换')
        at = self.send(ZERO)
        self.session.record(Decision('STOPPING', '已请求零速，等待返回站立'),
                            TargetState(False), ZERO, at, at)
        sleep(tm.PARK_WAIT)
        s = self.request('status')
        if not owns(s, self.gait, [ZERO]) or s['input_fresh']:
            self.lost_ownership = True
            raise RuntimeError('停车后控制权已变化，未切换模式')
        check_robot(s)
        if not s['walk_ready'] or not s['enabled']:
            raise RuntimeError('步态未就绪，请核对机器人模式')
        self.request('mode', {'mode': 'neutral'})
        self.gait = None
        self.after = monotonic()
        self.parking = False
        self.history.clear()
        self.last_tick = None

    def cycle(self, now):
        # A transient status delay before the first walk request cannot leave a
        # velocity in flight. Clear target history and never act on stale data.
        if self.waiting_since is not None and now-self.waiting_since >= tm.PREWALK_WAIT:
            self.waiting_since = self.last_tick = None
            self.controller.reset()
            self.session.stopped(reason='板端状态持续超时，已取消启动。请检查状态后重新启动跟随。')
            return
        try:
            self.tick(now)
            self.waiting_since = None
        except StatusExpired as exc:
            if (not self.session.standby or self.gait is not None or self.parking
                    or self.lost_ownership or self.pending is not None or self.history):
                raise
            self.controller.reset()
            self.last_tick = None
            if self.waiting_since is None:
                self.waiting_since = now
            self.session.record(Decision('WAIT_STATUS', f'{exc}，等待新状态，未请求行走'),
                                TargetState(False), ZERO, now)

    def tick(self, now):
        requested, name, stopping = self.session.intent()
        if stopping:
            self.park()
            self.last_tick = None  # Also reset when we stopped before entering walk.
            self.controller.reset()
            self.session.stopped()
            return
        # In passive camera standby no motion is requested or owned. A cold
        # camera can briefly delay HTTP reads. Session freshness still gates
        # selection/start, and the first active tick checks the full sample.
        if self.session.standby and not requested and self.gait is None:
            return
        sample = self.monitor.read(now)
        if not sample or sample[0] < self.after:
            if now-self.after >= tm.STATUS_MAX_AGE:
                raise RuntimeError('等待板端确认超时')
            return
        started, s, gaits = sample
        if (self.session.standby and s['mode'] == 'disarmed' and s['enabled'] is False
                and not s['fault'] and s['healthy'] and not s['health_blockers']
                and not s['input_fresh'] and s['active_velocity_policy'] is None):
            # An operator has removed torque. Drop our ownership without a
            # parking request, which could otherwise re-enable via neutral.
            self.gait = self.last_tick = self.pending = None
            self.controller.reset()
            self.history.clear()
            self.session.stopped(reason='已卸力，跟随已停止')
            return
        if self.gait is not None:
            if not s['enabled']:
                self.lost_ownership = True
                raise RuntimeError('机器人已卸力')
            if not owns(s, self.gait, self.commands_during(started)):
                self.lost_ownership = True
                raise RuntimeError('行走已结束或控制权已切换')
            check_robot(s)
            if self.gait != select(gaits, name):
                raise RuntimeError('运行中模型配置发生变化')
        else:
            if s['mode'] != 'neutral' or not s['enabled']:
                raise RuntimeError('已退出 neutral')
            _check_start(s)
        if not requested:
            return
        if self.last_tick is None:
            self.session.reset_sender()
        elif now-self.last_tick >= tm.CONTROL_MAX_GAP:
            raise RuntimeError('运控周期超时')
        self.last_tick = now
        gait = self.gait or select(gaits, name)
        target = TargetState.read(self.output.current(control=True))
        decision = self.controller.step(target, now, gait)
        if not s['walk_ready'] or s['walk_blockers']:
            self.controller.brake()
            decision = Decision('WAIT_GAIT', '步态未就绪 · ' + ', '.join(s['walk_blockers']), decision.desired)
        body = gait.normalize(decision.limited)
        if not self.session.intent()[0] or self.output.closed.is_set():
            return
        dispatch = monotonic()
        if dispatch-now >= tm.CONTROL_MAX_GAP:
            raise RuntimeError('下发前运控周期超时')
        if dispatch-started >= tm.STATUS_MAX_AGE:
            raise StatusExpired('下发前状态已过期')
        if target.valid and target.age_ms/1000+dispatch-now >= tm.OBS_MAX_AGE:
            self.controller.reset()
            decision = Decision('LOST', '下发前观测过期')
            body = ZERO
        sent = None
        if self.gait is None:
            if body != ZERO:
                self.request('mode', gait.mode())
                self.gait = gait
                self.after = monotonic()
                self.controller.brake()
                decision = Decision('WAIT_GAIT', '等待板端确认步态', decision.desired)
                body = ZERO
        else:
            sent = self.send(body)
        self.session.record(decision, target, body, now, sent)


def follow(output, request=None):
    request = request or api
    session = output.session
    monitor = StatusMonitor(session, request)
    loop = MotionLoop(output, request, monitor)
    monitor.start()
    try:
        pin(session.cpu.get('motion'))
        due = monotonic()
        while not output.closed.is_set():
            loop.cycle(monotonic())
            due += tm.CONTROL_PERIOD
            now = monotonic()
            if due <= now:
                due += (int((now-due)/tm.CONTROL_PERIOD)+1)*tm.CONTROL_PERIOD
            output.closed.wait(due-now)
    finally:
        try:
            loop.park()
        finally:
            monitor.done.set()
            monitor.join(timeout=tm.THREAD_WAIT)


def run(output):
    try:
        follow(output, output.virtual.request if output.session.demo else api)
    except Exception as exc:
        message = str(exc) or type(exc).__name__
        if exc.__context__:
            message = f'{exc.__context__} · 停车检查 {message}'
        output.session.stopped(message)
        output.sent = f'运控已退出 · {message}'
        print(output.sent, file=sys.stderr, flush=True)
    finally:
        output.motion_exited = True
