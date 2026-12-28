"""Mozi 工作台接口。启动进入 neutral，有移动需求时切 walk，按心跳下发最新指令。"""
from http.client import HTTPConnection
import json
import sys
from time import monotonic, sleep

from control import command
import src.timing as tm

ZERO = command({'valid': False})


def api(endpoint, body=None):
    conn = HTTPConnection('127.0.0.1', 1024, timeout=tm.HTTP_TIMEOUT)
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


def check_robot(s):
    if not s['healthy'] or s['fault'] or s['runaway_needs_neutral'] or s['feedback_degraded']:
        raise RuntimeError(f"板端异常 {s['fault'] or s['health_blockers']}")
    if not -1.01 <= s['projected_gravity'][2] < -.91:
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
    if not s['imu_sample_fresh']:
        raise RuntimeError('IMU 数据超时')
    for e in s['servo_errors']:
        if not isinstance(e, dict) or not isinstance(e.get('recent'), list):
            raise RuntimeError('无法确认舵机告警时效')
        if e['recent']:
            raise RuntimeError(f"舵机 ID {e['id']} 最近一秒告警 {e['recent']}")


def ensure_neutral(*, live):
    s = api('status')
    _check_start(s)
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


def owns(s, *commands):
    return (s['mode'] == 'walk' and s['active_velocity_policy'] is None
            and (not s['input_fresh'] or s['requested_velocity'] in commands))


def park(last, pending):
    try:
        if not owns(api('status'), last, pending):
            return
    except Exception:
        api('command', ZERO)
        raise
    api('command', ZERO)
    sleep(tm.PARK_WAIT)
    s = api('status')
    if owns(s, ZERO) and not s['input_fresh'] and s['walk_ready']:
        check_robot(s)
        api('mode', {'mode': 'neutral'})


def follow(output):
    output.sent = 'neutral · 等待目标'
    while not output.closed.is_set():
        if command(output.current(control=True)) != ZERO:
            s = api('status')
            if s['mode'] != 'neutral' or not s['enabled']:
                raise RuntimeError('neutral 已退出')
            _check_start(s)
            if s['walk_ready'] and not output.closed.is_set():
                api('mode', {'mode': 'walk'})
                break
        output.closed.wait(.2)
    else:
        return

    last = pending = ZERO
    next_status = 0.
    try:
        while not output.closed.is_set():
            start = monotonic()
            # 和工作台一致，状态低频轮询，指令按独立心跳更新。
            if start >= next_status:
                s = api('status')
                if not owns(s, last):
                    last = None
                    raise RuntimeError('行走已结束或控制权已切换')
                if not s['enabled']:
                    raise RuntimeError('机器人已卸力')
                check_robot(s)
                next_status = start + 1.

            pending = command(output.current(control=True)) if s['walk_ready'] else ZERO
            if output.closed.is_set():
                break
            api('command', pending)
            last = pending
            output.sent = 'walk · ' + (json.dumps(last) if s['walk_ready'] else '等待步态就绪 · 零速')
            output.closed.wait(max(0., start + tm.CONTROL_PERIOD - monotonic()))
    finally:
        if last is not None:
            park(last, pending)


def run(output):
    try:
        follow(output)
    except Exception as exc:
        output.sent = f'运控已退出 · {exc}'
        print(output.sent, file=sys.stderr, flush=True)
    finally:
        output.motion_exited = True
