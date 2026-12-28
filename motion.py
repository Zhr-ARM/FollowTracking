"""本地与实机共用 plan()。--neutral 仅使能默认姿态，--live 另启跟随线程。"""
from http.client import HTTPConnection
import json
import math
import src.timing as tm
import sys
from time import monotonic, sleep

from control import (Controller, PERIOD, STOP, YAW_SIGN, TURN_ON, TURN_OFF,
                     GO_ON, GO_OFF, TOO_CLOSE)


def api(endpoint, body=None):
    conn = HTTPConnection('127.0.0.1', 1024, timeout=tm.HTTP_TIMEOUT)
    try:
        data = None if body is None else json.dumps(body, allow_nan=False)
        conn.request('GET' if data is None else 'POST', '/api/' + endpoint, data,
                     {'Content-Type': 'application/json'})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f'{endpoint}: HTTP {response.status}')
        return json.load(response)
    finally:
        conn.close()


def command(speed):
    return dict(vx=speed[0], vy=0.0, vtheta=speed[1])


def hardware_issues(s):
    issues = []
    if not s['healthy']:
        issues.append('板端健康检查失败')
    if s['fault']:
        issues.append(f"故障 {s['fault']}")
    for key, label in (('hardware_ready', '硬件预检未完成'), ('imu_ready', 'IMU 未就绪')):
        if not s[key]:
            issues.append(label)
    if s['feedback_degraded']:
        issues.append('舵机反馈降级')
    if s['runaway_needs_neutral']:
        issues.append('失控保护已触发，请核对机器人状态')
    voltage, low = s['battery_min_v'], s['battery_low_warn_v']
    temp, high = s['servo_max_temp_c'], s['servo_temp_warn_c']
    if voltage is None or low is None or not voltage > low:
        issues.append(f'最低电压 {voltage} V，需高于 {low} V')
    if temp is None or high is None or not temp < high:
        issues.append(f'最高舵机温度 {temp} °C，需低于 {high} °C')
    return issues


def hardware_ok(s):
    return not hardware_issues(s)


def upright_and_enabled(s):
    return hardware_ok(s) and s['enabled'] and s['projected_gravity'][2] < -0.91


def _check_start(s):
    if s['input_fresh'] or s['active_velocity_policy'] is not None or any(
            s.get(k) for k in ('joint_test', 'posture_control', 'reach_control',
                               'upper_body_control', 'service_pending', 'held_joints')):
        raise RuntimeError('存在其他输入或控制任务，请先停止')
    issues = hardware_issues(s)
    if not s['imu_sample_fresh']:
        issues.append('IMU 数据超时')
    # 板端 wire.py 中 seen/count 是本次上电累计，recent 只包括最近一秒。
    errors = s['servo_errors']
    if not isinstance(errors, list):
        issues.append('舵机状态格式异常')
    else:
        for entry in errors:
            if not isinstance(entry, dict) or not isinstance(entry.get('recent'), list):
                issues.append(f'无法确认舵机告警时效 {entry}')
            elif entry['recent']:
                issues.append(f"舵机 ID {entry.get('id', '?')} 最近一秒告警 " +
                              ', '.join(map(str, entry['recent'])))
    if issues:
        issues.extend(map(str, s.get('health_blockers') or []))
        raise RuntimeError('硬件未就绪 · ' + '，'.join(issues))
    if not -1.01 <= s['projected_gravity'][2] < -0.91:
        raise RuntimeError('机身未直立，请先支撑扶正后重新启动。neutral 不会从躺姿起身')


def ensure_neutral(*, live):
    """只在启动时请求一次。中途卸力、切换模式或通信异常均不得重新使能。"""
    print('[motion] 请支撑机身并保持直立，等待 neutral 确认', file=sys.stderr, flush=True)
    s = api('status')
    if s['mode'] not in ('disarmed', 'neutral'):
        raise RuntimeError(f"当前模式 {s['mode']}，不接管")
    _check_start(s)
    if s['servo_errors']:
        history = '，'.join(f"ID {e.get('id', '?')} {e.get('seen')} ×{e.get('count', '?')}"
                            for e in s['servo_errors'])
        print(f'[motion] 舵机历史告警（最近一秒未报） · {history}', file=sys.stderr, flush=True)
    if s['mode'] == 'disarmed':
        if s['enabled']:
            raise RuntimeError('卸力状态与 MCU 使能反馈不一致')
        print('[motion] 请求 neutral，等待舵机使能及姿态渐变', file=sys.stderr, flush=True)
        api('mode', {'mode': 'neutral'})

    deadline = monotonic() + tm.NEUTRAL_TIMEOUT
    stable_since = None
    while monotonic() < deadline:
        s = api('status')
        if s['mode'] != 'neutral':
            raise RuntimeError(f"当前模式 {s['mode']}，停止启动，不重新使能")
        _check_start(s)
        if (s['enabled'] and s['neutral_remaining_s'] == 0
                and 'neutral_ramping' not in s['walk_blockers']
                and (not live or s['walk_ready'])):
            now = monotonic()
            if stable_since is None:
                stable_since = now
            elif now - stable_since >= tm.NEUTRAL_STABLE_TIME:
                print('[motion] neutral 已确认，舵机已使能，机身直立', file=sys.stderr, flush=True)
                return
        else:
            stable_since = None
        sleep(PERIOD)
    raise RuntimeError(f"等待 neutral 超时，enabled={s['enabled']}，阻塞项 {s['walk_blockers']}")


def owns(s, *speeds):
    return (s['mode'] == 'walk' and s['active_velocity_policy'] is None
            and (not s['input_fresh'] or any(s['requested_velocity'] == command(v) for v in speeds)))


class Clearance:
    """只允许最近 200 ms 的不同 ToF 采样补齐缺失格。"""
    def __init__(self):
        self.seen = {}
        self.seq, self.stamp = None, -math.inf

    def clear(self, tof, start, now, turning):
        age = tof.get('age_ms')
        if (not tof.get('valid') or tof.get('error') or not isinstance(age, (int, float))
                or not -1000*tm.TOF_CLOCK_TOLERANCE <= age < 1000*tm.TOF_MAX_AGE or now-start+max(0, age)/1000 >= tm.TOF_MAX_AGE):
            self.seen.clear()
            self.stamp = -math.inf
            return False
        grid, seq = tof['distances_m'], tof.get('sequence')
        if seq is None or seq != self.seq:
            self.seq, self.stamp = seq, start-max(0, age)/1000
            for row in (6, 7):
                for col in range(2, 6):
                    distance = grid[row][col]
                    if distance is None:
                        continue
                    if not .35 < distance < 4:
                        self.seen.clear()
                        self.stamp = -math.inf
                        return False
                    self.seen[row, col] = self.stamp
        recent = [c for (_, c), t in self.seen.items() if 0 <= now-t < tm.TOF_MAX_AGE]
        if len(recent) >= 6 and len(set(recent)) == 4:
            return True
        return turning and now-self.stamp < tm.TOF_MAX_AGE and all(
            grid[r][c] is not None and limit < grid[r][c] < 4
            for r, limit in ((5, .35), (6, .50)) for c in range(2, 6))


def plan(d, now, controller=None):
    c = controller or Controller()
    if not d['valid']:
        reason = {'waiting': '等待目标', 'expired': '等待相机新帧'}
        return c.reset(), reason.get(d['state'], '目标丢失，继续搜索')
    w, h = d['size']
    height = max(d['pred_height_ratio'], (d['raw_box'][3] - d['raw_box'][1]) / h)
    if height >= TOO_CLOSE:
        return c.reset(), '目标过近'
    error = d['pred_ex_left']
    rate = -2 * d.get('vx_px_s', 0.) / w
    speed = c.step(error, height, rate, now)
    vx, yaw = speed
    reason = '根据水平偏差转向' if yaw else '已对准 · 按框高前进' if vx else '保持距离'
    return speed, reason


def proposal(d, now, controller=None):
    speed, reason = plan(d, now, controller)
    vx, yaw = speed
    action = ('左转' if yaw*YAW_SIGN > 0 else '右转') if yaw else ('前进' if vx else '停止')
    return dict(action=action, reason=reason, body=command(speed),
                center=TURN_OFF if yaw else TURN_ON, go=GO_OFF if vx else GO_ON)


def park(last, pending):
    # 退出时先确认控制权。状态查询失败时仍尝试发零速。
    try:
        if not owns(api('status'), last, pending):
            return
    except Exception:
        api('command', command(STOP))
        raise
    api('command', command(STOP))
    sleep(tm.PARK_WAIT)
    s = api('status')
    if owns(s, STOP) and not s['input_fresh'] and upright_and_enabled(s) and s['walk_ready']:
        api('mode', {'mode': 'neutral'})
        print('[motion] neutral', file=sys.stderr, flush=True)


def follow(output):
    clearance = Clearance()
    pending = STOP
    last = None  # last 为 None 时没有控制权
    controller = Controller()
    try:
        while not output.closed.is_set():
            start = monotonic()
            s = api('status')
            if last is None and (s['mode'] != 'neutral' or s['input_fresh']
                                 or s['active_velocity_policy'] is not None):
                raise RuntimeError('neutral 已退出或控制权已切换，不再启动跟随')
            if last is not None and not owns(s, last):
                last = None
                raise RuntimeError('控制权已切换')
            if not upright_and_enabled(s):
                raise RuntimeError('机器人状态异常')
            d = output.current(control=True)
            now = monotonic()
            if output.closed.is_set():
                break
            speed, reason = plan(d, now, controller)
            if not s['walk_ready'] or (last is not None and s['policy_state'] != 'running'):
                speed, reason = controller.reset(), '等待步态就绪'
            elif speed != STOP and not clearance.clear(s['tof_8x8'], start, now, bool(speed[1])):
                speed, reason = controller.reset(), 'ToF 未放行，检查距离、遮挡或数据时效'
            if last is None:
                output.sent = 'neutral · ' + reason
                if speed != STOP:
                    api('mode', {'mode': 'walk'})
                    output.sent = 'POST /api/mode  ' + json.dumps({'mode':'walk'})
                    last = controller.reset()
                    print('[motion] walk', file=sys.stderr, flush=True)
            else:
                if output.closed.is_set():
                    break
                pending = speed  # POST 超时时，底层有可能已经执行
                api('command', command(speed))
                output.sent = ('walk · 已发零速 · ' + reason if speed == STOP else
                               'walk · 已发送 ' + json.dumps(command(speed)))
                if speed != last:
                    print(f'[motion] vx={speed[0]:+.2f} vtheta={speed[1]:+.2f}', file=sys.stderr, flush=True)
                last = speed
            output.closed.wait(max(0., PERIOD-(monotonic()-start)))
    finally:
        if last is not None:
            park(last, pending)


def run(output):
    output.sent = '读取 /api/status · 尚未接管'
    try:
        follow(output)
        output.sent = '运控已退出，请核对机器人状态'
    except Exception as exc:
        output.sent = f'运控已退出 · {exc}'
        print(f'[motion] {exc}', file=sys.stderr, flush=True)
    finally:
        output.motion_exited = True
        print('[motion] 运控已退出，请确认机器人状态。重新启动才会再次接管。', file=sys.stderr, flush=True)
