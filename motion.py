"""本地与实机共用 plan()。--neutral 仅使能默认姿态，--live 另启跟随线程。"""
from http.client import HTTPConnection
import json
import math
import src.timing as tm
import sys
from time import monotonic, sleep

from control import (Controller, PERIOD, STOP, YAW_SIGN, TURN_ON, TURN_OFF,
                     GO_ON, GO_OFF, TOO_CLOSE)

MAX_AGE = tm.OBS_MAX_AGE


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


def ready(s):
    return (hardware_ok(s) and s['walk_ready'] and s['enabled']
            and s['projected_gravity'][2] < -0.91)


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
                and (not live or ready(s))):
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


def validate(d, now, preview):
    """先检查估计是否可用。缺少检测时间只允许本地几何预览。"""
    if not d['valid']:
        return None, {'waiting':'等待挥手锁定目标', 'warmup':'等待卡尔曼预热',
                      'expired':'观测已超时', 'out_of_bounds':'预测框越界',
                      'lost':'目标丢失', 'uncertain':'等待身份确认'}.get(d['state'], '无有效目标')
    if not 0 <= now-d['read_mono_s'] < MAX_AGE:
        return None, '观测已过期'
    if d.get('raw_box') is None:
        return None, '缺少原始框'
    if preview and 'verify_age_ms' not in d:
        return True, ' · 仅几何预览，缺少 verify_age_ms'
    if d.get('verify_age_ms') is None:
        return None, '等待检测确认 · verify_age_ms'
    age = d['verify_age_ms'] + max(0, (now-d['read_mono_s'])*1000-d['processing_ms'])
    if not 0 <= d['processing_ms'] or not 0 <= d['verify_age_ms'] <= age < tm.IDENTITY_MAX_AGE*1000:
        return None, '检测确认已过期或时间戳异常'
    if age >= tm.IDENTITY_SOFT_AGE*1000 and not .75 <= (d.get('track_score') or 0) <= 1:
        return None, '等待高置信度追踪'
    return True, ''


def plan(d, now, controller=None, preview=False):
    c = controller or Controller()
    ok, note = validate(d, now, preview)
    if not ok:
        c.reset()
        return None, note
    w, h = d['size']
    height = d['pred_height_ratio']
    for x1, y1, x2, y2 in (d['raw_box'], d['box'], d['pred_box']):
        if not (1 < x1 < x2 < w-1 and 0 <= y1 < y2 < h-1 and (y2-y1)/h >= .12):
            c.reset()
            return None, '框太小或触及侧边、底边'
        height = max(height, (y2-y1)/h)
    error = d['pred_ex_left']
    raw = 1 - (d['raw_box'][0]+d['raw_box'][2])/w
    if height >= TOO_CLOSE:
        return c.reset(), '目标过近'
    # 保留旧版原始框一致性保护，避免放宽起转阈值后误向前走。
    if abs(error) > (TURN_OFF if c.last[1] else .06) and (raw*error <= 0 or abs(raw) < .03):
        c.reset()
        return None, '原始框和预测方向不一致'
    if abs(error) < TURN_ON and not c.last[1] and abs(raw) > .12:
        c.reset()
        return None, '等待原始框回到中心'
    rate = -2*d.get('vx_px_s', 0.)/w  # e = 1 - 2*cx/w
    speed = c.step(error, height, rate, now, d.get('frame'))
    vx, yaw = speed
    reason = ('根据水平误差与变化率转向' if yaw else '已对准 · 按框高前进' if vx else
              '保持距离' if height > GO_ON and abs(error) < TURN_ON else '停稳后等待新帧')
    return speed, reason + note


def proposal(d, now, live=False, controller=None):
    speed, reason = plan(d, now, controller, preview=not live)
    vx, yaw = speed or STOP
    action = ('左转' if yaw*YAW_SIGN > 0 else '右转') if yaw else ('前进' if vx else '停止')
    return dict(action=action, reason=reason, body=command(speed or STOP),
                center=TURN_OFF if yaw else TURN_ON, go=GO_OFF if vx else GO_ON)


def stable(prev, d):
    if not prev or not (prev['frame'] < d['frame'] and
                        0 < d['read_mono_s']-prev['read_mono_s'] <= tm.KF_MAX_GAP):
        return False
    a, b = prev['raw_box'], d['raw_box']
    overlap = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    return 3*overlap >= sum((x2-x1)*(y2-y1) for x1, y1, x2, y2 in (a, b))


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
    if owns(s, STOP) and not s['input_fresh'] and ready(s):
        api('mode', {'mode': 'neutral'})
        print('[motion] neutral', file=sys.stderr, flush=True)


def follow(output):
    clearance = Clearance()
    pending = STOP
    last = prev = None  # last 为 None 时没有控制权
    controller = Controller()
    reference = 0.
    try:
        while not output.closed.is_set():
            start = monotonic()
            s = api('status')
            if last is None and (s['mode'] != 'neutral' or not s['enabled']
                                 or s['input_fresh'] or s['active_velocity_policy'] is not None):
                raise RuntimeError('neutral 已退出或控制权已切换，不再启动跟随')
            if last is not None and not owns(s, last):
                last = None
                raise RuntimeError('控制权已切换')
            if last is not None and not ready(s):
                raise RuntimeError('机器人状态异常')
            d = output.current(control=True)
            now = monotonic()
            if d['valid'] and 'verify_age_ms' not in d:
                raise RuntimeError('main_predict 缺少 verify_age_ms，运控已禁用')
            if output.closed.is_set():
                break
            speed, reason = plan(d, now, controller)
            if speed is not None and not clearance.clear(
                    s['tof_8x8'], start, now, bool(speed[1])):
                speed, reason = None, 'ToF 未放行，检查距离、遮挡或数据时效'
            if speed is None:
                # 超时立即停。仅在两帧之间短暂过期时保留上一帧用于比较，
                # stable 仍要求两张有效真实帧间隔不超过 MAX_AGE。
                if d['state'] != 'expired':
                    prev = None
                speed = controller.reset()
            elif not prev or d['frame'] != prev['frame']:
                if not stable(prev, d):
                    speed = controller.reset()
                    reason = '等待连续两帧确认'
                prev = d
            elif (last is None or last == STOP) and speed != STOP:
                speed, reason = controller.reset(), '等待下一帧'
            if last is None and speed == STOP:
                output.sent = 'neutral · ' + reason
            if last is None:
                if speed != STOP:
                    if not (s['mode'] == 'neutral' and not s['input_fresh']
                            and s['active_velocity_policy'] is None and ready(s)):
                        raise RuntimeError('需空闲、就绪的 neutral 模式')
                    api('mode', {'mode': 'walk'})
                    output.sent = 'POST /api/mode  ' + json.dumps({'mode':'walk'})
                    last, prev = controller.reset(), None
                    print('[motion] walk', file=sys.stderr, flush=True)
            else:
                if s['policy_state'] != 'running':
                    speed, prev = controller.reset(), None
                    reason = '等待步态就绪'
                # 慢转或目标同步移动不再触发永久退出。反向偏离仍用真实观测检查。
                if speed[1]:
                    x1, _, x2, _ = d['raw_box']
                    error = abs(1 - (x1 + x2) / d['size'][0])
                    if not last[1]:
                        reference = error
                    elif error >= reference + .08:
                        speed = controller.reset()
                        reason = '转向误差增大，暂停并核对 YAW_SIGN'
                        prev = None
                    else:
                        reference = min(reference, error)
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
