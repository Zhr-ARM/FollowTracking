"""Read-only status validation before and during actuation."""
from math import isfinite
from ..controller.gaits import velocity_free


def upright(s):
    return -1.01 <= s['projected_gravity'][2] < -.91


def voltage_issue(s):
    """Voltage is the only telemetry warning that vetoes follow."""
    voltage, limit = s.get('battery_min_v'), s.get('battery_low_warn_v')
    if not all(type(v) in (int, float) and isfinite(v) and v > 0 for v in (voltage, limit)):
        return '无法确认电池电压或低压阈值'
    if voltage <= limit:
        return f'电压过低 {voltage} V（阈值 {limit} V）'
    return ''


def robot_warnings(s):
    """Advisory telemetry, independent of the board's fault and readiness flags."""
    notes = []
    errors = s.get('servo_errors')
    if isinstance(errors, list):
        for entry in errors:
            if isinstance(entry, dict) and entry.get('recent'):
                recent = entry['recent']
                text = '、'.join(map(str, recent)) if isinstance(recent, list) else str(recent)
                notes.append(f"舵机 {entry.get('id', '?')} {text}")
    temp, limit = s.get('servo_max_temp_c'), s.get('servo_temp_warn_c')
    if all(type(v) in (int, float) and isfinite(v) for v in (temp, limit)) and temp >= limit:
        notes.append(f'舵机温度 {temp} °C')
    drift = s.get('gyro_drift_warning')
    if drift is True or (isinstance(drift, dict) and drift.get('drifting')):
        notes.append('IMU 陀螺仪漂移')
    if s.get('feedback_degraded'):
        notes.append('关节反馈降级')
    return notes


def robot_issues(s, *, starting=False, require_upright=True):
    """One pass over a status snapshot. Keep an active writer's checks distinct from startup."""
    issues = []
    if (s.get('healthy') is not True or s.get('health_blockers') != [] or s.get('fault') != ''
            or s.get('runaway_needs_neutral') is not False):
        issues.append(f"板端异常 {s.get('fault') or s.get('health_blockers') or '健康状态不明'}")
    # The runtime explicitly tolerates brief MCU-approved gaps while enabled.
    # Admission from disarmed still requires complete feedback.
    if s.get('feedback_degraded') is not False and not (
            s.get('feedback_degraded') is True and s.get('enabled') is True
            and s.get('mode') in ('neutral', 'walk') and s.get('walk_ready') is True
            and s.get('walk_blockers') == []):
        issues.append('板端关节反馈未就绪')
    if s.get('imu_sample_fresh') is not True:
        issues.append('IMU 数据超时')
    if s.get('run', {}).get('enabled'):
        issues.append('跑步模式已开启')
    if require_upright and not upright(s):
        issues.append('机身未直立')
    low = voltage_issue(s)
    if low:
        issues.append(low)
    if not starting:
        return issues
    if not velocity_free(s):
        issues.append('外部速度输入占用控制权，站立待机时可接管' if s.get('input_fresh') is True
                      else '未收到速度控制状态')
    if s.get('active_velocity_policy', 'unknown') is not None:
        issues.append('当前步态仍在运行' if s.get('active_velocity_policy') else '未收到步态状态')
    for key, label in (('joint_test', '关节测试'), ('posture_control', '姿态控制'),
                       ('reach_control', '伸手控制'), ('upper_body_control', '上身控制'),
                       ('service_pending', '舵机服务'), ('held_joints', '关节保持')):
        if s.get(key):
            issues.append(label + '占用中')
    return issues


def check_robot(s, *, starting=False, require_upright=True):
    issues = robot_issues(s, starting=starting, require_upright=require_upright)
    if issues:
        raise RuntimeError(' · '.join(issues))


def _check_start(s, *, require_upright=True):
    check_robot(s, starting=True, require_upright=require_upright)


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
