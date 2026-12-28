"""KF 水平偏差和速度直接生成 Mozi 归一化指令，无历史状态。"""
from math import isfinite

KP, KD, KH = .75, .10, 1.2
CENTER, TARGET_HEIGHT, TOO_CLOSE = .10, .60, .78
MAX_V, MAX_W, YAW_SIGN = .12, .30, -1
STOP = (0., 0.)


def pd(error, rate, height, kp=KP, kd=KD, kh=KH):
    if not (-1 <= error <= 1 and isfinite(rate) and 0 < height < TOO_CLOSE):
        return STOP
    if abs(error) >= CENTER:
        yaw = YAW_SIGN * (kp * error + kd * rate)
        return 0., max(-MAX_W, min(MAX_W, yaw))
    return max(0., min(MAX_V, kh * (TARGET_HEIGHT - height))), 0.


def command(d):
    vx, yaw = STOP
    if d['valid']:
        w, h = d['size']
        height = max(d['pred_height_ratio'], (d['raw_box'][3] - d['raw_box'][1]) / h)
        vx, yaw = pd(d['pred_ex_left'], -2 * d.get('vx_px_s', 0.) / w, height)
    return dict(vx=round(vx, 5), vy=0., vtheta=round(yaw, 5))


def proposal(d):
    body = command(d)
    if body['vtheta']:
        action = '左转' if body['vtheta'] * YAW_SIGN > 0 else '右转'
        reason = '按水平偏差和速度转向'
    elif body['vx']:
        action, reason = '前进', '按框高接近目标'
    else:
        action, reason = '停止', '保持距离' if d['valid'] else '等待有效目标'
    return dict(action=action, reason=reason, body=body, center=CENTER, go=TARGET_HEIGHT)
