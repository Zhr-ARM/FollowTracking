"""跟随控制器。旧的无状态 PD 仅用于离线基线对照。"""
from dataclasses import dataclass
from math import copysign, isfinite

from src.gaits import DEFAULT_SPEED, Velocity
from src.timing import CONTROL_PERIOD, OBS_MAX_AGE

KP, KD, KH = .75, .10, 1.2
CENTER, TARGET_HEIGHT, TOO_CLOSE = .10, .60, .78
# The upright image uses positive error on the left. Mozi turns left for +vtheta.
MAX_V, MAX_W, YAW_SIGN = .12, .30, 1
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
        action = '左转' if body['vtheta'] > 0 else '右转'
        reason = '按水平偏差和速度转向'
    elif body['vx']:
        action, reason = '前进', '按框高接近目标'
    else:
        action, reason = '停止', '保持距离' if d['valid'] else '等待有效目标'
    return dict(action=action, reason=reason, body=body, center=CENTER, go=TARGET_HEIGHT)


# The stateless PD above remains available for the original /sim comparison
# and preview_box. Live, video and dashboard use the controller below.
# Defaults used by the reference controller. Live forward speed is gait-specific.
MAX_LINEAR, ACCEL = DEFAULT_SPEED.maximum, DEFAULT_SPEED.accel
MAX_YAW, YAW_ACCEL = .225, .90
ALIGN_ENTER, ALIGN_EXIT = .36, .26
RESUME_HEIGHT = .56
YAW_START, YAW_STOP = .10, .06


@dataclass(frozen=True)
class Decision:
    state: str
    reason: str
    desired: Velocity = Velocity()
    limited: Velocity = Velocity()


def approach(old, new, bound):
    return old + min(bound, max(-bound, new-old))


class FollowController:
    """One instance per session. All times are monotonic seconds."""
    def __init__(self, yaw_sign=YAW_SIGN):
        self.yaw_sign = yaw_sign
        self.reset()

    def reset(self):
        self.seen = False
        self.first_frame = None
        self.high_frame = -1
        self.expired_frame = None
        self.confirmed = self.align = self.turn = self.hold = False
        self.brake()

    def brake(self):
        self.previous = Velocity()
        self.last = None

    def lost(self, frame=-1):
        # Forget velocities and lock state, retain only the frame watermark.
        seen, high = self.seen, max(self.high_frame, frame)
        self.reset()
        self.seen, self.high_frame = seen, high

    def step(self, target, now, gait):
        if not target.valid:
            # A late camera frame is not a tracker loss. Brake now. Only the
            # immediately succeeding fresh frame may keep an existing lock.
            if target.state == 'expired' and self.confirmed and target.frame == self.high_frame:
                self.expired_frame = target.frame
                self.brake()
                return Decision('LOST', target.reason)
            self.lost(target.frame)
            return Decision('LOST' if self.seen else 'WAIT_TARGET', target.reason)
        if self.expired_frame is not None:
            if target.frame == self.expired_frame:
                return Decision('LOST', '等待新的观测帧')
            if (target.frame != self.expired_frame+1 or target.gap_ms is None
                    or not 0 < target.gap_ms <= OBS_MAX_AGE*1000):
                self.lost()
            self.expired_frame = None
        if target.frame < self.high_frame:
            self.lost()
            return Decision('LOST' if self.seen else 'WAIT_TARGET', '等待顺序正确的新观测')
        if not self.confirmed:
            if target.frame == self.high_frame:
                return Decision('LOST' if self.seen else 'WAIT_TARGET', '等待新的观测帧')
            if self.first_frame is None:
                self.first_frame = self.high_frame = target.frame
                return Decision('LOST' if self.seen else 'WAIT_TARGET', '等待第二帧有效观测')
            self.confirmed = self.seen = True
        self.high_frame = target.frame

        height, e = target.height, abs(target.error)
        self.hold = height >= (RESUME_HEIGHT if self.hold else TARGET_HEIGHT)
        self.turn = e >= (YAW_STOP if self.turn else YAW_START)
        self.align = e >= (ALIGN_EXIT if self.align else ALIGN_ENTER)
        if height >= TOO_CLOSE or (self.hold and not self.turn):
            self.brake()
            why = '目标过近，禁止移动' if height >= TOO_CLOSE else '已到跟随距离，保持位置'
            return Decision('HOLDING', why)

        # Blend forward and turn. Large errors suppress forward travel.
        alignment = max(0., min(1., (ALIGN_ENTER-e)/(ALIGN_ENTER-YAW_STOP)))
        speed = gait.follow_speed
        demand = min(1., (TARGET_HEIGHT-height) / .10) * alignment
        forward = 0. if self.hold or self.align else min(speed.forward(demand), gait.limits[0][1])
        yaw = 0.
        if self.turn:
            # D may slow down a turn, never reverse it while the error has the same sign.
            closing = copysign(1., target.error)*target.rate
            size = min(MAX_YAW, max(0., .90*(e-YAW_STOP) + .075*closing))
            # Small pure turns can fall below the selected gait's turning threshold.
            # Ramp through the dead zone only when a correction is still required.
            if not forward and size > 0 and gait.pure_turn_deadzone:
                size = max(gait.pure_turn_deadzone+.005, size)
            yaw = self.yaw_sign * copysign(size, target.error)
        desired = Velocity(forward, 0., yaw)
        dt = CONTROL_PERIOD if self.last is None else min(2*CONTROL_PERIOD, max(0., now-self.last))
        self.last = now
        # A hold, loss, unsafe board or stop preempts ramping immediately.
        vx = 0. if not forward else approach(self.previous.vx, forward, speed.accel*dt)
        # A sign reversal passes through an explicit zero before ramping in the other direction.
        yaw_target = 0. if self.previous.vtheta * yaw < 0. else yaw
        angular = approach(self.previous.vtheta, yaw_target, YAW_ACCEL*dt)
        self.previous = Velocity(vx, 0., angular)
        state, reason = ('FOLLOWING', '前进并修正方向' if yaw else '接近目标') if forward else ('ALIGNING', '原地对准目标')
        return Decision(state, reason, desired, self.previous)
