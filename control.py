"""跟随控制器。旧的无状态 PD 仅用于离线基线对照。"""
from dataclasses import dataclass
from math import copysign, isfinite

from src.gaits import DEFAULT_SPEED, Gait, Velocity
from src.timing import CONTROL_PERIOD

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
MAX_LINEAR, ACCEL = Gait().far_forward(1.), DEFAULT_SPEED.start_accel
MAX_YAW, YAW_ACCEL = .27, .90
ALIGN_ENTER, ALIGN_EXIT = .36, .26
RESUME_HEIGHT = .58
NEAR_HEIGHT, FAST_HEIGHT, FAR_HEIGHT = .567, .428, .35  # KF box height / image height
YAW_START, YAW_STOP = .10, .06
TREND_LOOKAHEAD = .35  # seconds
TREND_MAX_VX = .04    # m/s


@dataclass(frozen=True)
class Decision:
    state: str
    reason: str
    desired: Velocity = Velocity()
    limited: Velocity = Velocity()
    trend_vx: float = 0.


def approach(old, new, bound):
    return old + min(bound, max(-bound, new-old))


def forward_speed(height, alignment, gait):
    """Keep the close approach curve, then interpolate speeds at fixed heading."""
    demand = (TARGET_HEIGHT - max(height, NEAR_HEIGHT)) / .10
    near = min(gait.follow_speed.forward(demand * alignment), gait.limits[0][1])
    if height >= NEAR_HEIGHT:
        return near
    fast = gait.fast_forward(alignment)
    if height >= FAST_HEIGHT:
        fraction = (NEAR_HEIGHT - height) / (NEAR_HEIGHT - FAST_HEIGHT)
        return near + fraction * (fast - near)
    fraction = min(1., (FAST_HEIGHT - height) / (FAST_HEIGHT - FAR_HEIGHT))
    return fast + fraction * (gait.far_forward(alignment) - fast)


class FollowController:
    """One instance per session. All times are monotonic seconds."""
    def __init__(self, yaw_sign=YAW_SIGN):
        self.yaw_sign = yaw_sign
        self.reset()

    def reset(self):
        self.seen = False
        self.start_turn = None
        self.align = self.turn = self.hold = False
        self.brake()

    def brake(self):
        self.previous = Velocity()
        self.starting = True
        self.last = None

    def lost(self):
        seen = self.seen
        self.reset()
        self.seen = seen

    def step(self, target, now, gait):
        if not target.valid:
            self.lost()
            return Decision('LOST' if self.seen else 'WAIT_TARGET', target.reason)
        height, e = target.height, abs(target.error)
        # A standby box can be reused for many KF ticks. Only confirm an
        # initial turn with a newer image on the same side of the center.
        if not self.seen or self.start_turn is not None:
            if e < YAW_START:
                self.start_turn = None
            elif self.start_turn is None or self.start_turn[1] * target.error < 0:
                self.start_turn = (target.frame, target.error)
            elif target.frame > self.start_turn[0]:
                self.start_turn = None
        self.seen = True
        self.hold = height >= (RESUME_HEIGHT if self.hold else TARGET_HEIGHT)
        if self.start_turn is not None and height < TOO_CLOSE and (self.hold or e >= ALIGN_ENTER):
            self.brake()
            return Decision('WAIT_TARGET', '等待下一帧确认起步转向')
        self.turn = self.start_turn is None and e >= (YAW_STOP if self.turn else YAW_START)
        self.align = e >= (ALIGN_EXIT if self.align else ALIGN_ENTER)
        if height >= TOO_CLOSE or (self.hold and not self.turn):
            self.brake()
            why = '目标过近，禁止移动' if height >= TOO_CLOSE else '已到跟随距离，保持位置'
            return Decision('HOLDING', why)

        # Blend forward and turn. Large errors suppress forward travel.
        alignment = max(0., min(1., (ALIGN_ENTER-e)/(ALIGN_ENTER-YAW_STOP)))
        speed = gait.follow_speed
        forward = 0. if self.hold or self.align else forward_speed(height, alignment, gait)
        # A shrinking KF height predicts a receding target. Look ahead only
        # for forward speed, never for the hold/resume or steering decisions.
        trend_vx = 0.
        if forward and target.height_rate < 0:
            ahead = height + target.height_rate * TREND_LOOKAHEAD
            gain = forward_speed(ahead, alignment, gait) - forward
            trend_vx = min(TREND_MAX_VX * alignment, max(0., gain))
            forward += trend_vx
        yaw = 0.
        if self.turn:
            # D may slow down a turn, never reverse it while the error has the same sign.
            closing = copysign(1., target.error)*target.rate
            size = min(MAX_YAW, max(0., 1.08*(e-YAW_STOP) + .075*closing))
            # Small pure turns can fall below the selected gait's turning threshold.
            # Ramp through the dead zone only when a correction is still required.
            if not forward and size > 0 and gait.pure_turn_deadzone:
                size = max(gait.pure_turn_deadzone+.015, size)
            yaw = self.yaw_sign * copysign(size, target.error)
        desired = Velocity(forward, 0., yaw)
        dt = CONTROL_PERIOD if self.last is None else min(2*CONTROL_PERIOD, max(0., now-self.last))
        self.last = now
        # A hold, loss, unsafe board or stop preempts ramping immediately.
        accel = speed.start_accel if self.starting and forward > self.previous.vx else speed.accel
        vx = 0. if not forward else approach(self.previous.vx, forward, accel*dt)
        self.starting = not forward or (self.starting and vx < forward)
        # A sign reversal passes through an explicit zero before ramping in the other direction.
        yaw_target = 0. if self.previous.vtheta * yaw < 0. else yaw
        angular = approach(self.previous.vtheta, yaw_target, YAW_ACCEL*dt)
        self.previous = Velocity(vx, 0., angular)
        state, reason = ('FOLLOWING', '前进并修正方向' if yaw else '接近目标') if forward else ('ALIGNING', '原地对准目标')
        return Decision(state, reason, desired, self.previous, trend_vx)
