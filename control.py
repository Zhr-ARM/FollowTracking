"""视觉伺服。只计算指令，不访问相机、网络或机器人。"""
from dataclasses import dataclass
from math import copysign, isfinite
import src.timing as tm

STOP = (0.0, 0.0)
PERIOD = tm.CONTROL_PERIOD
YAW_SIGN = -1
TURN_ON, TURN_OFF = 0.10, 0.04
GO_ON, GO_OFF, TOO_CLOSE = 0.52, 0.60, 0.78
MAX_V, MAX_W = 0.12, 0.30
ACC_V, ACC_W = 0.30, 0.80

@dataclass(frozen=True)
class Gains:
    kp: float = 0.75
    kd: float = 0.10
    kh: float = 1.2
    ki: float = 0.0

def ramp(old, target, limit):
    return round(old + max(-limit, min(limit, target-old)), 5)

class Controller:
    def __init__(self, gains=Gains()):
        self.gains = gains
        self.reset()

    def reset(self):
        self.last = STOP
        self.integral = 0.
        self.frame = self.time = None
        return STOP

    def step(self, error, height, rate, now, frame):
        """预测可更新同一运动轴；启动、换轴仍需新真实帧。"""
        if (not all(map(isfinite, (error, height, rate, now))) or
                abs(error) > 1 or not .12 <= height < TOO_CLOSE):
            return self.reset()
        if self.time is not None and now < self.time:
            return self.reset()
        v, w = self.last
        turn = abs(error) > TURN_OFF if w else abs(error) >= TURN_ON
        go = height < GO_OFF if v else height <= GO_ON
        braking = (w != 0 and (not turn or error*w*YAW_SIGN <= 0)) or (v != 0 and (turn or not go))
        repeated = frame == self.frame and self.frame is not None
        dt = PERIOD if self.time is None else min(tm.CONTROL_MAX_DT, now-self.time)
        if self.last == STOP:
            dt = min(dt, PERIOD)
        self.time, self.frame = now, frame
        g = self.gains
        if braking or not (turn or go) or (repeated and self.last == STOP):
            self.integral = 0.
            self.last = STOP
        elif turn:
            p = g.kp * error
            d = max(-abs(p)*.65, min(abs(p)*.65, g.kd*rate))
            if g.ki and not repeated and abs(p+d+self.integral) < MAX_W:
                self.integral = max(-.04, min(.04, self.integral+g.ki*error*dt))
            target = YAW_SIGN * copysign(min(MAX_W, abs(p+d+self.integral)), error)
            self.last = (0., ramp(w, target, ACC_W*dt))
        else:
            self.integral = 0.
            target = min(MAX_V, max(.025, g.kh*(GO_OFF-height)))
            self.last = (ramp(v, target, ACC_V*dt), 0.)
        return self.last
