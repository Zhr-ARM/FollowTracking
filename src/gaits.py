"""Mozi velocity policy registry and SI ⇄ normalized command mapping."""
from dataclasses import dataclass
import math

AXES = ('vx', 'vy', 'vtheta')
DEFAULT = 'default'
DEFAULT_LIMITS = ((-.5, .5), (-.3, .3), (-.75, .75))
COMPATIBLE = {'walk', 'decoupled_loco', 'posture_loco', 'posture_loco_deep',
              'teleop_loco_gripper', 'teleop_pose_gripper'}


@dataclass(frozen=True)
class Velocity:
    vx: float = 0.
    vy: float = 0.
    vtheta: float = 0.

    def body(self):
        return dict(zip(AXES, (self.vx, self.vy, self.vtheta)))


@dataclass(frozen=True)
class Gait:
    name: str = DEFAULT
    limits: tuple = DEFAULT_LIMITS
    unavailable: str = ''

    @property
    def policy(self):
        return None if self.name == DEFAULT else self.name

    @property
    def pure_turn_deadzone(self):
        return .20 if self.name in (DEFAULT, 'walk') else None

    def mode(self):
        return {'mode': 'walk', **({'policy': self.policy} if self.policy else {})}

    def describe(self):
        return dict(name=self.name, limits=dict(zip(AXES, self.limits)), unavailable=self.unavailable,
                    pure_turn_deadzone=self.pure_turn_deadzone)

    def normalize(self, velocity):
        if self.unavailable:
            raise ValueError(self.unavailable)
        body = {}
        for (axis, value), (lo, hi) in zip(velocity.body().items(), self.limits):
            if not math.isfinite(value):
                raise ValueError('Invalid velocity')
            scale = hi if value >= 0 else -lo
            body[axis] = round(max(-1., min(1., value/scale)), 6)
        return body


def registry(policies):
    result = {DEFAULT: Gait()}
    for p in policies:
        if p.get('role') != 'velocity':
            continue
        name = p['name']
        if name in result:
            raise ValueError(f'重复步态 {name}')
        if name not in COMPATIBLE:
            result[name] = Gait(name, (), '需要额外观测或尚未适配')
            continue
        limits = p.get('command_limits')
        if limits is None and name == 'walk':
            result[name] = Gait(name)
            continue
        try:
            ranges = tuple(tuple(limits[axis]) for axis in AXES)
            for lo, hi in ranges:
                if not (type(lo) in (int, float) and type(hi) in (int, float)
                        and math.isfinite(lo) and math.isfinite(hi) and lo < 0 < hi):
                    raise ValueError
            result[name] = Gait(name, ranges)
        except (KeyError, TypeError, ValueError, OverflowError):
            result[name] = Gait(name, (), '缺少有效的三轴速度范围')
    return result


def select(gaits, name):
    gait = gaits.get(name)
    if not gait or gait.unavailable:
        raise ValueError(f'{name} · {gait.unavailable if gait else "板端无此步态"}')
    return gait
