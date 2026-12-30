"""Mozi velocity policy registry and SI ⇄ normalized command mapping."""
from dataclasses import dataclass
from functools import lru_cache
from types import MappingProxyType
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
class FollowSpeed:
    # Forward speeds in m/s at 30% and 100% approach demand, acceleration in m/s².
    # Interpolate from zero so a nearly reached target never forces a full step.
    cruise: float
    maximum: float
    accel: float

    @property
    def start_accel(self):
        return min(.60, 1.25 * self.accel)

    def forward(self, demand):
        if demand <= .30:
            return self.cruise * max(0., demand) / .30
        return self.cruise + (self.maximum - self.cruise) * (min(1., demand) - .30) / .70


# Follow targets only. The policy's SI-to-command conversion is independent.
FAST_BOOST = .04  # m/s at the 42.8% reference
FAR_EXTRA = .12  # additional m/s for a distant, centered target
DEFAULT_SPEED = FollowSpeed(.054, .240, .20)
FOLLOW_SPEEDS = {
    'decoupled_loco': FollowSpeed(.090, .240, .25),
    'posture_loco': FollowSpeed(.240, .300, .30),
    'posture_loco_deep': FollowSpeed(.240, .300, .30),
    'teleop_loco_gripper': FollowSpeed(.300, .420, .50),
    'teleop_pose_gripper': FollowSpeed(.360, .480, .50),
}


@dataclass(frozen=True)
class Gait:
    name: str = DEFAULT
    limits: tuple = DEFAULT_LIMITS
    unavailable: str = ''

    @property
    def policy(self):
        return None if self.name == DEFAULT else self.name

    @property
    def follow_speed(self):
        return FOLLOW_SPEEDS.get(self.name, DEFAULT_SPEED)

    def fast_forward(self, alignment):
        return min(self.follow_speed.forward(alignment) + FAST_BOOST * alignment, self.limits[0][1])

    def far_forward(self, alignment):
        extra = min(FAR_EXTRA, self.limits[0][1] - self.fast_forward(1.))
        return self.fast_forward(alignment) + extra * alignment

    @property
    def pure_turn_deadzone(self):
        if self.name in ('teleop_loco_gripper', 'teleop_pose_gripper'):
            return .175
        return .20 if self.name in (DEFAULT, 'walk') else None

    def mode(self):
        return {'mode': 'walk', **({'policy': self.policy} if self.policy else {})}

    def describe(self):
        return dict(name=self.name, limits=dict(zip(AXES, self.limits)), unavailable=self.unavailable,
                    pure_turn_deadzone=self.pure_turn_deadzone,
                    follow_max_vx=None if self.unavailable else self.far_forward(1.))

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


def velocity_free(status):
    # Only the upgraded runtime can isolate idle manual heartbeats during follow.
    return status.get('input_fresh') is False or (
        status.get('mode') == 'neutral' and status.get('input_fresh') is True
        and status.get('velocity_owner') == 'idle_zero'
        and status.get('requested_velocity') == dict.fromkeys(AXES, 0.))


def _spec(p):
    name, limits = p['name'], p.get('command_limits')
    if limits is None and name == 'walk':
        return name, DEFAULT_LIMITS
    try:
        ranges = tuple(tuple(limits[axis]) for axis in AXES)
        for lo, hi in ranges:
            if not (type(lo) in (int, float) and type(hi) in (int, float)
                    and math.isfinite(lo) and math.isfinite(hi) and lo < 0 < hi):
                raise ValueError
        return name, ranges
    except (KeyError, TypeError, ValueError, OverflowError):
        return name, ()


def registry(policies):
    # Immutable keys include every field affecting compatibility, including in-place edits.
    return _registry(tuple(_spec(p) for p in policies if p.get('role') == 'velocity'))


@lru_cache(maxsize=8)
def _registry(specs):
    result = {DEFAULT: Gait()}
    for name, ranges in specs:
        if name in result:
            raise ValueError(f'重复步态 {name}')
        reason = ('' if ranges else '缺少有效的三轴速度范围') if name in COMPATIBLE else '需要额外观测或尚未适配'
        result[name] = Gait(name, () if reason else ranges, reason)
    return MappingProxyType(result)


def select(gaits, name):
    gait = gaits.get(name)
    if not gait or gait.unavailable:
        raise ValueError(f'{name} · {gait.unavailable if gait else "板端无此步态"}')
    return gait
