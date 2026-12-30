"""Validated, immutable target snapshot shared with consumers."""
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class TargetState:
    valid: bool
    frame: int = 0
    reason: str = ''
    error: float = 0.
    rate: float = 0.
    raw_height: float | None = None
    predicted_height: float = 0.
    age_ms: float = 0.
    state: str = ''
    vx_px_s: float = 0.
    gap_ms: float | None = None
    height_rate: float = 0.

    @property
    def height(self):
        return self.predicted_height

    @classmethod
    def read(cls, d):
        if not d.get('valid'):
            frame = d.get('frame')
            age = d.get('age_ms')
            return cls(False, frame=frame if type(frame) is int and frame >= 0 else -1,
                       state=d.get('state', ''),
                       age_ms=age if type(age) in (int, float) and isfinite(age) and age >= 0 else 0.,
                       reason='目标丢失' if d.get('state') == 'lost' else '等待目标')
        try:
            w, h = d['size']
            e, ph = d['pred_ex_left'], d['pred_height_ratio']
            speed = d.get('vx_px_s', 0.)
            dh = d.get('height_rate', 0.)
            if not (all(map(isfinite, (w, h, e, ph, speed))) and w > 0 and h > 0
                    and -1 <= e <= 1 and 0 < ph <= 1):
                raise ValueError
            return cls(True, d.get('frame', 0), '', e, -2*speed/w, d.get('raw_height'), ph,
                       d.get('age_ms', 0.), d.get('state', ''), speed, d.get('gap_ms'),
                       dh if type(dh) in (int, float) and isfinite(dh) else 0.)
        except (KeyError, ValueError, TypeError, OverflowError, ZeroDivisionError):
            return cls(False, reason='无效目标数据')
