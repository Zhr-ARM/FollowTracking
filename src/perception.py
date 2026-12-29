"""Timestamped KF estimates and validated controller inputs."""
from dataclasses import dataclass
from math import isfinite

import src.timing as tm


def estimate(sample, now, horizon):
    """Return a new estimate at now. Never update the source frame or KF."""
    if sample is None:
        return dict(kind='estimate', state='waiting', valid=False)
    obs, raw, box, size, motion, gap = sample
    age = now - obs['read_mono_s']
    result = dict(kind='estimate', state=obs['state'], valid=False,
                  frame=obs['frame'], read_mono_s=obs['read_mono_s'], size=size,
                  age_ms=1000*age, gap_ms=gap, processing_ms=obs['processing_ms'],
                  read_ms=obs.get('read_ms'), track_ms=obs.get('track_ms'),
                  raw_box=raw, box=box, pred_box=None, pred_cx=None)
    if not obs['valid'] or obs['target_id'] != 1 or not box or not raw:
        return result
    if not 0 <= age < tm.OBS_MAX_AGE:
        result['state'] = 'expired'
        return result
    # 首帧、滤波器重置或外推越界时，直接使用当前观测，不丢弃目标。
    p = box
    vx = vy = 0.
    if motion and age <= horizon:
        cx, cy, w, h = (x + v * age for x, v in motion)
        if (0 <= cx-w/2 < cx+w/2 <= size[0] and 0 <= cy-h/2 < cy+h/2 <= size[1]):
            p = (cx-w/2, cy-h/2, cx+w/2, cy+h/2)
            vx, vy = motion[0][1], motion[1][1]
    x1, y1, x2, y2 = p
    result.update(valid=True, state='predicted' if p is not box else 'tracking',
                  pred_box=[round(x, 2) for x in p], pred_cx=round((x1+x2)/2, 2),
                  pred_ex_left=round(1-(x1+x2)/size[0], 5),
                  pred_height_ratio=round((y2-y1)/size[1], 5),
                  verify_age_ms=obs.get('verify_age_ms'),
                  vx_px_s=round(vx, 2), vy_px_s=round(vy, 2))
    return result


@dataclass(frozen=True)
class TargetState:
    valid: bool
    frame: int = 0
    reason: str = ''
    error: float = 0.
    rate: float = 0.
    raw_height: float = 0.
    predicted_height: float = 0.
    age_ms: float = 0.
    state: str = ''
    vx_px_s: float = 0.
    gap_ms: float | None = None

    @property
    def height(self):
        return max(self.raw_height, self.predicted_height)

    @classmethod
    def read(cls, d):
        if not d.get('valid'):
            frame = d.get('frame')
            age = d.get('age_ms')
            return cls(False, frame=frame if type(frame) is int and frame >= 0 else -1,
                       state=d.get('state', ''),
                       age_ms=age if type(age) in (int, float) and isfinite(age) and age >= 0 else 0.,
                       reason={'expired': '真实观测超时', 'lost': '目标丢失'}.get(
                d.get('state'), '等待有效目标'))
        try:
            w, h = d['size']
            x1, y1, x2, y2 = d['raw_box']
            e, ph, age = d['pred_ex_left'], d['pred_height_ratio'], d['age_ms']
            speed = d.get('vx_px_s', 0.)
            if not (all(map(isfinite, (w, h, x1, y1, x2, y2, e, ph, speed, age)))
                    and 0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h and -1 <= e <= 1
                    and type(d['frame']) is int and d['frame'] >= 0
                    and 0 < ph <= 1 and 0 <= age < tm.OBS_MAX_AGE*1000):
                raise ValueError
            gap = d.get('gap_ms')
            return cls(True, d['frame'], '', e, -2*speed/w, (y2-y1)/h, ph, age,
                       d.get('state', ''), speed, gap if type(gap) in (int, float) and isfinite(gap) else None)
        except (KeyError, ValueError, TypeError, OverflowError, ZeroDivisionError):
            return cls(False, reason='无效目标数据')
