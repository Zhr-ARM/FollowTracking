"""Timestamped KF estimates and validated controller inputs."""
from dataclasses import dataclass
from math import exp, expm1, isfinite

import src.timing as tm


def project(motion, age):
    """Constant velocity for the first 80 ms, then decay, especially for size."""
    grace = min(.08, age)
    tail = age - grace
    center_dt = grace - .24 * expm1(-tail/.24)
    size_dt = grace - .10 * expm1(-tail/.10)
    return tuple(x + v * (center_dt if i < 2 else size_dt)
                 for i, (x, v) in enumerate(motion))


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
                  raw_box=raw, box=box, pred_box=None, pred_cx=None,
                  blocked=obs.get('blocked'))
    if not obs['valid'] or obs['target_id'] != 1 or not box or not raw:
        return result
    if not 0 <= age < tm.OBS_MAX_AGE:
        result['state'] = 'expired'
        return result
    bridge = obs['state'] == 'coasting'
    if bridge and (not motion or age >= min(horizon, tm.KF_COAST_TIME)):
        result['state'] = 'lost'
        return result
    # 首帧、滤波器重置或外推越界时，直接使用当前观测，不丢弃目标。
    p = box
    vx = vy = 0.
    if motion and age <= horizon:
        cx, cy, w, h = project(motion, age)
        if (0 <= cx-w/2 < cx+w/2 <= size[0] and 0 <= cy-h/2 < cy+h/2 <= size[1]):
            p = (cx-w/2, cy-h/2, cx+w/2, cy+h/2)
            decay = exp(-max(0., age-.08)/.24)
            vx, vy = motion[0][1]*decay, motion[1][1]*decay
    if bridge and p is box:
        result['state'] = 'lost'
        return result
    x1, y1, x2, y2 = p
    state = 'coasting' if bridge else 'predicted' if p is not box else 'tracking'
    result.update(valid=True, state=state,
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
