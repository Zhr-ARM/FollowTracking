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


def estimate(sample, now, horizon=tm.KF_PREDICT_TIME):
    """Predict from the latest correction. Only result arrival drives loss."""
    if sample is None:
        return dict(kind='estimate', state='waiting', valid=False)
    obs, raw, box, size, motion, gap = sample
    elapsed = max(0., now - obs['received_at'])
    yolo_at = obs.get('yolo_at', obs['received_at'])
    result = dict(kind='estimate', frame=obs['frame'], size=size,
                  yolo_silence_ms=round(1000*max(0., now-yolo_at), 1),
                  read_mono_s=obs['read_mono_s'], age_ms=1000*(now-obs['read_mono_s']),
                  silence_ms=1000*elapsed, gap_ms=gap, processing_ms=obs['processing_ms'],
                  read_ms=obs.get('read_ms'), track_ms=obs.get('track_ms'),
                  measurement=obs['source'], raw_box=raw, box=box)
    if (now >= obs['received_at'] + tm.KF_LOST_AFTER
            or now >= yolo_at + tm.YOLO_LOST_AFTER):
        return dict(result, state='lost', valid=False, pred_box=None, raw_box=None, box=None)
    p = box
    vx = vy = height_rate = 0.
    if motion:
        cx, cy, w, h = project(motion, min(elapsed, horizon))
        w, h = min(size[0], max(1., w)), min(size[1], max(1., h))
        x = min(size[0]-w, max(0., cx-w/2))
        y = min(size[1]-h, max(0., cy-h/2))
        p = (x, y, x+w, y+h)
        decay = exp(-max(0., elapsed-.08)/.24) if elapsed < horizon else 0.
        vx, vy = motion[0][1]*decay, motion[1][1]*decay
        # Derivative of the same damped size projection used by project().
        if elapsed < horizon:
            height_rate = motion[3][1] / size[1] * exp(-max(0., elapsed-.08)/.10)
    x1, y1, x2, y2 = p
    result.update(valid=True, state='predicted' if motion else 'tracking',
                  pred_box=[round(x, 2) for x in p], pred_cx=round((x1+x2)/2, 2),
                  pred_ex_left=round(1-(x1+x2)/size[0], 5),
                  pred_height_ratio=round((y2-y1)/size[1], 5),
                  height_rate=round(height_rate, 6), vx_px_s=round(vx, 2), vy_px_s=round(vy, 2))
    return result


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
