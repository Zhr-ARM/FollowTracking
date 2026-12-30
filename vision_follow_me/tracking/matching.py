"""Associate sparse YOLO detections and bridge delayed boxes with NanoTrack."""

from dataclasses import dataclass
from math import hypot

import numpy as np

from .nanotrack import start_tracker, visible_box
from .appearance import appearance, appearance_distance
from ..detection.postprocess import box_iou
from ..config import timing as tm


def xyxy(rect):
    x, y, w, h = rect
    return x, y, x + w, y + h


def rect(box, shape):
    x1, y1, x2, y2 = map(round, box)
    value = visible_box((x1, y1, x2 - x1, y2 - y1), shape)
    return value if value and min(value[2:]) >= 8 else None


def center_distance(a, b, diagonal):
    return hypot((a[0] + a[2] - b[0] - b[2]) / 2,
                 (a[1] + a[3] - b[1] - b[3]) / 2) / diagonal


@dataclass
class Observation:
    box: tuple
    score: float
    feature: object
    original: object = None

    def lock(self):
        if self.feature is not None and self.original is None:
            self.original = self.feature.copy()
            self.original.setflags(write=False)
        return self

    def distance(self, feature):
        anchor = self.original if self.original is not None else self.feature
        fixed = appearance_distance(anchor, feature)
        recent = appearance_distance(self.feature, feature)
        return fixed, .75 * fixed + .25 * recent

    def confirm(self, other, trusted):
        self.box = other.box
        if trusted and self.original is not None and self.distance(other.feature)[0] < .23:
            self.feature = .94 * self.feature + .06 * other.feature


def plausible(previous, box, reference=None):
    """Cheap geometric veto, in xywh. Never use a prediction as evidence."""
    if previous is None:
        return True
    x, y, w, h = previous
    a, b, u, v = box
    if min(w, h, u, v) < 8:
        return False
    if (abs(2*(a-x)+u-w) > max(24, 1.10*w)
            or abs(2*(b-y)+v-h) > max(24, .65*h)
            or not .76 <= u/w <= 1.32 or not .80 <= v/h <= 1.25
            or not .74 <= (u*h)/(w*v) <= 1.35):
        return False
    if reference is None:
        return True
    # Catch gradual collapse onto the torso between two detector checks.
    rw, rh = reference[2:]
    return .60 <= v/rh <= 1.65 and .60 <= (u*rh)/(rw*v) <= 1.65


class TrackGuard:
    """A rejected candidate stays preview-only until a verified detector match."""
    def __init__(self):
        self.reference = self.previous = None
        self.blocked = None
        self.next_check = 0.

    def confirmed(self, box, now):
        self.reference = self.previous = box
        self.blocked = None
        self.next_check = now + tm.ID_INTERVAL

    def missed(self, people):
        # A detector miss alone cannot veto a good track.
        if people:
            self.blocked = "id-conflict"

    def plausible(self, box):
        return plausible(self.previous, box, self.reference)

    def check(self, target, frame, box):
        if self.blocked:
            return
        if not self.plausible(box):
            self.blocked = "box-jump"
            return
        if frame.time >= self.next_check:
            self.next_check = frame.time + tm.ID_INTERVAL
            if not self.matches(target, frame, box):
                self.blocked = "id-drift"
                return
        self.previous = box

    @staticmethod
    def matches(target, frame, box):
        return target.distance(appearance(frame.image, xyxy(box)))[0] <= .43


def match_target(observations, target, hint, shape):
    """只匹配已选中的人。丢框后允许凭外观从画面其他位置找回。"""
    if target is None:
        return min(observations, key=lambda o: (o.box[0], -o.score), default=None)

    ref = hint or target.box
    diagonal = hypot(*shape[:2])
    candidates = []
    for obs in observations:
        overlap = box_iou(ref, obs.box)
        distance = center_distance(ref, obs.box, diagonal)
        fixed, look = target.distance(obs.feature)
        nearby = hint is not None and (overlap >= .18 or distance < .06)
        if fixed <= (.42 if nearby else .25) and look <= (.40 if nearby else .24):
            score = 1 - look + .18 * overlap - .16 * distance
            candidates.append((score, obs, look))
    if not candidates:
        return None
    candidates.sort(key=lambda pair: pair[0], reverse=True)
    score, best, look = candidates[0]
    for rival_score, rival, rival_look in candidates[1:]:
        close = box_iou(best.box, rival.box) > .10
        if (score - rival_score < .075 or rival_look + .04 < look
                or ((close or hint is None) and rival_look - look < .07)):
            return None
    return best


def warp_box(corrected, anchor, now, shape):
    """Carry a YOLO correction from its capture frame into the live coordinate frame."""
    ax1, ay1, ax2, ay2 = anchor
    nx1, ny1, nx2, ny2 = now
    sx = (nx2 - nx1) / max(ax2 - ax1, 1)
    sy = (ny2 - ny1) / max(ay2 - ay1, 1)
    x1, y1, x2, y2 = corrected
    predicted = (nx1 + (x1 - ax1) * sx, ny1 + (y1 - ay1) * sy,
                 nx2 + (x2 - ax2) * sx, ny2 + (y2 - ay2) * sy)
    adjusted = tuple(.68 * a + .32 * b for a, b in zip(predicted, now))
    return rect(adjusted, shape)


def tracked_box(tracker, frame, min_score):
    found, box = tracker.update(frame)
    score = float(tracker.getTrackingScore())
    if not np.isfinite(score):
        return None, None
    return (visible_box(box, frame.shape) if found and score >= min_score else None), score


def catch_up(sample, detection, history, current, min_score, *, wave=False, target=None):
    """Initialize on the actual YOLO frame and replay a few recent checkpoints."""
    box = rect(detection.box, sample.image.shape)
    if box is None:
        return None, None
    tracker = start_tracker(sample.image, box)
    if sample.number == current.number:
        return tracker, box
    between = [frame for frame in history if sample.number < frame.number < current.number]
    # Pick one path before updating NanoTrack. A failed direct attempt goes
    # through normal detector reacquisition, never a second synchronous replay.
    direct = (wave and bool(between) and 0 < current.time - sample.time <= tm.FAST_HANDOFF
              and detection.distance(appearance(current.image, detection.box))[0] <= .32)
    steps = []
    if between and not direct:
        steps = [between[i] for i in sorted({len(between) // 3, (2 * len(between)) // 3})]
    for frame in [*steps, current]:
        prev = box
        box, _ = tracked_box(tracker, frame.image, min_score)
        if box is None or (direct and not plausible(prev, box)):
            return None, None
    if detection.feature is None and target is None:
        return tracker, box
    candidate = appearance(current.image, xyxy(box))
    if detection.feature is not None and appearance_distance(detection.feature, candidate) > .43:
        return None, None
    if target is not None and target.distance(candidate)[0] > .43:
        return None, None
    return tracker, box
