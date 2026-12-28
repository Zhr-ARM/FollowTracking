"""Associate sparse YOLO detections and bridge delayed boxes with NanoTrack."""

from dataclasses import dataclass
from math import hypot

import cv2
import numpy as np

from demo import start_tracker
from tracking import visible_box
from src.postprocess import box_iou


def xyxy(rect):
    x, y, w, h = rect
    return x, y, x + w, y + h


def rect(box, shape):
    x1, y1, x2, y2 = map(round, box)
    value = visible_box((x1, y1, x2 - x1, y2 - y1), shape)
    return value if value and min(value[2:]) >= 8 else None


def appearance(frame, box):
    x1, y1, x2, y2 = map(int, box)
    roi = frame[y1:y2, x1:x2]
    if roi.size == 0:
        return None
    tiny = cv2.resize(roi, (24, 32), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(tiny, cv2.COLOR_BGR2HSV)
    features = []
    for part in (hsv[3:16, 4:20], hsv[16:29, 4:20]):
        hs = cv2.calcHist([part], [0, 1], None, [12, 8], [0, 180, 0, 256]).ravel()
        value = cv2.calcHist([part], [2], None, [8], [0, 256]).ravel()
        features.extend((hs / hs.sum(), value / value.sum()))
    return np.concatenate(features) / 4


def appearance_distance(a, b):
    if a is None or b is None:
        return 1.0
    return float(cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA))


def center_distance(a, b, diagonal):
    return hypot((a[0] + a[2] - b[0] - b[2]) / 2,
                 (a[1] + a[3] - b[1] - b[3]) / 2) / diagonal


@dataclass
class Observation:
    box: tuple
    score: float
    feature: object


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
        look = appearance_distance(target.feature, obs.feature)
        nearby = overlap >= .10 or distance < (.075 if hint else .12)
        if look < .30 or (nearby and look < (.68 if hint else .47)):
            candidates.append((.8 * (1 - look) + .55 * overlap - .4 * distance, obs))
    if not candidates:
        return None
    candidates.sort(key=lambda pair: pair[0], reverse=True)
    score, best = candidates[0]
    if len(candidates) > 1 and score - candidates[1][0] < .065 and box_iou(ref, best.box) < .55:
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


def catch_up(sample, detection, history, current, min_score):
    """Initialize on the actual YOLO frame and replay a few recent checkpoints."""
    box = rect(detection.box, sample.image.shape)
    if box is None:
        return None, None
    tracker = start_tracker(sample.image, box)
    if sample.number == current.number:
        return tracker, box
    between = [frame for frame in history if sample.number < frame.number < current.number]
    steps = []
    if between:
        steps = [between[i] for i in sorted({len(between) // 3, (2 * len(between)) // 3})]
    for frame in [*steps, current]:
        box, _ = tracked_box(tracker, frame.image, min_score)
        if box is None:
            return None, None
    candidate = appearance(current.image, xyxy(box))
    if detection.feature is not None and appearance_distance(detection.feature, candidate) > .60:
        return None, None
    return tracker, box

