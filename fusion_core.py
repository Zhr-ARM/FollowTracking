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


@dataclass
class Identity:
    box: tuple
    feature: object
    missed: int = 0


class People:
    """ID 1 stays reserved for the original target even while it is absent."""

    def __init__(self):
        self.items = {}
        self.next_id = 1

    def update(self, observations, shape, target_hint=None):
        diagonal = hypot(shape[0], shape[1])
        assigned, used = {}, set()
        if 1 in self.items:
            target = self.items[1]
            ref = target_hint or target.box
            candidates = []
            for i, obs in enumerate(observations):
                overlap = box_iou(ref, obs.box)
                distance = center_distance(ref, obs.box, diagonal)
                look = appearance_distance(target.feature, obs.feature)
                if target_hint is not None:
                    valid = (overlap >= .10 or distance < .075) and (look < .68 or overlap > .58)
                elif target.missed < 2:
                    valid = look < .47 and (overlap >= .10 or distance < .12)
                else:
                    valid = look < .30
                if valid:
                    score = (1 - look) * (.80 if target.missed >= 2 and target_hint is None else .45)
                    candidates.append((score + .55 * overlap - .4 * distance, i, look))
            ranked = sorted(candidates, reverse=True)
            if ranked:
                best, i, look = ranked[0]
                separated = len(ranked) == 1 or best - ranked[1][0] >= .065
                if separated or (target_hint is not None and box_iou(ref, observations[i].box) >= .55):
                    assigned[1] = i
                    used.add(i)

        pairs = []
        for number, identity in self.items.items():
            if number == 1:
                continue
            for i, obs in enumerate(observations):
                if i in used:
                    continue
                overlap = box_iou(identity.box, obs.box)
                distance = center_distance(identity.box, obs.box, diagonal)
                look = appearance_distance(identity.feature, obs.feature)
                if (overlap > .12 or distance < .10) and look < .63:
                    pairs.append((overlap - distance + .35 * (1 - look), number, i))
        for _, number, i in sorted(pairs, reverse=True):
            if number not in assigned and i not in used:
                assigned[number] = i
                used.add(i)

        for number, identity in list(self.items.items()):
            if number in assigned:
                obs = observations[assigned[number]]
                look = appearance_distance(identity.feature, obs.feature)
                if identity.feature is None:
                    identity.feature = obs.feature
                elif obs.feature is not None and look < .32:
                    identity.feature = .88 * identity.feature + .12 * obs.feature
                identity.box, identity.missed = obs.box, 0
            else:
                identity.missed += 1
                if number != 1 and identity.missed > 5:
                    del self.items[number]

        new = sorted((i for i in range(len(observations)) if i not in used),
                     key=lambda i: (observations[i].box[0], -observations[i].score))
        for i in new:
            obs = observations[i]
            number = self.next_id
            self.next_id += 1
            assigned[number] = i
            self.items[number] = Identity(obs.box, obs.feature)
        return {number: observations[i] for number, i in sorted(assigned.items())}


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

