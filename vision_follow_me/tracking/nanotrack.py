"""Target visibility and optional asynchronous person verification."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic

import cv2
from ..config.settings import NANOTRACK


def visible_box(box, shape):
    x, y, w, h = box
    height, width = shape[:2]
    left, top = max(x, 0), max(y, 0)
    right, bottom = min(x + w, width), min(y + h, height)
    if w <= 0 or h <= 0 or right <= left or bottom <= top:
        return None
    visible_area = (right - left) * (bottom - top)
    if visible_area < 0.60 * w * h:
        return None
    return left, top, right - left, bottom - top


def luminance_spread(frame, box):
    x, y, w, h = box
    roi = frame[y:y + h, x:x + w]
    small = cv2.resize(roi, (32, 32), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return float(cv2.meanStdDev(gray)[1][0, 0])

def overlaps_person(track, person):
    x, y, w, h = track
    px1, py1, px2, py2 = person
    intersection = max(0, min(x + w, px2) - max(x, px1)) * max(0, min(y + h, py2) - max(y, py1))
    area = min(w * h, (px2 - px1) * (py2 - py1))
    return area > 0 and intersection / area >= 0.40


class PersonVerifier:
    def __init__(self, model_dir: Path):
        from vision_follow_me.detection.detector import Detector

        model = model_dir / "yolov8n_512x384_u8s8.onnx"
        self.detector = Detector(model, threads=1)
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.job = None
        self.generation = 0
        self.checked_generation = None
        self.next_check_at = 0.0

    def reset(self):
        self.generation += 1
        self.next_check_at = 0.0

    def confirm_person(self, frame, box):
        from vision_follow_me.detection.postprocess import postprocess
        from vision_follow_me.detection.preprocess import preprocess

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        tensor, transform = preprocess(rgb, self.detector.input_size)
        output = self.detector.infer(tensor)
        if output.ndim == 3 and output.shape[1] == 84:
            output = output[:, :, output[0, 4, :] >= 0.30]
        people = postprocess(output, transform, confidence_threshold=0.30)
        return any(overlaps_person(box, item.box) for item in people)

    def update(self, frame, box):
        confirmed = None
        if self.job is not None and self.job.done():
            job, self.job = self.job, None
            result = job.result()
            if self.checked_generation == self.generation:
                confirmed = result
        now = monotonic()
        if box is not None and self.job is None and now >= self.next_check_at:
            self.job = self.worker.submit(self.confirm_person, frame, box)
            self.checked_generation = self.generation
            self.next_check_at = now + 1.0
        return confirmed

    def close(self):
        self.worker.shutdown(wait=True, cancel_futures=True)


class TargetState:
    def __init__(self, min_score):
        self.min_score = min_score
        self.reset("ready")

    def reset(self, status):
        self.status = status
        self.weak_frames = 0
        self.no_person_checks = 0
        self.template_has_detail = False

    def set_template(self, frame, box):
        self.template_has_detail = luminance_spread(frame, box) >= 8

    def check_appearance(self, frame, box):
        if box is not None and self.template_has_detail and luminance_spread(frame, box) < 3:
            return None
        return box

    def update(self, candidate, score, confirmed):
        if confirmed is True:
            self.no_person_checks = 0
        elif confirmed is False:
            self.no_person_checks += 1
        reliable = candidate is not None and score is not None and score >= self.min_score
        self.weak_frames = 0 if reliable else self.weak_frames + 1
        if self.weak_frames >= 4 or self.no_person_checks >= 2:
            self.status = "lost"
            return None
        self.status = "tracking" if reliable else "searching"
        return candidate if reliable else None



def start_tracker(frame, box):
    params = cv2.TrackerNano_Params()
    params.backbone = str(NANOTRACK / "nanotrack_backbone_sim.onnx")
    params.neckhead = str(NANOTRACK / "nanotrack_head_sim.onnx")
    params.backend = cv2.dnn.DNN_BACKEND_OPENCV
    params.target = cv2.dnn.DNN_TARGET_CPU
    tracker = cv2.TrackerNano_create(params)
    tracker.init(frame, box)
    return tracker
