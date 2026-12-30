"""Pose inference and temporal gesture selection."""
from collections import deque
from time import monotonic
import math
import cv2

from ..config import timing as tm
from ..tracking.matching import xyxy
from .postprocess import box_iou

POSE_CONFIDENCE = .35
WAVE_SWINGS = 1
WAVE_POINTS = 2


class ArmHistory(deque):
    missed = False

    def miss(self, stamp, limit):
        # Keep one uncertain sample out of the measurements. Never invent a point.
        if self.missed or (self and stamp - self[-1][0] > limit):
            self.clear()
        self.missed = True


class WaveGate:
    def __init__(self, path, threads, span, max_gap=tm.WAVE_GAP_LOCAL, window=tm.WAVE_WINDOW_LOCAL):
        import numpy as np
        if not path.is_file():
            raise RuntimeError(f"Missing pose ONNX: {path}. Export yolov8n-pose.pt with nms=False.")
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError("Install onnxruntime in the running Python environment.") from exc
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(path), sess_options=opts,
                                            providers=["CPUExecutionProvider"])
        inp = self.session.get_inputs()[0]
        if (len(inp.shape) != 4 or inp.type != "tensor(float)" or inp.shape[:2] != [1, 3]
                or not all(isinstance(v, int) and v > 0 for v in inp.shape[2:])):
            raise ValueError("Use static FP32 YOLOv8n-pose ONNX, batch=1, dynamic=False")
        self.name = inp.name
        self.height, self.width = inp.shape[2:]
        self.span = span
        self.max_gap = max_gap
        self.window = window
        self.previous = []
        self.stamp = None
        self.debug = {}
        self.np = np

    def infer(self, frame):
        # 整帧 letterbox，所有人只需一次前向推理。输出映射回原始相机坐标。
        np = self.np
        start = monotonic()
        h, w = frame.image.shape[:2]
        scale = min(self.width / w, self.height / h)
        rw, rh = round(w * scale), round(h * scale)
        left, top = (self.width - rw) // 2, (self.height - rh) // 2
        padded = np.full((self.height, self.width, 3), 114, dtype=np.uint8)
        padded[top:top+rh, left:left+rw] = cv2.resize(frame.image, (rw, rh))
        blob = cv2.dnn.blobFromImage(padded, 1/255., swapRB=True)
        out = self.session.run(None, {self.name: blob})[0]
        if out.ndim != 3 or out.shape[:2] != (1, 56):
            raise ValueError(f"Expected YOLOv8 Pose (1,56,N), nms=False. Got {out.shape}")
        rows = out[0].T
        rows = rows[(rows[:, 4] >= POSE_CONFIDENCE) & np.isfinite(rows).all(axis=1)]
        boxes, scores, poses = [], [], []
        for row in rows:
            cx, cy, bw, bh, conf = map(float, row[:5])
            x1 = max(0, round((cx - bw/2 - left) / scale))
            y1 = max(0, round((cy - bh/2 - top) / scale))
            x2 = min(w, round((cx + bw/2 - left) / scale))
            y2 = min(h, round((cy + bh/2 - top) / scale))
            if min(x2-x1, y2-y1) < 8:
                continue
            k = row[5:].reshape(17, 3).copy()
            k[:, 0] = (k[:, 0] - left) / scale
            k[:, 1] = (k[:, 1] - top) / scale
            boxes.append([x1, y1, x2-x1, y2-y1])
            scores.append(conf)
            poses.append(k)
        found = []
        if boxes:
            keep = cv2.dnn.NMSBoxes(boxes, scores, POSE_CONFIDENCE, .5)
            for i in np.asarray(keep).reshape(-1):
                found.append((xyxy(boxes[i]), scores[i], poses[i]))
        return found, (monotonic()-start)*1000

    def select(self, found, stamp):
        # 临时用相邻姿态框的双向唯一匹配关联同一个人，重叠歧义时重新计数。
        gap = None if self.stamp is None else stamp - self.stamp
        gap_reset = gap is not None and not 0 < gap <= self.max_gap
        if gap is None or gap_reset:
            self.previous = []
        self.debug = {
            "wave_gap_ms": None if gap is None else round(gap * 1000, 1),
            "wave_gap_reset": gap_reset,
            "wave_points": 0,
            "wave_swings": 0,
            "wave_required": WAVE_SWINGS,
            "wave_span": self.span,
        }
        self.stamp = stamp
        pairs = [[i for i, (prev, _) in enumerate(self.previous)
                  if box_iou(prev, b) >= .32] for b, _, _ in found]
        current, winners = [], []
        for j, (box, score, k) in enumerate(found):
            links = pairs[j]
            arms = [ArmHistory(), ArmHistory()]
            if len(links) == 1 and sum(links[0] in a for a in pairs) == 1:
                arms = self.previous[links[0]][1]
            current.append((box, arms))
            width = math.hypot(float(k[5][0]-k[6][0]), float(k[5][1]-k[6][1]))
            if any(i != j and box_iou(box, b) > .38 for i,(b,_,_) in enumerate(found)):
                for points in arms:
                    points.clear()
                continue
            if min(k[5][2], k[6][2]) < .40 or width < .10*(box[3]-box[1]):
                for points in arms:
                    points.miss(stamp, self.max_gap)
                continue
            for side, points in enumerate(arms):
                # COCO 左右肩5/6、肘7/8、腕9/10。用肩宽归一化以减弱人的整体移动。
                shoulder, elbow, wrist = k[5+side], k[7+side], k[9+side]
                if min(wrist[2], elbow[2]) < .45:
                    points.miss(stamp, self.max_gap)
                    continue
                if wrist[1] >= shoulder[1] or wrist[1] >= elbow[1]:
                    points.clear()
                    continue
                if points and stamp - points[-1][0] > self.max_gap:
                    points.clear()
                points.missed = False
                offset = float(wrist[0]-shoulder[0]) / width
                points.append((stamp, offset))
                while points and stamp - points[0][0] > self.window:
                    points.popleft()
                swings = self.swings(points, self.span)
                self.debug["wave_points"] = max(self.debug["wave_points"], len(points))
                if len(points) < WAVE_POINTS or stamp - points[0][0] < tm.WAVE_MIN_DURATION:
                    continue
                # 同一人举手后向任意一侧横移一次即可。
                self.debug["wave_swings"] = min(WAVE_SWINGS, max(self.debug["wave_swings"], swings))
                if swings >= WAVE_SWINGS:
                    winners.append(j)
                    break
        self.previous = current
        if len(winners) > 1:
            self.previous = []
            return None, "wave-ambiguous"
        if not winners:
            return None, "wave-wait"
        return found[winners[0]], "wave-selected"

    @staticmethod
    def swings(points, span):
        low = high = points[0][1]
        direction = count = 0
        for _, x in list(points)[1:]:
            low, high = min(low, x), max(high, x)
            if direction != 1 and x-low >= span:
                direction, high = 1, x
                count += 1
            elif direction != -1 and high-x >= span:
                direction, low = -1, x
                count += 1
        return count
