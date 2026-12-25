#!/usr/bin/env python3
"""Wave to select ID 1. YOLO + NanoTrack (Mozi timing adaptation). Put this file beside demo.py and fusion_core.py.

Local USB: python fusion_wave_output_mozi.py --camera-backend local --port 8766
Mozi CSI:  python3 fusion_wave_output_mozi.py --camera-backend mozi --port 8766
Replay:    python3 fusion_wave_output_mozi.py --video test.mp4 --headless --trace
The source modules, weights and (if enabled) fusion.html stay in the project.
"""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import sys
from threading import Lock, Thread, get_native_id
from time import monotonic, sleep
from urllib.parse import urlsplit

import cv2
import src.timing as tm

HERE = Path(__file__).resolve().parent
MODELS = HERE / "models"
VISION = HERE / "main.py"

from demo import start_tracker
from fusion_core import (Observation, People, appearance, appearance_distance,
                         catch_up, tracked_box, warp_box, xyxy)
from src.detector import Detector
from src.postprocess import box_iou, postprocess
from src.preprocess import preprocess


def parse_size(value):
    try:
        w, h = map(int, value.lower().split("x"))
        if min(w, h) <= 0:
            raise ValueError
        return w, h
    except ValueError:
        raise argparse.ArgumentTypeError("Expected WxH, e.g. 1600x1200") from None


class Performance:
    """Report processing times, excluding capture from work_ms and GUI latency."""
    def __init__(self, period):
        self.period = period
        self.start = self.last = monotonic()
        self.values = {}
        self.events = {}
        self.frames = self.tracked = self.yolos = self.peak_bytes = 0
        self.first = None

    def add(self, name, value):
        if value is not None:
            if name not in self.values:
                self.values[name] = deque(maxlen=300)
            self.values[name].append(value)

    def event(self, name):
        self.events[name] = self.events.get(name, 0) + 1

    def report(self, final=False):
        now = monotonic()
        if not final and (not self.period or now - self.last < self.period):
            return
        self.last = now
        elapsed = max(now - self.start, 1e-6)
        stats = dict(kind="summary" if final else "stats", frames=self.frames,
                     fps_avg=round(self.frames / elapsed, 2),
                     yolo_fps_avg=round(self.yolos / elapsed, 2),
                     box_frames=self.tracked, first_box_ms=self.first,
                     history_peak_mib=round(self.peak_bytes / 1048576, 1),
                     events=self.events)
        for key, window in self.values.items():
            samples = sorted(window)
            for percentile in (50, 95):
                i = math.ceil(len(samples) * percentile / 100) - 1
                stats[f"{key}_p{percentile}_ms"] = round(samples[i], 2)
        print(json.dumps(stats), flush=True)


def trim_history(history):
    # Preserve the 150 ms sampling grid and its last anchor while YOLO is idle.
    while len(history) > 1:
        history.popleft()


ROTATIONS = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
             270: cv2.ROTATE_90_COUNTERCLOCKWISE}


def default_model_name(rotate):
    return "yolov8n_384x512_u8s8.onnx" if rotate in (90, 270) else "yolov8n_512x384_u8s8.onnx"


def read_opencv_frame(cap):
    ok, image = cap.read()
    return image if ok else None


def capture(args, cap):
    """Open the source and return its native frame reader."""
    if args.video:
        if not cap.open(str(args.video)):
            raise RuntimeError(f"Cannot open {args.video}")
    elif args.camera_backend == "local":
        from camera_local import open_local_camera
        open_local_camera(cap, args.camera, args.width, args.height, args.camera_fps)
    else:
        from camera import list_cameras, open_camera, read_frame
        cameras = list_cameras()
        if args.camera not in cameras:
            raise RuntimeError(f"Available camera IDs: {list(cameras)}")
        camera_cap = CaptureRate(cap, args.camera_fps) if args.camera_fps else cap
        open_camera(camera_cap, cameras[args.camera], (args.width, args.height),
                    crop=True, low_latency=True, source=f"{args.width}x{args.height}")
        return read_frame
    return read_opencv_frame



@dataclass
class Frame:
    number: int
    time: float
    image: object


def rate(times):
    return round((len(times) - 1) / (times[-1] - times[0]), 2) if len(times) > 1 else None


def detect(detector, frame, confidence):
    start = monotonic()
    rgb = cv2.cvtColor(frame.image, cv2.COLOR_BGR2RGB)
    tensor, mapping = preprocess(rgb, detector.input_size)
    prepared = monotonic()
    output = detector.infer(tensor)
    inferred = monotonic()
    if output.ndim != 3 or output.shape[0:2] != (1, 84):
        raise ValueError(f"Expected raw COCO YOLOv8 detect output (1, 84, N), got {output.shape}")
    candidates = output[:, :, output[0, 4, :] >= confidence]
    detections = postprocess(candidates, mapping, confidence)
    observations = [Observation(d.box, d.score, appearance(frame.image, d.box)) for d in detections]
    end = monotonic()
    return observations, round((end - start) * 1000, 1), {
        "pre": (prepared - start) * 1000, "infer": (inferred - prepared) * 1000,
        "post": (end - inferred) * 1000,
    }


class Preview:
    def __init__(self):
        self.lock = Lock()
        self.frames = {}
        self.encode_lock = Lock()
        self.encoded = {}

    def put(self, key, frame, data):
        with self.lock:
            self.frames[key] = (frame, data)

    def get(self, key):
        with self.lock:
            return self.frames.get(key)

    def jpeg(self, key):
        # The camera and tracker do not wait for JPEG encoding or the browser.
        with self.encode_lock:
            latest = self.get(key)
            if latest is None:
                return None
            frame, meta = latest
            cached = self.encoded.get(key)
            if cached is not None and cached[0] == frame.number:
                return cached[1], meta
            image = frame.image
            height, width = image.shape[:2]
            if max(width, height) > 640:
                scale = 640 / max(width, height)
                size = (max(1, round(width * scale)), max(1, round(height * scale)))
                image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
            ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 74])
            if not ok:
                raise RuntimeError("JPEG encode failed")
            payload = jpeg.tobytes()
            self.encoded[key] = (frame.number, payload)
            return payload, meta

    def handler(self):
        state = self
        page = (HERE / "fusion.html").read_bytes()

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, _format, *_args):
                pass

            def send(self, status, kind, payload, meta=None):
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", kind)
                    self.send_header("Content-Length", str(len(payload)))
                    self.send_header("Cache-Control", "no-store")
                    if meta is not None:
                        self.send_header("X-Tracking", json.dumps(meta))
                    self.end_headers()
                    self.wfile.write(payload)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def do_GET(self):
                route = urlsplit(self.path).path
                if route == "/":
                    self.send(200, "text/html; charset=utf-8", page)
                    return
                key = {"/live.jpg": "live", "/yolo.jpg": "yolo"}.get(route)
                if key is None:
                    self.send(404, "text/plain", b"Not found")
                    return
                try:
                    latest = state.jpeg(key)
                except (RuntimeError, cv2.error):
                    self.send(500, "text/plain", b"JPEG encode failed")
                    return
                if latest is None:
                    self.send(503, "text/plain", b"Waiting for a frame")
                    return
                payload, meta = latest
                self.send(200, "image/jpeg", payload, meta)

        return Handler


def prioritize_tracking(nice):
    # Linux scheduling priority is per thread. Keep the camera and NanoTrack responsive.
    if nice and sys.platform.startswith("linux"):
        thread = get_native_id()
        current = os.getpriority(os.PRIO_PROCESS, thread)
        os.setpriority(os.PRIO_PROCESS, thread, max(current, nice))


class CaptureRate:
    def __init__(self, capture, fps):
        self.capture, self.fps = capture, fps

    def open(self, pipeline, *args):
        source, caps, rest = pipeline.split(" ! ", 2)
        return self.capture.open(f"{source} ! {caps},framerate={self.fps}/1 ! {rest}", *args)


class OutputKalman:
    """仅滤波最终输出。四组独立的 [位置, 速度]，单位为像素和秒。

    x/y 表示中心，w/h 表示框尺寸。采用连续白噪声加速度模型，
    以真实采集间隔离散化。噪声是起始经验值，可用 --kf-noise 调节。
    """
    def __init__(self, noise=1.0, max_gap=tm.KF_MAX_GAP):
        self.max_gap = max_gap
        self.noise = noise
        self.reset()

    def reset(self):
        self.t = None
        self.samples = 0
        self.axes = []
        self.size = None

    @staticmethod
    def step(axis, z, dt, sigma, q):
        x, v, p00, p01, p11 = axis
        # P_pred = F P F^T + Q
        a = p00 + 2 * dt * p01 + dt * dt * (p11 + q * dt / 3)
        b = p01 + dt * (p11 + q * dt / 2)
        c = p11 + q * dt
        r = sigma * sigma
        s = a + r
        k0, k1 = a / s, b / s
        pred = x + dt * v
        err = z - pred
        return (pred + k0 * err, v + k1 * err, r * k0, r * k1,
                max(0.0, c - k1 * b))

    def update(self, box, stamp, shape, restart=False):
        if restart:
            self.reset()
        if box is None:
            # 失去观测时不发布预测框。短暂丢框后按真实间隔更新。
            return None
        x, y, w, h = map(float, box)
        height, width = shape[:2]
        if w <= 0 or h <= 0 or not all(map(math.isfinite, (x, y, w, h))):
            self.reset()
            return None
        z = (x + w / 2, y + h / 2, w, h)
        size = (width, height)
        scale = max(0.25, math.hypot(width, height) / 2000)
        dt = stamp - self.t if self.t is not None else 0.0
        init = self.size != size or not 0 < dt <= self.max_gap
        if not init:
            # 大幅跳变时丢弃旧速度，避免把两个相距很远的框连在一起。
            cx, cy, bw, bh = (a[0] for a in self.axes)
            init = (abs(z[0] - cx) > max(48 * scale, .65 * bw)
                    or abs(z[1] - cy) > max(48 * scale, .65 * bh)
                    or not .5 < w / bw < 2 or not .5 < h / bh < 2)
        self.t, self.size = stamp, size
        axes = []
        for i, value in enumerate(z):
            sigma = (6 if i < 2 else 10) * scale * self.noise
            if init:
                axes.append((value, 0., sigma ** 2, 0., (450 * scale) ** 2))
            else:
                q = ((360 if i < 2 else 230) * scale) ** 2
                axes.append(self.step(self.axes[i], value, dt, sigma, q))
        self.samples = 1 if init else self.samples + 1
        self.axes = axes
        cx, cy, bw, bh = (a[0] for a in axes)
        def bounds(center, length, limit):
            length = min(limit, max(1, round(length)))
            low = min(limit - length, max(0, round(center - length / 2)))
            return low, low + length
        x1, x2 = bounds(cx, bw, width)
        y1, y2 = bounds(cy, bh, height)
        return x1, y1, x2, y2


def recovered_matches(frame, box, score, target, min_score):
    """仅在 NanoTrack 已恢复且当前外观与检测样本接近时跳过重放。"""
    if box is None or score is None or score < max(.80, min_score):
        return False
    if target.feature is None:
        return False
    feature = appearance(frame.image, xyxy(box))
    return feature is not None and appearance_distance(target.feature, feature) < .32


# 只在首次选人时工作，不改变 fusion_core 的 ID 分配或追踪代码。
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
        rows = rows[(rows[:, 4] >= .35) & np.isfinite(rows).all(axis=1)]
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
            keep = cv2.dnn.NMSBoxes(boxes, scores, .35, .5)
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
        }
        self.stamp = stamp
        pairs = [[i for i, (prev, _) in enumerate(self.previous)
                  if box_iou(prev, b) >= .32] for b, _, _ in found]
        current, winners = [], []
        for j, (box, score, k) in enumerate(found):
            links = pairs[j]
            arms = [deque(), deque()]
            if len(links) == 1 and sum(links[0] in a for a in pairs) == 1:
                arms = self.previous[links[0]][1]
            current.append((box, arms))
            width = math.hypot(float(k[5][0]-k[6][0]), float(k[5][1]-k[6][1]))
            if (min(k[5][2], k[6][2]) < .40 or width < .10*(box[3]-box[1])
                    or any(i != j and box_iou(box, b) > .38 for i,(b,_,_) in enumerate(found))):
                for points in arms:
                    points.clear()
                continue
            for side, points in enumerate(arms):
                # COCO 左右肩5/6、肘7/8、腕9/10。用肩宽归一化以减弱人的整体移动。
                shoulder, elbow, wrist = k[5+side], k[7+side], k[9+side]
                if (min(wrist[2], elbow[2]) < .45 or wrist[1] >= shoulder[1]
                        or wrist[1] >= elbow[1]):
                    points.clear()
                    continue
                offset = float(wrist[0]-shoulder[0]) / width
                points.append((stamp, offset))
                while points and stamp - points[0][0] > self.window:
                    points.popleft()
                swings = self.swings(points, self.span)
                self.debug["wave_points"] = max(self.debug["wave_points"], len(points))
                self.debug["wave_swings"] = max(self.debug["wave_swings"], swings)
                if len(points) < 5 or stamp - points[0][0] < tm.WAVE_MIN_DURATION:
                    continue
                # 保留原动作幅度、关键点阈值及三段相反方向行程的要求。
                if swings >= 3:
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


# 原始外参 T_body_camera，chest_rgb_optical -> base_link，平移单位 m。
# 方向计算仅使用旋转。相机光心的平移不能提供目标深度。
T_BODY_CAMERA = [[-0.01595867159870884, -0.03449898242015398, 0.9992773093655127, 0.05698907822029124],
                 [-0.9996102149164197, 0.02344694302952574, -0.015154507491818625, -0.010865672011884677],
                 [-0.02290718305584466, -0.9991296517842638, -0.03485971729520976, 0.03472284704286265],
                 [0.0, 0.0, 0.0, 1.0]]


class MoziBearing:
    """可选 --mozi-intrinsics JSON 文件，参数必须对应相同视场、方向和图像尺寸。
    size_wh=[宽,高], K=3x3, D=一维数组, model=opencv/fisheye/rectified。
    已经校正过图像时使用 rectified、校正后内参、D=[]。不自动猜测或缩放内参。
    """
    def __init__(self, filename):
        import numpy as np
        self.np = np
        cfg = json.loads(Path(filename).read_text(encoding='utf-8'))
        if not isinstance(cfg, dict) or any(cfg.get(k) is None for k in ('size_wh','K','model','D')):
            raise ValueError("Expected size_wh, K, model and D in --mozi-intrinsics")
        self.size = cfg['size_wh']
        self.model = cfg['model']
        self.k = np.array(cfg['K'],dtype=float)
        self.d = np.array(cfg['D'],dtype=float).reshape(-1)
        if (self.k.shape!=(3,3) or not np.isfinite(self.k).all() or not np.isfinite(self.d).all()
                or min(self.k[0,0],self.k[1,1])<=0 or not np.allclose(self.k[2],[0,0,1])
                or abs(np.linalg.det(self.k)) < 1e-10
                or self.d.size not in {'opencv':(4,5,8,12,14),'fisheye':(4,),'rectified':(0,)}.get(self.model,())):
            raise ValueError("Check K and D for opencv, fisheye or rectified input")
        self.inv_k = np.linalg.inv(self.k)
        self.rotation = np.array(T_BODY_CAMERA)[:3,:3]

    def angle(self, u, v):
        np = self.np
        if self.model == 'rectified':
            direction = self.inv_k @ [u,v,1.]
        else:
            fun = cv2.fisheye.undistortPoints if self.model=='fisheye' else cv2.undistortPoints
            x,y = fun(np.array([[[u,v]]],dtype=float),self.k,self.d).reshape(2)
            if not np.isfinite([x,y]).all() or max(abs(x),abs(y))>100:
                return None
            direction = [x,y,1.]
        x,y,_ = self.rotation @ direction
        if math.hypot(x,y)<1e-8:
            return None
        return round(math.atan2(y,x),6)


def follow_observation(frame, output_box, score, acquired, verified_at, suspect, calibration, now):
    """每个处理帧计算。只保留本地观测，不发送消息或运动指令。"""
    h,w = frame.image.shape[:2]
    if calibration is not None and calibration.size != [w,h]:
        raise ValueError(f"Calibration size {calibration.size} != actual {[w,h]}. Check orientation and crop.")
    if output_box is None:
        state = "lost" if acquired else "waiting"
    else:
        state = "uncertain" if suspect else "tracking"
    obs = dict(frame=frame.number, read_mono_s=round(frame.time,6), state=state,
               target_id=1 if acquired else None, valid=(state=="tracking"),
               center_px=None, ex_left=None, height_ratio=None, edge=None,
               track_score=None, verify_age_ms=None if verified_at is None else round((now-verified_at)*1000),
               processing_ms=round((now-frame.time)*1000,1),
               bearing_rad=None, distance_m=None, distance_valid=False)
    if state=="tracking":
        x1,y1,x2,y2 = output_box
        u,v = (x1+x2)/2, (y1+y2)/2
        obs.update(center_px=[u,v], ex_left=round(1.-2.*u/w,4),
                   height_ratio=round((y2-y1)/h,4),
                   edge=bool(x1<=1 or y1<=1 or x2>=w-1 or y2>=h-1),
                   track_score=round(float(score),3) if score is not None and math.isfinite(score) else None,
                   bearing_rad=calibration.angle(u,v) if calibration else None)
    return obs


def print_follow(obs):
    def show(value):
        return "-" if value is None else str(value)
    print("[follow] " + " ".join(f"{k}={show(v)}" for k,v in obs.items()), flush=True)


def run(args, on_result=None, kf_gap=tm.KF_MAX_GAP):
    calibration = MoziBearing(args.mozi_intrinsics) if args.mozi_intrinsics else None
    verified_at = last_output_state = None
    suspect = False
    next_output = 0.0
    cv2.setNumThreads(args.threads)
    detector = Detector(args.model, args.yolo_threads)
    gate = (WaveGate(args.pose_model, args.pose_threads, args.wave_span,
                     args.wave_gap, args.wave_window) if not args.no_wave else None)
    scanning = pose_job = False
    empty_since = None
    if gate is not None:
        print("Waiting for person, then raise one wrist above shoulder and wave sideways.", flush=True)
        print(f"Wave timing: max_gap={args.wave_gap:.2f}s, window={args.wave_window:.2f}s, "
              f"pose_threads={args.pose_threads}; minimum 5 samples / 3 swings", flush=True)
    cap = cv2.VideoCapture()
    pool = ThreadPoolExecutor(max_workers=1, initializer=prioritize_tracking, initargs=(args.yolo_nice,))
    web = None
    preview = None if args.headless else Preview()
    people = People()
    smoother = None if args.no_kalman else OutputKalman(args.kf_noise, kf_gap)
    print(f"Kalman={smoother is not None}, fast_replay={not args.legacy_replay}", flush=True)
    history = deque(maxlen=18)
    live_times, detection_times = deque(maxlen=25), deque(maxlen=6)
    pose_times = deque(maxlen=6)
    tracker = None
    future = sample = hint = last_yolo_frame = None
    next_detect = 0.0
    weak = missed = count = repairs = acquisitions = 0
    box = score = yolo_ms = None
    last_action = "waiting"
    highest = 0
    perf = None
    weak_since = None
    next_preview = 0.0
    try:
        read_frame = capture(args, cap)
        if not args.headless:
            web = ThreadingHTTPServer(("127.0.0.1", args.port), preview.handler())
            Thread(target=web.serve_forever, daemon=True).start()
            print(f"Fusion preview ready on http://127.0.0.1:{args.port}", flush=True)

        period = 1.0 / max(cap.get(cv2.CAP_PROP_FPS), 1) if args.video else 0
        perf = Performance(args.stats_every)
        while args.frames == 0 or count < args.frames:
            start = monotonic()
            image = read_frame(cap)
            if image is None or image.size == 0:
                if args.video and count:
                    break
                raise RuntimeError("No frame from camera")
            # 保留传感器视场，在旋转和追踪之前缩小，降低访存和预览开销。
            if args.half_res:
                image = cv2.resize(image, None, fx=.5, fy=.5, interpolation=cv2.INTER_LINEAR)
            # All consumers use the same upright image and pixel coordinates.
            if args.rotate:
                image = cv2.rotate(image, ROTATIONS[args.rotate])
            count += 1
            frame = Frame(count, monotonic(), image)
            if count == 1:
                print(f"Input: {image.shape[1]}x{image.shape[0]}, "
                      f"source={args.video or args.camera_backend}, rotate={args.rotate}, model={args.model}", flush=True)
            perf.add("read", (frame.time - start) * 1000)
            if not history or frame.time - history[-1].time >= tm.HISTORY_INTERVAL:
                history.append(frame)
                if future is None and not args.full_history:
                    trim_history(history)
                perf.peak_bytes = max(perf.peak_bytes, sum(f.image.nbytes for f in history))
            score = box = None
            track_ms = None
            restart_filter = False
            corrected = False
            if tracker is not None:
                t = monotonic()
                box, score = tracked_box(tracker, image, args.min_track_score)
                track_ms = round((monotonic() - t) * 1000, 1)
                perf.add("track", track_ms)
                if box is None:
                    weak += 1
                    if weak_since is None:
                        weak_since = frame.time
                    # Ask for verification early without queuing a second job.
                    if weak == 2 and args.loss_seconds > 0:
                        next_detect = 0.0
                    lost = (frame.time - weak_since >= args.loss_seconds
                            if args.loss_seconds > 0 else weak >= 4)
                    if lost:
                        tracker = None
                        weak, weak_since = 0, None
                        last_action = "nano-lost"
                        perf.event(last_action)
                        next_detect = 0.0
                else:
                    weak, weak_since = 0, None

            ready = future is not None and future.done()
            selecting = False
            if ready and pose_job:
                found, pose_ms = future.result()
                future = None
                ready = False
                perf.add("pose", pose_ms)
                perf.event("pose-sample")
                pose_times.append(monotonic())
                if gate.stamp is not None:
                    perf.add("pose_gap", (sample.time - gate.stamp) * 1000)
                age = monotonic() - sample.time
                if age > args.max_yolo_age:
                    gate.previous = []
                    gate.stamp = None
                    gate.debug = {}
                    chosen, last_action = None, "wave-stale"
                else:
                    chosen, last_action = gate.select(found, sample.time)
                # 每次 Pose 推理都更新右侧预览。负数只用于预览候选，
                # 不进入 People，不分配正式身份；真正锁定后才显示 ID 1。
                if preview is not None:
                    preview.put("yolo", sample, {
                        "frame": sample.number, "size": [sample.image.shape[1], sample.image.shape[0]],
                        "boxes": [[-(i+1), *b, round(conf, 2)]
                                  for i, (b, conf, _) in enumerate(found)],
                        "ms": round(pose_ms, 1), "phase": "pose",
                        "pose_fps": rate(pose_times), **gate.debug,
                    })
                if chosen is None:
                    perf.event(last_action)
                if args.trace:
                    print(json.dumps({"event": last_action, "people": len(found),
                                      "pose_ms": round(pose_ms,1), "frame": sample.number,
                                      "pose_fps": rate(pose_times),
                                      "age_ms": round(age*1000), **gate.debug}), flush=True)
                if chosen is None:
                    if not found:
                        if empty_since is None:
                            empty_since = sample.time
                        if sample.time - empty_since >= tm.WAVE_EMPTY_TIME:
                            scanning = False
                            next_detect = 0.
                    else:
                        empty_since = None
                    if not args.full_history:
                        trim_history(history)
                    sample = hint = None
                else:
                    # 只传入胜出的一个人，People 的首次编号就是 1。
                    chosen_box, conf, _ = chosen
                    obs = Observation(chosen_box, conf, appearance(sample.image, chosen_box))
                    observations, yolo_ms, stages = [obs], round(pose_ms,1), {}
                    selecting = ready = True
            if ready:
                if not selecting:
                    observations, yolo_ms, stages = future.result()
                future = None
                consumed = monotonic()
                age = consumed - sample.time
                if not selecting:
                    detection_times.append(consumed)
                    perf.yolos += 1
                    perf.add("age", age * 1000)
                    perf.add("yolo", yolo_ms)
                for key, value in stages.items():
                    perf.add(key, value)
                fresh = age <= args.max_yolo_age
                waiting = gate is not None and not selecting
                if waiting and fresh and observations:
                    scanning = True
                    next_detect = 0.
                    empty_since = None
                    gate.previous = []
                    gate.stamp = None
                    pose_times.clear()
                    detection_times.clear()
                    print("Person detected. Wave left-right repeatedly above shoulder.", flush=True)

                # 初次锁定前尚无已确认的跟随身份。每次有效的首次捕获
                # 都从新的 People 映射开始，避免 catch_up 失败后 ID 1
                # 成为长期残留的身份。成功捕获后绝不自动重置 People。
                if fresh and not waiting and acquisitions == 0:
                    people = People()
                assigned = (people.update(observations, sample.image.shape, hint)
                            if fresh and not waiting else {})
                highest = max(highest, len(assigned))
                last_yolo_frame = sample.number
                if preview is not None:
                    preview.put("yolo", sample, {
                        "frame": sample.number, "size": [sample.image.shape[1], sample.image.shape[0]],
                        "boxes": ([[number, *obs.box, round(obs.score, 2)] for number, obs in assigned.items()]
                                  if not waiting and fresh else
                                  [[-(i+1), *obs.box, round(obs.score, 2)]
                                   for i, obs in enumerate(observations)]),
                        "ms": yolo_ms, "phase": "pose" if selecting else "detect",
                    })
                target = assigned.get(1)
                if not fresh:
                    last_action = "yolo-stale"
                elif waiting:
                    last_action = "wave-wait" if scanning else "waiting"
                elif target is None:
                    missed += 1
                    last_action = "yolo-miss"
                    if missed >= 2:
                        # Allow one immediate retry when dropping an active track.
                        # Repeated empty results must still obey the search interval.
                        if tracker is not None:
                            next_detect = 0.0
                        tracker = box = None
                        weak, weak_since = 0, None
                else:
                    missed = 0
                    # 提交时没有框，返回时却已恢复。只有单人且外观一致才省掉重放。
                    # 多人、低分、外观冲突、首次捕获、当前丢失均走原有 catch_up。
                    skip_replay = False
                    if (not args.legacy_replay and tracker is not None and box is not None
                            and hint is None and len(observations) == 1):
                        checked = monotonic()
                        skip_replay = recovered_matches(frame, box, score, target, args.min_track_score)
                        perf.add("replay_check", (monotonic() - checked) * 1000)
                    if skip_replay:
                        last_action = "yolo-confirm"
                        perf.event("replay-skipped")
                    elif tracker is None or box is None or hint is None:
                        perf.event("replay-run")
                        before_replay = monotonic()
                        trial, recovered = catch_up(sample, target, history, frame, args.min_track_score)
                        perf.add("catch_up", (monotonic() - before_replay) * 1000)
                        if trial is not None:
                            tracker, box, weak = trial, recovered, 0
                            weak_since = None
                            acquisitions += 1
                            restart_filter = True
                            last_action = "yolo-acquire"
                        else:
                            last_action = "catch-up-miss"
                            if acquisitions == 0:
                                perf.event("initial-acquire-retry")
                            next_detect = min(next_detect, sample.time + args.interval)
                    else:
                        overlap = box_iou(hint, target.box)
                        if .18 <= overlap < .78:
                            adjusted = warp_box(target.box, hint, xyxy(box), image.shape)
                            if adjusted is not None:
                                tracker, box = start_tracker(image, adjusted), adjusted
                                repairs += 1
                                corrected = True
                                last_action = "yolo-correct"
                            else:
                                last_action = "warp-rejected"
                        else:
                            last_action = "yolo-confirm" if overlap >= .78 else "keep-nano"
                if selecting:
                    if restart_filter:
                        print("Wave locked: ID 1. Pose inference stopped.", flush=True)
                        perf.event("wave-locked")
                        gate = None
                        scanning = False
                        next_detect = frame.time + args.locked_interval
                    else:
                        # 旧帧追赶失败时不能留下半初始化的 ID 1。
                        people = People()
                        gate.previous = []
                        gate.stamp = None
                        next_detect = 0.
                        print("Lock failed. Wave again.", flush=True)
                if last_action in ("yolo-acquire", "yolo-confirm", "yolo-correct"):
                    verified_at = sample.time
                    suspect = False
                elif last_action in ("yolo-miss", "keep-nano", "warp-rejected", "catch-up-miss"):
                    suspect = True
                perf.event(last_action)
                if args.trace:
                    print(json.dumps({"event": last_action, "frame": count, "yolo_frame": last_yolo_frame,
                                      "age_ms": round(age * 1000), "ids": list(assigned), "yolo_ms": yolo_ms}), flush=True)

                sample = hint = None
                if not args.full_history:
                    trim_history(history)

            if future is None and frame.time >= next_detect:
                sample, hint = frame, xyxy(box) if box is not None else None
                pose_job = scanning and gate is not None
                if pose_job:
                    future = pool.submit(gate.infer, sample)
                    interval = 1 / args.pose_fps
                else:
                    future = pool.submit(detect, detector, sample, args.confidence)
                    interval = args.locked_interval if box is not None else args.interval
                next_detect = frame.time + interval
            # 输出与跟踪状态分离，避免滤波结果再次反馈给身份匹配和跟踪校正。
            raw_box = tuple(map(int, xyxy(box))) if box is not None else None
            if smoother is None:
                output_box = raw_box
            else:
                kf_start = monotonic()
                output_box = smoother.update(box, frame.time, image.shape,
                                             restart_filter or tracker is None or (on_result is not None and corrected))
                perf.add("kf", (monotonic() - kf_start) * 1000)
            # 只观察最终结果，不修改跟踪器，也不受网页预览限帧影响。
            output_time = monotonic()
            obs = follow_observation(frame, output_box, None if restart_filter or corrected else score,
                                     acquisitions, verified_at, suspect, calibration, output_time)
            if on_result is not None:
                # 只发布真实帧快照，预测线程不持有滤波器、图像或跟踪器的引用。
                if smoother is not None and tracker is None:
                    smoother.reset()
                motion = None
                if smoother is not None and smoother.samples >= 2:
                    motion = tuple((float(a[0]), float(a[1])) for a in smoother.axes)
                obs.update(read_ms=round((frame.time-start)*1000, 1), track_ms=track_ms)
                on_result(obs, raw_box, output_box, (image.shape[1], image.shape[0]), motion)
            elif obs["state"] != last_output_state or output_time >= next_output:
                print_follow(obs)
                last_output_state = obs["state"]
                next_output = output_time + (1 / args.follow_hz if args.follow_hz else 0.)
            if args.trace_boxes:
                print(json.dumps({"kind": "box", "frame": count,
                                  "time_s": round(frame.time - perf.start, 5),
                                  "raw_box": raw_box, "box": output_box}), flush=True)
            perf.add("work", (monotonic() - frame.time) * 1000)
            if period:
                sleep(max(0, period - (monotonic() - start)))
            now = monotonic()
            if live_times:
                perf.add("gap", (now - live_times[-1]) * 1000)
            live_times.append(now)
            perf.frames = count
            if box is not None:
                perf.tracked += 1
                if perf.first is None:
                    perf.first = round((now - perf.start) * 1000)
            perf.report()
            if preview is None or now < next_preview:
                continue
            if args.preview_fps:
                next_preview = now + 1.0 / args.preview_fps
            status = "tracking" if box is not None else ("lost" if acquisitions else "waiting")
            data = {
                "frame": count, "size": [image.shape[1], image.shape[0]], "target": 1,
                "box": output_box, "raw_box": raw_box, "status": status, "event": last_action,
                "score": round(score, 3) if score is not None else None,
                "track_ms": track_ms, "fps": rate(live_times),
                "yolo_fps": 0.0 if scanning else rate(detection_times),
                "pose_fps": rate(pose_times) if scanning else None,
                "phase": "pose" if scanning else "detect",
                "yolo_frame": last_yolo_frame, "yolo_ms": yolo_ms,
                "repairs": repairs, "acquisitions": acquisitions,
            }
            preview.put("live", frame, data)
    except KeyboardInterrupt:
        pass
    finally:
        if perf is not None and perf.frames:
            perf.report(final=True)
        cap.release()
        if web is not None:
            web.shutdown()
            web.server_close()
        pool.shutdown()
    print(json.dumps({"frames": count, "most_ids": highest, "fps": rate(live_times),
                      "yolo_fps": rate(detection_times), "repairs": repairs,
                      "acquisitions": acquisitions, "last_yolo_ms": yolo_ms}), flush=True)


def main(on_result=None, kf_gap=tm.KF_MAX_GAP, *, before_run=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera-backend", choices=("local", "mozi"), default="local",
                        help="Local USB/webcam or Mozi CSI capture; --video overrides both.")
    parser.add_argument("--camera", type=int,
                        help="Camera index (default: 0 for local, 1 for Mozi).")
    parser.add_argument("--size", "--preview-size", type=parse_size, help="Capture WxH before orientation correction (Mozi: 1600x1200 to 1200x1600)")
    parser.add_argument("--half-res", action="store_true",
                        help="Process at half capture width and height before rotation; preserves field of view.")
    parser.add_argument("--width", type=int)
    parser.add_argument("--height", type=int)
    parser.add_argument("--camera-fps", type=int, help="Capture FPS (local 30, Mozi 15, 0 for driver default)")
    parser.add_argument("--preview-fps", type=float, default=tm.NATIVE_PREVIEW_HZ, help="Live web preview limit only, 0 for unlimited")
    parser.add_argument("--loss-seconds", type=float, default=tm.TRACK_LOSS_TIME,
                        help="Continuous weak track duration before reset. 0 restores legacy 4-frame rule.")
    parser.add_argument("--full-history", action="store_true", help="Keep the original 18-frame rolling history even between detections")
    parser.add_argument("--stats-every", type=float, default=tm.STATS_INTERVAL, help="Seconds between reports. 0 for final only")
    parser.add_argument("--rotate", type=int, choices=(0, 90, 180, 270), default=0,
                        help="Clockwise degrees before tracking. 90/270 select portrait YOLO unless --model is set.")
    parser.add_argument("--model", type=Path, help="Override the automatic YOLO model selection.")
    parser.add_argument("--video", type=Path)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--yolo-threads", type=int, default=1)
    parser.add_argument("--pose-threads", type=int,
                        help="Pose ORT threads, defaults to --yolo-threads; tune independently")
    parser.add_argument("--yolo-nice", type=int, default=7, help="Linux scheduler priority reduction for the YOLO worker.")
    parser.add_argument("--interval", type=float, default=tm.YOLO_INTERVAL, help="YOLO interval while looking for target 1.")
    parser.add_argument("--locked-interval", type=float, default=tm.YOLO_LOCKED_INTERVAL, help="YOLO interval while NanoTrack has a valid box.")
    parser.add_argument("--max-yolo-age", type=float, default=tm.YOLO_MAX_AGE)
    parser.add_argument("--confidence", type=float, default=.40)
    parser.add_argument("--min-track-score", type=float, default=.70)
    parser.add_argument("--frames", type=int, default=0)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--trace", action="store_true", help="Print one JSON line for each YOLO result.")
    parser.add_argument("--no-kalman", action="store_true", help="Output unfiltered boxes.")
    parser.add_argument("--kf-noise", type=float, default=1.0,
                        help="Measurement noise multiplier, 0.1 to 10. Higher is smoother with more lag.")
    parser.add_argument("--legacy-replay", action="store_true", help="Use original catch-up policy.")
    parser.add_argument("--trace-boxes", action="store_true",
                        help="Print raw and output xyxy per frame, including headless. Costs I/O.")
    parser.add_argument("--pose-model", type=Path, default=MODELS / "yolov8n-pose.onnx")
    parser.add_argument("--no-wave", action="store_true", help="Original leftmost target selection")
    parser.add_argument("--pose-fps", type=float, default=tm.POSE_HZ, help="Maximum sampling rate while selecting")
    parser.add_argument("--wave-span", type=float, default=.32, help="Min movement in shoulder widths")
    parser.add_argument("--wave-gap", type=float,
                        help="Max valid adjacent pose sample gap (Mozi 1.5s, local 0.7s)")
    parser.add_argument("--wave-window", type=float,
                        help="Wave motion history duration (Mozi 6.0s, local 2.8s)")
    parser.add_argument("--follow-hz",type=float,default=tm.FOLLOW_LOG_HZ,
                        help="Console output Hz; 0 prints every processed frame. State changes print immediately.")
    parser.add_argument("--mozi-intrinsics",type=Path,help="Optional matching chest camera calibration JSON")
    args = parser.parse_args()
    if args.model is None:
        args.model = MODELS / default_model_name(args.rotate)
    if args.pose_threads is None:
        args.pose_threads = args.yolo_threads
    if args.wave_gap is None:
        args.wave_gap = tm.WAVE_GAP_MOZI if args.camera_backend == "mozi" else tm.WAVE_GAP_LOCAL
    if args.wave_window is None:
        args.wave_window = tm.WAVE_WINDOW_MOZI if args.camera_backend == "mozi" else tm.WAVE_WINDOW_LOCAL
    if not (math.isfinite(args.wave_gap) and math.isfinite(args.wave_window)
            and .1 <= args.wave_gap <= 5.0 and 1.0 <= args.wave_window <= 15.0
            and args.wave_window >= args.wave_gap and args.pose_threads >= 1):
        parser.error("Expected wave-gap 0.1..5s, wave-window 1..15s >= wave-gap, pose-threads >=1")
    if not math.isfinite(args.follow_hz) or args.follow_hz<0:
        parser.error("--follow-hz must be finite and nonnegative")
    if args.half_res and args.mozi_intrinsics:
        parser.error("--half-res is incompatible with full-resolution intrinsics")
    if args.mozi_intrinsics and args.camera_backend!="mozi" and not args.video:
        parser.error("Built-in extrinsics are for Mozi chest RGB only. Omit --mozi-intrinsics on a local webcam.")
    if not (2 <= args.pose_fps <= 60 and .1 <= args.wave_span <= 2):
        parser.error("Expected pose-fps 2..60 and wave-span 0.1..2")
    if not .1 <= args.kf_noise <= 10:
        parser.error("--kf-noise must be between 0.1 and 10")
    if args.size and (args.width is not None or args.height is not None):
        parser.error("--size cannot be combined with --width or --height")
    if args.size:
        args.width, args.height = args.size
    else:
        args.width = 1600 if args.width is None else args.width
        args.height = 1200 if args.height is None else args.height
    if args.camera_fps is None:
        args.camera_fps = tm.CAMERA_HZ_LOCAL if args.camera_backend == "local" else tm.CAMERA_HZ_MOZI
    if not all(math.isfinite(x) and x >= 0 for x in
               (args.loss_seconds, args.preview_fps, args.stats_every)):
        parser.error("Timing values must be finite and non-negative")
    if args.camera is None:
        args.camera = 0 if args.camera_backend == "local" else 1
    if (args.camera < 0 or min(args.width, args.height) < 1
            or min(args.threads, args.yolo_threads) < 1 or not 0 <= args.camera_fps <= 60 or args.frames < 0 or not 1 <= args.port <= 65535
            or not 0 <= args.yolo_nice <= 19 or not args.interval >= .1 or not args.locked_interval >= .1 or not args.max_yolo_age > 0
            or not 0 < args.confidence <= 1 or not 0 < args.min_track_score <= 1):
        parser.error("Invalid port, model thresholds, frame limit, threads or timing.")
    if before_run is not None:
        before_run()  # 所有命令行参数校验通过后，才允许上层准备硬件。
    try:
        run(args, on_result, kf_gap)
    except KeyboardInterrupt:
        pass
    except (OSError, RuntimeError, ValueError, cv2.error) as exc:
        parser.exit(1, f"Fusion: {exc}\n")


if __name__ == "__main__":
    main()
 