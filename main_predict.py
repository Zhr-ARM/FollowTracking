#!/usr/bin/env python3
"""Wave to select ID 1. YOLO + NanoTrack (Mozi timing adaptation). Put this file beside demo.py and fusion_core.py.

Local USB: python main_predict.py --camera-backend local --port 8766
Mozi CSI:  python3 main_predict.py --camera-backend mozi --port 8766
Replay:    python3 main_predict.py --video test.mp4 --headless --trace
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
from time import monotonic, sleep, process_time
from urllib.parse import urlsplit

import cv2
import src.timing as tm
from src.cpu import add_args, configure_cpus, pin, pose_helper

HERE = Path(__file__).resolve().parent
MODELS = HERE / "models"

from demo import start_tracker
from fusion_core import (Observation, TrackGuard, appearance, match_target,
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
        # 新增：性能监控
        self.last_cpu = process_time()
        self.last_frames = 0
        self.last_yolos = 0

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

                # ========== 性能监控 ==========
        dt = max(now - self.last, 1e-6)
        cpu_now = process_time()

        # 当前进程 CPU 占用率
        cpu = (cpu_now - self.last_cpu) / dt * 100

        # 当前周期实际帧率
        fps = (self.frames - self.last_frames) / dt
        yolo_fps = (self.yolos - self.last_yolos) / dt

        # 内存占用和线程数量
        memory = peak_memory = threads = 0
        try:
            with open("/proc/self/status") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        memory = int(line.split()[1]) / 1024
                    elif line.startswith("VmHWM:"):
                        peak_memory = int(line.split()[1]) / 1024
                    elif line.startswith("Threads:"):
                        threads = int(line.split()[1])
        except OSError:
            pass

        # 更新统计基准
        self.last_cpu = cpu_now
        self.last_frames = self.frames
        self.last_yolos = self.yolos

        # 单独打印性能信息
        print(
            f"[PERF] CPU={cpu:.1f}% | "
            f"RAM={memory:.1f}MiB | "
            f"Peak={peak_memory:.1f}MiB | "
            f"Threads={threads} | "
            f"FPS={fps:.1f} | "
            f"YOLO={yolo_fps:.2f}Hz",
            file=sys.stderr,
            flush=True
        )
        # ==============================
        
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
        from camera import list_cameras, open_camera
        cameras = list_cameras()
        if args.camera not in cameras:
            raise RuntimeError(f"Available camera IDs: {list(cameras)}")
        camera_cap = CaptureRate(cap, args.camera_fps) if args.camera_fps else cap
        open_camera(camera_cap, cameras[args.camera], (args.width, args.height),
                    crop=True, low_latency=True, source=f"{args.width}x{args.height}")
    return read_opencv_frame



@dataclass
class Frame:
    number: int
    time: float
    image: object


def rate(times):
    return round((len(times) - 1) / (times[-1] - times[0]), 2) if len(times) > 1 else None


def detect(detector, frame, confidence, with_appearance=True):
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
    observations = [Observation(d.box, d.score, appearance(frame.image, d.box) if with_appearance else None)
                    for d in detections]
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


def prioritize_tracking(nice, cpus):
    pin(cpus)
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
    """用预测约束 NanoTrack 的输出，绝不把预测写入跟踪器或模板。

    x/y 表示中心，w/h 表示框尺寸。采用连续白噪声加速度模型，
    跟随模式按结果到达间隔离散化。噪声是起始经验值，可用 --kf-noise 调节。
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
        pred = x + dt * v
        err = z - pred
        # A single large innovation should not become the next velocity.
        # Bound the penalty so sustained real motion can still move the filter.
        r = sigma * sigma
        r *= min(6., max(1., err*err / (6.25 * (a+r))))
        s = a + r
        k0, k1 = a / s, b / s
        return (pred + k0 * err, v + k1 * err, r * k0, r * k1,
                max(0.0, c - k1 * b))

    def near_prediction(self, box, stamp, shape):
        """Allow one suspect size measurement near the predicted person to be skipped."""
        if self.samples < 2 or self.size != (shape[1], shape[0]):
            return False
        dt = stamp - self.t
        if not 0 < dt < min(tm.KF_JUMP_WINDOW, self.max_gap):
            return False
        x, y, w, h = box
        cx, cy, bw, bh = (a[0] + a[1]*dt for a in self.axes)
        return (abs(x+w/2-cx) < .32*bw and abs(y+h/2-cy) < .23*bh
                and .55*bw < w < 1.65*bw and .60*bh < h < 1.50*bh)

    def update(self, box, stamp, shape, restart=False):
        if restart:
            self.reset()
        if box is None:
            # 预测仅由发布端按真实帧时间计算，漏帧不更新 KF。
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
            sigma = (13 if i < 2 else 22) * scale * self.noise
            if init:
                axes.append((value, 0., sigma ** 2, 0., ((160 if i < 2 else 70) * scale) ** 2))
            else:
                q = ((245 if i < 2 else 105) * scale) ** 2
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


POSE_CONFIDENCE = .35
WAVE_SWINGS = 1
WAVE_POINTS = 2


def tracking_result(tracker, image, threshold):
    """Read NanoTrack once. A weak rectangle is for the preview only."""
    rect, score = tracked_box(tracker, image, -math.inf)
    if rect is None or score is None or not math.isfinite(score):
        return None, None, None
    return (rect if score >= threshold else None), score, tuple(map(int, xyxy(rect)))


class ArmHistory(deque):
    missed = False

    def miss(self, stamp, limit):
        # Keep one uncertain sample out of the measurements. Never invent a point.
        if self.missed or (self and stamp - self[-1][0] > limit):
            self.clear()
        self.missed = True


def build_gate(args):
    def create(threads):
        return WaveGate(args.pose_model, threads, args.wave_span,
                        args.wave_gap, args.wave_window)

    helper = pose_helper(args)
    if not helper:
        return create(args.pose_threads)

    def create_boosted():
        # ORT's single auxiliary thread inherits this temporary creator's
        # low priority and CPU 0. The calling inference worker stays on CPU 1.
        prioritize_tracking(10, helper)
        return create(2)

    try:
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="pose-init") as pool:
            gate = pool.submit(create_boosted).result()
        print("[pose] CPU 1 + low-priority helper on CPU 0", file=sys.stderr)
        return gate
    except (OSError, RuntimeError) as exc:
        print(f"[pose] single thread fallback: {exc}", file=sys.stderr)
        return create(1)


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


def follow_observation(frame, output_box, score, acquired, verified_at, calibration, now):
    """每个处理帧计算。只保留本地观测，不发送消息或运动指令。"""
    h,w = frame.image.shape[:2]
    if calibration is not None and calibration.size != [w,h]:
        raise ValueError(f"Calibration size {calibration.size} != actual {[w,h]}. Check orientation and crop.")
    if output_box is None:
        state = "lost" if acquired else "waiting"
    else:
        state = "tracking"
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


def prepare_models(args):
    """Do the blocking ORT session construction before starting live control."""
    cv2.setNumThreads(args.threads)
    inference = getattr(args, 'cpu_plan', {}).get('inference')
    # ORT workers inherit the creator's mask at session construction.
    restore = os.sched_getaffinity(0) if inference else None
    try:
        pin(inference)
        detector = Detector(args.model, args.yolo_threads)
        gate = build_gate(args) if not args.no_wave else None
    finally:
        pin(restore)
    return detector, gate


def detect_for_follow(detector, sample, confidence, target, hint, measure, largest=False, trace=None):
    """Deliver a matched detection even when the camera is blocked in read()."""
    observations, elapsed, stages = detect(detector, sample, confidence, not largest)
    if largest:
        def area(person):
            left, top, right, bottom = person.box
            return (right-left) * (bottom-top)
        match = max(observations, key=area, default=None)
    else:
        match = match_target(observations, target, hint, sample.image.shape)
    if match is not None:
        measure('yolo', sample, match.box)
    if trace:
        trace('yolo', frame=sample.number, ms=elapsed, count=len(observations),
              box=list(map(int, match.box)) if match is not None else None,
              score=round(float(match.score), 3) if match is not None else None,
              candidates=[[*map(int, o.box), round(float(o.score), 3)] for o in observations[:8]])
    return observations, elapsed, stages, match


def run(args, on_result=None, kf_gap=tm.KF_MAX_GAP, preview_class=Preview, measure=None,
        switch_tracking=None, trace=None):
    calibration = MoziBearing(args.mozi_intrinsics) if args.mozi_intrinsics else None
    # Standalone main_predict retains its original --no-wave selection.
    largest = measure is not None and args.no_wave
    verified_at = last_output_state = None
    next_output = 0.0
    inference = getattr(args, 'cpu_plan', {}).get('inference')
    # Transfer ownership. Retaining the tuple would keep the Pose helper alive.
    detector, gate = vars(args).pop('_prepared_models', None) or prepare_models(args)
    if gate is not None:
        print("Raise one wrist above shoulder and wave sideways.", flush=True)
    cap = cv2.VideoCapture()
    pool = ThreadPoolExecutor(max_workers=1, initializer=prioritize_tracking,
                              initargs=(args.yolo_nice, inference), thread_name_prefix="vision-infer")
    web = None
    preview = None if args.headless else preview_class()
    target = None
    guard = TrackGuard()
    skipped_jump = False
    wave_selected_at = None
    smoother = None if args.no_kalman or measure is not None else OutputKalman(args.kf_noise, kf_gap)
    # 仅在推理期间保存稀疏的回放帧。淘汰旧图像不影响目标或追踪器。
    history = deque(maxlen=18)
    live_times, detection_times = deque(maxlen=25), deque(maxlen=6)
    pose_times = deque(maxlen=6)
    tracker = None
    future = sample = hint = last_yolo_frame = None
    next_detect = 0.0
    count = repairs = acquisitions = 0
    box = score = yolo_ms = None
    last_action = "waiting"
    highest = 0
    perf = None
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
                if args.video:
                    if not count:
                        raise RuntimeError("No frame from video")
                    break
                # 暂时取不到图时继续读，KF 独立发布，不等待相机。
                sleep(1 / (args.camera_fps or 30))
                continue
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
            # Switch only between jobs. Discard the completed job, its replay
            # frames and the old tracker before accepting a new target.
            if switch_tracking and (future is None or future.done()):
                mode = switch_tracking()
                if mode is not None:
                    largest = args.no_wave = mode == 'largest'
                    future = sample = hint = target = tracker = None
                    verified_at = wave_selected_at = last_yolo_frame = None
                    guard = TrackGuard()
                    skipped_jump = False
                    history.clear()
                    if preview is not None:
                        with preview.lock:
                            preview.frames.pop('yolo', None)
                    gate = None if largest else build_gate(args)
                    next_detect = 0.
                    last_action = 'waiting'
            if future is not None and (not history or frame.time - history[-1].time >= tm.HISTORY_INTERVAL):
                history.append(frame)
                perf.peak_bytes = max(perf.peak_bytes, sum(f.image.nbytes for f in history))
            score = box = preview_box = None
            kf_miss = False
            was_blocked = guard.blocked
            track_ms = None
            restart_filter = False
            if tracker is not None:
                t = monotonic()
                box, score, preview_box = tracking_result(tracker, image, args.min_track_score)
                track_ms = round((monotonic() - t) * 1000, 1)
                perf.add("track", track_ms)
                if box is None:
                    # 保留 NanoTrack，下一帧仍可恢复；同时立即请求 YOLO 找回。
                    next_detect = 0.
                    guard.next_check = 0.
                    kf_miss = True
                elif not largest:
                    # Suppress one bad scale reading without changing the native
                    # tracker. A second jump or any identity conflict stays blocked.
                    if (not guard.blocked and not skipped_jump and not guard.plausible(box)
                            and (measure is not None or (smoother is not None
                                 and smoother.near_prediction(box, frame.time, image.shape)))
                            and guard.matches(target, frame, box)):
                        skipped_jump = kf_miss = True
                        guard.next_check = 0.
                    else:
                        guard.check(target, frame, box)
                        skipped_jump = False

            # Publish the actual track before detector replay or template repair.
            # Replay of an old detection must not count as a second measurement.
            accepted = box is not None and not guard.blocked and not kf_miss
            if measure is not None and accepted:
                measure('track', frame, xyxy(box), track_ms)
            if trace and tracker is not None:
                trace('nanotrack', frame=count, ms=track_ms, box=preview_box, score=score,
                      accepted=accepted, blocked=guard.blocked or None)

            if future is not None and future.done():
                age = monotonic() - sample.time
                last_yolo_frame = sample.number
                selecting = gate is not None
                if gate is not None:
                    found, yolo_ms = future.result()
                    pose_times.append(monotonic())
                    perf.add("pose", yolo_ms)
                    chosen, last_action = gate.select(found, sample.time)
                    boxes = [[-(i+1), *b, round(conf, 2)] for i, (b, conf, _) in enumerate(found)]
                    if args.trace:
                        print(json.dumps(dict(event=last_action, frame=sample.number,
                                              people=len(found), **gate.debug)), flush=True)
                    if chosen is not None:
                        b, conf, _ = chosen
                        wave_selected_at = monotonic()
                        target = Observation(b, conf, appearance(sample.image, b)).lock()
                        if measure is not None:
                            measure('yolo', sample, b)
                        print("Wave locked: ID 1. Pose inference stopped.", flush=True)
                    if trace:
                        trace('pose', frame=sample.number, ms=yolo_ms, count=len(found), action=last_action,
                              box=list(map(int, chosen[0])) if chosen is not None else None)
                    match = target
                else:
                    if measure is None:
                        observations, yolo_ms, stages = future.result()
                        match = match_target(observations, target, None if guard.blocked else hint,
                                             sample.image.shape)
                    else:
                        observations, yolo_ms, stages, match = future.result()
                    detection_times.append(monotonic())
                    perf.yolos += 1
                    perf.add("age", age * 1000)
                    perf.add("yolo", yolo_ms)
                    for key, value in stages.items():
                        perf.add(key, value)
                    if guard.blocked:
                        hint = None
                    if target is not None and match is None:
                        guard.missed(observations)
                    boxes = [[1 if obs is match else -(i+1), *obs.box, round(obs.score, 2)]
                             for i, obs in enumerate(observations)]
                    last_action = "yolo-miss" if target else "waiting"

                highest = max(highest, len(boxes))
                if preview is not None:
                    preview.put("yolo", sample, {
                        "frame": sample.number, "size": [sample.image.shape[1], sample.image.shape[0]],
                        "boxes": boxes, "ms": round(yolo_ms, 1),
                        "detection_threshold": POSE_CONFIDENCE if gate else args.confidence,
                        "track_threshold": args.min_track_score,
                        "ready_time": monotonic(),
                        "phase": "pose" if gate else "detect",
                        **(gate.debug if gate else {}),
                    })
                # Keep the NanoTrack instance for preview; only verified boxes reach KF.
                if match is not None:
                    gate = None
                    if largest:
                        target = match
                    elif target is None and measure is not None:
                        # Keep the same person even when tracker initialization fails.
                        target = match.lock()
                    overlap = box_iou(hint, match.box) if hint else 0.
                    if box is None or overlap < .18:
                        before_replay = monotonic()
                        trial, recovered = catch_up(sample, match, history, frame,
                                                    args.min_track_score, wave=selecting,
                                                    target=None if largest else target)
                        perf.add("catch_up", (monotonic() - before_replay) * 1000)
                        if trial is not None:
                            tracker, box = trial, recovered
                            acquisitions += 1
                            restart_filter = True
                            last_action = "yolo-acquire"
                            if wave_selected_at is not None:
                                perf.add("wave_to_track", (monotonic()-wave_selected_at)*1000)
                                wave_selected_at = None
                        else:
                            last_action = "catch-up-miss"
                            if largest:
                                tracker = box = None
                            else:
                                guard.blocked = last_action
                            if box is None:
                                next_detect = 0.
                    elif overlap < .78:
                        adjusted = warp_box(match.box, hint, xyxy(box), image.shape)
                        if adjusted is not None and (largest or guard.matches(target, frame, adjusted)):
                            tracker, box = start_tracker(image, adjusted), adjusted
                            repairs += 1
                            restart_filter = True
                            last_action = "yolo-correct"
                        else:
                            guard.blocked = last_action = "id-correction-rejected"
                    else:
                        last_action = "yolo-confirm"
                        if not largest and not guard.matches(target, frame, box):
                            guard.blocked = last_action = "id-confirm-rejected"

                    if restart_filter or last_action == "yolo-confirm":
                        if not largest:
                            if target is None or target.feature is None:
                                target = match.lock()
                            else:
                                target.confirm(match, trusted=last_action == "yolo-confirm" and len(boxes) == 1)
                        guard.confirmed(box, frame.time)
                        verified_at = sample.time
                        next_detect = sample.time + (args.interval if largest else args.locked_interval)
                if guard.blocked:
                    last_action = guard.blocked
                perf.event(last_action)
                if args.trace and gate is None:
                    print(json.dumps(dict(event=last_action, frame=count, yolo_frame=last_yolo_frame,
                                          age_ms=round(age * 1000), yolo_ms=yolo_ms)), flush=True)
                future = sample = hint = None
                history.clear()

            if future is None and frame.time >= next_detect:
                sample, hint = frame, xyxy(box) if box is not None and not guard.blocked else None
                if gate is not None:
                    future = pool.submit(gate.infer, sample)
                    interval = 1 / args.pose_fps
                else:
                    if measure is None:
                        future = pool.submit(detect, detector, sample, args.confidence)
                    else:
                        # Only this thread changes target, after this future completes.
                        future = pool.submit(detect_for_follow, detector, sample, args.confidence,
                                             target, hint, measure, largest, trace)
                    interval = args.locked_interval if box is not None and not largest else args.interval
                next_detect = frame.time + interval
            if guard.blocked:
                last_action = guard.blocked
                box = None
            if restart_filter:
                skipped_jump = False
            elif kf_miss:
                # Never feed the KF replacement to NanoTrack or YOLO association.
                box = None
            # Same-person YOLO corrections are measurements, not new targets.
            # Only a genuine acquisition or a discontinuity restarts the KF.
            raw_box = tuple(map(int, xyxy(box))) if box is not None else None
            if smoother is None:
                output_box = raw_box
            else:
                kf_start = monotonic()
                reset_kf = (restart_filter and last_action == "yolo-acquire"
                            and (was_blocked or not smoother.near_prediction(box, frame.time, image.shape)))
                output_box = smoother.update(box, frame.time, image.shape, reset_kf)
                perf.add("kf", (monotonic() - kf_start) * 1000)
            # 只观察最终结果，不修改跟踪器，也不受网页预览限帧影响。
            output_time = monotonic()
            obs = follow_observation(frame, output_box, None if restart_filter else score,
                                     target is not None, verified_at, calibration, output_time)
            if on_result is not None:
                obs['kf_miss'] = bool(kf_miss and not guard.blocked and box is None
                                      and smoother is not None and smoother.samples >= 2)
                obs['blocked'] = guard.blocked
                if obs['kf_miss'] and preview_box:
                    obs['candidate_height'] = (preview_box[3]-preview_box[1]) / image.shape[0]
                # 只发布真实帧快照，预测线程不持有滤波器、图像或跟踪器的引用。
                motion = None
                if smoother is not None and smoother.samples >= 2 and output_box is not None:
                    motion = tuple((float(a[0]), float(a[1])) for a in smoother.axes)
                obs.update(read_ms=round((frame.time-start)*1000, 1), track_ms=track_ms)
                on_result(obs, raw_box, output_box, (image.shape[1], image.shape[0]), motion)
            elif measure is None and (obs["state"] != last_output_state or output_time >= next_output):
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
            data = {
                "frame": count, "size": [image.shape[1], image.shape[0]], "target": 1,
                "box": output_box, "raw_box": raw_box, "status": obs["state"], "event": last_action,
                "preview_box": raw_box if restart_filter else preview_box,
                "score": score if not restart_filter else None,
                "track_threshold": args.min_track_score,
                "detection_threshold": POSE_CONFIDENCE if gate else args.confidence,
                "track_ms": track_ms, "fps": rate(live_times),
                "yolo_fps": 0.0 if gate else rate(detection_times),
                "pose_fps": rate(pose_times) if gate else None,
                "phase": "pose" if gate else "detect",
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


def argument_parser(description=__doc__):
    parser = argparse.ArgumentParser(description=description, allow_abbrev=False)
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
    parser.add_argument("--stats-every", type=float, default=tm.STATS_INTERVAL, help="Seconds between reports. 0 for final only")
    parser.add_argument("--rotate", type=int, choices=(0, 90, 180, 270), default=0,
                        help="Clockwise degrees before tracking. 90/270 select portrait YOLO unless --model is set.")
    parser.add_argument("--model", type=Path, help="Override the automatic YOLO model selection.")
    parser.add_argument("--video", type=Path)
    parser.add_argument("--port", type=int, default=8765)
    add_args(parser)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--yolo-threads", type=int, default=1)
    parser.add_argument("--pose-threads", type=int,
                        help="Set a fixed Pose thread count. Mozi auto adds a low-priority helper during selection only. Use 1 to disable.")
    parser.add_argument("--yolo-nice", type=int, default=None, help="Linux scheduler priority reduction for the YOLO worker.")
    parser.add_argument("--interval", type=float, default=tm.YOLO_INTERVAL, help="YOLO interval while looking for target 1.")
    parser.add_argument("--locked-interval", type=float, default=tm.YOLO_LOCKED_INTERVAL, help="YOLO interval while NanoTrack has a valid box.")
    parser.add_argument("--confidence", type=float, default=.40)
    parser.add_argument("--min-track-score", type=float, default=.70)
    parser.add_argument("--frames", type=int, default=0)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--trace", "--wave-debug", action="store_true", help="Print one JSON line for each YOLO result.")
    parser.add_argument("--no-kalman", action="store_true", help="Output unfiltered boxes.")
    parser.add_argument("--kf-noise", type=float, default=1.0,
                        help="Measurement noise multiplier, 0.1 to 10. Higher is smoother with more lag.")
    parser.add_argument("--trace-boxes", action="store_true",
                        help="Print raw and output xyxy per frame, including headless. Costs I/O.")
    parser.add_argument("--pose-model", type=Path, default=MODELS / "yolov8n-pose_u8s8_conv_qdq.onnx")
    parser.add_argument("--no-wave", action="store_true", help="Skip waving. follow.py selects the largest person, standalone selects leftmost.")
    parser.add_argument("--pose-fps", "--wave-hz", type=float, default=tm.POSE_HZ, help="Maximum sampling rate while selecting")
    parser.add_argument("--wave-span", type=float, default=.25, help="Min movement in shoulder widths")
    parser.add_argument("--wave-gap", type=float,
                        help="Max valid adjacent pose sample gap (Mozi 1.5s, local 0.7s)")
    parser.add_argument("--wave-window", type=float,
                        help="Wave motion history duration (Mozi 6.0s, local 2.8s)")
    parser.add_argument("--follow-hz",type=float,default=tm.FOLLOW_LOG_HZ,
                        help="Console output Hz; 0 prints every processed frame. State changes print immediately.")
    parser.add_argument("--mozi-intrinsics",type=Path,help="Optional matching chest camera calibration JSON")
    return parser


def parse_args(parser):
    args = parser.parse_args()
    if args.model is None:
        args.model = MODELS / default_model_name(args.rotate)
    if args.yolo_nice is None:
        args.yolo_nice = int(args.camera_backend == "mozi" and not args.video)
    args.auto_pose = args.pose_threads is None and args.yolo_threads == 1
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
    if not (0 < args.pose_fps <= 60 and .1 <= args.wave_span <= 2):
        parser.error("Expected pose-fps (0,60] and wave-span 0.1..2")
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
               (args.preview_fps, args.stats_every, args.interval, args.locked_interval)):
        parser.error("Timing values must be finite and non-negative")
    if args.camera is None:
        args.camera = 0 if args.camera_backend == "local" else 1
    if (args.camera < 0 or min(args.width, args.height) < 1
            or min(args.threads, args.yolo_threads) < 1 or not 0 <= args.camera_fps <= 60 or args.frames < 0 or not 1 <= args.port <= 65535
            or not 0 <= args.yolo_nice <= 19
            or not 0 < args.confidence <= 1 or not 0 < args.min_track_score <= 1):
        parser.error("Invalid port, model thresholds, frame limit, threads or timing.")
    return args


def main():
    parser = argument_parser()
    args = parse_args(parser)
    configure_cpus(parser, args)
    try:
        run(args)
    except KeyboardInterrupt:
        pass
    except (OSError, RuntimeError, ValueError, cv2.error) as exc:
        parser.exit(1, f"Fusion: {exc}\n")


if __name__ == "__main__":
    main()
 
