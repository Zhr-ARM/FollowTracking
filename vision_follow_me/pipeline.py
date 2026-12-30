"""Camera acquisition, asynchronous detection and tracking."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import sys
from threading import get_native_id
from time import monotonic, sleep, process_time

import cv2
from .config import timing as tm
from .config.settings import YOLO as MODELS
from .utils.cpu import add_args, configure_cpus, pin, pose_helper
from .dashboard.preview import Preview
from .dashboard.listener import serve_dashboard
from .estimation.kalman import OutputKalman
from .detection.gesture import WaveGate, POSE_CONFIDENCE
from .tracking.nanotrack import start_tracker
from .tracking.selection import largest_person
from .tracking.matching import (Observation, TrackGuard, appearance, match_target,
                         catch_up, tracked_box, warp_box, xyxy)
from .detection.detector import Detector
from .detection.postprocess import box_iou, postprocess
from .detection.preprocess import preprocess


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
        from .camera.local import open_local_camera
        open_local_camera(cap, args.camera, args.width, args.height, args.camera_fps)
    else:
        from .camera.mozi import list_cameras, open_camera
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


def tracking_result(tracker, image, threshold):
    """Read NanoTrack once. A weak rectangle is for the preview only."""
    rect, score = tracked_box(tracker, image, -math.inf)
    if rect is None or score is None or not math.isfinite(score):
        return None, None, None
    return (rect if score >= threshold else None), score, tuple(map(int, xyxy(rect)))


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
        match = largest_person(observations)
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
    web = ExitStack()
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
            web.enter_context(serve_dashboard(args, preview.handler()))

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
        web.close()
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
    parser.add_argument("--no-wave", action="store_true", help="Skip waving. Dashboard selects the largest person, legacy main_predict.py selects leftmost.")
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


def parse_args(parser, argv=None):
    args = parser.parse_args(argv)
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
