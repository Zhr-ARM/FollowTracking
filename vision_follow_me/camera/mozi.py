#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""通过 libcamera 和 OpenCV 预览或保存 UNO Q 的 CSI 图像。"""

import argparse
import os
import re
import subprocess
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import cv2

DEFAULT_PREVIEW_SOURCE = "3200x2400"
STANDARD_PREVIEW_SIZE = (640, 480)
SMALL_PREVIEW_SIZE = (320, 240)
LATEST_FRAME_QUEUE = "queue max-size-buffers=1 max-size-bytes=0 max-size-time=0 leaky=downstream"

def list_cameras():
    result = subprocess.run(["cam", "-l"], capture_output=True, text=True, timeout=15)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or "cam -l 枚举失败")
    return {int(n): path for n, path in re.findall(
        r"^\s*(\d+):\s+'.*?'\s+\(([^\r\n]+)\)\s*$", result.stdout, re.MULTILINE)}


def open_camera(cap, path, size=None, crop=False, *, low_latency=False,
                source=STANDARD_PREVIEW_SIZE):
    name = path.replace("\\", "\\\\").replace('"', '\\"')
    stages = [f'libcamerasrc camera-name="{name}"']
    if size:
        width, height = size
        caps = f"video/x-raw,width={width},height={height}"
        source_width, source_height = source.split("x")
        # Fix source size independently of the requested display size.
        stages.append(caps if crop else
                      f"video/x-raw,width={source_width},height={source_height}")
    if low_latency:
        stages.append(LATEST_FRAME_QUEUE)
    if size and not crop:
        stages.extend(["videoscale add-borders=true", f"{caps},pixel-aspect-ratio=1/1"])
    stages.extend(["videoconvert", "video/x-raw,format=BGR",
                   "appsink max-buffers=1 drop=true sync=false"])
    pipeline = " ! ".join(stages)
    if not cap.open(pipeline, cv2.CAP_GSTREAMER, [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 10000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 10000]):
        raise RuntimeError("无法启动采集，请检查连接、设备占用和 libcamerasrc 插件。")


def read_frame(cap):
    ret, frame = cap.read()
    if not ret or frame is None or frame.size == 0:
        raise RuntimeError("未收到图像帧，请检查摄像头连接。")
    return frame


def preview_stream(path, stop, frames, size, fps, crop, source):
    if stop.is_set():
        return
    cap = cv2.VideoCapture()
    try:
        # Avoid negotiating the 320x240 GStreamer output that showed black frames.
        resize_locally = size == SMALL_PREVIEW_SIZE and not crop
        pipeline_size = STANDARD_PREVIEW_SIZE if resize_locally else size
        open_camera(cap, path, pipeline_size, crop, low_latency=True, source=source)
        count = 0
        while not stop.is_set():
            frame = read_frame(cap)
            #if resize_locally:
                #frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            count += 1
            if count == 1:
                print(f"预览输出尺寸: {frame.shape[1]}x{frame.shape[0]}，显示上限: {fps} fps",
                      flush=True)
            frames.append((count, frame))
    finally:
        cap.release()


def preview(root, cameras, initial, size, fps, crop, source):
    import tkinter as tk
    from tkinter import messagebox, ttk

    numbers = list(cameras)
    root.title("IMX219 摄像头预览")
    selector = ttk.Combobox(root, state="readonly", width=68,
                            values=[f"摄像头 {n}: {cameras[n]}" for n in numbers])
    selector.pack(fill="x")
    selector.current(numbers.index(initial))
    image = ttk.Label(root, anchor="center")
    image.pack(fill="both", expand=True)
    pool = ThreadPoolExecutor(max_workers=1)
    stop = Event()
    future = frames = current = None

    def switch(event=None):
        nonlocal stop, frames, future, current
        stop.set()
        if future is not None:
            future.cancel()
        # Only the current selection's queue is displayed; workers release in order.
        stop, frames, current = Event(), deque(maxlen=1), None
        path = cameras[numbers[selector.current()]]
        image.configure(image="", text="正在打开摄像头…")
        image.photo = None
        future = pool.submit(preview_stream, path, stop, frames, size, fps, crop, source)

    def refresh():
        nonlocal current, future
        if future is not None and future.done():
            error = future.exception()
            future = None
            current = None
            image.configure(image="", text="摄像头打开失败，请重新选择")
            image.photo = None
            messagebox.showerror("摄像头打开失败", f"{selector.get()}\n{error}", parent=root)
        elif future is not None:
            try:
                current = frames.pop()
            except IndexError:
                pass
            else:
                count, frame = current
                if count == 1:
                    report_brightness("首帧", frame)
                h, w = frame.shape[:2]
                scale = min(1, 800 / w, 600 / h)
                small = frame if scale == 1 else cv2.resize(
                    frame, (max(1, round(w * scale)), max(1, round(h * scale))),
                    interpolation=cv2.INTER_AREA)
                rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
                header = f"P6\n{rgb.shape[1]} {rgb.shape[0]}\n255\n".encode("ascii")
                photo = tk.PhotoImage(data=header + rgb.tobytes(), format="PPM")
                image.configure(image=photo, text="")
                image.photo = photo
        root.after(max(1, 1000 // fps), refresh)

    def snapshot(event=None):
        if current is not None:
            count, frame = current
            report_brightness(f"第 {count} 帧", frame)
            save_frame(f"capture_cam{numbers[selector.current()]}_{count}.jpg", frame)

    selector.bind("<<ComboboxSelected>>", switch)
    root.bind("s", snapshot)
    root.bind("q", lambda event: root.quit())
    root.protocol("WM_DELETE_WINDOW", root.quit)
    root.deiconify()
    try:
        switch()
        root.after(30, refresh)
        root.mainloop()
    finally:
        stop.set()
        pool.shutdown(wait=True, cancel_futures=True)
    return 0


def fail(message):
    print(message, file=sys.stderr)
    return 1


def save_frame(path, frame):
    if not cv2.imwrite(path, frame):
        return fail(f"无法写入 {path}")
    print(f"已保存 {path}")
    return 0


def report_brightness(label, frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    low, high, _, _ = cv2.minMaxLoc(gray)
    mean = cv2.mean(gray)[0]
    print(f"{label}亮度 (0-255): min={low:.0f}, max={high:.0f}, mean={mean:.2f}",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", help="保存一帧并退出，不打开预览窗口")
    parser.add_argument("--warmup", type=int, default=20,
                        help="单帧保存前跳过的帧数（默认：20；0 保存首帧）")
    parser.add_argument("--camera", type=int, help="选择 cam -l 显示的摄像头编号")
    parser.add_argument("--preview-size", choices=("320x240", "640x480", "auto"),
                        default="640x480", help="预览输出尺寸；auto 不限制流尺寸")
    parser.add_argument("--preview-crop", action="store_true",
                        help="直接请求低分辨率采集，可降低负载，但可能裁剪视野")
    parser.add_argument("--preview-source", choices=("1600x1200", DEFAULT_PREVIEW_SOURCE),
                        help="预览采集尺寸（默认：3200x2400；1600x1200 需验证视野）")
    parser.add_argument("--preview-fps", type=int, default=10, metavar="1-30",
                        help="预览显示帧率上限（默认：10）")
    args = parser.parse_args()
    if args.warmup < 0:
        parser.error("--warmup 不能为负数")
    if not 1 <= args.preview_fps <= 30:
        parser.error("--preview-fps 范围为 1 到 30")
    if args.preview_source and (args.preview_crop or args.preview_size == "auto"):
        parser.error("--preview-source 不能与 --preview-crop 或 --preview-size auto 同用")

    if args.output is None and not (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")):
        return fail("未连接图形会话；请用 --output capture.jpg 保存一帧。")
    root = None
    if args.output is None:
        try:
            import tkinter as tk
            from tkinter import messagebox
        except ImportError:
            return fail("预览选择窗口需要 Tk：sudo apt install python3-tk")
        try:
            root = tk.Tk()
            root.withdraw()
        except tk.TclError as exc:
            return fail(f"无法连接图形会话：{exc}")

    def open_failed(reason):
        if root is not None:
            messagebox.showerror("摄像头打开失败", reason, parent=root)
        return fail(f"摄像头打开失败：{reason}")

    cap = None
    try:
        try:
            cameras = list_cameras()
        except (OSError, subprocess.TimeoutExpired, RuntimeError) as exc:
            return open_failed(f"无法枚举摄像头（cam -l）：{exc}")
        if not cameras:
            return open_failed("未检测到摄像头，请检查连接以及启动使用的 DTB。")
        number = args.camera if args.camera is not None else next(iter(cameras))
        if number not in cameras:
            return open_failed(f"摄像头 {number} 不在当前设备列表中。")
        path = cameras[number]
        window = f"Camera {number}: {path}"
        print(f"选择摄像头 {number}: {path}", flush=True)
        if not cv2.videoio_registry.hasBackend(cv2.CAP_GSTREAMER):
            return open_failed("当前 OpenCV 不包含可用的 GStreamer 后端。")
        if root is not None:
            size = None if args.preview_size == "auto" else tuple(
                map(int, args.preview_size.split("x")))
            return preview(root, cameras, number, size, args.preview_fps, args.preview_crop,
                           args.preview_source or DEFAULT_PREVIEW_SOURCE)

        cap = cv2.VideoCapture()
        open_camera(cap, path)
        for frame_count in range(1, args.warmup + 2):
            frame = read_frame(cap)
            if frame_count == 1:
                height, width = frame.shape[:2]
                print(f"已收到 IMX219 图像: {width}x{height}", flush=True)
                report_brightness("首帧", frame)
        if frame_count > 1:
            report_brightness(f"第 {frame_count} 帧", frame)
        return save_frame(args.output, frame)
    except (cv2.error, RuntimeError) as exc:
        return open_failed(f"{window}\n{exc}")
    except KeyboardInterrupt:
        return 130
    finally:
        if cap is not None:
            cap.release()
        if root is not None:
            root.destroy()


def test_camera():
    from time import monotonic

    cameras = list_cameras()
    print("检测到的摄像头:", cameras)

    if not cameras:
        print("未检测到摄像头")
        return

    path = next(iter(cameras.values()))
    cap = cv2.VideoCapture()

    try:
        open_camera(
            cap,
            path,
            size=(640, 480),
            low_latency=True,
            source="1600x1200"
        )

        print("摄像头打开成功")

        count = 0
        start = monotonic()

        while True:
            frame = read_frame(cap)
            count += 1

            elapsed = monotonic() - start

            # 每秒输出一次性能信息
            if elapsed >= 1.0:
                fps = count / elapsed
                h, w = frame.shape[:2]

                print(
                    f"Resolution={w}x{h} | "
                    f"FPS={fps:.2f} | "
                    f"Brightness={frame.mean():.2f}",
                    flush=True
                )

                count = 0
                start = monotonic()

            # 有图形环境时显示画面
            if os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY"):
                cv2.imshow("Camera Test", frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    except KeyboardInterrupt:
        print("\n测试结束")

    finally:
        cap.release()

        if os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY"):
            cv2.destroyAllWindows()


if __name__ == "__main__":
    if "--test" in sys.argv:
        test_camera()
    else:
        sys.exit(main())


