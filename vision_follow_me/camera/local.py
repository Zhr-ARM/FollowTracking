#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""通过 OpenCV 预览本地 USB 摄像头，支持 MJPG 和 WxH 分辨率参数。"""

import argparse
import cv2


def parse_size(value):
    """Parse 1600x1200, 640x480 or auto."""
    if value.lower() == "auto":
        return None, None
    try:
        width, height = map(int, value.lower().split("x"))
        if width <= 0 or height <= 0:
            raise ValueError
    except ValueError:
        raise argparse.ArgumentTypeError("分辨率格式应为 1600x1200，或 auto") from None
    return width, height


def open_local_camera(cap, camera=0, width=1600, height=1200, fps=30):
    """Open a local webcam; the caller owns cap and must release it.

    Keeps the positional interface used by fusion_local.py. Width and height
    are capture requests, not resizing operations. Both may be None for auto.
    """
    auto_size = width is None and height is None
    if (camera < 0 or not 0 <= fps <= 60
            or (not auto_size and (width is None or height is None
                                   or width <= 0 or height <= 0))):
        raise ValueError("Invalid local camera index, dimensions or FPS.")

    if not cap.open(camera, cv2.CAP_ANY):
        cap.release()
        raise RuntimeError(
            f"Cannot open local camera {camera}. "
            "Check its connection, permissions, camera index and whether another app is using it."
        )

    try:
        # Set the compressed USB transport format before selecting its mode.
        if not cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG")):
            print("Warning: camera backend did not accept the MJPG request.", flush=True)

        if not auto_size:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if fps:
            cap.set(cv2.CAP_PROP_FPS, fps)

        actual_width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        actual_height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        actual_fps = cap.get(cv2.CAP_PROP_FPS)
        fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
        codec = "".join(chr((fourcc >> (8 * i)) & 255) for i in range(4))
        requested_size = "auto" if auto_size else f"{width}x{height}"
        print(
            f"Local camera {camera}: requested {requested_size} @ {fps or 'default'} FPS, MJPG; "
            f"reported {actual_width:.0f}x{actual_height:.0f} @ {actual_fps:.1f} FPS, {codec!r}",
            flush=True,
        )
        if not auto_size and (actual_width, actual_height) != (width, height):
            print("Warning: camera returned a different resolution.", flush=True)
        if fps and actual_fps > 0 and abs(actual_fps - fps) > 0.5:
            print("Warning: camera returned a different FPS.", flush=True)
        if codec != "MJPG":
            print("Warning: reported camera format is not MJPG.", flush=True)
    except Exception:
        cap.release()
        raise


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="本地摄像头编号")
    parser.add_argument("--source-size", "--size", type=parse_size,
                        help="采集分辨率，例如 1600x1200；auto 不指定（默认 1600x1200）")
    parser.add_argument("--preview-fps", "--fps", type=int, default=30,
                        help="请求采集帧率（默认 30；0 不指定）")
    # Backward compatibility with the previous local script.
    parser.add_argument("--width", type=int, help="旧版参数：采集宽度")
    parser.add_argument("--height", type=int, help="旧版参数：采集高度")
    args = parser.parse_args(argv)
    if args.source_size is not None and (args.width is not None or args.height is not None):
        parser.error("--preview-size 不能与 --width 或 --height 同时使用")
    if args.source_size is not None:
        args.width, args.height = args.preview_size
    else:
        args.width = 1600 if args.width is None else args.width
        args.height = 1200 if args.height is None else args.height
    if args.camera < 0 or not 0 <= args.preview_fps <= 60:
        parser.error("camera 必须非负，preview-fps 范围为 0-60")
    if args.width is not None and min(args.width, args.height) <= 0:
        parser.error("分辨率必须为正整数")
    return args


def main():
    args = parse_args()
    cap = cv2.VideoCapture()
    try:
        open_local_camera(cap, args.camera, args.width, args.height, args.preview_fps)
        count = 0
        while True:
            ok, frame = cap.read()
            if not ok or frame is None or frame.size == 0:
                raise RuntimeError("No frame from local camera.")
            count += 1
            if count == 1:
                print(f"First frame: {frame.shape[1]}x{frame.shape[0]}, shape={frame.shape}",
                      flush=True)
            cv2.imshow("Local camera - Q to quit", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
