#!/usr/bin/env python3
"""Collect Mozi calibration images, quantize Pose Conv layers, benchmark CPU ORT.

Put next to fusion_wave_output_mozi.py on Mozi. Quantization may also run on a PC.
Does not overwrite any original model or change the running fusion program.
"""
import argparse
from pathlib import Path
from time import perf_counter, monotonic, time
import sys
import tempfile


def collect(args):
    import cv2
    from types import SimpleNamespace
    from vision_follow_me.pipeline import capture

    args.out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture()
    count = 0
    prefix = str(int(time() * 1000))
    try:
        capture(SimpleNamespace(video=None, camera_backend="mozi",
                                camera=args.camera, width=args.width,
                                height=args.height, camera_fps=args.camera_fps), cap)
        print("Move and wave in front of the camera, vary position and distance.", flush=True)
        next_time = monotonic()
        while count < args.count:
            ok, frame = cap.read()
            if not ok or frame is None or frame.size == 0:
                raise RuntimeError("Camera read failed")
            now = monotonic()
            if now < next_time:
                continue
            path = args.out / f"pose_{prefix}_{count:04d}.jpg"
            ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if not ok:
                raise RuntimeError("JPEG encoding failed")
            if path.exists():
                raise FileExistsError(path)
            path.write_bytes(data.tobytes())
            count += 1
            next_time = now + args.gap
            if count % 10 == 0 or count == args.count:
                print(f"Collected {count}/{args.count}", flush=True)
    finally:
        cap.release()
    print(f"Saved {count} images to {args.out}")


def session(model, threads):
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(model), sess_options=opts,
                                providers=["CPUExecutionProvider"])


def contract(sess):
    inputs = sess.get_inputs()
    if len(inputs) != 1:
        raise ValueError("Expected single input")
    inp = inputs[0]
    if (inp.type != "tensor(float)" or len(inp.shape) != 4 or inp.shape[:2] != [1, 3]
            or not all(isinstance(x, int) and x > 0 for x in inp.shape)):
        raise ValueError(f"Expected static FP32 NCHW batch 1 input, got {inp.type} {inp.shape}")
    return inp.name, tuple(inp.shape)


def image_paths(directory, limit):
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    paths = sorted(p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in extensions)
    if not paths:
        raise ValueError(f"No calibration/test images in {directory}")
    if len(paths) > limit:
        if limit == 1:
            paths = paths[:1]
        else:
            paths = [paths[i * (len(paths) - 1) // (limit - 1)] for i in range(limit)]
    return paths


def preprocess(path, shape):
    import cv2
    import numpy as np
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise ValueError(f"Cannot decode {path}")
    h, w = image.shape[:2]
    H, W = shape[2:]
    scale = min(W / w, H / h)
    rw, rh = max(1, round(w * scale)), max(1, round(h * scale))
    left, top = (W - rw) // 2, (H - rh) // 2
    padded = np.full((H, W, 3), 114, dtype=np.uint8)
    padded[top:top+rh, left:left+rw] = cv2.resize(image, (rw, rh))
    # Exact WaveGate preprocessing: BGR -> RGB, scale 1/255, NCHW.
    return cv2.dnn.blobFromImage(padded, 1/255., swapRB=True)


def check_output(sess, name, tensor):
    import numpy as np
    result = sess.run(None, {name: tensor})
    out = result[0]
    if out.ndim != 3 or out.shape[:2] != (1, 56):
        raise ValueError(f"Expected raw YOLOv8 Pose (1,56,N), got {out.shape}")
    if out.dtype != np.float32 or not np.isfinite(out).all():
        raise ValueError("Expected finite float32 output")
    return result


def quantize(args):
    import onnx
    from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod,
                                          QuantFormat, QuantType, quantize_static)
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class Reader(CalibrationDataReader):
        def __init__(self, name, shape, paths):
            self.name, self.shape, self.paths = name, shape, paths
            self.rewind()

        def rewind(self):
            self.iterator = iter(self.paths)

        def get_next(self):
            path = next(self.iterator, None)
            return None if path is None else {self.name: preprocess(path, self.shape)}

    paths = image_paths(args.images, args.calib_max)
    if len(paths) < 20:
        print("WARNING: fewer than 20 calibration images; results may be unreliable.", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    original = session(args.model, 1)
    original_name, original_shape = contract(original)
    example = preprocess(paths[0], original_shape)
    expected = check_output(original, original_name, example)[0].shape
    del original

    outputs = {kind: args.out / f"{args.model.stem}_{kind}_all_qdq.onnx"
               for kind in args.formats}
    if any(p.exists() for p in outputs.values()):
        raise FileExistsError("One or more outputs already exist. Choose a new output directory.")
    with tempfile.TemporaryDirectory(dir=args.out) as temp:
        prepared = Path(temp) / "prepared.onnx"
        # Known static shape; ONNX shape inference + graph optimization before PTQ.
        quant_pre_process(str(args.model), str(prepared), skip_symbolic_shape=True)
        prep = session(prepared, 1)
        name, shape = contract(prep)
        if shape != original_shape:
            raise ValueError("Preprocessing changed model input shape")
        del prep
        for kind, dest in outputs.items():
            stage = Path(temp) / dest.name
            print(f"Quantizing {kind}, {len(paths)} real images, Conv layers only...", flush=True)
            quantize_static(
                model_input=str(prepared), model_output=str(stage),
                calibration_data_reader=Reader(name, shape, paths),
                quant_format=QuantFormat.QDQ,
                activation_type=QuantType.QInt8 if kind == "s8s8" else QuantType.QUInt8,
                weight_type=QuantType.QInt8, per_channel=args.per_channel,
                calibrate_method=CalibrationMethod.MinMax,
                op_types_to_quantize=None,
            )
            graph = onnx.load(str(stage)).graph
            q = sum(n.op_type == "QuantizeLinear" for n in graph.node)
            dq = sum(n.op_type == "DequantizeLinear" for n in graph.node)
            int8_weights = sum(t.data_type == onnx.TensorProto.INT8 and len(t.dims) >= 2
                               for t in graph.initializer)
            if not (q and dq and int8_weights):
                raise ValueError("No effective Conv QDQ quantization found in output")
            print(f"Q nodes={q}, DQ nodes={dq}, INT8 weight tensors={int8_weights}", flush=True)
            del graph
            test = session(stage, 1)
            qname, qshape = contract(test)
            if qshape != original_shape:
                raise ValueError("Quantized input shape does not match original")
            result = check_output(test, qname, example)[0]
            if result.shape != expected:
                raise ValueError(f"Quantized output shape {result.shape} != {expected}")
            del test
            if dest.exists():
                raise FileExistsError(dest)
            stage.rename(dest)
            print(f"Saved {dest} ({dest.stat().st_size/1048576:.2f} MiB); "
                  "FP32 I/O and raw pose shape verified", flush=True)


def bench(args):
    import numpy as np
    import onnxruntime as ort
    print(f"ORT {ort.__version__}; providers={ort.get_available_providers()}", flush=True)
    cached_inputs = {}
    records = {}
    for threads in args.threads:
        for model in args.models:
            sess = session(model, threads)
            name, shape = contract(sess)
            if shape not in cached_inputs:
                if args.images:
                    paths = image_paths(args.images, min(args.runs, 8))
                    cached_inputs[shape] = [preprocess(p, shape) for p in paths]
                else:
                    rng = np.random.default_rng(2026)
                    cached_inputs[shape] = [rng.random(shape, dtype=np.float32)]
            tensors = cached_inputs[shape]
            check_output(sess, name, tensors[0])
            for i in range(args.warmup):
                sess.run(None, {name: tensors[i % len(tensors)]})
            times = []
            for i in range(args.runs):
                feed = {name: tensors[i % len(tensors)]}
                start = perf_counter()
                sess.run(None, feed)
                times.append((perf_counter() - start) * 1000)
            p50, p95 = np.percentile(times, [50, 95])
            records[(threads, model)] = float(p50)
            base = records[(threads, args.models[0])]
            print(f"{model.name:44s} threads={threads} "
                  f"p50={p50:8.2f} ms p95={p95:8.2f} ms "
                  f"mean={np.mean(times):8.2f} ms speedup_vs_first={base/p50:.3f}x",
                  flush=True)
            del sess
    print("Timing covers session.run only, excludes camera, preprocess and postprocess.")
    print("Images: real inputs" if args.images else "Images: deterministic synthetic tensor (timing only)")
    print("Measure gesture accuracy and full pipeline separately before switching models.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("collect", help="Collect real Mozi frames")
    c.add_argument("--out", type=Path, default=Path("pose_calib"))
    c.add_argument("--count", type=int, default=120)
    c.add_argument("--gap", type=float, default=.5)
    c.add_argument("--camera", type=int, default=1)
    c.add_argument("--width", type=int, default=1600)
    c.add_argument("--height", type=int, default=1200)
    c.add_argument("--camera-fps", type=int, default=15)
    c.set_defaults(func=collect)
    q = sub.add_parser("quantize", help="Create Conv-only static QDQ variants")
    q.add_argument("--model", type=Path, required=True)
    q.add_argument("--images", type=Path, required=True)
    q.add_argument("--out", type=Path, required=True)
    q.add_argument("--formats", nargs="+", choices=["s8s8", "u8s8"],
                   default=["s8s8", "u8s8"])
    q.add_argument("--calib-max", type=int, default=120)
    q.add_argument("--per-channel", action="store_true")
    q.set_defaults(func=quantize)
    b = sub.add_parser("bench", help="Benchmark pure ORT forward latency")
    b.add_argument("--models", nargs="+", type=Path, required=True,
                   help="First model is the baseline")
    b.add_argument("--threads", nargs="+", type=int, default=[1, 2, 3])
    b.add_argument("--runs", type=int, default=15)
    b.add_argument("--warmup", type=int, default=3)
    b.add_argument("--images", type=Path, help="Optional separate real test images")
    b.set_defaults(func=bench)
    args = p.parse_args()
    if (args.command == "collect" and
        (args.count <= 0 or args.gap <= 0 or args.width <= 0 or args.height <= 0 or
         not 0 <= args.camera_fps <= 60)):
        p.error("Invalid collection parameters")
    if args.command == "quantize" and (args.calib_max < 1 or len(set(args.formats)) != len(args.formats)):
        p.error("Invalid calibration count or duplicate formats")
    if args.command == "bench" and (min(args.threads) < 1 or args.runs < 1 or args.warmup < 0):
        p.error("Invalid benchmark count or threads")
    try:
        args.func(args)
    except (RuntimeError, ImportError, ValueError, OSError) as exc:
        sys.exit(f"ERROR: {exc}")


if __name__ == "__main__":
    main()
