# 视觉跟踪

将整个 `vision_follow_me/` 放在项目根目录下，使用 `python -m vision_follow_me.main` 运行。需要 NumPy、带 TrackerNano 的 OpenCV 和 ONNX Runtime。板端相机请沿用设备提供的 Python 环境。模型位于 `models/yolo/` 和 `models/nanotrack/`。

- 本地摄像头可用 `--camera-backend local --camera 0`，离线视频可用 `--video 文件名`。
- 默认招手选人，`--no-wave` 使用最大目标。原始独立预览入口为 `python -m vision_follow_me.pipeline`，保留最左选人行为。
- 首页 `/` 提供画面和趋势，`/vision` 提供分屏调试，`/classic` 保留旧版画面。`GET /capabilities` 查询已加载模块。纯视觉只接受同源的 `POST /vision/control`，只允许 `tracking` 操作，值为 `wave` 或 `largest`。
- `VisionPipeline.from_args(["--video", "test.mp4"])` 建立管线，`run()` 阻塞采集，其他线程用 `get_target()` 非阻塞读取最近一次估计。每次运行新建管线。
- `TargetState.valid` 为假时忽略目标。`error` 左正右负，`rate` 为每秒偏差变化量，`predicted_height` 是预测框高占比，`height_rate` 为每秒占比变化量，`age_ms` 是本次估计时的帧龄。切换模式清空之前的目标。
- 网页事件使用 `/events`。`/kf.ndjson` 和 `/predict.json` 沿用原始发布格式，`ex_left` 对应 `error`，`height_ratio` 对应 `predicted_height`。

板端相机诊断可用 python -m vision_follow_me.camera.mozi --test。测试时请勿同时占用摄像头。
