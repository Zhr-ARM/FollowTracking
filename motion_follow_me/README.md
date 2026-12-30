# Mozi 跟随控制

运行环境需要能导入 `vision_follow_me`。两个包可并排放置，也可分别放在项目根目录，通过 `PYTHONPATH` 指向视觉包的父目录。视觉模型和网页资源由视觉包提供。联合入口是 `motion_follow_me/follow.py`，无需个人仓库的根启动脚本。

```bash
python -m motion_follow_me.follow --video sample.mp4
```

使用视频时只预览。控制器从 `get_target()` 获取目标，`controller/` 计算速度和步态映射，`mozi/motion.py` 负责状态轮询及唯一的速度写入。`mozi/api.py` 请求本机 `127.0.0.1:1024`，`mozi/safety.py` 校验状态。`dashboard/` 向视觉网页添加运动面板和同源操作接口。

板端待机可使用 `python -m motion_follow_me.follow --camera-backend mozi --camera 1 --rotate 270 --half-res --web-standby`。使用前应确认 Runtime 兼容、机身稳定、活动范围安全和独立急停可用。停止跟随不会卸力，关闭页面不会停车。`--live` 或 `--neutral` 有使能动作，不能作为只读预览。

可选的 `--demo` 和 `/sim` 需要 `debug/simulation/`。`--demo --devices` 还需要 `debug/devices/` 和 Paramiko。未安装调试包仍可使用联合预览和实机控制台。
