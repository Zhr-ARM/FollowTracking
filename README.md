# TrackingFollow

从项目根目录运行。开发板沿用 `/opt/mozi_venv/bin/python`，请保留系统已有的 OpenCV 和 CSI 支持。同一端口只启动一个服务。

## 控制台连接

从已授权电脑直接访问 [144 控制台](http://192.168.110.144:8766/)，无需 VS Code 端口转发。本机地址仍为 http://127.0.0.1:8766/ 。纯视觉、联合跟随、普通仿真共用这套配置。带 --devices 的工作站模式和其他端口只绑定本机。

板端根目录的 .env.dashboard 只留在设备上。第一项是板端局域网 IPv4 地址，第二项是允许访问的操作者电脑 IPv4 地址，以空格分隔。任一地址变更时更新此文件，重启控制台生效。移走此文件后仅监听本机。只在可信局域网使用，不要将控制台端口映射到公网。

## 在 144 上测试

纯视觉控制台显示相机、检测、跟踪框、预测和性能数据。可以切换招手追踪和最大目标追踪，无运动控制端点。

```bash
/opt/mozi_venv/bin/python -B -m vision_follow_me.main --camera-backend mozi --camera 1 --rotate 270 --half-res
```

联合控制台默认只预览，增加 `--web-standby` 可以等待网页操作。待机启动不会自动使能，点击启动跟随后可能实际运动。请在现场核对支撑、活动范围和独立急停。关闭浏览器不会停车。

```bash
/opt/mozi_venv/bin/python -B follow.py --camera-backend mozi --camera 1 --rotate 270 --half-res --web-standby
```

离线演示使用模拟目标和内存中的机器人，不需要摄像头。`--devices` 为工作站选项，需要 Paramiko。更多启动参数、使能、停止、卸力和故障处理见 [使用说明](使用说明.md)。

```bash
python follow.py --demo
```

## 开发分工

| 模块 | 位置 |
| --- | --- |
| 图像采集、人体检测、挥手、追踪 | `vision_follow_me/{camera,detection,tracking}/` |
| KF、融合、预测和目标接口 | `vision_follow_me/estimation/` 和 `vision_follow_me/output.py` |
| 视觉调度、页面和事件流 | `vision_follow_me/pipeline.py` 和 `vision_follow_me/dashboard/` |
| 速度决策和步态映射 | `motion_follow_me/controller/` |
| 机器人通信、状态检查和指令发送 | `motion_follow_me/mozi/` |
| 联合启动、会话与运控面板 | `motion_follow_me/follow.py`、`session.py` 和 `dashboard/` |
| 设备管理和仿真 | `debug/devices/` 和 `debug/simulation/` |

`follow.py` 是兼容入口。两个包放在同一目录时可直接运行。分开存放时将视觉包的父目录加入 Python 模块搜索路径。不要将包内的 `mozi/` 加入搜索路径，避免与 Runtime 混淆。各包的模型、网页、配置和说明要随包一起分发。

## 验证

```bash
python -B -m unittest discover -s vision_follow_me/tests
python -B -m unittest discover -v
```

完整测试需要 `requirements-dev.txt` 所列额外依赖。用 `MOZI_FOLLOW_RUNTIME` 指定带夹爪策略的本地运行时代码目录以启用可选的 ONNX 仿真测试。测试用模拟控制板，不向真实机器人下发动作。原来的 `main_predict.py`、`demo.py`、`preview_box.py` 和相机脚本仍可用。
