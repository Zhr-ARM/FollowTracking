"""目标跟随系统统一时间配置，时间单位均为秒。"""

# ==============================
# 1. YOLO / NanoTrack
# ==============================

YOLO_INTERVAL = 1.0  # 搜索目标时检测提交间隔
YOLO_LOCKED_INTERVAL = 1.7  # 已追踪时检测提交间隔
HISTORY_INTERVAL = 0.15  # 历史图像采样间隔
FAST_HANDOFF = 0.40  # 仅新鲜的挥手帧先尝试直接跟到当前帧
ID_INTERVAL = 0.35  # 两次 YOLO 之间的轻量外观抽查间隔

# ==============================
# 2. 挥手识别
# ==============================

WAVE_GAP_LOCAL = 0.7  # 本地相邻姿态采样最大间隔
WAVE_GAP_MOZI = 1.5  # Mozi 相邻姿态采样最大间隔
WAVE_WINDOW_LOCAL = 2.8  # 本地挥手历史窗口
WAVE_WINDOW_MOZI = 6.0  # Mozi 挥手历史窗口
WAVE_MIN_DURATION = 0.35  # 挥手动作最短持续时间

# ==============================
# 3. 卡尔曼滤波与预测
# ==============================

POSE_HZ = 10.0  # Pose 提交频率上限
KF_MAX_GAP = 1.5  # KF 两次真实有效观测最大间隔，超出重新初始化
KF_PREDICT_TIME = 0.5  # 仅限制速度外推时长，超出后使用观测框
KF_COAST_TIME = 0.50  # 已跟随时短暂漏帧的上限，同时受 OBS_MAX_AGE 和 --predict-ms 限制
KF_OUTPUT_HZ = 20  # 仅控制预测发布，实机取样仍由 CONTROL_PERIOD 独立调度
BOX_TIMEOUT = 3.0  # 网页保留最后框的时间，不允许据此运动

# ==============================
# 4. 运动控制
# ==============================

CONTROL_PERIOD = 0.05  # 20 Hz，错过周期后跳过，不补发
STATUS_PERIOD = 0.10  # 独立状态线程
STATUS_MAX_AGE = 0.25  # 从状态请求开始计时
COMMAND_TIMEOUT = 0.12  # 单次速度 POST socket 超时
CONTROL_MAX_GAP = 0.25  # 超过此间隔禁止续发非零指令
OBS_MAX_AGE = 0.50  # 实机真实观测最大年龄，超出发零速

# ==============================
# 5. 硬件通信与保护
# ==============================

HTTP_TIMEOUT = 0.5  # 单次 HTTP socket 超时；不是底层指令看门狗
NEUTRAL_TIMEOUT = 15.0  # 启动等待站立就绪的最长时间
PARK_WAIT = 0.7  # 退出时发零速后等待时间

# ==============================
# 6. 网页与程序运行
# ==============================

WEB_TIMEOUT = 4.0  # 网页连接写入超时
WEB_HZ = 10  # 网页数据推送频率
PREVIEW_HZ = 8.0  # follow 图像预览频率
NATIVE_PREVIEW_HZ = 0  # 独立视觉预览频率，0 不限速
STATS_INTERVAL = 5.0  # 视觉统计输出周期
KF_STATS_INTERVAL = 1.0  # 预测统计输出周期
THREAD_WAIT = 1.0  # 发布等待及退出 join 超时
FOLLOW_LOG_HZ = 5.0  # 独立视觉终端输出频率
CAMERA_HZ_LOCAL = 30  # 本地相机默认帧率
CAMERA_HZ_MOZI = 15  # Mozi 相机默认帧率
