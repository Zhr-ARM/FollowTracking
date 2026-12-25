"""目标跟随系统统一时间配置，时间单位均为秒。"""

# ==============================
# 1. YOLO / NanoTrack
# ==============================

YOLO_INTERVAL = 1.0  # 搜索目标时检测提交间隔
YOLO_LOCKED_INTERVAL = 1.7  # 已追踪时检测提交间隔
YOLO_MAX_AGE = 3.5  # 检测/Pose 结果最大年龄；过期结果不参与匹配
TRACK_LOSS_TIME = 0.8  # 连续丢框多久才销毁追踪器；不代表允许继续运动
HISTORY_INTERVAL = 0.15  # 历史图像采样间隔

# ==============================
# 2. 挥手识别
# ==============================

WAVE_GAP_LOCAL = 0.7  # 本地相邻姿态采样最大间隔
WAVE_GAP_MOZI = 1.5  # Mozi 相邻姿态采样最大间隔
WAVE_WINDOW_LOCAL = 2.8  # 本地挥手历史窗口
WAVE_WINDOW_MOZI = 6.0  # Mozi 挥手历史窗口
WAVE_MIN_DURATION = 0.35  # 挥手动作最短持续时间
WAVE_EMPTY_TIME = 2.0  # 无人多久退出姿态扫描

# ==============================
# 3. 卡尔曼滤波与预测
# ==============================

POSE_HZ = 10.0  # Pose 提交频率上限
KF_MAX_GAP = 1.5  # KF 两次真实有效观测最大间隔，超出重新初始化
KF_PREDICT_TIME = 0.5  # 外推有效期；实机另受 OBS_MAX_AGE 限制
KF_OUTPUT_HZ = 30  # 预测发布频率，不是机器人指令频率
BOX_TIMEOUT = 3.0  # 网页保留最后框的时间，不允许据此运动

# ==============================
# 4. 运动控制
# ==============================

CONTROL_PERIOD = 0.10  # 运控循环目标周期
CONTROL_MAX_DT = 0.20  # 加速度计算最大步长，防止卡顿后速度突变
OBS_MAX_AGE = 0.50  # 实机真实观测最大年龄，超出发零速
IDENTITY_MAX_AGE = 5.0  # 最近身份确认最大年龄

# ==============================
# 5. 硬件通信与保护
# ==============================

IDENTITY_SOFT_AGE = 3.6  # 超过此年龄要求较高追踪置信度
HTTP_TIMEOUT = 0.5  # 单次 HTTP socket 超时；不是底层指令看门狗
NEUTRAL_TIMEOUT = 15.0  # 启动等待站立就绪的最长时间
NEUTRAL_STABLE_TIME = 0.3  # 站立连续稳定确认时间
TOF_MAX_AGE = 0.20  # 避障数据最大年龄，不建议随视觉延迟放宽
TOF_CLOCK_TOLERANCE = 0.01  # ToF 时间戳允许的微小负偏差
PARK_WAIT = 0.7  # 退出时发零速后等待时间

# ==============================
# 6. 网页与程序运行
# ==============================

WEB_TIMEOUT = 4.0  # 网页连接写入超时
WEB_HZ = 30  # 网页数据推送频率
PREVIEW_HZ = 8.0  # follow 图像预览频率
NATIVE_PREVIEW_HZ = 0  # 独立视觉预览频率，0 不限速
STATS_INTERVAL = 5.0  # 视觉统计输出周期
KF_STATS_INTERVAL = 1.0  # 预测统计输出周期
THREAD_WAIT = 1.0  # 发布等待及退出 join 超时
FOLLOW_LOG_HZ = 5.0  # 独立视觉终端输出频率
CAMERA_HZ_LOCAL = 30  # 本地相机默认帧率
CAMERA_HZ_MOZI = 15  # Mozi 相机默认帧率
