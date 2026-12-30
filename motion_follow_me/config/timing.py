"""Control timing in seconds."""
# ==============================
# 4. 运动控制
# ==============================

CONTROL_PERIOD = 0.05  # 20 Hz，错过周期后跳过，不补发
STATUS_PERIOD = 0.10  # 独立状态线程
STATUS_MAX_AGE = 0.25  # 从状态请求开始计时
COMMAND_TIMEOUT = 0.12  # 单次速度 POST socket 超时
CONTROL_MAX_GAP = 0.25  # 超过此间隔禁止续发非零指令

# ==============================
# 5. 硬件通信与保护
# ==============================

HTTP_TIMEOUT = 0.5  # 单次 HTTP socket 超时；不是底层指令看门狗
NEUTRAL_TIMEOUT = 15.0  # 启动等待站立就绪的最长时间
PARK_WAIT = 0.7  # 退出时发零速后等待时间

THREAD_WAIT = 1.0  # 发布等待及退出 join 超时
