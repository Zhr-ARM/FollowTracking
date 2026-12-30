import math
from ..config import timing as tm


class OutputKalman:
    """用预测约束 NanoTrack 的输出，绝不把预测写入跟踪器或模板。

    x/y 表示中心，w/h 表示框尺寸。采用连续白噪声加速度模型，
    跟随模式按结果到达间隔离散化。噪声是起始经验值，可用 --kf-noise 调节。
    """
    def __init__(self, noise=1.0, max_gap=tm.KF_MAX_GAP):
        self.max_gap = max_gap
        self.noise = noise
        self.reset()

    def reset(self):
        self.t = None
        self.samples = 0
        self.axes = []
        self.size = None

    @staticmethod
    def step(axis, z, dt, sigma, q):
        x, v, p00, p01, p11 = axis
        # P_pred = F P F^T + Q
        a = p00 + 2 * dt * p01 + dt * dt * (p11 + q * dt / 3)
        b = p01 + dt * (p11 + q * dt / 2)
        c = p11 + q * dt
        pred = x + dt * v
        err = z - pred
        # A single large innovation should not become the next velocity.
        # Bound the penalty so sustained real motion can still move the filter.
        r = sigma * sigma
        r *= min(6., max(1., err*err / (6.25 * (a+r))))
        s = a + r
        k0, k1 = a / s, b / s
        return (pred + k0 * err, v + k1 * err, r * k0, r * k1,
                max(0.0, c - k1 * b))

    def near_prediction(self, box, stamp, shape):
        """Allow one suspect size measurement near the predicted person to be skipped."""
        if self.samples < 2 or self.size != (shape[1], shape[0]):
            return False
        dt = stamp - self.t
        if not 0 < dt < min(tm.KF_JUMP_WINDOW, self.max_gap):
            return False
        x, y, w, h = box
        cx, cy, bw, bh = (a[0] + a[1]*dt for a in self.axes)
        return (abs(x+w/2-cx) < .32*bw and abs(y+h/2-cy) < .23*bh
                and .55*bw < w < 1.65*bw and .60*bh < h < 1.50*bh)

    def update(self, box, stamp, shape, restart=False):
        if restart:
            self.reset()
        if box is None:
            # 预测仅由发布端按真实帧时间计算，漏帧不更新 KF。
            return None
        x, y, w, h = map(float, box)
        height, width = shape[:2]
        if w <= 0 or h <= 0 or not all(map(math.isfinite, (x, y, w, h))):
            self.reset()
            return None
        z = (x + w / 2, y + h / 2, w, h)
        size = (width, height)
        scale = max(0.25, math.hypot(width, height) / 2000)
        dt = stamp - self.t if self.t is not None else 0.0
        init = self.size != size or not 0 < dt <= self.max_gap
        if not init:
            # 大幅跳变时丢弃旧速度，避免把两个相距很远的框连在一起。
            cx, cy, bw, bh = (a[0] for a in self.axes)
            init = (abs(z[0] - cx) > max(48 * scale, .65 * bw)
                    or abs(z[1] - cy) > max(48 * scale, .65 * bh)
                    or not .5 < w / bw < 2 or not .5 < h / bh < 2)
        self.t, self.size = stamp, size
        axes = []
        for i, value in enumerate(z):
            sigma = (13 if i < 2 else 22) * scale * self.noise
            if init:
                axes.append((value, 0., sigma ** 2, 0., ((160 if i < 2 else 70) * scale) ** 2))
            else:
                q = ((245 if i < 2 else 105) * scale) ** 2
                axes.append(self.step(self.axes[i], value, dt, sigma, q))
        self.samples = 1 if init else self.samples + 1
        self.axes = axes
        cx, cy, bw, bh = (a[0] for a in axes)
        def bounds(center, length, limit):
            length = min(limit, max(1, round(length)))
            low = min(limit - length, max(0, round(center - length / 2)))
            return low, low + length
        x1, x2 = bounds(cx, bw, width)
        y1, y2 = bounds(cy, bh, height)
        return x1, y1, x2, y2
