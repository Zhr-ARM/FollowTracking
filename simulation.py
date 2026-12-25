"""离线闭环仿真。每次请求独立计算，不导入机器人接口，不改运行参数。"""
import json
import math
from pathlib import Path
from random import Random
from urllib.parse import parse_qs, urlsplit

from control import Controller, Gains, STOP, PERIOD, YAW_SIGN, MAX_W, MAX_V, TURN_ON

# 默认值、最小、最大、步长。延迟单位 ms。
DEFAULT = Gains()
FIELDS = {
    'error': (.48, -.70, .70, .01), 'height': (.44, .25, .85, .01),
    'vision': (100, 0, 400, 100), 'delay': (100, 0, 500, 100),
    'tau': (220, 20, 800, 20), 'noise': (.008, 0, .06, .002),
    'speed': (0, 0, .4, .02), 'response': (1.6, .4, 3, .1),
    'kp': (DEFAULT.kp, .1, 2., .05), 'kd': (DEFAULT.kd, 0, .6, .01),
    'ki': (0, 0, .3, .01), 'kh': (DEFAULT.kh, .2, 2., .1),
}


def baseline(e, h):
    """旧版单阈值建议，用来隔离控制律差异，不模拟实机安全检查。"""
    if h >= .78 or h < .12:
        return STOP
    if abs(e) > .06:
        return 0., math.copysign(MAX_W, e)*YAW_SIGN
    return (MAX_V, 0.) if h < .60 else STOP


def run(p, gains):
    rng = Random(42)
    c = Controller(gains) if gains else None
    see, act = round(p['vision']/100), round(p['delay']/100)
    alpha = 1 - math.exp(-1000*PERIOD/p['tau'])
    e, distance = p['error'], 1/p['height']
    v = yaw = rate = 0.
    measurements, commands, rows = [], [], []
    for i in range(121):
        t, h = i*PERIOD, 1/distance
        measurements.append((e+rng.gauss(0,p['noise']), h+rng.gauss(0,p['noise']/2)))
        if i < see:
            u = STOP
        else:
            x, r = measurements[i-see]
            if i > see:
                slope = (x-measurements[i-see-1][0])/PERIOD
                rate += .45*(slope-rate)
            # 一阶速度估计补偿视觉延迟。两组使用相同的估计、噪声和运动模型。
            x += rate*PERIOD*see
            if abs(x) > 1:
                u = c.reset() if c else STOP
            else:
                u = c.step(x,r,rate,t,i) if c else baseline(x,r)
        commands.append(u)
        rows.append([round(a,5) for a in (t, e, h, *u)])
        vx, w = commands[i-act] if i >= act else STOP
        v += alpha*(vx-v)
        yaw += alpha*(w-yaw)
        e += PERIOD*(p['speed']*math.cos(t) - p['response']*yaw*YAW_SIGN)
        distance = max(1., distance-2.2*v*PERIOD)
    return dict(rows=rows, metrics=metrics(rows, p['speed']))


def metrics(rows, moving):
    err = [r[1] for r in rows]
    last_out = max((i for i,e in enumerate(err) if abs(e)>TURN_ON), default=-1)
    turns = [math.copysign(1,r[4]) for r in rows if r[4]]
    switches = sum((a[3:] == [0,0]) != (b[3:] == [0,0]) for a,b in zip(rows,rows[1:]))
    peak = max(max(abs(a[j]-b[j]) for j in (3,4)) for a,b in zip(rows,rows[1:]))
    return dict(settle=None if moving or last_out+1>len(rows)-11 else rows[last_out+1][0],
                overshoot=None if moving or not err[0] else max(0, -min(err) if err[0]>0 else max(err)),
                reversals=sum(a!=b for a,b in zip(turns,turns[1:])),
                residual=sum(map(abs,err[-10:]))/10, switches=switches, peak=peak)


def compare(params):
    p = {}
    for k, (default, lo, hi, inc) in FIELDS.items():
        x = float(params.get(k, [default])[0])
        if not lo <= x <= hi:
            raise ValueError(k)
        p[k] = x
    gains = Gains(kp=p['kp'], kd=p['kd'], kh=p['kh'], ki=p['ki'])
    return {'fields':FIELDS, 'old':run(p, None),
            'p':run(p, Gains(kp=gains.kp, kd=0, kh=gains.kh)), 'tuned':run(p, gains)}


def serve(handler):
    url = urlsplit(handler.path)
    if url.path == '/sim':
        body = (Path(__file__).parent/'web/sim.html').read_bytes()
        mime = 'text/html'
    else:
        try:
            data = compare(parse_qs(url.query, max_num_fields=16))
        except ValueError:
            return handler.send_error(400)
        body = json.dumps(data, allow_nan=False, separators=(',',':')).encode()
        mime = 'application/json'
    handler.send_response(200)
    handler.send_header('Content-Type', mime+'; charset=utf-8')
    handler.send_header('Cache-Control', 'no-store')
    handler.send_header('Content-Length', str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)
