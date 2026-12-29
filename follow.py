#!/usr/bin/env python3
"""KF-OUT: latest NDJSON estimates on stdout, all diagnostics on stderr.
The original camera/tracker modules and main_predict.py must be beside this file.
Vision only by default. --neutral enables the default pose. --live also enables following.
"""
import argparse
from collections import Counter
from contextlib import redirect_stdout
import json
import math
import signal
import sys
import threading
import time

import main_predict as vision
import motion
import src.timing as tm
from src.perception import estimate, project
from src.session import FollowSession
from src import dashboard
from src.gaits import DEFAULT
from control import TARGET_HEIGHT, TOO_CLOSE, YAW_SIGN, YAW_START

clock=time.monotonic
BOX_TIMEOUT = tm.BOX_TIMEOUT  # 从最后一次可靠观测计时。只影响输出框，不延长控制有效期。

def display_box(result, anchor, now, horizon):
    """补帧不回写 KF，不更改 valid。外推到上限后只保留最后位置。"""
    if result['valid']:
        source = {'predicted':'kf', 'coasting':'kf-bridge'}.get(result['state'], 'observed')
        return result['pred_box'], source, result['age_ms']
    if anchor is None:
        return None, 'none', None
    stamp, box, velocity = anchor
    age = now - stamp
    if not 0 <= age < BOX_TIMEOUT:
        return None, 'none', None
    age_ms = round(age*1000, 1)
    if not velocity:
        return list(box), 'held', age_ms
    # 每次都从最后一份 KF 状态按时间计算，避免多次积分和虚假更新。
    cx, cy, w, h = project(velocity, min(age, horizon))
    width, height = result['size']
    if not all(map(math.isfinite,(cx,cy,w,h))) or not (1 <= w <= width and 1 <= h <= height):
        return list(box), 'held', age_ms
    x = min(max(0., cx-w/2), width-w)
    y = min(max(0., cy-h/2), height-h)
    p = [round(float(i),2) for i in (x,y,x+w,y+h)]
    if x != cx-w/2 or y != cy-h/2:
        return p, 'edge', age_ms
    return p, 'coast' if age <= horizon else 'held', age_ms


class PredictionOutput:
    """发布定时器与终端写入解耦。输出拥堵时跳过积压的旧估计。"""
    def __init__(self,args):
        self.args=args
        self.session = FollowSession(args)
        self.devices = None
        self.gap=args.gap_ms/1000
        self.horizon=args.predict_ms/1000
        self.changed=threading.Condition()
        self.images={}
        self.rate=self.valid_rate=self.p95=self.write_rate=None
        self.motion_exited = False
        self.report = None
        self.written = 0
        self.skipped = 0
        self.latest=self.raw=None
        self.sent = None
        self.sample = self.anchor = None
        self.last_input = None
        self.closed=threading.Event()
        self.worker=threading.Thread(target=self.publish, name='kf-publish', daemon=True)
        self.sink=args.sink
        self.writer=threading.Thread(target=self.write_latest, name='kf-stdout', daemon=True)

    def accept(self,obs,raw,box,size,motion):
        with self.changed:
            # Keep camera sequencing separate from the last real KF measurement.
            stamp = obs['read_mono_s']
            gap = None if self.last_input is None else round(1000*(stamp-self.last_input[0]),1)
            ordered = self.last_input is not None and stamp > self.last_input[0] and obs['frame'] > self.last_input[1]
            self.last_input = stamp, obs['frame']
            if (obs.get('target_id') not in (None, 1) or obs['state'] in ('reset', 'stopped')
                    or self.sample and (gap < 0 or tuple(size) != self.sample[3])):
                self.anchor = None
            if (obs.get('kf_miss') and not obs.get('blocked') and not obs['valid']
                    and obs['state'] == 'lost' and obs.get('target_id') == 1 and ordered
                    and self.sample and tuple(size) == self.sample[3]
                    and (obs.get('candidate_height') or 0.) < TOO_CLOSE):
                prior, last_raw, last_box, _, velocity, last_gap = self.sample
                age = stamp - prior['read_mono_s']
                if (prior['valid'] and prior['target_id'] == 1 and velocity and last_raw and last_box
                        and 0 < age < min(self.gap, self.horizon, tm.KF_COAST_TIME, tm.OBS_MAX_AGE)):
                    # Same frame number, timestamp and measured height. Repeated
                    # predictions cannot create a new confirmation or extend expiry.
                    self.sample = (dict(prior, state='coasting'), last_raw, last_box,
                                   tuple(size), velocity, last_gap)
                    return
            self.sample = (dict(obs), raw, box, tuple(size), motion, gap)
            observed = box if box is not None else raw
            if obs['valid'] and obs['state'] == 'tracking' and obs['target_id'] == 1 and observed is not None:
                x1, y1, x2, y2 = map(float, observed)
                if all(map(math.isfinite, (x1,y1,x2,y2))) and max(x1,0) < min(x2,size[0]) and max(y1,0) < min(y2,size[1]):
                    visible = (max(0,x1),max(0,y1),min(size[0],x2),min(size[1],y2))
                    velocity = tuple((float(x),float(v)) for x,v in motion) if motion else None
                    self.anchor = (obs['read_mono_s'], visible, velocity)

    def image(self,key,number):
        with self.changed:
            self.images[key]=int(number)

    def start(self):
        self.writer.start()
        self.worker.start()

    def write_latest(self):
        seq = 0
        while not self.closed.is_set():
            data = self.next_packet(seq, False)
            if data is None:
                continue
            try:
                self.sink.write(json.dumps(data,allow_nan=False,separators=(',',':'))+'\n')
                self.sink.flush()
                report = self.report
                if report is not None:
                    self.report = None
                    print(report, file=sys.stderr, flush=True)
            except (OSError,ValueError) as exc:
                print('KF output failed:', exc, file=sys.stderr, flush=True)
                return
            with self.changed:
                self.written += 1
                self.skipped += data['seq'] - seq - 1
            seq = data['seq']

    def close(self):
        self.closed.set()
        if self.devices:
            self.devices.close()
        with self.changed:
            self.changed.notify_all()
        if self.worker.ident is not None:
            self.worker.join(timeout=tm.THREAD_WAIT)
        if self.writer.ident is not None:
            self.writer.join(timeout=tm.THREAD_WAIT)

    def current(self, *, control=False):
        with self.changed:
            if not control:
                if self.latest is None:
                    return dict(seq=0,state='starting',valid=False)
                return dict(self.latest)
            sample = self.sample
        # 与 JSON 复用同一预测函数，但用运控取样时刻，避免排队或阻塞在 stdout。
        return estimate(sample, clock(), self.horizon)

    def next_packet(self,last,web):
        with self.changed:
            self.changed.wait_for(lambda:self.closed.is_set() or
                (self.latest is not None and self.latest['seq']>last), timeout=tm.THREAD_WAIT)
            if self.closed.is_set() or self.latest is None or self.latest['seq']<=last:
                return None
            data=dict(self.latest)
            if web:
                data.update(raw_box=self.raw,
                            raw_height=(self.raw[3]-self.raw[1])/data['size'][1] if self.raw else None,
                            images=dict(self.images),kf_hz=self.valid_rate,
                            publish_hz=self.rate,write_hz=self.write_rate,skipped=self.skipped,
                            motion_exited=self.motion_exited,p95=self.p95,predict_ms=self.args.predict_ms,
                            backend='模拟' if self.session.demo else self.args.camera_backend,
                            live=self.args.live or self.session.standby, neutral=self.args.neutral, sent=self.sent)
        if web:
            view = self.session.snapshot()
            data['motion'] = view
            data['sent'] = self.sent or view['reason']
            body = view.get('normalized')
            action = '停止'
            if body and body['vx']:
                action = '前进'
            elif body and body['vtheta']:
                action = '左转' if body['vtheta'] > 0 else '右转'
            data['advice'] = dict(action=action, reason=view['reason'], body=body,
                                  center=YAW_START, go=TARGET_HEIGHT)
        return data

    def publish(self):
        interval=1./self.args.kf_hz
        due=clock()
        previous=mark=None
        n=good=seq=written_at_mark=0
        deltas=[]
        gaps=Counter()
        while not self.closed.is_set():
            with self.changed:
                sample, anchor = self.sample, self.anchor
            t=clock()
            result=estimate(sample,t,self.horizon)
            box, source, box_age = display_box(result, anchor, t, self.horizon)
            if not result['valid'] and box is not None:
                gaps[result['state']] += 1
            seq+=1
            data=dict(seq=seq,t_mono_s=round(t,6),frame=result.get('frame'),
                      read_mono_s=result.get('read_mono_s'),age_ms=result.get('age_ms'),
                      gap_ms=result.get('gap_ms'),size=result.get('size'),
                      processing_ms=result.get('processing_ms'),track_ms=result.get('track_ms'),
                      verify_age_ms=result.get('verify_age_ms'),
                      state=result['state'],valid=result['valid'],pred_box=box,blocked=result.get('blocked'),
                      box_source=source,box_age_ms=box_age,
                      cx=result.get('pred_cx'),cy=None,vx_px_s=None,vy_px_s=None,
                      ex_left=result.get('pred_ex_left'),height_ratio=result.get('pred_height_ratio'))
            raw = result.get('raw_box') if result['valid'] and result['state'] != 'coasting' else None
            if result['valid']:
                y1,y2=data['pred_box'][1::2]
                data.update(cy=round((y1+y2)/2,2),vx_px_s=result['vx_px_s'],
                            vy_px_s=result['vy_px_s'])
            elif box is not None:
                x1, y1, x2, y2 = box
                w, h = data['size']
                data.update(cx=round((x1+x2)/2,2), cy=round((y1+y2)/2,2),
                            ex_left=round(1-(x1+x2)/w,5), height_ratio=round((y2-y1)/h,5))
            if not self.session.controllable:
                self.session.preview_tick(result, t)
            if previous is not None:
                deltas.append(1000*(t-previous))
                n+=1
                good+=int(data['valid'])
            else:
                mark=t
            previous=t
            report=t-mark>=tm.KF_STATS_INTERVAL and n>0
            with self.changed:
                self.latest, self.raw = data, raw
                if report:
                    self.rate=round(n/(t-mark),1)
                    self.write_rate=round((self.written-written_at_mark)/(t-mark),1)
                    written_at_mark=self.written
                    self.valid_rate=round(good/(t-mark),1)
                    self.p95=round(sorted(deltas)[math.ceil(n*.95)-1],2)
                self.changed.notify_all()
            if report:
                detail = ' '.join(f'{name}={n}' for name,n in gaps.items()) or '-'
                gaps.clear()
                self.report = (f"[KF-OUT] publish={self.rate}Hz written={self.write_rate}Hz valid={self.valid_rate}Hz "
                      f"p95={self.p95}ms seq={seq} frame={data['frame']} "
                      f"{data['state']} age={data['age_ms']}ms xy=({data['cx']},{data['cy']}) bridge_ticks[{detail}]")
                mark=t
                n=good=0
                deltas.clear()
            due+=interval
            now=clock()
            if due<=now:
                due += (int((now-due)/interval)+1)*interval
            self.closed.wait(due-now)


def three_view(base, output):
    class ThreeView(base):
        def put(self, key, frame, data):
            # Leave both source images untouched. JPEG is cached by frame in Preview.
            super().put(key, frame, data)
            output.image(key,frame.number)

        def tracking_jpeg(self):
            # Use the actual detection frame before acquisition, then the tracked
            # camera frame. A box from another timestamp would drift on motion.
            live = self.get('live')
            if live is None:
                return None
            frame, status = live
            if status.get('status') == 'lost':
                with output.changed:
                    sample = output.sample
                    latest_input = output.last_input
                if (sample and sample[0]['state'] == 'coasting' and latest_input
                        and latest_input[1] == frame.number and estimate(sample, clock(), output.horizon)['valid']):
                    # Overlay the prediction at image time, never a later frame's box.
                    at_frame = estimate(sample, frame.time, output.horizon)
                    payload, meta = self.jpeg('live')
                    if at_frame['valid'] and meta.get('frame') == frame.number:
                        return payload, dict(meta, source='kf', event='kf-bridge', status='tracking',
                                             box=at_frame['pred_box'], raw_box=None, score=None)
            candidate = self.get('yolo')
            if (not any(status.get(k) for k in ('preview_box','box','raw_box'))
                    and status.get('status') != 'tracking' and candidate and candidate[1].get('boxes')
                    and candidate[0].number <= frame.number
                    and frame.time-candidate[1].get('ready_time', candidate[0].time) < 1.0):
                payload, meta = self.jpeg('yolo')
                if meta.get('boxes') and meta['frame'] <= frame.number:
                    return payload, dict(meta, boxes=meta['boxes'][:20], status=status['status'],
                                         event=status.get('event'), source='detection')
            payload, meta = self.jpeg('live')
            return payload, dict(meta, source='tracker')

        def handler(self):
            preview = self
            original = super().handler()
            class Handler(original):
                def end_headers(self):
                    self.send_header('X-Frame-Options', 'DENY')
                    self.send_header('X-Content-Type-Options', 'nosniff')
                    super().end_headers()

                def do_POST(self):
                    dashboard.change(self, output.session, output.devices)

                def do_GET(self):
                    route = self.path.partition('?')[0]
                    if self.path == '/live.jpg?tracking=1':
                        result = preview.tracking_jpeg()
                        if result is None:
                            return self.send(503, 'text/plain', b'Waiting for camera')
                        return self.send(200, 'image/jpeg', *result)
                    if route in dashboard.PAGES:
                        return dashboard.serve_asset(self, route, output.devices)
                    if route.startswith('/device/'):
                        return dashboard.device_read(self, route, output.devices)
                    if route in ('/sim','/sim/data'):
                        from simulation import serve
                        return serve(self)
                    if route == '/classic':
                        self.path = '/'
                        return super().do_GET()
                    if route == '/predict.json':
                        return self.send(200,'application/json',json.dumps(
                            output.current(),allow_nan=False).encode())
                    if route not in ('/events','/kf.ndjson'):
                        return super().do_GET()
                    try:
                        self.send_response(200)
                        web = route == '/events'
                        self.send_header('Content-Type','text/event-stream; charset=utf-8' if web else 'application/x-ndjson')
                        self.send_header('Cache-Control','no-cache, no-transform')
                        self.send_header('X-Accel-Buffering','no')
                        self.send_header('Connection','close')
                        self.end_headers()
                        self.connection.settimeout(tm.WEB_TIMEOUT)
                        seq=0
                        while not output.closed.is_set():
                            data=output.next_packet(seq,web)
                            if data is None:
                                if web:
                                    self.wfile.write(b': idle\n\n')
                                    self.wfile.flush()
                                continue
                            seq=data['seq']
                            pkt=json.dumps(data,separators=(',',':'),allow_nan=False)
                            self.wfile.write((('data: '+pkt+'\n\n') if web else pkt+'\n').encode())
                            self.wfile.flush()
                            if web:
                                output.closed.wait(1./output.args.web_hz)
                    except OSError:
                        pass
                    finally:
                        self.close_connection = True
            return Handler
    return ThreeView


def run(args):
    """main_predict owns capture, wave selection, tracking and the KF."""
    paths = (args.model,) if args.no_wave else (args.model, args.pose_model)
    for path in (() if args.demo else paths):
        if not path.is_file():
            raise SystemExit(f'Missing model: {path}')
    output = PredictionOutput(args)
    controller = None
    if args.demo:
        from src.demo_board import DemoBoard
        from src.demo_policy import load_grippers
        from src.gaits import select
        try:
            output.virtual = DemoBoard(output.session, load_grippers())
            select(output.virtual.profiles, args.policy)
        except (OSError, ImportError, ValueError, RuntimeError) as exc:
            raise SystemExit(f'[demo] {exc}') from exc
    if getattr(args, 'devices', False):
        from src.devices import DeviceManager
        output.devices = DeviceManager(output)
        print('[devices] 设备管理已启用，等待手动连接', file=sys.stderr, flush=True)
    if output.session.controllable:
        controller = threading.Thread(target=motion.run, args=(output,), name='mozi-motion')
        def interrupt(*_):
            output.closed.set()
            raise KeyboardInterrupt
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, interrupt)
    try:
        if not args.demo and (args.neutral or args.live or output.session.standby):
            args._prepared_models = vision.prepare_models(args)
        if args.neutral or args.live:
            try:
                motion.ensure_neutral(live=args.live, policy=args.policy)
            except Exception as exc:
                raise SystemExit(f'[motion] 启动中止 · {exc}。请核对实际使能状态，程序不会自动卸力。') from exc
        output.start()
        if controller:
            label = 'DEMO' if args.demo else 'WEB-STANDBY' if output.session.standby else 'LIVE'
            action = 'waiting for target' if output.session.requested else 'waiting for dashboard start'
            print(f'[motion] {label} | {action}', file=sys.stderr, flush=True)
            controller.start()

        preview = three_view(vision.Preview, output)
        if args.demo:
            from src.demo_board import run as run_demo
            run_demo(output, preview)
        else:
            vision.run(args, output.accept, output.gap, preview)
    except (OSError, RuntimeError, ValueError, vision.cv2.error) as exc:
        raise SystemExit(f'Follow: {exc}') from exc
    finally:
        output.close()
        if controller and controller.ident is not None:
            controller.join()
        if (args.neutral or args.live or output.session.standby) and output.worker.ident is not None:
            print('[motion] 程序结束，不自动卸力。请支撑机身并在板载控制页核对状态。', file=sys.stderr, flush=True)


def main():
    parser = vision.argument_parser(__doc__)
    parser.set_defaults(port=8766, preview_fps=tm.PREVIEW_HZ)
    parser.add_argument('--predict',action='store_true',help=argparse.SUPPRESS)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--neutral',action='store_true',help='Enable neutral pose at startup, preview only, no walk')
    modes.add_argument('--live', action='store_true', help='Enable neutral, await web Start (headless starts automatically)')
    modes.add_argument('--web-standby', action='store_true',
                       help='Preview and wait for web control, never enable motors at startup')
    modes.add_argument('--demo', action='store_true', help='Dashboard with simulated targets and in-memory Mozi, no hardware')
    parser.add_argument('--devices', action='store_true', help='Enable manual SSH device management on the --demo dashboard')
    parser.add_argument('--auto-start', action='store_true', help='With --live, start tracking without a web click')
    parser.add_argument('--policy', default=DEFAULT, help='Velocity policy name or default (omit policy in Mozi API)')
    parser.add_argument('--yaw-sign', type=int, choices=(-1, 1), default=YAW_SIGN, help='Camera-left to turn sign')
    parser.add_argument('--web-hz',type=int,default=tm.WEB_HZ,help='Web sample rate only')
    parser.add_argument('--predict-ms',type=int,default=round(tm.KF_PREDICT_TIME*1000))
    parser.add_argument('--gap-ms',type=int,default=round(tm.KF_MAX_GAP*1000))
    parser.add_argument('--kf-hz',type=int,default=tm.KF_OUTPUT_HZ)
    args = vision.parse_args(parser)
    actuate = args.live or args.neutral or args.web_standby
    if args.web_standby and args.headless:
        parser.error('--web-standby requires the dashboard')
    if actuate and (args.camera_backend != 'mozi' or args.video is not None):
        parser.error('--neutral/--live/--web-standby require --camera-backend mozi and cannot be used with --video')
    if min(args.predict_ms, args.gap_ms) < 0 or min(args.kf_hz, args.web_hz) <= 0:
        parser.error('Expected non-negative prediction times and positive output rates')
    if not all(map(math.isfinite, (args.kf_hz, args.web_hz))):
        parser.error('Rates must be finite')
    if args.demo and (args.headless or args.video or args.camera_backend != 'local'):
        parser.error('--demo is standalone, with a web page and no video or camera')
    if args.devices and not args.demo:
        parser.error('--devices requires --demo on the operator workstation')
    if args.auto_start and not args.live:
        parser.error('--auto-start requires --live')
    if args.policy != DEFAULT and not (args.live or args.demo):
        parser.error('--policy requires --live or --demo')
    vision.configure_cpus(parser, args)
    args.sink=sys.stdout
    with redirect_stdout(sys.stderr):
        run(args)


if __name__=='__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
