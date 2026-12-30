#!/usr/bin/env python3
"""KF-OUT: latest NDJSON estimates on stdout, all diagnostics on stderr.
The original camera/tracker modules and main_predict.py must be beside this file.
Vision only by default. --neutral enables the default pose. --live also enables following.
"""
import argparse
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
from src.perception import estimate
from src.session import FollowSession
from src.follow_log import FollowLog, LOG_PATH
from src import dashboard
from src.gaits import DEFAULT
from control import TARGET_HEIGHT, YAW_SIGN, YAW_START

clock=time.monotonic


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
        self.sample = self.control = None
        self.pending = {}
        self.kf = None if getattr(args, 'no_kalman', False) else vision.OutputKalman(
            getattr(args, 'kf_noise', 1.), self.gap)
        self.closed=threading.Event()
        self.worker=threading.Thread(target=self.publish, name='kf-publish', daemon=True)
        self.sink=args.sink
        self.writer=threading.Thread(target=self.write_latest, name='kf-stdout', daemon=True)

    def measure(self, source, frame, coords, track_ms=None):
        """Queue one real observation. Never retain the image or re-use a result."""
        h, w = frame.image.shape[:2]
        arrived = clock()
        obs = dict(frame=frame.number, read_mono_s=frame.time, source=source,
                   received_at=arrived, processing_ms=round((arrived-frame.time)*1000, 1),
                   track_ms=track_ms, valid=True, target_id=1)
        self.accept(obs, coords, None, (w, h), None)

    def accept(self, obs, raw, box, size, motion):
        # The demo can supply an already filtered box and velocity.
        if not obs.get('valid') or obs.get('target_id') != 1 or raw is None:
            return
        x1, y1, x2, y2 = map(float, raw)
        if not (0 <= x1 < x2 <= size[0] and 0 <= y1 < y2 <= size[1]):
            return
        obs = dict(obs)
        source = obs.setdefault('source', 'track')
        with self.changed:
            if 'received_at' not in obs:
                obs['received_at'] = clock()
            self.pending[source] = obs, (x1, y1, x2, y2), box, tuple(size), motion

    def switch_tracking(self):
        """Called between inference jobs so old results cannot enter the new KF."""
        with self.session.lock:
            mode = self.session.pending_tracking
            if mode is None:
                return None
            with self.changed:
                self.pending.clear()
                self.sample = self.control = self.latest = self.raw = None
                self.images.clear()
                if self.kf is not None:
                    self.kf.reset()
            self.session.tracking = mode
            self.session.pending_tracking = None
            return mode

    def tick(self):
        """Single owner of the KF. Consume both slots once per independent tick."""
        with self.changed:
            return self._tick(clock())

    def _tick(self, now):
        pending, self.pending = self.pending, {}
        chosen = pending.get('track') or pending.get('yolo')
        if chosen:
            obs, raw, box, size, motion = chosen
            # Count silence from the last arrival, even when track wins this tick.
            stamp = max(value[0]['received_at'] for value in pending.values())
            # Keep the YOLO hit even when Track supplies this tick's KF box.
            if 'yolo' in pending:
                obs['yolo_at'] = pending['yolo'][0]['received_at']
            else:
                obs['yolo_at'] = self.sample[0]['yolo_at'] if self.sample else stamp
            obs['received_at'] = stamp
            dt = None if self.sample is None else stamp-self.sample[0]['received_at']
            if box is None:
                if self.kf is None:
                    box = raw
                else:
                    x, y, right, bottom = raw
                    box = self.kf.update((x, y, right-x, bottom-y), stamp, size[::-1],
                                         restart=dt is None or dt >= tm.KF_LOST_AFTER)
                    if self.kf.samples >= 2:
                        motion = tuple(a[:2] for a in self.kf.axes)
            self.sample = obs, raw, box, size, motion, None if dt is None else round(dt*1000, 1)
        result = estimate(self.sample, now, self.horizon)
        if result['valid']:
            raw = result['raw_box']
            result['raw_height'] = (raw[3]-raw[1])/result['size'][1]
            if not chosen:
                result['state'] = 'coasting'
        self.control = result
        return now, result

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
            value = self.control if control else self.latest
            return dict(value) if value is not None else dict(seq=0, state='waiting', valid=False)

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
        try:
            self._publish()
        finally:
            # A failed publisher must also stop the motion worker.
            self.closed.set()

    def _publish(self):
        interval=1./self.args.kf_hz
        due=clock()
        previous=mark=None
        n=good=seq=written_at_mark=0
        deltas=[]
        while not self.closed.is_set():
            t, result = self.tick()
            box = result.get('pred_box')
            seq+=1
            data=dict(seq=seq,t_mono_s=round(t,6),frame=result.get('frame'),
                      read_mono_s=result.get('read_mono_s'),age_ms=result.get('age_ms'),
                      gap_ms=result.get('gap_ms'),size=result.get('size'),
                      processing_ms=result.get('processing_ms'),track_ms=result.get('track_ms'),
                      measurement=result.get('measurement'),silence_ms=result.get('silence_ms'),
                      state=result['state'],valid=result['valid'],pred_box=box,blocked=result.get('blocked'),
                      box_source='kf' if box else 'none',box_age_ms=result.get('silence_ms'),
                      cx=result.get('pred_cx'),cy=None,vx_px_s=None,vy_px_s=None,
                      ex_left=result.get('pred_ex_left'),height_ratio=result.get('pred_height_ratio'))
            raw = result.get('raw_box') if result['valid'] else None
            if result['valid']:
                y1,y2=data['pred_box'][1::2]
                data.update(cy=round((y1+y2)/2,2),vx_px_s=result['vx_px_s'],
                            vy_px_s=result['vy_px_s'], height_rate=result['height_rate'])
            self.session.trace('kf', frame=data['frame'], state=data['state'], source=data['measurement'],
                               size=data['size'], box=box, height=data['height_ratio'], error=data['ex_left'],
                               height_rate=data.get('height_rate'), vx_px_s=data['vx_px_s'],
                               age_ms=data['age_ms'], silence_ms=data['silence_ms'],
                               yolo_silence_ms=result.get('yolo_silence_ms'))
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
                self.report = (f"[KF-OUT] publish={self.rate}Hz written={self.write_rate}Hz valid={self.valid_rate}Hz "
                      f"p95={self.p95}ms seq={seq} frame={data['frame']} "
                      f"{data['state']} age={data['age_ms']}ms xy=({data['cx']},{data['cy']}) source={data['measurement']}")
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
                kf = output.current(control=True)
                if kf['valid'] and kf['size'] == (frame.image.shape[1], frame.image.shape[0]):
                    payload, meta = self.jpeg('live')
                    if meta.get('frame') == frame.number:
                        return payload, dict(meta, source='kf', event='kf-bridge', status='tracking',
                                             box=kf['pred_box'], raw_box=None, score=None)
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


def run(args, log=None):
    """Vision supplies measurements. The publisher owns the follow KF."""
    paths = (args.model,) if args.no_wave else (args.model, args.pose_model)
    for path in (() if args.demo else paths):
        if not path.is_file():
            raise SystemExit(f'Missing model: {path}')
    output = PredictionOutput(args)
    output.session.log = log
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
        for sig in (signal.SIGINT, signal.SIGTERM, getattr(signal, 'SIGHUP', None)):
            if sig is None:
                continue
            signal.signal(sig, interrupt)
    try:
        if not args.demo and (args.neutral or args.live or output.session.standby):
            args._prepared_models = vision.prepare_models(args)
        if args.neutral or args.live:
            try:
                motion.ensure_neutral(live=args.live, policy=args.policy)
            except Exception as exc:
                raise SystemExit(f'[motion] 启动中止 · {exc}。请核对实际使能状态，程序不会自动卸力。') from exc
        if log:
            log('run', tracking=output.session.tracking, gait=output.session.selected,
                live=args.live, demo=args.demo, kf_hz=args.kf_hz)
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
            vision.run(args, preview_class=preview, measure=output.measure,
                       switch_tracking=output.switch_tracking, trace=output.session.trace)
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
    with redirect_stdout(sys.stderr), FollowLog() as log:
        print(f'[log] {LOG_PATH}', file=sys.stderr, flush=True)
        run(args, log)


if __name__=='__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
