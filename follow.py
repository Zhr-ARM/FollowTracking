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
from pathlib import Path
import signal
import sys
import threading
import time

import motion as motion
import src.timing as tm
from control import Controller

clock=time.monotonic
BOX_TIMEOUT = tm.BOX_TIMEOUT  # 从最后一次可靠观测计时。只影响输出框，不延长控制有效期。
HERE = Path(__file__).resolve().parent
MODELS = HERE / 'models'
if not MODELS.is_dir() and (HERE.parent/'models').is_dir():
    MODELS = HERE.parent / 'models'

def display_box(result, anchor, now, horizon):
    """补帧不回写 KF，不更改 valid。外推到上限后只保留最后位置。"""
    if result['valid']:
        return result['pred_box'], 'kf', result['age_ms']
    if anchor is None:
        return None, 'none', None
    stamp, box, velocity = anchor
    age = now - stamp
    if not 0 <= age < BOX_TIMEOUT:
        return None, 'none', None
    age_ms = round(age*1000, 1)
    current = stamp == result.get('read_mono_s')
    if not velocity:
        return list(box), 'observed' if current and age <= horizon else 'held', age_ms
    # 每次都从最后一份 KF 状态按时间计算，避免多次积分和虚假更新。
    cx, cy, w, h = (x + v*min(age, horizon) for x, v in velocity)
    width, height = result['size']
    if not all(map(math.isfinite,(cx,cy,w,h))) or not (1 <= w <= width and 1 <= h <= height):
        return list(box), 'held', age_ms
    x = min(max(0., cx-w/2), width-w)
    y = min(max(0., cy-h/2), height-h)
    p = [round(float(i),2) for i in (x,y,x+w,y+h)]
    if x != cx-w/2 or y != cy-h/2:
        return p, 'edge', age_ms
    return p, 'coast' if age <= horizon else 'held', age_ms


def estimate(sample, now, horizon):
    """Return a new estimate at now. Never update the source frame or KF."""
    if sample is None:
        return dict(kind='estimate', state='waiting', valid=False)
    obs, raw, box, size, motion, gap = sample
    age = now - obs['read_mono_s']
    result = dict(kind='estimate', state=obs['state'], valid=False,
                  frame=obs['frame'], read_mono_s=obs['read_mono_s'], size=size,
                  age_ms=round(1000*age, 1), gap_ms=gap, processing_ms=obs['processing_ms'],
                  read_ms=obs.get('read_ms'), track_ms=obs.get('track_ms'),
                  raw_box=raw, box=box, pred_box=None, pred_cx=None)
    if not obs['valid'] or obs['state'] != 'tracking' or obs['target_id'] != 1 or not box:
        if result['state'] == 'tracking':
            result['state'] = 'unconfirmed'
        return result
    result['cx'] = (box[0]+box[2])/2
    if not 0 <= age <= horizon:
        result['state'] = 'expired'
        return result
    if not motion:
        result['state'] = 'warmup'
        return result
    cx, cy, w, h = (x+v*age for x, v in motion)
    p = (cx-w/2, cy-h/2, cx+w/2, cy+h/2)
    if (not all(map(math.isfinite, p)) or w < 1 or h < 1
            or not 0 <= p[0] < p[2] <= size[0] or not 0 <= p[1] < p[3] <= size[1]):
        result['state'] = 'out_of_bounds'
        return result
    result.update(valid=True, state='predicted', pred_box=[round(x,2) for x in p],
                  pred_cx=round(cx,2), pred_ex_left=round(1-2*cx/size[0],5),
                  pred_height_ratio=round(h/size[1],5), vx_px_s=round(motion[0][1],2))
    for key in ('verify_age_ms', 'track_score'):
        if key in obs:
            result[key] = obs[key]
    return result


class PredictionOutput:
    """发布定时器与终端写入解耦。输出拥堵时跳过积压的旧估计。"""
    def __init__(self,args):
        self.args=args
        self.gap=args.gap_ms/1000
        self.horizon=args.predict_ms/1000
        self.changed=threading.Condition()
        self.images={}
        self.rate=self.valid_rate=self.p95=self.write_rate=None
        self.motion_exited = False
        self.report = None
        self.written = 0
        self.skipped = 0
        self.latest=None
        self.advice = self.sent = None
        self.preview_control = Controller()
        self.sample = self.anchor = None
        self.closed=threading.Event()
        self.worker=threading.Thread(target=self.publish,daemon=True)
        self.sink=args.sink
        self.writer=threading.Thread(target=self.write_latest, name='kf-stdout', daemon=True)

    def accept(self,obs,raw,box,size,motion):
        with self.changed:
            gap=None if self.sample is None else round(1000*(obs['read_mono_s']-self.sample[0]['read_mono_s']),1)
            if (obs.get('target_id') not in (None, 1) or obs['state'] in ('reset', 'stopped')
                    or self.sample and (gap < 0 or tuple(size) != self.sample[3])):
                self.anchor = None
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
                self.closed.set()
                print('KF output failed:', exc, file=sys.stderr, flush=True)
                import _thread
                _thread.interrupt_main()
                return
            with self.changed:
                self.written += 1
                self.skipped += data['seq'] - seq - 1
            seq = data['seq']

    def close(self):
        self.closed.set()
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
                data.update(images=dict(self.images),kf_hz=self.valid_rate,
                            publish_hz=self.rate,write_hz=self.write_rate,skipped=self.skipped,
                            motion_exited=self.motion_exited,p95=self.p95,predict_ms=self.args.predict_ms,
                            backend=self.args.camera_backend, advice=self.advice,
                            live=self.args.live, neutral=self.args.neutral, sent=self.sent)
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
            if source not in ('kf', 'none'):
                gaps[result['state']] += 1
            seq+=1
            data=dict(seq=seq,t_mono_s=round(t,6),frame=result.get('frame'),
                      read_mono_s=result.get('read_mono_s'),age_ms=result.get('age_ms'),
                      gap_ms=result.get('gap_ms'),size=result.get('size'),
                      processing_ms=result.get('processing_ms'),track_ms=result.get('track_ms'),
                      verify_age_ms=result.get('verify_age_ms'),
                      state=result['state'],valid=result['valid'],pred_box=box,
                      box_source=source,box_age_ms=box_age,
                      cx=result.get('pred_cx'),cy=None,vx_px_s=None,vy_px_s=None,
                      ex_left=result.get('pred_ex_left'),height_ratio=result.get('pred_height_ratio'))
            if result['valid']:
                y1,y2=data['pred_box'][1::2]
                data.update(cy=round((y1+y2)/2,2),vx_px_s=result['vx_px_s'],
                            vy_px_s=round(sample[4][1][1],2))
            elif box is not None:
                x1, y1, x2, y2 = box
                w, h = data['size']
                data.update(cx=round((x1+x2)/2,2), cy=round((y1+y2)/2,2),
                            ex_left=round(1-(x1+x2)/w,5), height_ratio=round((y2-y1)/h,5))
            advice = None if getattr(self.args, 'headless', False) else motion.proposal(
                result, t, getattr(self.args, 'live', False), self.preview_control)
            if previous is not None:
                deltas.append(1000*(t-previous))
                n+=1
                good+=int(data['valid'])
            else:
                mark=t
            previous=t
            report=t-mark>=tm.KF_STATS_INTERVAL and n>0
            with self.changed:
                self.latest, self.advice = data, advice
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

        def handler(self):
            original = super().handler()
            page = (HERE / 'web' / 'follow.html').read_bytes()
            class Handler(original):
                def do_GET(self):
                    route = self.path.partition('?')[0]
                    if route in ('/', '/predict'):
                        return self.send(200, 'text/html; charset=utf-8', page)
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
    sys.path.insert(0, str(HERE))
    import main_predict as vision
    from inspect import signature
    if not {'on_result','kf_gap','before_run'} <= set(signature(vision.main).parameters):
        raise SystemExit('请同步更新 main_predict.py，缺少启动前检查接口。')
    model = args.model or MODELS / vision.default_model_name(args.rotate)
    pose = args.pose_model
    for path in (model,pose):
        if not path.is_file():
            raise SystemExit(f'Missing model: {path}')
    output = PredictionOutput(args)
    # Keep main_predict's own detector, People, WaveGate, acquisition and loss handling.
    saved_preview, saved_argv = vision.Preview, sys.argv
    vision.Preview = three_view(saved_preview, output)
    sys.argv = [str(vision.__file__), '--model', str(model), '--pose-model', str(pose),
                '--camera-backend', args.camera_backend, '--port', str(args.port),
                '--preview-fps', str(args.preview_fps)]
    if args.wave_debug:
        sys.argv.append('--trace')
    if args.headless:
        sys.argv.append('--headless')
    for name in ('camera','camera_fps','size','video','pose_fps','rotate'):
        value = getattr(args,name)
        if value is not None:
            sys.argv.extend(['--'+name.replace('_','-'),str(value)])
    sys.argv.extend(args.vision_options)
    print(f'KF-OUT | native main_predict | {args.camera_backend} | target {args.kf_hz} Hz | '
          f'prediction limit {args.predict_ms} ms | models: {model.parent}',flush=True)
    controller = None
    if args.live:
        controller = threading.Thread(target=motion.run, args=(output,), name='mozi-motion')
        def interrupt(*_):
            output.closed.set()
            raise KeyboardInterrupt
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, interrupt)
    def prepare():
        if args.neutral or args.live:
            try:
                motion.ensure_neutral(live=args.live)
            except Exception as exc:
                raise SystemExit(f'[motion] 启动中止 · {exc}。请核对实际使能状态，程序不会自动卸力。') from exc
        output.start()
        if controller:
            print('[motion] LIVE | waiting for a verified target', file=sys.stderr, flush=True)
            controller.start()

    try:
        vision.main(on_result=output.accept, kf_gap=output.gap, before_run=prepare)
    finally:
        output.close()
        if controller and controller.ident is not None:
            controller.join()
        vision.Preview,sys.argv=saved_preview,saved_argv
        if (args.neutral or args.live) and output.worker.ident is not None:
            print('[motion] 程序结束，不自动卸力。请支撑机身并在板载控制页核对状态。', file=sys.stderr, flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False,epilog='Additional options pass through to main_predict.py, including --wave-gap, --wave-window and --wave-span.')
    parser.add_argument('--predict',action='store_true',help='Accepted for compatibility. Prediction is always enabled.')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--neutral',action='store_true',help='Enable neutral pose at startup, preview only, no walk')
    modes.add_argument('--live',action='store_true',help='Enable neutral pose at startup, then follow a verified target')
    parser.add_argument('--headless',action='store_true',help='No HTTP server or JPEG encoding')
    parser.add_argument('--web-hz',type=int,default=tm.WEB_HZ,metavar='1..60',help='Web sample rate only')
    parser.add_argument('--predict-ms',type=int,default=round(tm.KF_PREDICT_TIME*1000),metavar='1..600')
    parser.add_argument('--gap-ms',type=int,default=round(tm.KF_MAX_GAP*1000),metavar='1..5000')
    parser.add_argument('--kf-hz',type=int,default=tm.KF_OUTPUT_HZ,metavar='1..120')
    parser.add_argument('--camera-backend',choices=('local','mozi'),default='local')
    parser.add_argument('--camera',type=int)
    parser.add_argument('--camera-fps',type=int)
    parser.add_argument('--preview-fps',type=float,default=tm.PREVIEW_HZ)
    parser.add_argument('--port',type=int,default=8766)
    parser.add_argument('--size')
    parser.add_argument('--rotate',type=int,choices=(0,90,180,270),default=0,
                        help='Clockwise degrees before tracking. 90/270 select portrait YOLO unless --model is set.')
    parser.add_argument('--model',type=Path,help='Override the automatic YOLO model selection.')
    parser.add_argument('--pose-model',type=Path,default=MODELS/'yolov8n-pose_u8s8_conv_qdq.onnx')
    parser.add_argument('--video',type=Path)

    parser.add_argument('--pose-fps','--wave-hz',type=float,help='Forward to native --pose-fps; default from main_predict')
    parser.add_argument('--wave-debug',action='store_true',help='Enable native --trace for pose sampling and ID 1 events')
    args, args.vision_options=parser.parse_known_args()
    actuate = args.live or args.neutral
    if actuate and (args.camera_backend != 'mozi' or args.video is not None):
        parser.error('--neutral/--live require --camera-backend mozi and cannot be used with --video')
    if actuate and any(opt.startswith('--') and any(name.startswith(opt.split('=')[0])
            for name in ('--video','--camera-backend','--no-wave','--no-kalman'))
            for opt in args.vision_options):
        parser.error('Ambiguous vision options in --neutral/--live mode. Use full option names.')
    if '--no-wave' in args.vision_options or '--no-kalman' in args.vision_options:
        parser.error('Native wave and Kalman must be enabled for this entry point.')
    if not 1 <= args.predict_ms <= 600 or not 1 <= args.gap_ms <= 5000 or not 1 <= args.kf_hz <= 120 or not 1 <= args.web_hz <= 60:
        parser.error('Expected --predict-ms 1..600, --gap-ms 1..5000, --kf-hz 1..120, --web-hz 1..60')
    args.sink=sys.stdout
    with redirect_stdout(sys.stderr):
        run(args)


if __name__=='__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
