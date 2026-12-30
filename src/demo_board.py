"""Local demo. No robot, network client or sensor. Uses the production controller."""
from http.server import ThreadingHTTPServer
from math import sin
from threading import Lock, Thread
from time import monotonic
import sys

from src.gaits import AXES, DEFAULT, Velocity, registry
from src.demo_policy import JointPreview


def policy(name, x, y, yaw):
    return dict(role='velocity', name=name, command_limits=dict(
        vx=[x[0], x[1]], vy=[-y, y], vtheta=[-yaw, yaw]))


POLICIES = [dict(role='velocity', name='walk'),
            policy('decoupled_loco', (-.30, .40), .20, 1.0),
            policy('posture_loco', (-.28, .36), .18, .80),
            policy('posture_loco_deep', (-.28, .36), .18, .80),
            policy('perceptive_loco', (-.30, .45), .22, 1.0),
            policy('loco_reach', (-.20, .28), .14, .65)]


class DemoBoard:
    def __init__(self, session, bundles=None):
        self.session = session
        self.lock = Lock()
        self.mode = 'neutral'
        self.policy = None
        self.command = Velocity().body()
        self.stamp = -1.
        self.bundles = bundles or {}
        self.policies = POLICIES + [bundle.summary() for bundle in self.bundles.values()]
        self.profiles = registry(self.policies)
        self.episode = self.trace = self.failure = None

    def _velocity(self):
        ready = self.session.scene != 'blocked' or self.session.phase == 'STOPPING'
        fresh = monotonic()-self.stamp <= .30
        limits = self.profiles[self.policy or DEFAULT].limits
        effective = Velocity().body()
        if fresh and ready:
            for k, (low, high) in zip(AXES, limits):
                value = self.command[k]
                effective[k] = abs(value)*(high if value >= 0 else low)
        return ready, fresh, effective

    def advance(self):
        with self.lock:
            episode = self.episode
            if episode is None or self.failure:
                return
            velocity = self._velocity()[2]
        # Inference runs independently from status reads and the velocity writer.
        try:
            trace = episode.advance(velocity)
        except Exception as exc:
            with self.lock:
                if self.episode is episode:
                    self.failure = f'ONNX 演示中止 · {exc}'
            return
        with self.lock:
            if self.episode is episode:
                self.trace = trace

    def policy_worker(self, closed):
        due = monotonic()
        while not closed.is_set():
            self.advance()
            due += .02
            if due <= monotonic():
                due = monotonic()+.02
            closed.wait(max(0., due-monotonic()))

    def request(self, endpoint, body=None):
        with self.lock:
            if endpoint == 'mode':
                self.mode, self.policy = body['mode'], body.get('policy')
                bundle = self.bundles.get(self.policy)
                self.episode = JointPreview(bundle) if bundle is not None else None
                self.trace = None
                self.stamp = -1.
                self.command = Velocity().body()
                return {}
            if endpoint == 'command':
                assert self.mode == 'walk'
                self.command, self.stamp = body, monotonic()
                return {}
            assert endpoint == 'status'
            ready, fresh, effective = self._velocity()
            return dict(mode=self.mode, active_velocity_policy=self.policy, enabled=True,
                        policies=self.policies, health_blockers=[], healthy=not self.failure,
                        fault=self.failure or '', demo_onnx=self.trace,
                        walk_ready=ready, walk_blockers=[] if ready else ['demo_blocked'],
                        runaway_needs_neutral=False, imu_sample_fresh=True, servo_errors=[],
                        feedback_degraded=False, projected_gravity=[0., 0., -1.],
                        battery_min_v=7.9, battery_low_warn_v=7.2,
                        servo_max_temp_c=32., servo_temp_warn_c=65.,
                        input_fresh=fresh, requested_velocity=self.command,
                        effective_velocity=effective)


def run(output, preview):
    with ThreadingHTTPServer(('127.0.0.1', output.args.port), preview().handler()) as web:
        Thread(target=web.serve_forever, daemon=True, name='demo-web').start()
        print(f'[demo] http://127.0.0.1:{web.server_port}/ · 模拟数据，无设备连接', file=sys.stderr)
        frame = 0
        worker = None
        if output.virtual.bundles:
            worker = Thread(target=output.virtual.policy_worker, args=(output.closed,),
                            daemon=True, name='demo-onnx')
            worker.start()
        try:
            while not output.closed.is_set():
                now = monotonic()
                scene = output.session.scene
                frame += 1
                valid = scene != 'lost'
                x = 500+110*sin(now*1.5)
                h, raw_h = 240+25*sin(now), 245+25*sin(now)
                if scene == 'align':
                    x = 215
                elif scene == 'hold':
                    x, h, raw_h = 500, 372, 390
                def box(height):
                    return (x-70, 300-height/2, x+70, 300+height/2) if valid else None
                obs = dict(valid=valid, source='yolo', frame=frame, read_mono_s=now, processing_ms=0.,
                           state='tracking' if valid else 'lost', target_id=1)
                output.accept(obs, box(raw_h), box(h), (1000, 600), None)
                output.closed.wait(1/15)
        finally:
            output.closed.set()
            web.shutdown()
            if worker:
                worker.join(timeout=1.)
