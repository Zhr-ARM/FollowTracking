"""In-process target provider for the camera pipeline and independent consumers."""
import threading
import time

from .config import timing as tm
from .estimation.fusion import ObservationBuffer
from .estimation.target import TargetState
from .estimation.kalman import OutputKalman
from .dashboard.events import EventStream


class TrackingSession:
    """Only target selection is exposed by a standalone vision server."""
    def __init__(self, args):
        self.lock = threading.Lock()
        self.tracking = 'largest' if args.no_wave else 'wave'
        self.pending_tracking = None

    def change(self, action, value=None):
        if action != 'tracking' or value not in ('wave', 'largest'):
            raise ValueError('仅支持切换视觉追踪模式')
        with self.lock:
            if self.pending_tracking:
                raise ValueError('正在切换追踪模式')
            if value != self.tracking:
                self.pending_tracking = value


class VisionPipeline(ObservationBuffer, EventStream):
    """One pipeline per capture. run() blocks, get_target() reads the latest snapshot."""
    now = staticmethod(time.monotonic)
    session_type = TrackingSession

    @classmethod
    def from_args(cls, argv=()):
        """Build the same vision pipeline as the CLI, without consuming host arguments."""
        from .main import parse_options
        return cls(parse_options(list(argv)))

    def __init__(self,args):
        self.args=args
        self.session = self.session_type(args)
        self.devices = None
        self.gap=args.gap_ms/1000
        self.horizon=args.predict_ms/1000
        self.changed=threading.Condition()
        self.images={}
        self.rate=self.valid_rate=self.p95=self.write_rate=None
        self.report = None
        self.written = 0
        self.skipped = 0
        self.latest=self.raw=None
        self.sample = self.control = None
        self.pending = {}
        self.kf = None if getattr(args, 'no_kalman', False) else OutputKalman(
            getattr(args, 'kf_noise', 1.), self.gap)
        self.closed=threading.Event()
        self.worker=threading.Thread(target=self.publish, name='kf-publish', daemon=True)
        self.sink=args.sink
        self.writer=threading.Thread(target=self.write_latest, name='kf-stdout', daemon=True)

    def image(self,key,number):
        with self.changed:
            self.images[key]=int(number)

    def start(self):
        self.writer.start()
        self.worker.start()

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


    def get_target(self):
        """Return a validated snapshot without waiting for the next video frame."""
        return TargetState.read(self.current(control=True))

    def enrich_packet(self, data):
        with self.session.lock:
            data['vision'] = dict(tracking=self.session.tracking,
                                  pending_tracking=self.session.pending_tracking)

    def observe_estimate(self, result, data, t, box):
        """Optional listener invoked after prediction, outside the sample lock."""

    def run(self):
        from . import pipeline
        from .dashboard.server import three_view
        try:
            self.start()
            pipeline.run(self.args, preview_class=three_view(pipeline.Preview, self),
                         measure=self.measure, switch_tracking=self.switch_tracking)
        finally:
            self.close()
