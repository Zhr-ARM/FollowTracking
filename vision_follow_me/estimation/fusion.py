"""Collect observations from the inference loop; only the KF thread consumes them."""
from .prediction import estimate
from ..config import timing as tm


class ObservationBuffer:
    """Latest-per-source slots, protected by the pipeline condition variable."""

    def measure(self, source, frame, coords, track_ms=None):
        """Queue one real observation. Never retain the image or re-use a result."""
        h, w = frame.image.shape[:2]
        arrived = self.now()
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
                obs['received_at'] = self.now()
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
            return self._tick(self.now())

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
