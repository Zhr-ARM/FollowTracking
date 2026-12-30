"""Bounded JSON Lines recorder. Producers enqueue scalars, never camera frames."""
from collections import deque
from datetime import datetime
from itertools import count
import json
from pathlib import Path
from shutil import copyfileobj
import sys
from threading import Event, Thread
from time import monotonic, time

LOG_PATH = Path(__file__).resolve().parents[1] / 'logs' / 'follow.jsonl'
MAX_BYTES = 2 * 1024 * 1024


class FollowLog:
    def __init__(self, path=LOG_PATH, limit=MAX_BYTES):
        self.path = Path(path)
        self.limit = limit
        self.pending = deque(maxlen=128)
        self.seq = count(1)
        self.start = monotonic()
        self.done = Event()
        self.writer = Thread(target=self._run, name='follow-log', daemon=True)

    def __enter__(self):
        self.writer.start()
        return self

    def __exit__(self, *_):
        self.done.set()
        self.writer.join(timeout=2.)

    def __call__(self, event, **data):
        if not self.done.is_set():
            self.pending.append((next(self.seq), time(), monotonic()-self.start, event, data))

    def _trim(self):
        # Keep the newest half, aligned to a complete line. Stream the copy
        # so compaction never loads a log-sized buffer in the robot process.
        temp = self.path.with_suffix('.jsonl.tmp')
        try:
            with self.path.open('rb') as src, temp.open('wb') as dst:
                src.seek(-self.limit//2, 2)
                src.readline(8192)
                copyfileobj(src, dst, length=32768)
            temp.replace(self.path)
        finally:
            temp.unlink(missing_ok=True)

    def _run(self):
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_bytes(b'')
            size = 0
            while True:
                closing = self.done.wait(.25)
                batch = bytearray()
                for _ in range(len(self.pending)):
                    seq, stamp, elapsed, event, data = self.pending.popleft()
                    row = dict(n=seq, time=datetime.fromtimestamp(stamp).isoformat(timespec='milliseconds'),
                               t=round(elapsed, 4), event=event, **data)
                    try:
                        line = json.dumps(row, ensure_ascii=False, allow_nan=False,
                                          separators=(',', ':')).encode() + b'\n'
                    except (ValueError, TypeError, OverflowError):
                        continue
                    if len(line) > min(8192, self.limit//2):
                        continue
                    if size + len(batch) + len(line) > self.limit:
                        if batch:
                            with self.path.open('ab') as dst:
                                dst.write(batch)
                            batch.clear()
                        self._trim()
                        size = self.path.stat().st_size
                    batch.extend(line)
                if batch:
                    with self.path.open('ab') as dst:
                        dst.write(batch)
                    size += len(batch)
                if closing:
                    return
        except OSError as exc:
            self.done.set()
            print(f'[log] {self.path}: {exc}', file=sys.stderr, flush=True)
