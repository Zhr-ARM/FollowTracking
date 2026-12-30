"""Latest-only publication; never block camera or KF on a slow reader."""
import json
import sys
import math
from ..config import timing as tm


class EventStream:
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
                            p95=self.p95,predict_ms=self.args.predict_ms,
                            backend=self.args.camera_backend)
        if web:
            self.enrich_packet(data)
        return data

    def publish(self):
        try:
            self._publish()
        finally:
            # A failed publisher must also stop the motion worker.
            self.closed.set()

    def _publish(self):
        interval=1./self.args.kf_hz
        due=self.now()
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
            self.observe_estimate(result, data, t, box)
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
            now=self.now()
            if due<=now:
                due += (int((now-due)/interval)+1)*interval
            self.closed.wait(due-now)
