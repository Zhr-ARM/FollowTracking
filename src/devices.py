"""One explicit device connection per dashboard. Polling never writes to Mozi."""
import json
import secrets
from threading import Event, Lock, Thread
from time import monotonic

from motion import _check_start, upright
from src.gaits import DEFAULT, registry
from src.robot_link import NotListening, RobotLink
from src.timing import STATUS_MAX_AGE


class Rehearsal:
    """Run the same device controls against the existing in-memory board and ONNX worker."""
    ip = '5070ti'
    simulated = True
    preview = False

    def __init__(self, output):
        self.output = output
        state = output.session.snapshot()
        if not state['demo'] or state['running'] or state['stopping']:
            raise ValueError('请先停止当前演示')

    def status(self):
        return self.output.virtual.request('status')

    def event(self):
        if not self.preview:
            raise NotListening()
        return dict(self.output.current(), live=False, motion=self.output.session.snapshot())

    def control(self, action, value):
        self.output.session.change(action, value)

    def connected(self):
        return not self.output.closed.is_set()

    def owns_preview(self):
        return self.preview

    def launch(self):
        self.preview = True

    def end_preview(self):
        self.preview = False

    def close(self):
        self.preview = False


def neutral_blocker(s):
    if s.get('mode') == 'neutral' and s.get('enabled') is True:
        return '已使能，当前为默认姿态'
    if s.get('mode') != 'disarmed' or s.get('enabled') is not False:
        return '进入默认姿态前，请先确认机器人处于卸力状态'
    if s.get('hardware_ready') is not True or s.get('imu_ready') is not True:
        return '硬件或 IMU 尚未就绪'
    try:
        _check_start(s)
    except RuntimeError as exc:
        return str(exc)
    except (KeyError, TypeError, IndexError, ValueError, AttributeError):
        return '无法确认使能条件'
    if (s.get('healthy') is not True or s.get('health_blockers') != [] or s.get('fault') != ''
            or s.get('imu_sample_fresh') is not True or s.get('input_fresh') is not False
            or s.get('feedback_degraded') is not False or s.get('runaway_needs_neutral') is not False):
        return '无法确认运控健康状态或控制权'
    return ''


def controller_blocker(view, may_run):
    """Power control is independent of model selection and walk readiness."""
    if may_run or view.get('running') or view.get('stopping'):
        return '请先停止跟随并等待停止确认'
    if view.get('vision') in ('off', 'preview'):
        return ''
    if (view.get('controller') and view.get('running') is False and view.get('stopping') is False):
        if view.get('motion_exited') and view.get('state') == 'FAULT':
            return ''  # A confirmed dead worker cannot own control. Board checks still apply.
        if view.get('standby') and view.get('state') == 'IDLE' and not view.get('status_stale'):
            return ''
    return '无法确认跟随已停止，请检查跟随服务'


def power_review(view, may_run):
    """Read-only. Return the reason for blocking neutral and an optional stop record ID."""
    board = view.get('board')
    if not board:
        return view.get('board_error') or '等待运控状态', ''
    controller = controller_blocker(view, may_run)
    reason = view.get('neutral_blocker', '无法确认使能条件')
    record = board.get('stop_record', '') if not controller else ''
    if board.get('fault'):
        reason = '停机记录 ' + str(board['fault'])
        if board.get('watchdog_stop'):
            reason += '（主机看门狗超时）'
        if board.get('health_blockers'):
            reason += ' · 当前异常 ' + '、'.join(map(str, board['health_blockers']))
        elif board.get('healthy') is not True:
            reason += ' · 运控尚未恢复'
        if board.get('upright') is False:
            reason += ' · 机身未直立'
        elif board.get('upright') is None:
            reason += ' · 暂无有效姿态'
    return ' · '.join(filter(None, (reason, controller))), record


def stop_record(s, standing):
    """Identify a recorded MCU stop eligible for manual torque-off confirmation only."""
    details = s.get('fault_details') or {}
    if (s.get('fault') != 'Safety fault: mcu_fault' or not isinstance(details, dict)
            or details.get('blockers') != ['mcu_fault'] or s.get('mode') != 'disarmed'
            or s.get('enabled') is not False or s.get('input_fresh') is not False
            or s.get('active_velocity_policy') is not None or s.get('healthy') is not True
            or s.get('health_blockers') != [] or s.get('hardware_ready') is not True
            or s.get('feedback_degraded') is not False or standing is not True):
        return ''
    seq = details.get('feedback_sequence')
    stamp = details.get('mcu_sample_us')
    return f'{seq}-{stamp}' if type(seq) is int and type(stamp) is int else ''


def sample(link):
    """Read runtime and follow service independently. A camera can run without motion."""
    start = monotonic()
    view = dict(online=link.connected(), vision='unknown', board=None, gaits=[], controller=False,
                running=False, stopping=False, ready=False, selected=None, state=None,
                reason='', owned=link.owns_preview(), board_error='', vision_error='')
    if not view['online']:
        return view
    try:
        status = link.status()
        view['neutral_blocker'] = neutral_blocker(status)
        if 'policies' in status:
            view['gaits'] = [g.describe() for g in registry(status['policies']).values()]
        standing = None
        if status.get('imu_ready') is True and status.get('imu_sample_fresh') is True:
            try:
                standing = upright(status)
            except (KeyError, IndexError, TypeError):
                pass
        mode = status['mode']
        active = status.get('active_velocity_policy') or DEFAULT
        details = status.get('fault_details') or {}
        diagnostic = details.get('mcu_diagnostic') if isinstance(details, dict) else None
        watchdog = (isinstance(diagnostic, dict) and isinstance(diagnostic.get('fault_names'), list)
                    and 'host_watchdog' in diagnostic['fault_names'])
        view['board'] = dict(mode=mode, active=active if mode == 'walk' else None,
                             enabled=status['enabled'], healthy=status['healthy'],
                             input_fresh=status.get('input_fresh'),
                             requested=status.get('requested_velocity'), effective=status.get('effective_velocity'),
                             fault=status.get('fault') or '', health_blockers=status.get('health_blockers', []),
                             upright=standing, stop_record=stop_record(status, standing),
                             watchdog_stop=watchdog, neutral_remaining_s=status.get('neutral_remaining_s'),
                             ready=status['walk_ready'], blockers=status.get('walk_blockers', []),
                             battery=status.get('battery_min_v'), temperature=status.get('servo_max_temp_c'),
                             rtt_ms=round(1000*(monotonic()-start), 1))
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        view['board_error'] = str(exc) if isinstance(exc, ValueError) else '运控状态格式不兼容'
    try:
        event = link.event()
        m = event.get('motion') or {}
        if not isinstance(event.get('live'), bool) or not isinstance(m, dict):
            raise ValueError('无法识别视觉服务')
        if not link.simulated and m.get('demo'):
            raise ValueError('目标运行的是演示服务')
        control = (link.simulated or event['live']) and m.get('controllable') is True
        if control and not all(key in m for key in ('state','running','stopping','gaits','selected')):
            raise ValueError('控制接口版本不兼容')
        view.update(vision='live' if control else 'legacy' if event['live'] else 'preview',
                    frame=event.get('frame'), valid=event.get('valid'), backend=event.get('backend'),
                    controller=control, legacy=not m)
        if control:
            supported = {g['name'] for g in m['gaits'] if not g.get('unavailable')}
            for gait in view['gaits']:
                if gait['name'] not in supported and not gait['unavailable']:
                    gait['unavailable'] = '跟随服务不支持此模型'
            b = view['board']
            idle = bool(b and not m.get('status_stale') and m['state'] == 'IDLE'
                        and m['running'] is False and m['stopping'] is False)
            ready = (idle and b['mode'] == 'neutral' and b['enabled'] is True and b['healthy'] is True
                     and b['ready'] is True and not b['blockers'] and m.get('can_start') is True)
            standby = m.get('standby') is True
            view['motion_exited'] = event.get('motion_exited') is True
            view['status_stale'] = bool(m.get('status_stale'))
            view['start_blocker'] = m.get('start_blocker') or ''
            view['signals'] = {k:m.get(k) for k in (
                'frame','age_ms','desired','limited','normalized','sent','sent_age_ms','status_age_ms')}
            view['signals']['ramped'] = (m.get('board') or {}).get('ramped') if not view['status_stale'] else None
            selectable = ready or (idle and standby and b['mode'] in ('neutral', 'disarmed')
                                   and m.get('can_select') is True)
            view.update(state=m['state'], reason=m.get('reason'), selected=m['selected'],
                        running=m['running'], stopping=m['stopping'], ready=ready,
                        standby=standby, selectable=selectable)
    except NotListening:
        view['vision'] = 'off'
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        view.update(vision='unknown', controller=False, ready=False,
                    vision_error=str(exc) if isinstance(exc, ValueError) else '视觉状态格式不兼容')
    json.dumps(view, allow_nan=False)
    return view


class Connection:
    def __init__(self, link):
        self.link = link
        self.token = secrets.token_urlsafe(18)
        self.lock = Lock()
        self.closed = Event()
        self.wake = Event()
        self.view = {}
        self.stamp = 0.
        self.generation = 0
        self.pending = self.note = ''
        self.expected = None
        self.sent_at = self.confirmed_at = 0.
        self.may_run = False

    def watch(self):
        while not self.closed.is_set():
            self.wake.clear()
            self.refresh()
            self.wake.wait(.25 if self.link.simulated or self.pending else .4 if self.view.get('running') else 1.)

    def refresh(self):
        with self.lock:
            generation = self.generation
            if generation % 2:  # Never accept a read taken mid-command as confirmation.
                return
        stamp = monotonic()
        try:
            view = sample(self.link)
        except Exception:
            # A bad packet must never leave the last green state on screen.
            view = dict(online=False, vision='unknown', board_error='读取设备状态失败')
        with self.lock:
            if generation != self.generation or self.closed.is_set():
                return
            self.stamp, self.view = stamp, view
            controller = view.get('controller')
            b = view.get('board') or {}
            disarmed = (b.get('mode') == 'disarmed' and b.get('enabled') is False
                        and b.get('input_fresh') is False)
            idle = (controller and view['state'] == 'IDLE' and not view['running']
                    and not view['stopping'] and (b.get('mode') == 'neutral' or disarmed))
            exited = (controller and view.get('motion_exited') and view.get('state') == 'FAULT'
                      and view.get('running') is False and view.get('stopping') is False and disarmed)
            if controller and (view['running'] or view['stopping']):
                self.may_run = True
            elif exited:
                # A dead worker cannot accept stop. Power requests have their own feedback.
                self.may_run = False
                if self.pending in ('start', 'stop') or not (self.pending or self.note):
                    self.pending = ''
                    self.note = '跟随进程已退出，已确认卸力。再次跟随前请重新启动视觉。'
                    self.confirmed_at = monotonic()
            elif idle and self.pending not in ('start', 'stop'):
                self.may_run = False
            walk_ready = b.get('ready') is True and not b.get('blockers')
            neutral = (b.get('mode') == 'neutral' and b.get('enabled') is True
                       and b.get('healthy') is True and not b.get('health_blockers') and not b.get('fault')
                       and (b.get('neutral_remaining_s') == 0 or
                            b.get('neutral_remaining_s') is None and walk_ready)
                       and 'neutral_ramping' not in (b.get('blockers') or []))
            done = {'launch': (view['vision'] == 'preview' or
                               controller and (self.link.simulated or view.get('standby')),
                               '视觉已启动'),
                    'end_preview': (view['vision'] == 'off' and not view.get('owned'), '视觉已关闭'),
                    'select': (controller and view['selected'] == self.expected, '跟随服务已确认预选模型'),
                    'start': (controller and view['running'], '跟随服务已接受启动'),
                    'neutral': (neutral, '已进入默认姿态，' + ('步态就绪' if walk_ready else '步态未就绪')),
                    'disarm': (disarmed, '已确认卸力'),
                    'confirm_disarm': (disarmed and not b.get('fault'), '板端已确认卸力，未请求使能'),
                    'stop': (idle, '已停止跟随，已卸力' if disarmed else '已停止跟随，已回到站立待机')}
            if self.pending:
                ok, note = done[self.pending]
                if self.pending == 'neutral' and b.get('fault'):
                    self.note = '使能未完成，板端报告 ' + str(b['fault'])
                    self.pending = ''
                    self.confirmed_at = monotonic()
                    return
                if self.pending == 'start' and view.get('state') == 'FAULT':
                    self.note = view.get('reason') or '跟随启动失败'
                    self.pending = ''
                    self.confirmed_at = monotonic()
                    return
                if ok:
                    if self.pending == 'stop':
                        self.may_run = False
                    self.note, self.pending = note, ''
                    self.confirmed_at = monotonic()
                elif monotonic()-self.sent_at > {'launch':25,'neutral':15}.get(self.pending,6):
                    self.note = '操作结果未确认，请检查设备实际状态'
                    self.pending = ''

    def snapshot(self):
        with self.lock:
            view = self.view.copy()
            stale = not self.stamp or monotonic()-self.stamp > 3 or not view.get('online')
            ok = not stale and not self.pending
            b = view.get('board') or {}
            real = not self.link.simulated and view.get('online') is True
            if stale:
                reason, record = '设备状态过期，请复查', ''
            elif self.pending:
                reason, record = '等待操作结果', ''
            else:
                reason, record = power_review(view, self.may_run)
            can_neutral = (ok and real and not reason and b.get('mode') == 'disarmed'
                           and b.get('enabled') is False)
            can_disarm = (real and self.pending != 'disarm' and (stale or self.pending == 'neutral' or
                          b.get('mode') != 'disarmed' or b.get('enabled') is not False))
            uncertain = (stale or not view.get('controller') or not view.get('board')
                         or view.get('state') == 'FAULT' or not (view.get('running') or view.get('stopping')))
            note = self.note
            if self.confirmed_at and (stale or monotonic()-self.confirmed_at > 8
                                      or (self.may_run and note.startswith('已停止'))):
                note = ''
            return dict(view, token=self.token, ip=self.link.ip, simulated=self.link.simulated,
                        stale=stale, pending=self.pending, note=note,
                        age_ms=round(1000*(monotonic()-self.stamp)) if self.stamp else None,
                        can_launch=ok and view.get('vision') == 'off' and not view.get('owned') and not self.may_run,
                        can_close=bool(not self.may_run and ok and view.get('owned')),
                        can_select=bool(ok and view.get('gaits') and view.get('selectable') and not self.may_run),
                        can_neutral=bool(can_neutral), neutral_reason=reason,
                        confirm_disarm_id=(self.link.ip + '/' + record) if real and record else '',
                        can_disarm=bool(can_disarm),
                        can_start=bool(ok and view.get('gaits') and view.get('ready') and not self.may_run),
                        can_stop=self.may_run or self.pending in ('start','stop'),
                        can_forget=bool(self.stamp and not self.pending and (stale or uncertain and self.may_run)),
                        can_disconnect=bool(not self.pending and not self.may_run and not view.get('owned')))

    def command(self, action, value):
        view = self.snapshot()
        if action in ('neutral','disarm','confirm_disarm'):
            confirm = action == 'confirm_disarm'
            expected = view['confirm_disarm_id'] if confirm else self.link.ip
            if self.link.simulated or not expected or value != expected:
                raise ValueError('请重新核对实机 IP 并确认操作')
            if action == 'neutral' or confirm:
                if not confirm and not view['can_neutral']:
                    raise ValueError(view['neutral_reason'] or '无法确认使能条件')
                def invoke():
                    # Both reads must be fresh, including the time spent waiting on vision.
                    started = monotonic()
                    latest = sample(self.link)
                    reason, record = power_review(latest, self.may_run)
                    if not latest.get('online') or monotonic() - started >= STATUS_MAX_AGE:
                        raise ValueError('使能复查超时，请重新检查连接和机身状态')
                    if confirm:
                        if not record or self.link.ip + '/' + record != expected:
                            raise ValueError('停机记录或现场状态已变化，请复查')
                        # Explicit torque-off only. Never chain this with a neutral request.
                        self.link.power('disarmed')
                        return
                    if reason or latest.get('neutral_blocker') != '':
                        raise ValueError(reason or '无法确认使能条件')
                    self.link.power('neutral')
            else:
                # Independent of camera and worker availability.
                if not view['can_disarm']:
                    raise ValueError('设备已卸力、正在卸力或连接不可用')
                invoke = lambda: self.link.power('disarmed')
        elif action == 'launch' and view['can_launch']:
            # Avoid starting a duplicate if another client opened the port since the last poll.
            try:
                self.link.event()
            except NotListening:
                pass
            else:
                raise ValueError('已有视觉服务，请刷新状态')
            invoke = self.link.launch
        elif action == 'end_preview' and view['can_close']:
            if view.get('controller'):
                state = self.link.event().get('motion', {})
                if state.get('running') is not False or state.get('stopping') is not False:
                    raise ValueError('请先确认跟随已停止')
            invoke = self.link.end_preview
        elif action == 'stop' and view['can_stop']:
            invoke = lambda: self.link.control('stop', None)
        elif action in ('select', 'start') and view['can_select']:
            if not any(g['name'] == value and not g['unavailable'] for g in view['gaits']):
                raise ValueError('设备未提供此模型或跟随服务尚未适配')
            if action == 'start' and not view['can_start']:
                raise ValueError('请先在现场确认站立待机和步态就绪')
            if action == 'start' and value != view['selected']:
                raise ValueError('预选模型已变化，请重新确认')
            invoke = lambda: self.link.control(action, value)
        else:
            raise ValueError('当前设备状态不允许此操作，请检查连接和跟随状态')
        with self.lock:
            self.generation += 1
            self.note = ''
            self.confirmed_at = 0.
            self.pending, self.expected, self.sent_at = action, value, monotonic()
            if action == 'start':
                self.may_run = True
        try:
            invoke()
        except ValueError:
            with self.lock:
                self.pending = ''
                self.note = '请求失败或响应丢失，请核对设备实际状态'
            raise
        finally:
            with self.lock:
                self.generation += 1
            self.wake.set()

    def close(self):
        self.closed.set()
        self.wake.set()
        self.link.close()


class DeviceManager:
    def __init__(self, output, factory=RobotLink):
        self.output = output
        self.factory = factory
        self.active = None
        self.actions = Lock()

    def snapshot(self):
        current = self.active
        return current.snapshot() if current else {'token': None}

    def match(self, token):
        current = self.active
        if current is None or not token or token != current.token:
            raise ValueError('设备连接已变化，请刷新页面')
        return current

    def change(self, data):
        action = data['action']
        if not self.actions.acquire(timeout=4 if action in ('stop','disarm') else 0):
            raise ValueError('另一项操作正在执行，请稍后重试')
        try:
            if action in ('connect', 'rehearse'):
                if self.active:
                    raise ValueError('请先断开当前设备')
                if action == 'connect':
                    link = self.factory(data.get('ip', ''), data.get('username', 'arduino'),
                                        data.get('password', ''), data.get('fingerprint', ''))
                else:
                    link = Rehearsal(self.output)
                self.active = Connection(link)
                Thread(target=self.active.watch, daemon=True, name='device-status').start()
                return
            current = self.match(data.get('token'))
            if action in ('disconnect', 'forget'):
                view = current.snapshot()
                if not view['can_disconnect'] and not (action == 'forget' and view['can_forget']):
                    raise ValueError('请先停止跟随并关闭本次启动的视觉')
                self.close()
            elif action == 'refresh':
                current.wake.set()
            else:
                current.command(action, data.get('value'))
        finally:
            self.actions.release()

    def image(self, token):
        current = self.match(token)
        view = current.snapshot()
        if view['simulated'] or view['stale'] or view['vision'] not in ('live', 'preview', 'legacy'):
            raise ValueError('没有可用画面')
        payload = current.link.image()
        self.match(token)
        return payload

    def close(self):
        current, self.active = self.active, None
        if current:
            current.close()
