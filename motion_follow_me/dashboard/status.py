"""Attach motion diagnostics to web events, never to raw vision output."""
from ..config.settings import TARGET_HEIGHT, YAW_START


def attach_motion(output, data):
    data.update(motion_exited=output.motion_exited,
                backend='模拟' if output.session.demo else output.args.camera_backend,
                live=output.args.live or output.session.standby, neutral=output.args.neutral)
    view = output.session.snapshot()
    data['motion'] = view
    data['sent'] = output.sent or view['reason']
    body = view.get('normalized')
    action = '停止'
    if body and body['vx']:
        action = '前进'
    elif body and body['vtheta']:
        action = '左转' if body['vtheta'] > 0 else '右转'
    data['advice'] = dict(action=action, reason=view['reason'], body=body,
                          center=YAW_START, go=TARGET_HEIGHT)
