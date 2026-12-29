"""Linux thread affinity. Keep CSI vision off Mozi's policy cores 2 and 3."""
import os
from pathlib import Path
import sys


def add_args(parser):
    for role, help_text in (
        ('vision', 'Mozi CSI: 0,1 (camera, tracking, status, web and native workers)'),
        ('inference', 'Mozi CSI: last vision CPU (YOLO / pose)'),
        ('motion', 'Mozi CSI: first vision CPU (control and sender)'),
    ):
        parser.add_argument('--'+role+'-cpus', default='auto',
                            help='auto, inherit or comma-separated Linux CPU IDs. '+help_text)


def choose(spec, allowed, auto):
    if spec == 'inherit':
        return None
    if spec == 'auto':
        mask = auto
    else:
        if not all(p.isascii() and p.isdecimal() for p in spec.split(',')):
            raise ValueError('expected auto, inherit or comma-separated CPU IDs')
        mask = set(map(int, spec.split(',')))
    if mask is not None and (not mask or not mask <= allowed):
        raise ValueError(f'choose available CPUs from {sorted(allowed)}')
    return sorted(mask) if mask else None


def pin(mask):
    if mask:
        os.sched_setaffinity(0, mask)
        if set(mask) != os.sched_getaffinity(0):
            raise RuntimeError(f'CPU affinity mismatch: {mask}')


def pose_helper(args):
    """Auto Mozi only. Explicit thread counts or affinity masks take precedence."""
    if (args.no_wave or args.camera_backend != 'mozi' or args.video
            or getattr(args, 'demo', False) or not getattr(args, 'auto_pose', False)
            or any(getattr(args, role + '_cpus') != 'auto'
                   for role in ('vision', 'inference', 'motion'))):
        return None
    plan = getattr(args, 'cpu_plan', {})
    if plan.get('vision') == [0, 1] and plan.get('inference') == [1]:
        return [0]
    return None


def configure_cpus(parser, args):
    roles = ('vision', 'inference', 'motion')
    specs = {k: getattr(args, k + '_cpus') for k in roles}
    linux = sys.platform.startswith('linux') and hasattr(os, 'sched_setaffinity')
    if not linux and any(s not in ('auto', 'inherit') for s in specs.values()):
        parser.error('Explicit CPU masks require Linux')
    csi = linux and args.camera_backend == 'mozi' and not args.video and not getattr(args, 'demo', False)
    try:
        allowed = os.sched_getaffinity(0) if linux else set()
        vision = choose(specs['vision'], allowed, allowed & {0, 1} if csi else None)
        plan = dict(vision=vision)
        for role, index in [('inference', -1), ('motion', 0)]:
            default = {vision[index]} if csi and vision else None
            plan[role] = choose(specs[role], allowed, default) or vision
        if vision:
            pin(vision)
            # NumPy / OpenCV may have created native workers at import time.
            for task in Path('/proc/self/task').iterdir():
                try:
                    os.sched_setaffinity(int(task.name), vision)
                except ProcessLookupError:
                    continue
        args.cpu_plan = plan
    except (ValueError, OSError, OverflowError, RuntimeError) as exc:
        parser.error(f'CPU affinity: {exc}')
    if any(plan.values()):
        print(f'[cpu] {plan} cv={args.threads} yolo={args.yolo_threads} pose={args.pose_threads} '
              f'nice={args.yolo_nice}', file=sys.stderr, flush=True)
