"""Standalone tracking with a vision-only dashboard. No robot connection."""
from contextlib import redirect_stdout
import sys

from . import pipeline as vision
from .config import timing as tm
from .output import VisionPipeline


def add_output_args(parser):
    parser.set_defaults(port=8766, preview_fps=tm.PREVIEW_HZ)
    parser.add_argument('--web-hz',type=int,default=tm.WEB_HZ,help='Web sample rate only')
    parser.add_argument('--predict-ms',type=int,default=round(tm.KF_PREDICT_TIME*1000))
    parser.add_argument('--gap-ms',type=int,default=round(tm.KF_MAX_GAP*1000))
    parser.add_argument('--kf-hz',type=int,default=tm.KF_OUTPUT_HZ)


def validate_output(parser, args):
    if min(args.predict_ms, args.gap_ms) < 0 or min(args.kf_hz, args.web_hz) <= 0:
        parser.error('Expected non-negative prediction times and positive output rates')
    args.sink = sys.stdout


def parse_options(argv=None):
    parser = vision.argument_parser(__doc__)
    add_output_args(parser)
    args = vision.parse_args(parser, argv)
    validate_output(parser, args)
    vision.configure_cpus(parser, args)
    return args


def main():
    args = parse_options()
    with redirect_stdout(sys.stderr):
        try:
            VisionPipeline(args).run()
        except KeyboardInterrupt:
            pass
        except (OSError, RuntimeError, ValueError, vision.cv2.error) as exc:
            raise SystemExit(f'Vision: {exc}') from exc


if __name__ == '__main__':
    main()
