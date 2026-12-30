"""Follow controller thresholds and speed limits."""
KP, KD, KH = .75, .10, 1.2
CENTER, TARGET_HEIGHT, TOO_CLOSE = .10, .60, .78
# The upright image uses positive error on the left. Mozi turns left for +vtheta.
MAX_V, MAX_W, YAW_SIGN = .12, .30, 1
STOP = (0., 0.)

MAX_YAW, YAW_ACCEL = .27, .90
ALIGN_ENTER, ALIGN_EXIT = .36, .26
RESUME_HEIGHT = .58
NEAR_HEIGHT, FAST_HEIGHT, FAR_HEIGHT = .567, .428, .35  # KF box height / image height
YAW_START, YAW_STOP = .10, .06
TREND_LOOKAHEAD = .35  # seconds
TREND_MAX_VX = .04    # m/s
