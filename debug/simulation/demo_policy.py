"""Local ONNX preview with virtual joint feedback. Only loaded by --demo."""
from math import isfinite
import os
from pathlib import Path
import sys
from time import perf_counter

GRIPPERS = {'teleop_loco_gripper': 472, 'teleop_pose_gripper': 496}
RUNTIME = Path(__file__).resolve().parents[3] / 'mozi' / 'mozi_runtime_follow'


def load_grippers():
    """Use the deployed runtime's spec validation, ONNX sessions and golden tests."""
    root = Path(os.environ.get('MOZI_FOLLOW_RUNTIME', RUNTIME)).expanduser().resolve()
    python = root / 'python'
    models = python / 'mozi' / 'models'
    if not root.is_dir() and 'MOZI_FOLLOW_RUNTIME' not in os.environ:
        return {}  # Standalone FollowTracking without a local Mozi checkout.
    if not (python / 'mozi' / 'moves' / 'teleop_pose.py').is_file():
        raise RuntimeError(f'未找到夹爪版运行时 {root}')
    sys.path.insert(0, str(python))
    try:
        from mozi.policy import bundle as loader
        if Path(loader.__file__).resolve().parents[2] != python:
            raise RuntimeError('导入的 Mozi 运行时与配置不一致')
        bundles = {}
        for name, expected in GRIPPERS.items():
            b = loader.load_bundle(models / name)
            if (b.name != name or b.role != 'velocity' or b.observation_dim != expected
                    or b.action_dim != 12 or len(b.spec.obs_joints) != 19
                    or b.spec.dt != .02 or b.golden_error is None or not b.command_limits):
                raise RuntimeError(f'{name} · 模型接口或自检不匹配')
            bundles[name] = b
            print(f'[demo] {name} · ONNX {expected} → 12 · 自检误差 {b.golden_error:.3g}', file=sys.stderr)
        return bundles
    finally:
        sys.path.remove(str(python))


class JointPreview:
    """In-memory policy feedback. No bridge, HTTP client, or actuator is attached."""

    def sync_write_kp(self, ids, gains):
        """A simulated policy may request gains. There are no physical servos."""

    @property
    def encoder_velocities(self):
        velocity = self.obs.robot_state.motor_velocities
        return tuple(velocity[name] for name in self.motor_names)

    def __init__(self, bundle):
        from mozi.constants import MOTOR_TO_ID, NEUTRAL_POSE
        from mozi.moves.policy_walk import PolicyWalkMove
        from mozi.observer import Observation
        self.motor_names = tuple(MOTOR_TO_ID)
        self.obs = Observation()
        self.step = 0
        state = self.obs.robot_state
        state.gyro = [0., 0., 0.]
        state.projected_gravity = [0., 0., -1.]
        state.motor_positions = dict(NEUTRAL_POSE)
        state.motor_velocities = dict.fromkeys(NEUTRAL_POSE, 0.)
        self.move = PolicyWalkMove(self, bundle)

    def advance(self, velocity):
        from mozi.moves.move import MotorCommand, MoveState
        state = self.obs.robot_state
        dt = self.move.spec.dt
        state.time_s = self.step*dt
        self.step += 1
        self.obs.user_input.velocity = velocity
        cmd = MotorCommand()
        latency = None
        if self.move.state == MoveState.ACTIVE:
            inputs = self.move.prepare_inference(self.obs)
            t = perf_counter()
            action = self.move.infer(inputs)
            latency = round((perf_counter()-t)*1000, 3)
            self.move.apply_action(action, cmd)
            if self.move.runaway:
                raise RuntimeError('虚拟关节反馈触发策略保护')
        else:
            self.move.on_start(self.obs, cmd)

        # Simple first-order joint response, not a physics or balance test.
        for name, target in cmd.target_angles.items():
            delta = .20*(target-state.motor_positions[name])
            if not isfinite(delta):
                raise RuntimeError('策略输出非有限值')
            state.motor_velocities[name] = delta/dt
            state.motor_positions[name] += delta
        return dict(name=self.move.bundle.name, steps=self.move.inference_count,
                    inputs=self.move.bundle.observation_dim, outputs=self.move.bundle.action_dim,
                    inference_ms=latency, ramped=self.move.ramped_command())
