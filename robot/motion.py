"""Check and execute one Pool shot through native Task moves and a sampled strike."""

import csv
from dataclasses import dataclass, replace
from pathlib import Path
import time

from . import settings as cfg
from .aiming import aim_setup

import mujoco
import numpy as np
from scipy.optimize import brentq
from scipy.spatial.transform import Rotation

from src.utils.calibration import (
    CAD_RAIL_TOP_M, finite_vector, fit_calibration, flange_tip_offset, latest_points_file, point_in_frame,
    tool_rotation_for_heading,
)
from src.utils.config import ROBOT_IP, TCP_OFFSET_M, TCP_Z_ROT_DEG
from src.utils.robot import RobotPose, flange_telemetry, read_pose, read_six, read_start, send_plan, task_move_and_wait
from src.utils.simulation import (
    DEFAULT_SEED_DEG, Engine, UnreachableError, euler_xyz, joint_path, limits_from_urdf, make_line_model,
    plan_joints, start_joints_deg, verify_strike,
)
from src.utils.stroke_geometry import stroke_xy
from src.utils.trajectory import DT, avoidance_path, strike_profile


@dataclass(frozen=True)
class Shot:
    cue: np.ndarray
    theta_deg: float
    level: int
    others: tuple
    distances_m: tuple[float, float] | None = None

    @classmethod
    def parse(cls, command, table=None, *, distances_mm=None):
        if not isinstance(command, dict) or command.get("type") != "shot_command" or command.get("frame") != "T":
            raise ValueError("Expected a shot_command in frame T")
        cue = finite_vector(command.get("cue_pos_m"), 2, "Cue position")
        theta = float(command.get("phi_deg", np.nan))
        level = command.get("stroke_level")
        if not np.isfinite(theta) or type(level) is not int or not 1 <= level <= len(cfg.SPEED_M_S_BY_LEVEL):
            raise ValueError("Expected a finite heading and integer stroke_level 1 through 5")
        others = ()
        if table is not None:
            if not isinstance(table, dict) or table.get("type") != "table_state" or table.get("frame") != "T":
                raise ValueError("Expected the GUI's table_state in frame T")
            balls = [(b["class"], finite_vector([b["x"], b["y"]], 2, "Ball position")) for b in table["balls"]]
            cues = [xy for name, xy in balls if name == "cue"]
            if len(cues) != 1 or np.linalg.norm(cues[0] - cue) > .0005:
                raise ValueError("The table state and shot must refer to the same cue ball")
            others = tuple(xy for name, xy in balls if name != "cue")
        distances = None
        if distances_mm is not None:
            values = finite_vector(distances_mm, 2, "Acceleration and braking distances")
            if np.any(values <= 0):
                raise ValueError("Acceleration and braking distances must be positive")
            distances = tuple(values / 1000)
        return cls(cue, (theta + 180) % 360 - 180, level, others, distances)


@dataclass(frozen=True)
class Move:
    label: str
    tip: np.ndarray
    rotation: np.ndarray
    level: int = cfg.TASK_LEVEL

    def flange_pose(self, tip_in_tool):
        offset_rotation = Rotation.from_euler("z", -TCP_Z_ROT_DEG, degrees=True)
        rotation = Rotation.from_matrix(self.rotation) * offset_rotation
        return np.r_[self.tip - self.rotation @ tip_in_tool, euler_xyz(rotation)].tolist()


@dataclass
class TaskPath:
    moves: tuple
    ends: list
    states: np.ndarray
    time_s: np.ndarray
    stop_at_waypoints: bool = False


@dataclass
class CheckedRoute:
    name: str
    shot: Shot
    avoidance_m: float
    snapshot: RobotPose | None
    approach: TaskPath
    plan: dict
    strike_states: np.ndarray
    returning: TaskPath
    tip_in_tool: np.ndarray
    min_workspace_sigma: float

    def replay_data(self):
        strike_time = DT * np.arange(1, len(self.strike_states))
        offset = self.approach.time_s[-1]
        return (np.vstack((self.approach.states, self.strike_states[1:], self.returning.states[1:])),
                np.r_[self.approach.time_s, offset + strike_time,
                      offset + strike_time[-1] + self.returning.time_s[1:]])


@dataclass(frozen=True)
class PreparedStrike:
    target: Move
    start_joints_deg: np.ndarray
    plan: dict
    flange_offset: np.ndarray
    returning: TaskPath


def _check_strike_start(position, rotation, target):
    angle = Rotation.from_matrix(rotation @ target.rotation.T).magnitude()
    if np.linalg.norm(position - target.tip) > .002 or angle > np.deg2rad(1):
        raise ValueError("Measured TCP is outside the strike-start tolerance")


def _check_contact(model, data, joints, label):
    data.qpos[:] = joints
    mujoco.mj_forward(model, data)
    for contact in data.contact:
        if contact.dist < -1e-5:
            names = (model.geom(contact.geom1).name, model.geom(contact.geom2).name)
            raise ValueError(f"{label}: contact between {names[0]} and {names[1]}")


class WorkspaceMarginError(ValueError):
    def __init__(self, description, sigma):
        super().__init__(f"Near singularity: {description} | model minimum {cfg.MIN_WORKSPACE_SIGMA:.3f} m/rad")
        self.sigma = sigma


def check_workspace_margin(model, states, stage):
    """Measure the least available Cartesian motion over the entire sampled route."""
    scratch = mujoco.MjData(model)
    site = model.site("tcp").id
    jacobian = np.empty((6, model.nv))
    minimum, lowest_at = np.inf, 0
    for index, joints in enumerate(states):
        scratch.qpos[:] = joints
        mujoco.mj_kinematics(model, scratch)
        mujoco.mj_comPos(model, scratch)
        mujoco.mj_jacSite(model, scratch, jacobian[:3], jacobian[3:], site)
        jacobian[3:] *= cfg.WORKSPACE_ROTATION_SCALE_M
        sigma = np.linalg.svd(jacobian, compute_uv=False)[-1]
        if sigma < minimum:
            minimum, lowest_at = sigma, index

    description = (f"{stage} | sigma_min {minimum:.4f} m/rad at sample {lowest_at + 1}/{len(states)}"
                   f" | J3 {np.rad2deg(states[lowest_at, 2]):.1f} deg")
    if minimum < cfg.MIN_WORKSPACE_SIGMA:
        raise WorkspaceMarginError(description, float(minimum))
    print(description, flush=True)
    return float(minimum)


def braking_jerk(velocity, impact_sample):
    acceleration = np.gradient(velocity, DT, axis=0)
    jerk = np.gradient(acceleration, DT, axis=0)[impact_sample:]
    return float(np.linalg.norm(jerk, axis=1).max())


class TaskPathIKError(ValueError):
    pass


def _sample_task_move(engine, data, q, move, tip_in_tool):
    xyz, rotation = engine._kinematics(data, q)
    flange = xyz - rotation @ tip_in_tool
    delta = move.tip - move.rotation @ tip_in_tool - flange
    rotvec = Rotation.from_matrix(move.rotation @ rotation.T).as_rotvec()
    distance, angle = np.linalg.norm(delta), np.linalg.norm(rotvec)
    count = max(1, int(np.ceil(distance / .004)), int(np.ceil(angle / np.deg2rad(2))))
    # Viewer timing is illustrative. The controller uses the configured native speed level.
    duration = max(.20, distance / (.28 if move.level == cfg.LIFT_TASK_LEVEL else .14), angle / 1.6)
    states = []
    for i in range(1, count + 1):
        u = i / count
        orientation = Rotation.from_rotvec(u * rotvec).as_matrix() @ rotation
        try:
            q = engine._ik(data, q, flange + u * delta + orientation @ tip_in_tool, orientation)
        except ValueError as error:
            lower, upper = engine.limits.T
            nearest = np.argmin(np.minimum(q - lower, upper - q))
            lo, at, hi = np.rad2deg([lower[nearest], q[nearest], upper[nearest]])
            raise TaskPathIKError(
                f"{move.label}: {error} at {u:.0%}; nearest model limit is J{nearest + 1} "
                f"({at:.1f}° in [{lo:g}°, {hi:g}°])"
            ) from error
        _check_contact(engine.model, data, q, move.label)
        states.append(q.copy())
    return move, states, np.linspace(duration / count, duration, count)


def _opposite_yaw_waypoint(tip, rotation, move, tip_in_tool):
    rotvec = Rotation.from_matrix(move.rotation @ rotation.T).as_rotvec()
    angle = np.linalg.norm(rotvec)
    if angle < np.deg2rad(2):
        return None
    # Split the longer rotation into two short native moves along the flange line.
    mid_rotation = Rotation.from_rotvec((.5 - np.pi / angle) * rotvec).as_matrix() @ rotation
    flange_mid = (tip - rotation @ tip_in_tool + move.tip - move.rotation @ tip_in_tool) / 2
    return replace(move, label=f"Opposite yaw before {move.label}", rotation=mid_rotation,
                   tip=flange_mid + mid_rotation @ tip_in_tool)


def check_task_path(engine, start, moves, tip_in_tool, *, alternate_yaw=True, stop_at_waypoints=False):
    """Check each flange move and try the opposite yaw when continuous IK fails."""
    data = mujoco.MjData(engine.model)
    q = start.copy()
    states, times, ends, planned_moves = [q.copy()], [0.0], [], []
    _check_contact(engine.model, data, q, "Initial pose")
    for move in moves:
        try:
            segments = [_sample_task_move(engine, data, q, move, tip_in_tool)]
        except TaskPathIKError as shortest:
            if not alternate_yaw:
                raise
            xyz, rotation = engine._kinematics(data, q)
            mid = _opposite_yaw_waypoint(xyz, rotation, move, tip_in_tool)
            if mid is None:
                raise
            try:
                first = _sample_task_move(engine, data, q, mid, tip_in_tool)
                second = _sample_task_move(engine, data, first[1][-1], move, tip_in_tool)
            except ValueError as alternate:
                raise ValueError(f"{shortest}\nOpposite yaw: {alternate}") from alternate
            print(f"{shortest}\n{move.label}: opposite yaw via a checked intermediate waypoint.", flush=True)
            segments = [first, second]
        for waypoint, samples, elapsed in segments:
            if stop_at_waypoints:
                # Keep the checked spatial samples and use a rest-to-rest time law in the preview.
                duration = elapsed[-1]
                elapsed = 1.875 * duration * np.array([
                    brentq(lambda u: u**3 * (10 + u * (-15 + 6 * u)) - progress, 0, 1)
                    for progress in elapsed / duration
                ])
            states.extend(samples)
            times.extend(times[-1] + elapsed)
            q = samples[-1]
            ends.append(q)
            planned_moves.append(waypoint)
            if stop_at_waypoints:
                states.append(q.copy())
                times.append(times[-1] + .2)
    return TaskPath(tuple(planned_moves), ends, np.asarray(states), np.asarray(times), stop_at_waypoints)


def check_raised_approach(engine, start, moves, tip_in_tool):
    options = dict(alternate_yaw=False, stop_at_waypoints=True)
    try:
        return check_task_path(engine, start, moves, tip_in_tool, **options)
    except ValueError as shortest:
        raised, turn = moves[:2]
        mid = _opposite_yaw_waypoint(raised.tip, raised.rotation, turn, tip_in_tool)
        if mid is None:
            raise
        # A turn can succeed at the raised pose and still fail farther along the approach.
        print(f"{shortest}\nRechecking the entire raised approach with the opposite yaw.", flush=True)
        try:
            return check_task_path(engine, start, (raised, mid, *moves[1:]), tip_in_tool, **options)
        except ValueError as alternate:
            raise ValueError(f"{shortest}\nOpposite yaw at raised pose: {alternate}") from alternate


class Planner:
    def __init__(self, points, wait, approach_m, brake_m, avoidance_m, manual_z_m, *, table_pose=None):
        center = np.asarray(cfg.TABLE_CORRECTION_CENTER_M)
        if table_pose is None:
            points = latest_points_file() if points is None else Path(points)
            self.calibration = fit_calibration(points, center_cad_on_points=True, rail_top_origin=True)
            offset_m, yaw_deg = cfg.TABLE_CORRECTIONS_BY_FILE.get(
                points.name, (cfg.TABLE_POSITION_CORRECTION_M, cfg.TABLE_YAW_CORRECTION_DEG),
            )
            correction = np.eye(4)
            correction[:3, :3] = Rotation.from_euler("z", yaw_deg, degrees=True).as_matrix()
            correction[:3, 3] = center + offset_m - correction[:3, :3] @ center
            self.transform = self.calibration["T_base_from_table"] @ correction
        else:
            center_base, yaw_deg = table_pose
            self.transform = np.eye(4)
            self.transform[:3, :3] = Rotation.from_euler("z", yaw_deg, degrees=True).as_matrix()
            self.transform[:3, 3] = center_base - self.transform[:3, :3] @ center
            self.calibration = dict(cad_cloth_center_table_m=center - [0, 0, CAD_RAIL_TOP_M],
                                    tip_offset_tcp_m=flange_tip_offset(TCP_OFFSET_M, TCP_Z_ROT_DEG))
        self.calibration["T_base_from_table"] = self.transform
        self.calibration["T_table_from_base"] = np.linalg.inv(self.transform)
        self.approach_m, self.brake_m, self.avoidance_m = approach_m, brake_m, avoidance_m
        cloth = self.calibration["cad_cloth_center_table_m"][2]
        self.ball_z = cloth + cfg.BALL_RADIUS_M + manual_z_m
        self.impact_z = cfg.STROKE_Z_M + manual_z_m
        cad = self.transform.copy()
        cad[:3, 3] = point_in_frame(self.transform, self.calibration["cad_cloth_center_table_m"])
        cad[:3, 3] += manual_z_m * self.transform[:3, 2]
        self.calibration["T_base_from_cad"] = cad
        self.flange_offset = flange_tip_offset(TCP_OFFSET_M, TCP_Z_ROT_DEG, self.calibration["tip_offset_tcp_m"])
        self.tip_in_tool = Rotation.from_euler("z", -TCP_Z_ROT_DEG, degrees=True).apply(self.flange_offset)
        self.wait_pool = np.asarray(cfg.WAIT_POSES_M[wait])
        self.wait = self.move("Waiting pose", self.wait_pool, 0.0)
        self.center_xy = self.calibration["cad_cloth_center_table_m"][:2]
        self.limits = limits_from_urdf()
        if table_pose is not None:
            self.seeds = np.asarray([cfg.WORKSPACE_WAIT_SEED_DEG, DEFAULT_SEED_DEG])
        else:
            seeds = [self.calibration.get("joint_positions_deg", [DEFAULT_SEED_DEG])]
            for other in cfg.recent_teaching_files():
                if other != points:
                    seeds.append(fit_calibration(other).get("joint_positions_deg", [DEFAULT_SEED_DEG]))
            self.seeds = np.vstack(seeds)
        self._impact_model = None
        self._last_impact_seed = None

    def move(self, label, xyz, theta, level=cfg.TASK_LEVEL):
        direction = self.transform[:3, :3] @ Rotation.from_euler("z", theta, degrees=True).apply([1, 0, 0])
        return Move(label, point_in_frame(self.transform, xyz), tool_rotation_for_heading(direction), level)

    def _scene(self, shot, snapshot, *, include_cue=False):
        xy = () if shot is None else shot.others
        if include_cue:
            xy = (*xy, shot.cue)
        # The optional Z correction translates the physical surface and modeled ball centers together.
        balls = [(point_in_frame(self.transform, np.r_[p, self.ball_z]), cfg.BALL_RADIUS_M) for p in xy]
        model, offset = make_line_model(self.calibration, snapshot, include_table=True, balls=balls)
        model.opt.timestep = DT
        model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
        return model, offset

    def _geometry(self, shot, avoidance_m):
        approach, brake = shot.distances_m or (self.approach_m, self.brake_m)
        start, hit, stop, direction = stroke_xy(shot.cue, shot.theta_deg, approach, brake, cfg.BALL_RADIUS_M)
        return (np.r_[start, self.impact_z], np.r_[hit, self.impact_z], np.r_[stop, self.impact_z + avoidance_m],
                self.transform[:3, :2] @ direction)

    @property
    def impact_model(self):
        if self._impact_model is None:
            self._impact_model, _ = make_line_model(self.calibration, None, include_table=False)
        return self._impact_model

    def check_impact_workspace(self, shot):
        """Check whether a feasible pose exists at the selected contact point."""
        _, hit, _, _ = self._geometry(shot, 0)
        target = self.move("Impact", hit, shot.theta_deg)
        seeds = [cfg.WORKSPACE_WAIT_SEED_DEG, *self.seeds, DEFAULT_SEED_DEG]
        if self._last_impact_seed is not None:
            seeds.insert(0, self._last_impact_seed)
        best = None
        with Engine(self.impact_model) as engine, engine.lock:
            for seed in seeds:
                try:
                    angles = start_joints_deg(engine, target.tip, target.rotation, [seed])
                except ValueError:
                    continue
                try:
                    margin = check_workspace_margin(engine.model, np.deg2rad(angles)[None, :], "Impact")
                except WorkspaceMarginError as error:
                    if best is None or error.sigma > best.sigma:
                        best = error
                else:
                    self._last_impact_seed = angles
                    return margin
        if best is not None:
            raise best
        raise UnreachableError("No in-limit IK solution found for the selected impact pose")

    def aiming_setup(self, smooth_lift):
        cad_origin = point_in_frame(self.calibration["T_table_from_base"], self.calibration["T_base_from_cad"][:3, 3])
        return aim_setup(self.transform[:3, :3], self.tip_in_tool, cad_origin,
                         self.impact_z, self.ball_z, smooth_lift)

    def _waypoints(self, shot, name, start, stop, avoidance_m):
        theta = shot.theta_deg
        hover = start + [0, 0, cfg.HOVER_ABOVE_START_M]
        z = max(cfg.TRANSIT_Z_M, hover[2], self.wait_pool[2], stop[2] + cfg.POST_STRIKE_LIFT_M)
        center = self.move("Center above table", np.r_[self.center_xy, z], theta)
        above_start = self.move("Transit above start", np.r_[start[:2], z], theta)
        approach = []
        if name == "center":
            approach.extend((center, above_start))
        elif name == "raised":
            raised = self.move("Raise above waiting pose", np.r_[self.wait_pool[:2], z], 0.0)
            approach.append(raised)
            if theta != 0.0:
                # Keep the flange pivot fixed while the off-axis tip turns around it.
                rotation = above_start.rotation
                tip = raised.tip + (rotation - raised.rotation) @ self.tip_in_tool
                approach.append(Move("Rotate at raised pose", tip, rotation))
            approach.append(above_start)
        approach.extend((self.move("Hover above start", hover, theta), self.move("Descend to strike start", start, theta)))
        returning = []
        if avoidance_m == 0:
            returning.append(self.move("Post-strike lift 25 mm", stop + [0, 0, cfg.POST_STRIKE_LIFT_M],
                                       theta, cfg.LIFT_TASK_LEVEL))
        returning.append(self.move("Raise to return height", np.r_[stop[:2], z], theta))
        if name == "center":
            returning.append(center)
        returning.append(self.wait)
        return approach, returning

    def waiting_joints(self, model):
        with Engine(model) as engine:
            return np.deg2rad(start_joints_deg(engine, self.wait.tip, self.wait.rotation, self.seeds))

    def move_to_wait(self, *, alternate_yaw=False):
        print("[STARTUP] Checking the move to the waiting pose.", flush=True)
        snapshot = read_start()
        distance, angle = self._waiting_pose_error(snapshot)
        if distance <= .002 and angle <= np.deg2rad(1):
            print("[STARTUP] Already at the waiting pose.", flush=True)
            return
        model, _ = self._scene(None, snapshot)
        with Engine(model) as engine, engine.lock:
            path = check_task_path(engine, np.deg2rad(snapshot.joints_deg), (self.wait,), self.tip_in_tool,
                                   alternate_yaw=alternate_yaw)
        check_workspace_margin(model, path.states, "Move to waiting pose")
        with flange_telemetry(ROBOT_IP) as indy:
            if np.max(np.abs(read_pose(indy).joints_deg - snapshot.joints_deg)) > .2:
                raise RuntimeError("Starting joints changed during the waiting-pose check.")
            check_native_moves(indy, path, self.tip_in_tool)
        print("[STARTUP] Waiting pose reached.", flush=True)

    def _waiting_pose_error(self, snapshot):
        pose = snapshot.tcp_pose_m_deg
        flange = Rotation.from_euler("xyz", pose[3:], degrees=True)
        tip = pose[:3] + flange.apply(self.flange_offset)
        tool = flange * Rotation.from_euler("z", TCP_Z_ROT_DEG, degrees=True)
        angle = (Rotation.from_matrix(self.wait.rotation).inv() * tool).magnitude()
        return np.linalg.norm(tip - self.wait.tip), angle

    def validate_wait(self, snapshot):
        distance, angle = self._waiting_pose_error(snapshot)
        if distance > .025 or angle > np.deg2rad(8):
            raise RuntimeError("Place the robot near the waiting pose in Conty")

    def _stroke(self, model, q, shot, geometry, avoidance_m):
        approach, brake = shot.distances_m or (self.approach_m, self.brake_m)
        start, hit, _, direction = geometry
        target = self.move("Stroke", start, shot.theta_deg)
        hit_base = point_in_frame(self.transform, hit)
        speed = cfg.SPEED_M_S_BY_LEVEL[shot.level - 1]
        tcp_path, brake_arc = avoidance_path(hit_base, direction, self.transform[:3, 2], brake, avoidance_m)
        profile = strike_profile(approach, brake_arc, speed)
        print(f"Level {shot.level} | {speed:.3f} m/s | approach {approach*1000:g} mm | brake XY {brake*1000:g} mm"
              f" | brake along path {brake_arc*1000:.2f} mm")
        jerk_limit = cfg.TCP_JERK_WARNING_M_S3
        for label, length in (("Approach", approach), ("Brake", brake_arc)):
            jerk = speed**3 / length**2
            suffix = f" | WARNING estimated path jerk exceeds {jerk_limit:g} m/s^3" if jerk > jerk_limit else ""
            print(f"{label} peak {speed**2/length:.3f} m/s^2 | {jerk:.3f} m/s^3{suffix}")
        with Engine(model) as engine, engine.lock:
            actual, rotation = engine._kinematics(engine.data, q)
            _check_strike_start(actual, rotation, target)
            case = {"name": "gui_shot"}
            path = joint_path(engine, hit_base, np.rad2deg(q), [profile], direction, target.rotation, tcp_path=tcp_path)
            plan = plan_joints(case, profile, path, hit_base, engine, self.limits, direction, target.rotation, tcp_path=tcp_path)
            reference_sigma = check_workspace_margin(model, plan["joint_data"][:, :6], "Stroke reference")
            peak_jerk = speed**3 / min(approach, brake_arc)**2
            if tcp_path is not None:
                peak = braking_jerk(plan["tcp_reference_velocity_m_s"], plan["impact_sample"])
                peak_jerk = max(peak_jerk, peak)
                warning = f" | WARNING exceeds {jerk_limit:g} m/s^3" if peak > jerk_limit else ""
                print(f"Brake estimated 3D TCP jerk {peak:.3f} m/s^3{warning}")
            plan["peak_tcp_jerk_m_s3"] = float(peak_jerk)
            states = verify_strike(engine, plan, hit_base, direction, self.limits, speed, keep_states=True)
            plan["min_workspace_sigma"] = min(reference_sigma, check_workspace_margin(model, states, "Simulated stroke"))
        return plan, states

    def check(self, shot, name, snapshot=None, *, avoidance_m=None):
        lift = self.avoidance_m if avoidance_m is None else avoidance_m
        geometry = self._geometry(shot, lift)
        start, hit, stop, _ = geometry
        if lift > 0:
            print(f"smooth | {lift * 1000:g} mm lift during braking")
        else:
            print(f"cut | {cfg.POST_STRIKE_LIFT_M * 1000:g} mm vertical lift after stopping")
        print(f"{name} | Pool start, hit, stop (m)\n{np.array([start, hit, stop]).round(6)}", flush=True)
        approach_moves, return_moves = self._waypoints(shot, name, start, stop, lift)
        if snapshot is not None:
            self.validate_wait(snapshot)
        model, _ = self._scene(shot, snapshot, include_cue=True)
        q = self.waiting_joints(model) if snapshot is None else np.deg2rad(snapshot.joints_deg)
        check_approach = check_raised_approach if name == "raised" else check_task_path
        with Engine(model) as engine, engine.lock:
            approach = check_approach(engine, q, approach_moves, self.tip_in_tool)
        approach_sigma = check_workspace_margin(model, approach.states, "Approach")
        if approach.stop_at_waypoints:
            print("Raised approach with full stops | " + " -> ".join(move.label for move in approach.moves), flush=True)
        strike_model, _ = self._scene(shot, snapshot)
        plan, states = self._stroke(strike_model, approach.ends[-1], shot, geometry, lift)
        with Engine(strike_model) as engine, engine.lock:
            returning = check_task_path(engine, plan["joint_data"][-1, :6], return_moves, self.tip_in_tool)
        return_sigma = check_workspace_margin(strike_model, returning.states, "Return")
        minimum = min(approach_sigma, plan["min_workspace_sigma"], return_sigma)
        print(f"{name} | approach and return sampled IK PASS", flush=True)
        return CheckedRoute(name, shot, lift, snapshot, approach, plan, states, returning, self.tip_in_tool, minimum)

    def preview(self, checked):
        from .preview import show_replay

        centers = [point_in_frame(self.transform, np.r_[xy, self.ball_z])
                   for xy in (checked.shot.cue, *checked.shot.others)]
        states, times = checked.replay_data()
        mode = "smooth" if checked.avoidance_m > 0 else "cut"
        show_replay(self.calibration, checked.snapshot, centers, states, times, text=f"{checked.name} / {mode}")

    def prepare(self, checked):
        """Reach the strike start and validate the stroke from the measured arrival."""
        # Re-read before moving so an operator adjustment cannot invalidate an accepted path.
        snapshot = read_start()
        self.validate_wait(snapshot)
        if np.max(np.abs(snapshot.joints_deg - np.rad2deg(checked.approach.states[0]))) > .2:
            raise RuntimeError("Waiting joints changed after preflight. Check the shot again.")
        print("[APPROACH]", flush=True)
        with flange_telemetry(ROBOT_IP) as indy:
            check_native_moves(indy, checked.approach, checked.tip_in_tool)
        print("[STRIKE START] Arrived. Checking the strike and return from the measured pose.", flush=True)
        geometry = self._geometry(checked.shot, checked.avoidance_m)
        start, _, stop, _ = geometry
        actual_start = read_start()
        model, offset = self._scene(checked.shot, actual_start)
        plan, _ = self._stroke(model, np.deg2rad(actual_start.joints_deg), checked.shot, geometry, checked.avoidance_m)
        _, return_moves = self._waypoints(checked.shot, checked.name, start, stop, checked.avoidance_m)
        with Engine(model) as engine, engine.lock:
            returning = check_task_path(engine, plan["joint_data"][-1, :6], return_moves, checked.tip_in_tool)
        check_workspace_margin(model, returning.states, "Return from measured strike start")
        return PreparedStrike(checked.approach.moves[-1], actual_start.joints_deg, plan, offset, returning)

    def strike(self, prepared, *, recording_dir=None):
        """Recheck the parked robot and send the approved stroke."""
        current = read_start()
        if np.max(np.abs(current.joints_deg - prepared.start_joints_deg)) > .2:
            raise RuntimeError("Strike-start joints changed after arrival. Check the shot again.")
        pose = current.tcp_pose_m_deg
        flange = Rotation.from_euler("xyz", pose[3:], degrees=True)
        tip = pose[:3] + flange.apply(prepared.flange_offset)
        tool = flange * Rotation.from_euler("z", TCP_Z_ROT_DEG, degrees=True)
        _check_strike_start(tip, tool.as_matrix(), prepared.target)

        return_joints = []

        def sample_return(indy):
            before = time.time_ns()
            joints = read_six(indy.get_joint_pos, "return joint position")
            return_joints.append([(before + time.time_ns()) // 2, *joints])

        def return_after_strike(indy):
            print("[RETURN]", flush=True)
            if recording_dir is None:
                check_native_moves(indy, prepared.returning, self.tip_in_tool)
            else:
                check_native_moves(indy, prepared.returning, self.tip_in_tool, on_poll=sample_return)

        print("[STRIKE]", flush=True)
        try:
            send_plan(prepared.plan, prepared.target.rotation, prepared.flange_offset,
                      name="gui_shot", output_dir=cfg.DEPLOYMENT / "logs", on_complete=return_after_strike,
                      bundle=recording_dir, lead_in_s=cfg.RECORD_LEAD_IN_S if recording_dir is not None else 0.0)
        finally:
            if return_joints:
                try:
                    with (recording_dir / "return_joints.csv").open("w", newline="", encoding="utf-8-sig") as stream:
                        writer = csv.writer(stream)
                        writer.writerow(["pc_unix_ns", *[f"q{i+1}_deg" for i in range(6)]])
                        writer.writerows(return_joints)
                except OSError as error:
                    print(f"Could not save the return joint log: {error}", flush=True)

    def execute(self, checked):
        self.strike(self.prepare(checked))


def check_native_moves(indy, path, tip_in_tool, *, on_poll=None):
    """Use the controller's Task velocity levels for transit and restore its previous level."""
    initial = indy.get_task_vel_level()
    if type(initial) is not int or not 1 <= initial <= 9:
        raise RuntimeError("Could not read the current Task velocity level")
    active = initial
    flange_offset = Rotation.from_euler("z", TCP_Z_ROT_DEG, degrees=True).apply(tip_in_tool)
    try:
        for move, q in zip(path.moves, path.ends):
            print(move.label, flush=True)
            if active != move.level:
                if indy.set_task_vel_level(move.level) is not None:
                    raise RuntimeError(f"Controller rejected Task velocity level {move.level}")
                active = move.level
            goal, expected = move.flange_pose(tip_in_tool), np.rad2deg(q)
            try:
                task_move_and_wait(indy, goal, flange_offset, on_poll=on_poll,
                                   require_stationary=path.stop_at_waypoints)
                measured = finite_vector(indy.get_joint_pos(), 6, "Measured joints")
                if np.max(np.abs(measured - expected)) > 3:
                    raise RuntimeError(f"controller used a different IK branch. Measured joints (deg) {measured.round(2)}")
            except (RuntimeError, ValueError, OSError) as error:
                raise RuntimeError(f"{move.label}: {error}\nFlange goal (m, deg) {np.round(goal, 5)}"
                                   f"\nChecked joints (deg) {expected.round(2)}") from error
    finally:
        if active != initial and not indy.lock.locked() and indy.set_task_vel_level(initial) is not None:
            raise RuntimeError("Controller rejected restoring the previous Task velocity level")


