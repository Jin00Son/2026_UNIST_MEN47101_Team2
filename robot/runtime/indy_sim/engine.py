"""Threaded six-axis MuJoCo servo and Cartesian path planner. All inputs are SI."""

from dataclasses import dataclass, field
import threading
from time import monotonic

import mujoco
import numpy as np
from scipy.optimize import brentq

from .geometry import interpolate_rotation, rotation_error, rotation_matrix, vector
from .model import load_model
from .trajectory import SampledJointPath, validate_samples


class BusyError(RuntimeError):
    pass


class UnreachableError(ValueError):
    pass


class MotionCancelledError(RuntimeError):
    pass


def path_peak_velocity_coefficients(knots):
    """Exact peak |dq/dt| * duration for this engine's piecewise-linear path.

    The quintic time-law derivative increases up to s=0.5 and then decreases.
    Evaluate each segment at its closest point to s=0.5, including both sides
    of knot boundaries; multiplying by 1/duration gives per-joint peak rates.
    """
    segments = len(knots) - 1
    edges = np.linspace(0., 1., segments + 1)
    progress = np.clip(.5, edges[:-1], edges[1:])
    times = np.array([brentq(lambda u: u**3*(10+u*(-15+6*u))-s, 0., 1.) for s in progress])
    rates = 30 * (times*(1-times))**2
    return np.max(np.abs(np.diff(knots, axis=0)) * segments * rates[:, None], axis=0)


@dataclass
class _Command:
    finished: threading.Event = field(default_factory=threading.Event)
    succeeded: bool = False


@dataclass
class _Path:
    knots: np.ndarray
    duration: float
    start_time: float
    xyz: np.ndarray
    rotation: np.ndarray
    cartesian: bool
    settled: int = 0

    def reference(self, elapsed):
        # Minimum-jerk time law. Quintic peak rate is 1.875/duration.
        u = min(1.0, max(0.0, elapsed / self.duration))
        s = u**3 * (10 + u * (-15 + 6*u))
        ds = 30 * (u*(1-u))**2 / self.duration
        n = len(self.knots) - 1
        i = min(n-1, int(s*n))
        delta = self.knots[i+1] - self.knots[i]
        return self.knots[i] + (s*n-i)*delta, (ds*n)*delta


class Engine:
    def __init__(self, model=None, *, realtime_factor=1.0, joint_speed=0.8,
                 linear_speed=0.10, angular_speed=0.7, joint_tolerance=0.0035,
                 position_tolerance=0.001, angle_tolerance=0.007,
                 velocity_tolerance=0.02, task_velocity_levels_m_s=None,
                 cartesian_joint_velocity_limits=None):
        settings = (realtime_factor, joint_speed, linear_speed, angular_speed,
                    joint_tolerance, position_tolerance, angle_tolerance, velocity_tolerance)
        if not all(np.isfinite(x) and x > 0 for x in settings):
            raise ValueError("Speeds, tolerances and realtime_factor must be finite and positive")
        self.realtime_factor = realtime_factor
        self.joint_speed = joint_speed
        self.linear_speed = linear_speed
        self.angular_speed = angular_speed
        self.joint_tolerance = joint_tolerance
        self.position_tolerance = position_tolerance
        self.angle_tolerance = angle_tolerance
        self.velocity_tolerance = velocity_tolerance
        self.task_velocity_levels_m_s = None
        self.task_velocity_level = None
        if task_velocity_levels_m_s is not None:
            levels = vector(task_velocity_levels_m_s, 9, "simulation task velocity levels")
            if np.any(levels <= 0) or np.any(np.diff(levels) <= 0):
                raise ValueError("simulation task velocity table must contain nine increasing positive speeds")
            self.task_velocity_levels_m_s = levels
            self.task_velocity_level = 1
            self.linear_speed = float(levels[0])
        self.cartesian_joint_velocity_limits = None
        if cartesian_joint_velocity_limits is not None:
            limits = vector(cartesian_joint_velocity_limits, 6, "Cartesian joint velocity limits (rad/s)")
            if np.any(limits <= 0):
                raise ValueError("Cartesian joint velocity limits must be positive")
            self.cartesian_joint_velocity_limits = limits
        self.last_motion_plan = None
        self.model = load_model() if model is None else model
        self.data = mujoco.MjData(self.model)
        joints = np.array([self.model.joint(f"joint{i}").id for i in range(6)])
        self._q = self.model.jnt_qposadr[joints].copy()
        self._v = self.model.jnt_dofadr[joints].copy()
        self._a = np.array([self.model.actuator(f"servo{i}").id for i in range(6)])
        self._kp = self.model.actuator_gainprm[self._a, 0].copy()
        if np.any(self._kp <= 0):
            raise ValueError("robot position actuators require positive proportional gains")
        self._kv = -self.model.actuator_biasprm[self._a, 2] + self.model.dof_damping[self._v]
        self.limits = self.model.jnt_range[joints].copy()
        self._tcp = self.model.site("tcp").id
        self.lock = threading.RLock()
        self._exit = threading.Event()
        self._state = "ready"
        self._error = None
        self._worker_failed = False
        self._command = None
        self._path = None
        self._target_q = None
        self._target_pose = None
        self._mass = np.empty((self.model.nv, self.model.nv))
        self._acceleration = np.zeros(self.model.nv)
        self._trace = None
        self._trace_next = 0.0
        self._trace_period = .002
        mujoco.mj_forward(self.model, self.data)
        self._hold = self.data.qpos[self._q].copy()
        self.data.ctrl[self._a] = self._hold
        self._thread = threading.Thread(target=self._run, name="indy-mujoco", daemon=True)
        self._thread.start()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def get_joints(self):
        with self.lock:
            return self.data.qpos[self._q].tolist()

    def _pose(self, data):
        return data.site_xpos[self._tcp].copy(), data.site_xmat[self._tcp].reshape(3, 3).copy()

    def get_tcp(self):
        with self.lock:
            return self._pose(self.data)

    def get_joint_velocity(self):
        with self.lock:
            return self.data.qvel[self._v].copy()

    def set_task_velocity_level(self, level):
        with self.lock:
            self._ensure_open()
            if self.task_velocity_levels_m_s is None:
                raise NotImplementedError("configure an explicit simulation-only velocity-level table first")
            if isinstance(level, bool) or not isinstance(level, (int, np.integer)) or not 1 <= level <= 9:
                raise ValueError("task velocity level must be an integer from 1 to 9")
            if self._state == "busy":
                raise BusyError("change this simulation's velocity level only while stopped")
            self.task_velocity_level = int(level)
            self.linear_speed = float(self.task_velocity_levels_m_s[level-1])

    def start_recording(self, frequency=500):
        if not np.isfinite(frequency) or frequency <= 0:
            raise ValueError("recording frequency must be positive")
        with self.lock:
            self._trace = []
            self._trace_period = 1.0 / frequency
            self._trace_next = self.data.time

    def stop_recording(self):
        """Rows: time, q[6], dq[6], tcp[3], tcp_velocity[3], qref[6], vref[6], force[6]."""
        with self.lock:
            result = np.asarray(self._trace or [], dtype=float).reshape(-1, 37)
            self._trace = None
            return result

    def status(self):
        with self.lock:
            return self._state

    def snapshot(self):
        with self.lock:
            xyz, rotation = self._pose(self.data)
            target = self._target_pose
            return dict(state=self._state, error=self._error, sim_time=float(self.data.time),
                        joints_rad=self.get_joints(), tcp_xyz_m=xyz.tolist(),
                        tcp_rotation=rotation.tolist(),
                        target_joints_rad=None if self._target_q is None else self._target_q.tolist(),
                        target_tcp_xyz_m=None if target is None else target[0].tolist(),
                        target_tcp_rotation=None if target is None else target[1].tolist())

    def wait(self, timeout=None):
        """Await the command current at entry. A timed-out/cancelled/failed wait returns False."""
        with self.lock:
            command = self._command
            if command is None:
                return self._state == "ready"
        return command.finished.wait(timeout) and command.succeeded

    def _end(self, state, error=None):
        self._state, self._error, self._path = state, error, None
        if self._command is not None and not self._command.finished.is_set():
            self._command.succeeded = state == "done"
            self._command.finished.set()

    def stop(self):
        with self.lock:
            self._ensure_open()
            self._hold = self.data.qpos[self._q].copy()
            self.data.ctrl[self._a] = self._hold
            if self._state == "error":
                return
            self._target_q = self._target_pose = None
            self._end("stopped")

    def clear_error(self):
        """Acknowledge a planning/settling error without changing actual joint positions."""
        with self.lock:
            self._ensure_open()
            if self._state == "error":
                self._target_q = self._target_pose = self._command = None
                self._end("ready")

    def reset(self, joints=None):
        """Simulator initialization. This is the sole operation that sets live qpos."""
        target = self._validate_joints(np.zeros(6) if joints is None else joints)
        with self.lock:
            self._ensure_open()
            self._end("ready")
            self._command = self._target_q = self._target_pose = None
            mujoco.mj_resetData(self.model, self.data)
            self.data.qpos[self._q] = target
            self.data.ctrl[self._a] = target
            self._hold = target
            mujoco.mj_forward(self.model, self.data)

    def _ensure_open(self):
        if self._exit.is_set() or self._worker_failed:
            raise RuntimeError(self._error or "simulation is closed")

    def _reserve(self):
        self._ensure_open()
        if self._state == "busy":
            raise BusyError("motion already in progress")
        if self._state == "error":
            raise RuntimeError(f"clear the simulation error first: {self._error}")
        self._command = _Command()
        self._target_q = self._target_pose = None
        self._state = "busy"
        self._error = None
        return self._command

    def _validate_joints(self, joints):
        target = vector(joints, 6, "joints (rad)")
        if np.any(target < self.limits[:, 0]) or np.any(target > self.limits[:, 1]):
            raise ValueError("joint target exceeds the model's joint limits")
        return target

    def _kinematics(self, scratch, q):
        scratch.qpos[self._q] = q
        mujoco.mj_kinematics(self.model, scratch)
        mujoco.mj_comPos(self.model, scratch)
        return self._pose(scratch)

    def _install(self, knots, duration, xyz, rotation, cartesian):
        # Arc-length samples can have different joint slopes near a singularity.
        self.last_motion_plan = None
        if cartesian and self.cartesian_joint_velocity_limits is not None:
            coefficients = path_peak_velocity_coefficients(knots)
            joint_duration = float(np.max(coefficients / self.cartesian_joint_velocity_limits))
            requested_duration = float(duration)
            duration = max(.20, requested_duration, joint_duration)
            self.last_motion_plan = dict(task_level=self.task_velocity_level,
                assumed_task_peak_m_s=self.linear_speed,
                requested_duration_s=requested_duration, planned_duration_s=duration,
                joint_retimed=bool(joint_duration > max(.20, requested_duration) + 1e-9),
                limiting_joint=int(np.argmax(coefficients / self.cartesian_joint_velocity_limits) + 1),
                nominal_peak_joint_velocity_rad_s=(coefficients / max(requested_duration, 1e-9)).tolist(),
                reference_peak_joint_velocity_rad_s=(coefficients / duration).tolist(),
                joint_planning_limits_rad_s=self.cartesian_joint_velocity_limits.tolist(),
                meaning="Explicit simulation assumptions; not Neuromeka firmware timing or level calibration")
        else:
            peak_slope = np.max(np.abs(np.diff(knots, axis=0))) * (len(knots)-1)
            duration = max(0.20, 1.875*peak_slope/self.joint_speed, duration)
        self._path = _Path(knots, float(duration), self.data.time, xyz, rotation, cartesian)
        self._target_q = knots[-1]
        self._target_pose = xyz, rotation

    def move_joints(self, joints):
        target = self._validate_joints(joints)
        with self.lock:
            self._reserve()
            start = self.data.qpos[self._q].copy()
            xyz, rotation = self._kinematics(mujoco.MjData(self.model), target)
            self._install(np.stack([start, target]), 0, xyz, rotation, False)

    def move_samples(self, samples, frequency):
        """Replay a complete rest-to-rest joint trajectory without retiming.

        These are simulation validation rules, not undocumented firmware rules.
        This entry point intentionally does not apply the point-to-point speed
        settings: silently slowing data would invalidate a speed experiment.
        """
        samples, frequency = validate_samples(samples, frequency)
        q = samples[:, :6]
        if np.any(q < self.limits[:, 0]) or np.any(q > self.limits[:, 1]):
            raise ValueError("sampled joint position exceeds model limits")
        if np.max(np.abs(samples[[0, -1], 6:])) > 1e-6:
            raise ValueError("this simulation profile requires zero endpoint velocity and acceleration")
        with self.lock:
            self._ensure_open()
            if self._state == "busy":
                raise BusyError("motion already in progress")
            if np.max(np.abs(self.data.qpos[self._q] - q[0])) > self.joint_tolerance:
                raise ValueError("first trajectory sample does not match the measured starting joints")
            if np.max(np.abs(self.data.qvel[self._v])) > self.velocity_tolerance:
                raise ValueError("robot must be stationary before sampled replay")
            xyz, rotation = self._kinematics(mujoco.MjData(self.model), q[-1])
            self._reserve()
            self._path = SampledJointPath(samples, frequency, self.data.time, xyz, rotation)
            self._target_q, self._target_pose = q[-1].copy(), (xyz, rotation)
            return self._path.start_time

    def _ik(self, scratch, seed, xyz, rotation):
        # Translational residual in metres; scale angular rows to a 0.3 m lever arm.
        lower, upper = self.limits.T
        jp = np.empty((3, self.model.nv))
        jr = np.empty_like(jp)

        def residual(q):
            current_xyz, current_rotation = self._kinematics(scratch, q)
            return np.r_[xyz-current_xyz, 0.3*rotation_error(rotation, current_rotation)]

        # Small deterministic elbow perturbations also allow departure from a straight-arm
        # singularity, at which the first-order positional gradient can vanish.
        offset = np.array([0., .025, -.05, .012, .025, -.012])
        for initial in (seed, seed+offset, seed-offset):
            q = np.clip(initial, lower, upper)
            error = residual(q)
            for _ in range(70):
                if np.linalg.norm(error[:3]) < 0.000015 and np.linalg.norm(error[3:]) < .000018:
                    if np.max(np.abs(q-seed)) < 0.6:
                        return q
                    break
                mujoco.mj_jacSite(self.model, scratch, jp, jr, self._tcp)
                jac = np.vstack((jp[:, self._v], 0.3*jr[:, self._v]))
                delta = jac.T @ np.linalg.solve(jac @ jac.T + 1e-7*np.eye(6), error)
                delta *= min(1., .14 / max(1e-12, np.max(np.abs(delta))))
                for fraction in (1., .5, .25, .1):
                    candidate = np.clip(q+fraction*delta, lower, upper)
                    next_error = residual(candidate)
                    if np.dot(next_error, next_error) < np.dot(error, error):
                        q, error = candidate, next_error
                        break
                else:
                    break
        raise UnreachableError("no continuous in-limit IK solution for the requested TCP path")

    def move_linear(self, xyz, rotation):
        target = vector(xyz, 3, "TCP position (m)")
        rotation = rotation_matrix(rotation)
        with self.lock:
            command = self._reserve()
            start_q = self.data.qpos[self._q].copy()
            start_xyz, start_rotation = self._pose(self.data)
            self._target_pose = target, rotation
        try:
            # Exact loose upper bound by the sum of lengths in the site's parent chain.
            radius = np.linalg.norm(self.model.site_pos[self._tcp])
            body = self.model.site_bodyid[self._tcp]
            while body:
                radius += np.linalg.norm(self.model.body_pos[body])
                body = self.model.body_parentid[body]
            if np.linalg.norm(target) > radius + 1e-6:
                raise UnreachableError("TCP target is outside the arm's reach")
            delta = target - start_xyz
            rotvec = rotation_error(rotation, start_rotation)
            distance, angle = np.linalg.norm(delta), np.linalg.norm(rotvec)
            count = max(1, int(np.ceil(distance/.002)), int(np.ceil(angle/np.deg2rad(1))))
            knots = [start_q]
            scratch = mujoco.MjData(self.model)
            for i in range(1, count+1):
                if command.finished.is_set():
                    raise MotionCancelledError("Cartesian planning cancelled")
                s = i / count
                r = interpolate_rotation(start_rotation, rotvec, s)
                knots.append(self._ik(scratch, knots[-1], start_xyz+s*delta, r))
            duration = 1.875 * max(distance/self.linear_speed, angle/self.angular_speed)
            with self.lock:
                if command.finished.is_set():
                    raise MotionCancelledError("Cartesian planning cancelled")
                self._install(np.stack(knots), duration, target, rotation, True)
        except Exception as exc:
            with self.lock:
                if not command.finished.is_set():
                    self._end("error", str(exc))
            raise

    def _step(self):
        path = self._path
        elapsed = 0 if path is None else self.data.time - path.start_time
        if path is None:
            qref, vref = self._hold, 0.0
            aref = None
        elif isinstance(path, SampledJointPath):
            qref, vref, aref = path.sample(elapsed)
        else:
            qref, vref = path.reference(elapsed)
            aref = None
        # tau = kp*(qref - q) - kv*qvel + feedforward. Express the last term
        # through the same position servo so its URDF torque limit caps the total.
        feedforward = self.data.qfrc_bias[self._v] + self._kv*vref
        if aref is not None:
            mujoco.mj_fullM(self.model, self._mass, self.data.qM)
            self._acceleration[:] = 0
            self._acceleration[self._v] = aref
            feedforward += (self._mass @ self._acceleration)[self._v]
        self.data.ctrl[self._a] = qref + feedforward/self._kp
        mujoco.mj_step(self.model, self.data)
        # mj_step integrates qpos last. Refresh derived site transforms for coherent reads.
        mujoco.mj_kinematics(self.model, self.data)
        if self._trace is not None and self.data.time >= self._trace_next:
            mujoco.mj_comPos(self.model, self.data)
            jacobian = np.empty((3, self.model.nv))
            mujoco.mj_jacSite(self.model, self.data, jacobian, None, self._tcp)
            position, _ = self._pose(self.data)
            if path is not None:
                observed_qref, observed_vref = path.reference(self.data.time - path.start_time)
            else:
                observed_qref, observed_vref = self._hold, np.zeros(6)
            self._trace.append(np.r_[self.data.time, self.data.qpos[self._q],
                self.data.qvel[self._v], position, jacobian @ self.data.qvel,
                observed_qref, observed_vref, self.data.actuator_force[self._a]])
            self._trace_next = self.data.time + self._trace_period - 1e-12
        if path is None or elapsed < path.duration:
            return
        settled = (np.max(np.abs(self.data.qpos[self._q]-path.knots[-1])) <= self.joint_tolerance
                   and np.max(np.abs(self.data.qvel[self._v])) <= self.velocity_tolerance)
        if settled and path.cartesian:
            xyz, rotation = self._pose(self.data)
            settled = (np.linalg.norm(xyz-path.xyz) <= self.position_tolerance
                       and np.linalg.norm(rotation_error(path.rotation, rotation)) <= self.angle_tolerance)
        path.settled = path.settled+1 if settled else 0
        if path.settled*self.model.opt.timestep >= .025:
            self._hold = path.knots[-1]
            self._end("done")
        elif elapsed > path.duration + 3.0:
            self._hold = self.data.qpos[self._q].copy()
            self._end("error", "tracking failed to settle within the configured tolerances")

    def _run(self):
        deadline = monotonic()
        period = self.model.opt.timestep / self.realtime_factor
        try:
            while not self._exit.is_set():
                now = monotonic()
                if now < deadline:
                    self._exit.wait(deadline-now)
                    continue
                # Group overdue ticks (Windows timer resolution) and limit GUI/lock starvation.
                count = min(12, 1 + int((now-deadline)/period))
                with self.lock:
                    for _ in range(count):
                        self._step()
                deadline += count*period
                if now-deadline > 0.1:
                    deadline = now
        except Exception as exc:
            with self.lock:
                self._worker_failed = True
                self._end("error", f"MuJoCo worker failed: {exc}")

    def close(self):
        with self.lock:
            self._exit.set()
            self._end("closed")
        if threading.current_thread() is not self._thread:
            self._thread.join()
