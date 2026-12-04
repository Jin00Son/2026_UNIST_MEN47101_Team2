"""Passive viewer with live diagnostics in base-frame SI and display units."""

import threading
from time import monotonic, sleep
import warnings

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation


def _values(values):
    return " ".join(f"{v:.1f}" for v in values)


def _pose_text(position, rotation):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Gimbal lock")
        euler = Rotation.from_matrix(rotation).as_euler("xyz", degrees=True)
    return f"{_values(1000 * np.asarray(position))} / {_values(euler)}"


def diagnostic_lines(sample):
    target_q, target_xyz = sample["target_joints_rad"], sample["target_tcp_xyz_m"]
    target_tcp = "-" if target_xyz is None else _pose_text(target_xyz, sample["target_tcp_rotation"])
    return [
        f'{sample["sim_time"]:.2f}s  {sample["state"].upper()}',
        "Joints [deg]  " + _values(np.rad2deg(sample["joints_rad"])),
        "TCP [mm / deg]  " + _pose_text(sample["tcp_xyz_m"], sample["tcp_rotation"]),
        "Goal joints [deg]  " + ("-" if target_q is None else _values(np.rad2deg(target_q))),
        "Goal TCP [mm / deg]  " + target_tcp,
        "Error  " + (sample["error"] or "-"),
    ]


def replay_states(model, states, times_s, camera, *, factor=1.0, inspect=False, text=""):
    """Play recorded MuJoCo states. Return False if playback was closed early."""
    from mujoco.viewer import launch_passive

    data = mujoco.MjData(model)
    data.qpos[:] = states[0]
    mujoco.mj_forward(model, data)
    with launch_passive(model, data, show_left_ui=False, show_right_ui=False) as handle:
        with handle.lock():
            handle.cam.lookat[:] = camera.lookat
            handle.cam.azimuth = camera.azimuth
            handle.cam.elevation = camera.elevation
            handle.cam.distance = camera.distance
        if text:
            handle.set_texts((None, None, text, ""))
        started = monotonic()
        for state, elapsed in zip(states, times_s):
            sleep(max(0.0, started + elapsed / factor - monotonic()))
            if not handle.is_running():
                return False
            with handle.lock():
                data.qpos[:] = state
                mujoco.mj_forward(model, data)
            handle.sync()
        if inspect:
            while handle.is_running():
                handle.sync()
                sleep(0.04)
        elif handle.is_running():
            sleep(0.5)
    return True


class SimulationViewer:
    def __init__(self, engine):
        self.engine = engine
        self.stop = threading.Event()
        self.failure = None
        self.frames = 0
        self.min_q = None
        self.max_q = None

    def __enter__(self):
        import mujoco.viewer

        with self.engine.lock:
            self.handle = mujoco.viewer.launch_passive(
                self.engine.model, self.engine.data, show_left_ui=False, show_right_ui=False)
        with self.handle.lock():
            self.handle.cam.lookat[:] = [0, -0.06, 0.67]
            self.handle.cam.azimuth = 135
            self.handle.cam.elevation = -16
            self.handle.cam.distance = 2.45
        self.thread = threading.Thread(target=self._refresh, name="indy-viewer", daemon=True)
        self.thread.start()
        return self

    def running(self):
        if self.failure:
            raise RuntimeError("MuJoCo viewer sync failed") from self.failure
        return self.handle.is_running()

    def _refresh(self):
        try:
            while self.handle.is_running() and not self.stop.is_set():
                with self.engine.lock:
                    sample = self.engine.snapshot()
                    self.handle.set_texts((None, None, "\n".join(diagnostic_lines(sample)), ""))
                    self.handle.sync()
                q = np.array(sample["joints_rad"])
                self.min_q = q if self.min_q is None else np.minimum(self.min_q, q)
                self.max_q = q if self.max_q is None else np.maximum(self.max_q, q)
                self.frames += 1
                self.stop.wait(1/30)
        except Exception as exc:
            self.failure = exc

    def __exit__(self, exc_type, *_):
        self.stop.set()
        self.thread.join()
        self.handle.close()
        if exc_type is None and self.failure:
            raise RuntimeError("MuJoCo viewer sync failed") from self.failure
        if self.frames:
            span_deg = np.rad2deg(self.max_q - self.min_q).max()
            print(f"Viewer: {self.frames} synced frames, largest joint excursion {span_deg:.2f} deg",
                  flush=True)
