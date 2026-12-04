"""Save joint and tool-tip plots from measured IndyDCP samples."""

import numpy as np
from matplotlib.figure import Figure
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation


def smooth_samples(time, values, orders):
    """Resample the PC polling data uniformly before estimating derivatives."""
    t = np.linspace(time[0], time[-1], len(time))
    values = np.column_stack([np.interp(t, time, axis) for axis in values.T])
    window = min(7, len(t) if len(t) % 2 else len(t) - 1)
    return t, [savgol_filter(values, window, 3, deriv=order, delta=t[1] - t[0], axis=0)
               for order in orders]


def save_hardware_plots(output, tag, rows, joint_samples, tip_offset):
    """Convert a flange trace to the physical tip and save three PNG figures."""
    rows = np.asarray(rows[:len(joint_samples)], dtype=float)
    joint_samples = np.asarray(joint_samples, dtype=float)
    if len(rows) < 5:
        raise ValueError("At least five complete samples are needed for derivative plots")
    valid = np.isfinite(rows[:, :13]).all(axis=1) & np.isfinite(joint_samples).all(axis=1)
    rows, joint_samples = rows[valid], joint_samples[valid]
    if len(rows) < 5 or np.any(np.diff(np.column_stack((rows[:, 0], joint_samples[:, :2])), axis=0) <= 0):
        raise ValueError("Motion plots require five or more finite, increasing telemetry samples")

    flange_rotation = Rotation.from_euler("xyz", rows[:, 10:13], degrees=True)
    tip_xyz = rows[:, 7:10] + flange_rotation.apply(tip_offset)
    joint_t, (joint_accel, joint_jerk) = smooth_samples(joint_samples[:, 1], joint_samples[:, 2:], (1, 2))
    tip_t, (tip_pos, tip_vel, tip_accel, tip_jerk) = smooth_samples(rows[:, 0], tip_xyz, (0, 1, 2, 3))

    joint_figure = Figure(figsize=(10, 10), layout="constrained")
    axes = joint_figure.subplots(4, 1, sharex=True)
    series = ((joint_samples[:, 0], rows[:, 1:7], "Angle [deg]"),
              (joint_samples[:, 1], joint_samples[:, 2:], "Velocity [deg/s]"),
              (joint_t, joint_accel, "Acceleration [deg/s²]"),
              (joint_t, joint_jerk, "Jerk [deg/s³]"))
    for axis, (time, values, label) in zip(axes, series):
        axis.plot(time, values, label=[f"J{i}" for i in range(1, 7)])
        axis.set_ylabel(label)
        axis.grid(alpha=.25)
    axes[0].legend(ncol=6)
    axes[-1].set_xlabel("PC time since motion request [s]")

    tip_figure = Figure(figsize=(10, 8), layout="constrained")
    axes = tip_figure.subplots(3, 1, sharex=True)
    for axis, values, label in zip(axes, (tip_vel, tip_accel, tip_jerk),
                                   ("Velocity [m/s]", "Acceleration [m/s²]", "Jerk [m/s³]")):
        axis.plot(tip_t, values, label=["Base X", "Base Y", "Base Z"])
        axis.plot(tip_t, np.linalg.norm(values, axis=1), color="black", label="Magnitude")
        axis.set_ylabel(label)
        axis.grid(alpha=.25)
    axes[0].legend(ncol=4)
    axes[-1].set_xlabel("PC time since motion request [s]")

    distance_figure = Figure(figsize=(8, 4), layout="constrained")
    axis = distance_figure.subplots()
    tip_distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(tip_pos, axis=0), axis=1))]
    axis.plot(1000 * tip_distance, np.linalg.norm(tip_vel, axis=1))
    axis.set(xlabel="Tip distance travelled [mm]", ylabel="Tip speed [m/s]")
    axis.grid(alpha=.25)

    files = []
    for figure, label in ((joint_figure, "joint_time"), (tip_figure, "tip_time"),
                          (distance_figure, "tip_speed_distance")):
        path = output / f"{tag}_{label}.png"
        figure.savefig(path, dpi=150)
        files.append(path.name)
    return files
