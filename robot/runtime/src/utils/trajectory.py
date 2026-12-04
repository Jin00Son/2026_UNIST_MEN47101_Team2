"""Time laws and sampled joint trajectories."""
from pathlib import Path

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import CubicHermiteSpline, CubicSpline

from src.utils.stroke_geometry import brake_lift_fraction

FREQUENCY = 4000
DT = 1 / FREQUENCY
REST_S = 0.25


def ramp(distance, speed, time):
    """Integrate a symmetric triangular acceleration ramp from zero to speed."""
    u = np.clip(time / (distance / speed), 0.0, 2.0)
    tail = np.maximum(u - 1.0, 0.0)
    return (distance / 6 * (u**3 - 2 * tail**3), speed / 2 * (u**2 - 2 * tail**2),
            speed**2 / distance * (u - 2 * tail))


def strike_profile(approach_m, brake_m, speed):
    # Keep impact on a controller tick, padding the two ends by fractional rests.
    approach_s, brake_s = 2 * np.array([approach_m, brake_m]) / speed
    before, after = np.ceil(np.array([approach_s, brake_s]) / DT).astype(int)
    x0, v0, a0 = ramp(approach_m, speed, approach_s + np.arange(-before, 1) * DT)
    x1, v1, a1 = ramp(brake_m, speed, brake_s - np.arange(1, after + 1) * DT)
    x, v, a = np.r_[x0 - approach_m, brake_m - x1], np.r_[v0, v1], np.r_[a0, -a1]
    x[[0, before, -1]] = [-approach_m, 0, brake_m]
    v[[0, before, -1]], a[[0, before, -1]] = [0, speed, 0], 0
    return x, v, a, before


def avoidance_path(hit, direction, up, brake_m, lift_m):
    if lift_m == 0:
        return None, brake_m

    u = np.linspace(0, 1, 1025)
    dz_du = 140 * lift_m * u**3 * (1 - u)**3
    arc = cumulative_trapezoid(np.hypot(brake_m, dz_du), u, initial=0)
    progress = CubicSpline(arc, u, bc_type=((1, 1 / brake_m), (1, 1 / brake_m)))

    def path(s):
        u = np.clip(progress(np.clip(s, 0, arc[-1])), 0, 1)
        advance = np.minimum(s, 0) + brake_m * u
        height = lift_m * brake_lift_fraction(u)
        slope = 140 * lift_m / brake_m * u**3 * (1 - u)**3
        position = hit + advance[:, None] * direction + height[:, None] * up
        tangent = (direction + slope[:, None] * up) / np.hypot(1, slope)[:, None]
        return position, tangent

    return path, arc[-1]


def velocity_ramp(speed, acceleration_limit, jerk_limit):
    """Integrate +J, 0, -J to go from (v=0, a=0) to (v=speed, a=0)."""
    ideal_rise = min(acceleration_limit / jerk_limit, np.sqrt(speed / jerk_limit))
    rise_steps = int(np.ceil(ideal_rise * FREQUENCY))
    flat_steps = int(np.ceil(max(0.0, speed / acceleration_limit - ideal_rise) * FREQUENCY))
    rise = rise_steps * DT
    flat = flat_steps * DT
    t = np.arange(2 * rise_steps + flat_steps + 1) * DT
    # Rounding phase times up keeps the requested velocity exact and lowers the jerk.
    jerk = speed / (rise * (rise + flat))
    since_flat = np.maximum(t - rise, 0.0)
    since_fall = np.maximum(t - rise - flat, 0.0)
    x = jerk / 6 * (t**3 - since_flat**3 - since_fall**3)
    v = jerk / 2 * (t**2 - since_flat**2 - since_fall**2)
    a = jerk * (t - since_flat - since_fall)
    x[-1], v[-1], a[-1] = 0.5 * speed * t[-1], speed, 0.0
    return x, v, a


def stroke_profile(case, approach, approach_distance_m=None):
    speed = case["strike_speed_m_s"]
    pre_x, pre_v, pre_a = velocity_ramp(
        speed, approach["acceleration_m_s2"], approach["jerk_m_s3"])
    if approach_distance_m is not None:
        extra = approach_distance_m - pre_x[-1]
        if extra < -1e-12:
            raise ValueError(f"approach needs {pre_x[-1] * 1000:.1f} mm at {speed:g} m/s")
        ramp_times = np.arange(len(pre_x)) * DT
        duration = ramp_times[-1] + max(0.0, extra) / speed
        count = int(np.ceil(duration / DT - 1e-10))
        # A fractional initial hold aligns impact to the sample grid while
        # keeping both the starting position and impact velocity exact.
        elapsed = np.arange(count + 1) * DT - (count * DT - duration)
        t_ramp = np.clip(elapsed, 0, ramp_times[-1])
        ramp = CubicHermiteSpline(ramp_times, pre_x, pre_v)
        pre_x = ramp(t_ramp) + speed * np.maximum(0, elapsed - ramp_times[-1])
        pre_v = ramp(t_ramp, 1)
        pre_a = ramp(t_ramp, 2)
        coast = elapsed >= ramp_times[-1]
        pre_v[coast] = speed
        pre_a[coast] = 0
        pre_x[[0, -1]] = [0, approach_distance_m]
        pre_v[[0, -1]] = [0, speed]
        pre_a[[0, -1]] = 0
    ramp_x, ramp_v, ramp_a = velocity_ramp(
        speed, case["brake_acceleration_m_s2"], case["brake_jerk_m_s3"])
    # Reverse the velocity ramp for braking and share the exact impact sample.
    x = np.r_[pre_x - pre_x[-1], ramp_x[-1] - ramp_x[-2::-1]]
    v = np.r_[pre_v, ramp_v[-2::-1]]
    a = np.r_[pre_a, -ramp_a[-2::-1]]
    return x, v, a, len(pre_x) - 1


def pad_rest(samples, frequency, rest_s=.25):
    count = round(rest_s * frequency)
    first, last = np.zeros((count, 18)), np.zeros((count, 18))
    first[:, :6], last[:, :6] = samples[0, :6], samples[-1, :6]
    data = np.vstack((first, samples, last))
    return np.arange(len(data)) / frequency, data


def scalar_profile(distance, requested_speed, acceleration, frequency, min_cruise, min_ramp=.25):
    """Return x/v/a and metadata; a short-path stress case is explicitly labelled.

    Normal cases use cosine velocity ramps with bounded peak acceleration and
    a constant-speed plateau. If that speed cannot fit in the path, a quintic
    pulse demonstrates the acceleration needed; it is never a real candidate.
    """
    ramp = max(min_ramp, np.pi * requested_speed / (2 * acceleration))
    cruise = distance / requested_speed - ramp
    if cruise >= min_cruise:
        nr = int(np.ceil(ramp * frequency))
        # Quantization preserves distance while never increasing the requested peak speed.
        nc = max(int(np.ceil((distance / requested_speed - nr / frequency) * frequency)),
                 int(np.ceil(min_cruise * frequency)))
        total = 2 * nr + nc
        tr, tc = nr / frequency, nc / frequency
        peak = distance / (tr + tc)
        t = np.arange(total + 1) / frequency
        x, v, a = [np.empty_like(t) for _ in range(3)]
        first = t < tr
        middle = (t >= tr) & (t <= tr + tc)
        last = t > tr + tc
        u = t[first] / tr
        x[first] = .5 * peak * (t[first] - tr / np.pi * np.sin(np.pi * u))
        v[first] = .5 * peak * (1 - np.cos(np.pi * u))
        a[first] = .5 * peak * np.pi / tr * np.sin(np.pi * u)
        x[middle] = .5 * peak * tr + peak * (t[middle] - tr)
        v[middle], a[middle] = peak, 0
        elapsed = t[last] - tr - tc
        u = elapsed / tr
        x[last] = .5 * peak * tr + peak * tc + .5 * peak * (elapsed + tr / np.pi * np.sin(np.pi * u))
        v[last] = .5 * peak * (1 + np.cos(np.pi * u))
        a[last] = -.5 * peak * np.pi / tr * np.sin(np.pi * u)
        info = dict(profile='cosine_ramps_and_cruise', cruise_window_s=[tr, tr+tc],
                    bounded_acceleration_feasible=True, stress_reason=None)
    else:
        intervals = int(np.ceil(1.875 * distance / requested_speed * frequency))
        t = np.arange(intervals + 1) / frequency
        duration = t[-1]
        u = t / duration
        x = distance * (10*u**3 - 15*u**4 + 6*u**5)
        v = distance * (30*u**2 - 60*u**3 + 30*u**4) / duration
        a = distance * (60*u - 180*u**2 + 120*u**3) / duration**2
        info = dict(profile='quintic_short_path_stress', cruise_window_s=None,
                    bounded_acceleration_feasible=False,
                    stress_reason='Requested peak cannot provide the minimum cruise time within the distance and acceleration budget; acceleration is intentionally higher for simulation comparison.')
    x[0], x[-1] = 0., distance
    v[[0, -1]], a[[0, -1]] = 0., 0.
    info.update(motion_duration_s=float(t[-1]), requested_peak_m_s=requested_speed,
                reference_peak_m_s=float(np.max(v)), reference_peak_acceleration_m_s2=float(np.max(np.abs(a))))
    return t, x, v, a, info


def _frequency(value):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError("frequency must be an integer in Hz")
    if not 1 <= value <= np.iinfo(np.uint32).max:
        raise ValueError("frequency must be a positive uint32 value")
    return int(value)


def make_joint_trajectory(q_start_deg, q_goal_deg, duration=5.0, frequency=4000):
    """Return (time_seconds[N], data[N,18]); input deg, output rad and derivatives.

frequency must match the controller's supported trajectory sampling rate
before transmission. The default 4000 Hz follows the manufacturer example.
This function generates a path; it does not check collisions or robot limits.
"""
    frequency = _frequency(frequency)
    endpoints = np.asarray([q_start_deg, q_goal_deg], dtype=np.float64)
    if endpoints.shape != (2, 6) or not np.isfinite(endpoints).all():
        raise ValueError("start and goal must each contain six finite joint angles")
    duration = float(duration)
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError("duration must be positive and finite")
    interval_count = duration * frequency
    if not np.isfinite(interval_count):
        raise ValueError("duration * frequency must be finite")
    intervals = round(interval_count)
    if intervals < 1 or not np.isclose(interval_count, intervals, rtol=0, atol=1e-8):
        raise ValueError("duration must be an integer multiple of 1/frequency")

    time = np.arange(intervals + 1, dtype=np.float64) / frequency
    u = time / duration
    s = 10*u**3 - 15*u**4 + 6*u**5
    ds = (30*u**2 - 60*u**3 + 30*u**4) / duration
    dds = (60*u - 180*u**2 + 120*u**3) / duration**2
    q_start, q_goal = np.deg2rad(endpoints)
    delta = q_goal - q_start
    q = q_start + s[:, None] * delta
    qdot = ds[:, None] * delta
    qddot = dds[:, None] * delta
    data = np.ascontiguousarray(np.column_stack((q, qdot, qddot)), dtype='<f8')
    return time, data


def _validated_data(data):
    data = np.asarray(data, dtype='<f8')
    if data.ndim != 2 or data.shape[1] != 18 or data.shape[0] < 2:
        raise ValueError("trajectory must have shape (N,18), with N >= 2")
    if not np.isfinite(data).all():
        raise ValueError("trajectory contains NaN or infinity")
    return np.ascontiguousarray(data)


def save_joint_trajectory(data, frequency, output_dir):
    """Write data-only TXT and controller-ready TXT/BIN with a 20-byte BIN header.

The header is [type=1, frequency, data_groups=3, axes=6, sample_count].
The *_file SDK methods read paths on the controller, not on this PC.
"""
    data = _validated_data(data)
    frequency = _frequency(frequency)
    if data.shape[0] > np.iinfo(np.uint32).max:
        raise ValueError("sample count exceeds the uint32 header field")
    header = np.array([1, frequency, 3, 6, data.shape[0]], dtype='<u4')
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = [output_dir / name for name in
             ('joint_home_to_pos1.txt', 'joint_home_to_pos1_ext.txt', 'joint_home_to_pos1.bin')]
    np.savetxt(paths[0], data, fmt='%.17g')
    with paths[1].open('w', encoding='ascii') as stream:
        stream.write(' '.join(map(str, header.tolist())) + '\n')
        np.savetxt(stream, data, fmt='%.17g')
    paths[2].write_bytes(header.tobytes() + data.tobytes(order='C'))
    return paths
