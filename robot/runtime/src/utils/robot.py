"""Read IndyDCP telemetry and send checked joint trajectories."""
from contextlib import contextmanager
import csv
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from importlib import import_module
import json
from math import isfinite
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from src.utils import config
from src.utils.calibration import finite_vector, fit_calibration, flange_tip_offset, point_in_frame, tool_rotation_for_heading
from src.utils.config import ROOT
from src.utils.stroke_metrics import centerline_metrics
from src.utils.trajectory import _frequency, _validated_data


STATIONARY_SPEED_DEG_S = .5


@dataclass(frozen=True)
class RobotPose:
    joints_deg: np.ndarray
    tcp_pose_m_deg: np.ndarray


def indy_dcp_module():
    # The MuJoCo launcher installs its process-local SDK under the legacy name.
    adapted = sys.modules.get("indy_utils.indydcp_client")
    if adapted is not None:
        return adapted
    try:
        return import_module("src.indy_utils.indydcp_client")
    except ModuleNotFoundError as error:
        if error.name != "src.indy_utils.indydcp_client":
            raise
        raise RuntimeError("Install the controller's IndyDCP client in robot/runtime/src/indy_utils/indydcp_client.py.") from error


def check_base_flange(indy):
    if indy.get_task_base() != 0 or indy.get_reference_frame() != [0.0] * 6:
        raise RuntimeError("Select the Base reference frame in Conty")
    if indy.get_default_tcp() != [0.0] * 6 or indy.get_tcp_comp() != [0.0] * 6:
        raise RuntimeError("Select the default flange TCP in Conty")


def read_pose(indy):
    return RobotPose(finite_vector(indy.get_joint_pos(), 6, "Robot joints"),
                     finite_vector(indy.get_task_pos(), 6, "Robot flange pose"))


@contextmanager
def flange_telemetry(robot_ip):
    """Open an IndyDCP connection with poses expressed at the flange in Base."""
    if not robot_ip:
        raise RuntimeError("Set INDY_ROBOT_IP to the controller IP before using hardware mode.")
    indy = indy_dcp_module().IndyDCPClient(robot_ip, "NRMK-Indy7")
    indy.set_timeout_sec(2)
    if not indy.connect():
        raise RuntimeError("Could not connect to the robot to read the current pose")
    try:
        check_base_flange(indy)
        yield indy
    finally:
        indy.disconnect()


def read_start():
    with flange_telemetry(config.ROBOT_IP) as indy:
        if indy.get_robot_status().get("busy"):
            raise RuntimeError("Read the starting pose with the robot stationary")
        return read_pose(indy)


def read_six(read, label):
    values = read()
    if not isinstance(values, list) or len(values) != 6 or not all(map(isfinite, values)):
        raise RuntimeError(f"Could not read {label}")
    return values


def submit_joint_trajectory(indy, data, frequency):
    """Submit once through the bundled SDK; None does NOT establish acceptance.

Call only with an explicitly connected physical client, after matching the
current robot pose to data[0,:6] and checking limits and the sampling rate.
The MuJoCo adapter supports type=1 rest-to-rest sampled replay. Use
trajectory_lab.py for bundled example generation, playback and measurements.
"""
    data = _validated_data(data)
    frequency = _frequency(frequency)
    header_values = [1, frequency, 3, 6, data.shape[0]]
    # The bundled Python SDK leaves its header dtype implicit. On Windows
    # with NumPy 1.26 it is int32; other platforms / NumPy 2 may use int64.
    if np.array(header_values).dtype != np.dtype('<i4'):
        raise RuntimeError('Bundled SDK requires a 32-bit little-endian option header; use the verified Windows NumPy 1.26 environment.')
    indy.move_ext_traj_bin(1, frequency, 6, data.ravel(order='C').tolist(), 3)


def move_to_table(target_table_m, *, tcp_offset_m=None, tcp_z_rot_deg=0.0, theta_pool_deg=0.0,
                  calib_points_file=None, robot_ip=config.ROBOT_IP, execute=False, wait_for_arrival=False):
    """Move a custom TCP using the controller's flange-centred default TCP."""
    calibration = fit_calibration(calib_points_file)
    T_ee_tcp = np.eye(4)
    T_ee_tcp[:3, :3] = Rotation.from_euler("z", tcp_z_rot_deg, degrees=True).as_matrix()
    T_ee_tcp[:3, 3] = flange_tip_offset(tcp_offset_m, tcp_z_rot_deg, calibration["tip_offset_tcp_m"])

    T_base_pool = calibration["T_base_from_table"]
    theta = np.deg2rad(theta_pool_deg)
    heading = T_base_pool[:3, :3] @ [np.cos(theta), np.sin(theta), 0.0]
    T_base_tcp = np.eye(4)
    T_base_tcp[:3, :3] = tool_rotation_for_heading(heading)
    T_base_tcp[:3, 3] = point_in_frame(T_base_pool, target_table_m)
    T_base_ee = T_base_tcp @ np.linalg.inv(T_ee_tcp)
    angles = Rotation.from_matrix(T_base_ee[:3, :3]).as_euler("xyz", degrees=True)
    goal = np.r_[T_base_ee[:3, 3], angles].tolist()
    print("T_ee_tcp\n", T_ee_tcp)
    print("Target TCP in Pool (m)", target_table_m)
    print("Target TCP in Base (m)", T_base_tcp[:3, 3])
    print("Flange move goal (m, deg)", goal)
    if not execute:
        print("Preview mode (EXECUTE=False)")
        return

    if wait_for_arrival:
        _move_and_check_arrival(robot_ip, goal, T_ee_tcp[:3, 3])
        return

    client = indy_dcp_module()
    indy = client.IndyDCPClient(robot_ip, "NRMK-Indy7")
    if indy.connect():
        try:
            reply = indy.task_move_to(goal)
            if reply is None:
                print("Task move accepted")
            else:
                detail = getattr(client, "err_to_string", str)(reply)
                print(f"Task move rejected (SDK {reply}) | {detail}")
        finally:
            indy.disconnect()


def _move_and_check_arrival(robot_ip, goal, tip_offset):
    with flange_telemetry(robot_ip) as indy:
        task_move_and_wait(indy, goal, tip_offset)
    print("Reached the Pool start pose", flush=True)


def task_move_and_wait(indy, goal, tip_offset, *, on_poll=None, require_stationary=False):
    """Send one Base-frame flange goal and wait for the measured tip to arrive."""
    target_rotation = Rotation.from_euler("xyz", goal[3:], degrees=True)
    target_tip = np.asarray(goal[:3]) + target_rotation.apply(tip_offset)
    fault_flags = ("error", "collision", "emergency", "resetting")
    status = indy.get_robot_status()
    if not status.get("ready") or any(
            status.get(key) for key in (*fault_flags, "busy", "teaching", "direct_teaching")):
        raise RuntimeError(f"Robot must be ready and stationary for the Task move. {status}")
    reply = indy.task_move_to(goal)
    if reply is not None:
        raise RuntimeError(f"Task move rejected (SDK {reply})")

    try:
        deadline = time.monotonic() + 60.0
        while time.monotonic() < deadline:
            status = indy.get_robot_status()
            if any(status.get(key) for key in fault_flags):
                raise RuntimeError(f"Robot reported a fault during the start move. {status}")
            if on_poll is not None:
                on_poll(indy)
            if status.get("movedone") and not status.get("busy"):
                pose = np.asarray(read_six(indy.get_task_pos, "flange pose"))
                rotation = Rotation.from_euler("xyz", pose[3:], degrees=True)
                tip = pose[:3] + rotation.apply(tip_offset)
                angle = (target_rotation.inv() * rotation).magnitude()
                if np.linalg.norm(tip - target_tip) <= .002 and angle <= np.deg2rad(1):
                    if not require_stationary or np.max(np.abs(read_six(
                            indy.get_joint_vel, "joint velocity"))) <= STATIONARY_SPEED_DEG_S:
                        return
            time.sleep(0.05)
        if require_stationary:
            raise TimeoutError(f"Task goal did not arrive and settle within 60 s (joint speed ≤ {STATIONARY_SPEED_DEG_S:g} deg/s)")
        raise TimeoutError("Could not verify arrival at the Task goal within 60 s")
    except (KeyboardInterrupt, OSError, RuntimeError, ValueError):
        if not indy.lock.locked():
            try:
                indy.stop_motion()
            except (OSError, RuntimeError):
                pass
        raise


def check_plan(case, tcp_speed_mm_s, tcp_acceleration_m_s2, joint_speed_deg_s):
    meta = case['metadata']
    if not meta['real_candidate']:
        raise ValueError('This case is simulation-only; the physical runner will not transmit it.')
    caps = [tcp_speed_mm_s, tcp_acceleration_m_s2, joint_speed_deg_s]
    if not np.isfinite(caps).all() or min(caps) <= 0:
        raise ValueError('test ceilings must be positive and finite')
    if meta['reference_tcp_peak_m_s']*1000 > tcp_speed_mm_s * 1.001:
        raise ValueError('reference TCP speed exceeds the specified test ceiling')
    if max(meta['peak_joint_velocity_deg_s']) > joint_speed_deg_s:
        raise ValueError('reference joint speed exceeds the specified test ceiling')
    acceleration = np.gradient(case['tcp_reference_velocity_m_s'], case['time_s'], axis=0)
    if np.max(np.linalg.norm(acceleration, axis=1)) > tcp_acceleration_m_s2 * 1.001:
        raise ValueError('reference TCP acceleration exceeds the specified test ceiling')


def check_start(joints_deg, tcp_pose, status, case, manifest):
    joints_deg = np.asarray(joints_deg, dtype=float)
    tcp_pose = np.asarray(tcp_pose, dtype=float)
    if joints_deg.shape != (6,) or tcp_pose.shape != (6,) or not np.isfinite(np.r_[joints_deg, tcp_pose]).all():
        raise RuntimeError('robot must report six finite joints and six finite TCP values')
    if not status.get('ready') or any(status.get(k) for k in
            ('busy', 'error', 'collision', 'emergency', 'resetting', 'teaching', 'direct_teaching')):
        raise RuntimeError(f'robot is not stationary and ready: {status}')
    expected = case['metadata']['start_joints_deg']
    if np.max(np.abs(np.asarray(joints_deg) - expected)) > .2:
        raise RuntimeError('starting joints differ by more than 0.2 deg; no automatic approach is performed')
    tolerance = .002 if manifest.get('test') == 'calibrated_long_centerline' else .005
    if np.linalg.norm(tcp_pose[:3] - case['tcp_reference_m'][0]) > tolerance:
        raise RuntimeError(f'measured TCP differs by more than {tolerance * 1000:g} mm. '
                           'Check the robot model, Base frame, tool and TCP before regenerating.')
    expected_rotation = np.asarray(manifest['start_rotation_matrix'])
    actual_rotation = Rotation.from_euler('xyz', tcp_pose[3:], degrees=True).as_matrix()
    angle = Rotation.from_matrix(actual_rotation @ expected_rotation.T).magnitude()
    if angle > np.deg2rad(1):
        raise RuntimeError('measured TCP orientation differs by more than 1 deg')


def execute_one(args, case, manifest, *, on_complete=None, lead_in_s=0.0):
    # Only this explicit execution branch imports and constructs the real SDK client.
    client = indy_dcp_module()
    if not getattr(client, '__file__', None):
        raise RuntimeError('Use trajectory_lab.py simulate for the simulated client')
    centerline = manifest.get('test') == 'calibrated_long_centerline'
    if centerline:
        points = Path(manifest['points_file'])
        if sha256(points.read_bytes()).hexdigest() != manifest['points_sha256']:
            raise RuntimeError('the taught table points changed. Generate and preview with the current points.')
        transform = np.asarray(manifest['T_base_from_table'])
        table = manifest['table']
        strike = np.asarray(table['strike_tip_table_m'])
        xy_min = np.asarray(table['xy_min_m'])
        xy_max = np.minimum(table['xy_max_m'], [table['furthest_tip_table_m'][0], np.inf])
        joint_limits = np.minimum(args.max_joint_speed_deg_s,
                                  np.rad2deg(manifest['joint_velocity_limits_rad_s']))

        def tip_in_table(pose):
            return (np.asarray(pose[:3]) - transform[:3, 3]) @ transform[:3, :3]

        def outside_envelope(tip):
            return np.any(tip[:2] < xy_min) or np.any(tip[:2] > xy_max)
    indy = client.IndyDCPClient(args.robot_ip, 'NRMK-Indy7')
    rows = []
    tip_offset = manifest.get('tip_offset_flange_m')
    joint_samples = []
    sent = False
    success = False
    failure = None
    request_time = None
    request_unix_ns = None
    meta = case['metadata']

    def sample():
        status = indy.get_robot_status()
        before = time.perf_counter()
        pose = read_six(indy.get_task_pos, 'TCP pose') if centerline else indy.get_task_pos()
        after = time.perf_counter()
        joints = read_six(indy.get_joint_pos, 'joint position') if centerline else indy.get_joint_pos()
        after_joints = time.perf_counter()
        stamp = .5 * (before + after)
        rows.append([stamp, *joints, *pose, status['busy'], status['movedone'], status['error']])
        joint_velocity = None
        if centerline:
            tip_table = tip_in_table(pose)
            joint_velocity = np.asarray(read_six(indy.get_joint_vel, 'joint velocity'))
            rows[-1].extend([*joint_velocity, *tip_table])
            if outside_envelope(tip_table):
                raise RuntimeError(f'the measured tip exceeded the table envelope at {tip_table} m')
            if np.any(np.abs(joint_velocity) > joint_limits):
                raise RuntimeError('a measured joint speed exceeded its test ceiling')
        if any(status.get(k) for k in ('error', 'emergency', 'collision')):
            raise RuntimeError(f'controller reported a fault: {status}')
        if tip_offset is not None:
            joint_velocity = read_six(indy.get_joint_vel, 'joint velocity')
            after_velocity = time.perf_counter()
            joint_samples.append([.5 * (after + after_joints),
                                  .5 * (after_joints + after_velocity), *joint_velocity])
        return status, joints, pose, stamp, joint_velocity

    def check_stationary(velocity):
        velocity = np.asarray(velocity, dtype=float)
        if (velocity.shape != (6,) or not np.isfinite(velocity).all()
                or np.max(np.abs(velocity)) > STATIONARY_SPEED_DEG_S):
            raise RuntimeError(f'robot is not stationary within {STATIONARY_SPEED_DEG_S:g} deg/s')

    try:
        if not indy.connect():
            raise ConnectionError('IndyDCP connection failed')
        indy.set_timeout_sec(2.)
        if centerline and (indy.get_task_base() != 0 or indy.get_reference_frame() != [0.0] * 6):
            raise RuntimeError('select the Base reference frame for a calibrated table stroke')
        status = indy.get_robot_status()
        joints = indy.get_joint_pos()
        pose = indy.get_task_pos()
        check_start(joints, pose, status, case, manifest)
        if centerline and outside_envelope(tip_in_table(pose)):
            raise RuntimeError('the measured start tip is outside the table envelope')
        check_stationary(indy.get_joint_vel())
        program = indy.get_program_state()
        if program.get('running') or program.get('pause'):
            raise RuntimeError('a controller program is running or paused')
        if lead_in_s > 0:
            print(f'Recording stationary joints for {lead_in_s:g} s before sending the strike.', flush=True)
            until = time.perf_counter() + lead_in_s
            while True:
                status, joints, pose, _, velocity = sample()
                check_start(joints, pose, status, case, manifest)
                check_stationary(indy.get_joint_vel() if velocity is None else velocity)
                if time.perf_counter() >= until:
                    break
                time.sleep(.01)
            program = indy.get_program_state()
            if program.get('running') or program.get('pause'):
                raise RuntimeError('a controller program is running or paused')
        print('Sending one candidate after the preflight checks; use the controller stop if physical conditions change.', flush=True)
        request_unix_ns = time.time_ns()
        request_time = time.perf_counter()
        sent = True
        submit_joint_trajectory(indy, case['joint_data'], meta['frequency_hz'])
        seen_motion = False
        settled_since = None
        deadline = request_time + meta['duration_s'] + 8.
        while time.perf_counter() < deadline:
            status, joints, _, stamp, _ = sample()
            displacement = np.max(np.abs(np.asarray(joints)-meta['start_joints_deg']))
            seen_motion |= bool(status['busy'] or displacement > .1)
            end_error = np.max(np.abs(np.asarray(joints)-meta['end_joints_deg']))
            if seen_motion and not status['busy'] and status['movedone'] and end_error <= .21:
                if settled_since is None:
                    settled_since = stamp
                if not centerline or stamp - settled_since >= 0.12:
                    success = True
                    break
            else:
                settled_since = None
            time.sleep(.01)
        if not success:
            raise TimeoutError('motion start and completion were not both observed within the time budget')
        if on_complete is not None:
            success = False
            on_complete(indy)
            success = True
    except BaseException as exc:
        failure = f'{type(exc).__name__}: {exc}'
        if sent:
            # The legacy decorator can leave its lock held after a socket exception.
            # Do not deadlock trying to use that connection for another command.
            if not indy.lock.locked():
                try:
                    indy.stop_motion()
                except Exception:
                    print('Stop could not be confirmed over this connection; use the controller stop.', flush=True)
            else:
                print('Connection failed with the SDK lock held; use the controller stop.', flush=True)
        raise
    finally:
        try:
            indy.disconnect()
        finally:
            output = args.bundle / 'hardware_results'
            output.mkdir(exist_ok=True)
            if rows:
                origin = rows[0][0] if request_time is None else request_time
                for row in rows:
                    row[0] -= origin
                for row in joint_samples:
                    row[0] -= origin
                    row[1] -= origin
            # A monotonic identifier avoids overwriting an earlier physical experiment.
            tag = f'{meta["name"]}_{time.monotonic_ns()}'
            names = ['pc_time_since_request_s'] + [f'q{i+1}_deg' for i in range(6)]
            names += ['tcp_x_m', 'tcp_y_m', 'tcp_z_m', 'tcp_u_deg', 'tcp_v_deg', 'tcp_w_deg', 'busy', 'movedone', 'error']
            report = dict(case=meta['name'], success=success, failure=failure, samples=len(rows),
                request_pc_unix_ns=request_unix_ns,
                timing_note='PC polling times; command start is not synchronized to controller time. Derived speed is an estimate, not a certified maximum.')
            if centerline:
                report['reference_strike_speed_m_s'] = meta['reference_tcp_peak_m_s']
            x_velocity = [None] * len(rows)
            if len(rows) >= 3:
                values = np.asarray([row + [np.nan] * ((25 if centerline else 16) - len(row)) for row in rows])
                dt = np.diff(values[:, 0])
                velocity = np.gradient(values[:, 7:10], values[:, 0], axis=0)
                report.update(median_poll_period_s=float(np.median(dt)),
                    max_poll_period_s=float(np.max(dt)),
                    estimated_tcp_peak_mm_s=float(np.max(np.linalg.norm(velocity, axis=1))*1000),
                    final_joint_error_deg=float(np.max(np.abs(values[-1, 1:7]-meta['end_joints_deg']))))
                if centerline and np.isfinite(values[:, 16:25]).all():
                    xyz = values[:, 22:25]
                    x_velocity = np.gradient(xyz[:, 0], values[:, 0])
                    measured = centerline_metrics(values[:, 0], xyz[:, 0], x_velocity, strike[0])
                    report['centerline_estimate'] = measured
                    report['peak_joint_velocity_deg_s'] = np.max(np.abs(values[:, 16:22]), axis=0).tolist()
                    report['max_y_error_mm'], report['max_z_error_mm'] = (
                        1000 * np.max(np.abs(xyz[:, 1:] - strike[1:]), axis=0)).tolist()
            if centerline:
                names += [f'j{i+1}_deg_s' for i in range(6)]
                names += ['tip_table_x_m', 'tip_table_y_m', 'tip_table_z_m', 'est_tip_table_vx_m_s']
                rows = [row + [None] * (25 - len(row)) + [vx] for row, vx in zip(rows, x_velocity)]
            with (output / f'{tag}.csv').open('w', newline='', encoding='utf-8-sig') as stream:
                writer = csv.writer(stream)
                if tip_offset is None:
                    writer.writerow(names)
                    writer.writerows(rows)
                else:
                    writer.writerow([*names, 'joint_position_time_s', 'joint_velocity_time_s',
                                     *[f'encoder_j{i}_deg_s' for i in range(1, 7)]])
                    padded = joint_samples + [[None] * 8] * (len(rows) - len(joint_samples))
                    writer.writerows(row + measured for row, measured in zip(rows, padded))
            if tip_offset is not None:
                try:
                    from src.utils.telemetry import save_hardware_plots

                    report['plots'] = save_hardware_plots(output, tag, rows, joint_samples, tip_offset)
                    report['plot_note'] = 'Derivatives use a 7-sample maximum Savitzky-Golay window on resampled PC time.'
                except (ImportError, OSError, RuntimeError, ValueError) as error:
                    report['plot_error'] = str(error)
            (output / f'{tag}.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
            print(json.dumps(report, indent=2), flush=True)


def send_plan(plan, rotation, tip_offset, name="pool_x_scurve", *, output_dir=None, on_complete=None,
              bundle=None, lead_in_s=0.0):
    flange = Rotation.from_matrix(rotation) * Rotation.from_euler("z", -config.TCP_Z_ROT_DEG, degrees=True)
    start, end = np.rad2deg(plan["joint_data"][[0, -1], :6])
    metadata = dict(name=name, frequency_hz=plan["frequency_hz"],
                    duration_s=plan["time_s"][-1], start_joints_deg=start, end_joints_deg=end)
    # The controller reports the flange pose. The planner uses the tip.
    motion = dict(plan, tcp_reference_m=plan["tcp_reference_m"] - flange.apply(tip_offset), metadata=metadata)
    output_dir = ROOT / "traj_data" / name if output_dir is None else Path(output_dir)
    folder = Path(bundle) if bundle is not None else output_dir / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True, exist_ok=bundle is not None)
    print("Hardware logs", folder / "hardware_results", flush=True)
    execute_one(SimpleNamespace(robot_ip=config.ROBOT_IP, bundle=folder), motion,
                dict(start_rotation_matrix=flange.as_matrix(), tip_offset_flange_m=tip_offset),
                on_complete=on_complete, lead_in_s=lead_in_s)
