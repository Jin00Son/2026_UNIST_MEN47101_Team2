"""MuJoCo model construction, IK, simulation checks and replay."""
import warnings
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from src.utils import config
from src.utils.calibration import flange_tip_offset, point_in_frame, tool_rotation_for_heading
from src.utils.stroke_metrics import centerline_metrics
from src.utils.trajectory import DT, FREQUENCY, REST_S, pad_rest

from indy_sim.display import replay_states
from indy_sim.engine import Engine, UnreachableError
from indy_sim.model import SCENE, URDF, add_mini_pool_table, load_model

DEFAULT_SEED_DEG = [0.0, -8.923, -100.442, 0.0, -70.635, 0.0]
STROKE_DIRECTION = np.array([1.0, 0.0, 0.0])
FLANGE_DOWN = np.diag([-1.0, 1.0, -1.0])
MINI_POOL_CENTER_OFFSET_M = (-0.02, 0.0)
TRACE_FIELDS = (
    "time_s", "ref_tip_x_m", "ref_tip_vx_m_s", "tip_x_m", "tip_vx_m_s",
    "ball_x_m", "ball_vx_m_s", "normal_force_n", "cross_track_error_m",
    "joint_speed_limit_ratio", "actuator_torque_limit_ratio",
)


def limits_from_urdf():
    joints = {joint.get('name'): joint for joint in ET.parse(URDF).getroot().findall('joint')}
    return np.asarray([float(joints[f'joint{i}'].find('limit').get('velocity')) for i in range(6)])


def fk_trace(model, data, stride=1):
    scratch = mujoco.MjData(model)
    tcp = model.site('tcp').id
    qadr = [model.joint(f'joint{i}').qposadr[0] for i in range(6)]
    vadr = [model.joint(f'joint{i}').dofadr[0] for i in range(6)]
    jp = np.empty((3, model.nv))
    positions, velocities, rotations = [], [], []
    indices = np.unique(np.r_[np.arange(0, len(data), stride), len(data)-1])
    for i in indices:
        scratch.qpos[qadr] = data[i, :6]
        mujoco.mj_kinematics(model, scratch)
        mujoco.mj_comPos(model, scratch)
        mujoco.mj_jacSite(model, scratch, jp, None, tcp)
        positions.append(scratch.site_xpos[tcp].copy())
        velocities.append(jp[:, vadr] @ data[i, 6:12])
        rotations.append(scratch.site_xmat[tcp].reshape(3, 3).copy())
    return indices, np.asarray(positions), np.asarray(velocities), np.asarray(rotations)


def euler_xyz(rotation):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Gimbal lock detected")
        return rotation.as_euler("xyz", degrees=True)


def preview_tool_config(tip_offset, snapshot, *, cad_rotation=None):
    """Match the active TCP to the model flange at the recorded starting joints."""
    tcp_xyz = np.zeros(3)
    tcp_rotation = Rotation.identity()
    if snapshot is not None:
        model = load_model()
        data = mujoco.MjData(model)
        data.qpos[:] = np.deg2rad(snapshot.joints_deg)
        mujoco.mj_kinematics(model, data)
        flange = data.site("tcp")
        inverse = Rotation.from_matrix(flange.xmat.reshape(3, 3)).inv()
        tcp_xyz = inverse.apply(snapshot.tcp_pose_m_deg[:3] - flange.xpos)
        tcp_rotation = inverse * Rotation.from_euler("xyz", snapshot.tcp_pose_m_deg[3:], degrees=True)

    config = dict(tcp_xyz_m=tcp_xyz, tcp_rpy_deg=euler_xyz(tcp_rotation))
    if cad_rotation is not None:
        # STEP mount origin is at the flange, with +Z axial and +X facing the ball.
        parts = (("head", .156566), ("mount", .483774), ("base", .138265),
                 ("shank", .151529), ("neck", .069867))
        config["tool"] = dict(type="mesh", visual_file="end_tip_v2/visual.stl",
                              collision_meshes=[(f"end_tip_v2/{part}.stl", weight) for part, weight in parts],
                              xyz_m=tcp_xyz, rpy_deg=euler_xyz(tcp_rotation * cad_rotation), mass_kg=0.02)
        return config

    tip_flange = tcp_xyz + tcp_rotation.apply(tip_offset)
    length = np.linalg.norm(tip_flange)
    if length > 1e-6:
        radius = min(0.003, length / 4)
        alignment, _ = Rotation.align_vectors(tip_flange[None] / length, [[0.0, 0.0, 1.0]])
        config["tool"] = dict(type="capsule", xyz_m=tip_flange / 2,
                              size_m=[radius, length / 2 - radius],
                              rpy_deg=euler_xyz(alignment), mass_kg=0.02)
    return config


def calibrated_scene(calibration, *, show_points=False):
    scene = ET.parse(SCENE).getroot()
    cad = calibration["T_base_from_cad"]
    add_mini_pool_table(scene, cad[:3, 3], cad[:3, :3])
    if show_points:
        world = scene.find("worldbody")
        for label, key, size, color in (
            ("fit", "fitted_tip_points_base_m", "0.004", "0.1 1 1 1"),
            ("taught", "tip_points_base_m", "0.003", "1 0.61 0.12 1"),
        ):
            for index, point in enumerate(calibration[key], 1):
                ET.SubElement(world, "site", name=f"{label}_{index}", type="sphere", size=size,
                              pos=" ".join(map(str, point)), rgba=color)
    return scene


def make_line_model(calibration, snapshot, *, include_table, show_points=False, balls=(), scene=None):
    tool_rotation = Rotation.from_euler("z", config.TCP_Z_ROT_DEG, degrees=True)
    tip_offset = flange_tip_offset(config.TCP_OFFSET_M, config.TCP_Z_ROT_DEG, calibration["tip_offset_tcp_m"])
    model_config = preview_tool_config(tip_offset, snapshot, cad_rotation=tool_rotation)
    flange_rotation = Rotation.from_euler("xyz", model_config["tcp_rpy_deg"], degrees=True)
    model_config["tcp_xyz_m"] = model_config["tcp_xyz_m"] + flange_rotation.apply(tip_offset)
    model_config["tcp_rpy_deg"] = euler_xyz(flange_rotation * tool_rotation)
    if scene is None:
        scene = (calibrated_scene(calibration, show_points=show_points) if include_table
                 else ET.parse(SCENE).getroot())
    for index, (center, radius) in enumerate(balls):
        ET.SubElement(scene.find("worldbody"), "geom", name=f"observed_ball_{index}", type="sphere",
                      pos=" ".join(map(str, center)), size=str(radius), rgba="0.93 0.8 0.4 1",
                      contype="1", conaffinity="0")
    return load_model(model_config, scene=scene), tip_offset


def nominal_start(engine, calibration, target_pool, theta_pool_deg=0.0):
    transform = calibration["T_base_from_table"]
    theta = np.deg2rad(theta_pool_deg)
    heading = transform[:3, :3] @ [np.cos(theta), np.sin(theta), 0.0]
    rotation = tool_rotation_for_heading(heading)
    target = point_in_frame(transform, target_pool)
    seeds = calibration.get("joint_positions_deg", [DEFAULT_SEED_DEG])
    scratch = mujoco.MjData(engine.model)
    for seed in seeds:
        try:
            return engine._ik(scratch, np.deg2rad(seed), target, rotation)
        except UnreachableError:
            continue
    raise UnreachableError("Could not find the main.py starting pose from the saved IK seeds")


def start_joints_deg(engine, position, orientation, seeds_deg):
    scratch = mujoco.MjData(engine.model)
    lower, upper = engine.limits.T

    def residual(joints):
        xyz, rotation = engine._kinematics(scratch, joints)
        angle = Rotation.from_matrix(rotation @ orientation.T).as_rotvec()
        return np.r_[xyz - position, 0.3 * angle]

    for seed in np.deg2rad(seeds_deg):
        guess = np.clip(seed, lower + 1e-8, upper - 1e-8)
        solved = least_squares(residual, guess, bounds=(lower, upper), max_nfev=65)
        if np.linalg.norm(solved.fun[:3]) < 1.5e-5 and np.linalg.norm(solved.fun[3:]) < 1.8e-5:
            return np.rad2deg(solved.x)
    raise ValueError("No in-limit IK solution for the starting pose")


def make_scene(settings, strike, table_transform=None, *, include_ball=True, model_config=None):
    scene = ET.parse(SCENE).getroot()
    scene.find("option").set("timestep", str(DT))
    world = scene.find("worldbody")
    radius = settings["ball_diameter_m"] / 2
    x, y, z = strike
    table_top = z - radius
    table = settings.get("table", {})
    contacts = ET.SubElement(scene, "contact")
    if table.get("model") == "mini_pool":
        if table_transform is None:
            dx, dy = table.get("center_from_strike_xy_m", MINI_POOL_CENTER_OFFSET_M)
            add_mini_pool_table(scene, [x + dx, y + dy, table_top])
        else:
            add_mini_pool_table(scene, table_transform[:3, 3], table_transform[:3, :3])
    else:
        ET.SubElement(world, "geom", name="billiards_table", type="box",
                      pos=f"{x + 0.355} {y} {table_top - 0.02}", size="0.4 0.26 0.02",
                      rgba="0.06 0.34 0.24 1")
        if include_ball:
            ET.SubElement(contacts, "pair", geom1="billiards_table", geom2="billiard_ball",
                          condim="6", friction="0.18 0.18 0.001 0.0001 0.0001",
                          solref="0.002 1", solimp="0.95 0.99 0.001")
    if include_ball:
        direction = STROKE_DIRECTION if table_transform is None else table_transform[:3, 0]
        ball_pos = np.asarray(strike) + radius * direction
        ball = ET.SubElement(world, "body", name="ball", pos=" ".join(map(str, ball_pos)))
        ET.SubElement(ball, "freejoint", name="ball_free")
        ET.SubElement(ball, "geom", name="billiard_ball", type="sphere", size=str(radius),
                      mass=str(settings["ball_mass_kg"]), rgba="1 0.73 0.19 1")
        ET.SubElement(contacts, "pair", geom1="tool_shape", geom2="billiard_ball", condim="1",
                      solref=f"{settings['tip_contact_time_constant_s']} "
                             f"{settings['tip_contact_damping_ratio']}",
                      solimp="0.95 0.99 0.0002")
    # At the downward flange pose, local -X points along base +X.
    # The TCP site is the front surface of the 6 mm radius cue capsule.
    return load_model(model_config if model_config is not None else {
        "tcp_xyz_m": [-0.156, 0.0, 0.0],
        "tool": {
            "type": "capsule", "size_m": [0.006, 0.075], "xyz_m": [-0.075, 0.0, 0.0],
            "rpy_deg": [0.0, -90.0, 0.0], "mass_kg": 0.08, "rgba": [0.74, 0.46, 0.20, 1],
        },
    }, scene=scene)


def joint_path(engine, strike, seed_deg, profiles, direction=STROKE_DIRECTION, rotation=FLANGE_DOWN,
               *, tcp_path=None):
    """Solve continuous IK. A custom path returns positions and tangents for the input distances."""
    low = min(x[0] for x, _, _, _ in profiles)
    high = max(x[-1] for x, _, _, _ in profiles)
    grid = np.linspace(low, high, int(np.ceil((high - low) / 0.001)) + 1)
    positions = strike + grid[:, None] * direction if tcp_path is None else tcp_path(grid)[0]
    scratch = mujoco.MjData(engine.model)
    q = np.deg2rad(seed_deg)
    knots = []
    for position in positions:
        q = engine._ik(scratch, q, position, rotation)
        knots.append(q)
    return CubicSpline(grid, knots, axis=0)


def plan_joints(case, profile, path, strike, engine, velocity_limits,
                direction=STROKE_DIRECTION, rotation=FLANGE_DOWN, *, tcp_path=None):
    x, v, a, hit = profile
    q, qs, qss = path(x), path(x, 1), path(x, 2)
    samples = np.column_stack((q, qs * v[:, None], qss * v[:, None]**2 + qs * a[:, None]))
    if np.any(q < engine.limits[:, 0]) or np.any(q > engine.limits[:, 1]):
        raise ValueError(f"{case['name']}: joint position limit exceeded")
    speed_ratios = np.max(np.abs(samples[:, 6:12]), axis=0) / velocity_limits
    limiting_joint = int(np.argmax(speed_ratios))
    if speed_ratios[limiting_joint] > 1:
        raise ValueError(f"{case['name']}: J{limiting_joint + 1} reference speed at "
                         f"{speed_ratios[limiting_joint]:.1%} of the URDF limit. "
                         "Reduce strike speed or choose a different strike pose.")
    reference, tangent = (strike + x[:, None] * direction, direction) if tcp_path is None else tcp_path(x)
    indices, positions, _, rotations = fk_trace(engine.model, samples, stride=8)
    if (np.max(np.linalg.norm(positions - reference[indices], axis=1)) > 5e-5
            or np.max(np.abs(rotations - rotation)) > 1e-4):
        raise ValueError(f"{case['name']}: offline IK does not follow the cue path")
    time_s, samples = pad_rest(samples, FREQUENCY, REST_S)
    pad = round(REST_S * FREQUENCY)
    return {
        "time_s": time_s, "joint_data": samples, "impact_sample": pad + hit,
        "tcp_reference_m": np.pad(reference, ((pad, pad), (0, 0)), mode="edge"),
        "tcp_reference_velocity_m_s": np.pad(v[:, None] * tangent, ((pad, pad), (0, 0))),
        "frequency_hz": FREQUENCY,
        "brake_time_s": (len(x) - 1 - hit) * DT,
        "stop_distance_m": x[-1],
        "reference_joint_speed_limit_ratio": speed_ratios[limiting_joint],
        "limiting_joint": limiting_joint + 1,
    }


def simulate(engine, plan, strike, velocity_limits, keep_states, direction=STROKE_DIRECTION, *, settle_s=0):
    model, data = engine.model, engine.data
    tcp = model.site("tcp").id
    ball = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "ball")
    dofs = [model.joint(f"joint{i}").dofadr[0] for i in range(6)]
    torque_limits = model.actuator_forcerange[:, 1]
    ball_geom, hit_pair = None, None
    if ball >= 0:
        ball_dof = model.joint("ball_free").dofadr[0]
        ball_geom = model.geom("billiard_ball").id
        hit_pair = {model.geom("tool_shape").id, ball_geom}
    table_geoms = {i for i in range(model.ngeom) if model.geom(i).name.startswith("billiards_table")}
    jacobian = np.empty((3, model.nv))
    wrench = np.zeros(6)
    samples = plan["joint_data"]
    count = len(samples) + round(settle_s * FREQUENCY)
    rows = np.empty((count, len(TRACE_FIELDS)))
    tip_xyz = np.empty((count, 3))
    tip_velocity = np.empty_like(tip_xyz)
    joint_velocity = np.empty((count, 6))
    states = np.empty((count, model.nq)) if keep_states else None
    unwanted_pairs = set()
    engine.reset(samples[0, :6])
    start = engine.move_samples(samples, FREQUENCY)
    for i in range(count):
        t = i * DT
        ref_i = min(i, len(samples) - 1)
        # Read the state at the start of the interval, when MuJoCo evaluates contact.
        if states is not None:
            states[i] = data.qpos
        mujoco.mj_comPos(model, data)
        mujoco.mj_jacSite(model, data, jacobian, None, tcp)
        tip = data.site_xpos[tcp]
        tip_xyz[i] = tip
        joint_velocity[i] = data.qvel[dofs]
        tip_velocity[i] = jacobian @ data.qvel
        tip_x, tip_vx = tip @ direction, tip_velocity[i] @ direction
        delta = tip - strike
        error = np.linalg.norm(delta - (delta @ direction) * direction)
        ball_x, ball_vx = np.nan, np.nan
        if ball >= 0:
            ball_x = data.xpos[ball] @ direction
            ball_vx = data.qvel[ball_dof:ball_dof + 3] @ direction
        speed_ratio = np.max(np.abs(data.qvel[dofs]) / velocity_limits)

        engine._step()
        if abs(data.time - start - t - DT) > 1e-8:
            raise RuntimeError("MuJoCo reset or lost simulation time during the stroke")
        normal_force = 0.0
        for index, contact in enumerate(data.contact):
            if contact.efc_address < 0:
                continue
            pair = {contact.geom1, contact.geom2}
            if pair == hit_pair:
                mujoco.mj_contactForce(model, data, index, wrench)
                normal_force += wrench[0]
            elif ball_geom not in pair or not pair.intersection(table_geoms):
                unwanted_pairs.add(tuple(sorted(model.geom(g).name for g in pair)))
        rows[i] = (
            t, plan["tcp_reference_m"][ref_i] @ direction, plan["tcp_reference_velocity_m_s"][ref_i] @ direction,
            tip_x, tip_vx, ball_x, ball_vx, normal_force, error,
            speed_ratio, np.max(np.abs(data.actuator_force) / torque_limits),
        )
    trace = dict(zip(TRACE_FIELDS, rows.T))
    trace.update(tip_xyz_base_m=tip_xyz, tip_velocity_base_m_s=tip_velocity, joint_velocity_rad_s=joint_velocity)
    return trace, states, sorted(unwanted_pairs)


def verify_strike(engine, plan, strike, direction, velocity_limits, speed, *, keep_states=False):
    with engine.lock:
        trace, states, contacts = simulate(engine, plan, strike, velocity_limits, keep_states, direction, settle_s=0.05)
        status = engine.status()
    metrics = centerline_metrics(trace["time_s"], trace["tip_x_m"], trace["tip_vx_m_s"], strike @ direction)
    impact = metrics["speed_at_crossing_m_s"]
    indices = np.minimum(np.arange(len(trace["time_s"])), len(plan["time_s"]) - 1)
    error = np.linalg.norm(trace["tip_xyz_base_m"] - plan["tcp_reference_m"][indices], axis=1).max()
    peak = np.linalg.norm(trace["tip_velocity_base_m_s"], axis=1).max()
    print(f"MuJoCo impact speed {impact} m/s | peak 3D speed {peak:.4f} m/s | tracking error {1000 * error:.3f} mm")
    if contacts:
        raise RuntimeError(f"MuJoCo contacts {contacts}")
    if (status != "done" or impact is None or abs(impact - speed) > .05 * speed
            or peak > 1.05 * speed or metrics["time_to_rest_ms"] is None or error > .002
            or trace["joint_speed_limit_ratio"].max() > 1
            or trace["actuator_torque_limit_ratio"].max() >= .99):
        raise RuntimeError("MuJoCo tracking or model limit check failed")
    print("MuJoCo PASS", flush=True)
    return states


def replay(model, states, strike, factor, viewer, gif_path, *, camera=None):
    if camera is None:
        camera = mujoco.MjvCamera()
        camera.lookat[:] = strike + [-0.06, 0.0, 0.15]
        camera.azimuth, camera.elevation, camera.distance = 126, -23, 1.37
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "mini_pool_table") >= 0:
            camera.elevation, camera.distance = -32, 1.55
    data = mujoco.MjData(model)
    fps = 25
    stride = max(1, round(FREQUENCY * factor / fps))
    frames = list(range(0, len(states) - 1, stride)) + [len(states) - 1]
    if viewer:
        replay_states(model, states[frames], np.asarray(frames) * DT, camera, factor=factor)
    if gif_path is not None:
        from PIL import Image

        images = []
        with mujoco.Renderer(model, width=640, height=480) as renderer:
            for i in frames:
                data.qpos[:] = states[i]
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera=camera)
                images.append(Image.fromarray(renderer.render()))
        images[0].save(gif_path, save_all=True, append_images=images[1:],
                       duration=round(1000 / fps), loop=0)
