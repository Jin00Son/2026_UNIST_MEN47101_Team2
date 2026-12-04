"""Replay the checked Indy7 motion with dynamic billiard balls."""

import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .settings import BALL_RADIUS_M
from src.utils.simulation import calibrated_scene, make_line_model


def contact_model(calibration, snapshot, centers):
    scene = calibrated_scene(calibration)
    scene.find("option").set("timestep", "0.001")
    world = scene.find("worldbody")
    table = world.find("body[@name='mini_pool_table']")

    # Reserve one contact bit for balls. Keep the CAD's bed, cushions and pockets.
    for geom in [world.find("geom[@name='floor']"), *table.findall("geom")]:
        if geom.get("contype", "1") != "0":
            geom.set("contype", "0")
            geom.set("conaffinity", "4")
            name = geom.get("name", "")
            if name.startswith("billiards_table_bed"):
                # Rolling resistance fitted to the recorded corner-pocket shot.
                geom.set("friction", "0.18 0.001 0.0015")
            elif name.startswith("billiards_table_cushion_"):
                geom.set("solref", "0.004 0.55")

    contacts = ET.SubElement(scene, "contact")
    for i, center in enumerate(centers):
        name = f"preview_ball_{i}"
        ball = ET.SubElement(world, "body", name=name, pos=" ".join(map(str, center)))
        ET.SubElement(ball, "freejoint")
        ET.SubElement(ball, "geom", name=name, type="sphere", size=str(BALL_RADIUS_M),
                      mass="0.011", rgba="0.98 0.97 0.93 1" if i == 0 else "0.99 0.67 0.21 1",
                      contype="4", conaffinity="4", condim="6", friction="0.15 0.001 0.0001",
                      solref="0.004 0.45", solimp="0.95 0.99 0.001")
        # tool_shape is the tip's head mesh. The rest of the arm replays the checked path.
        ET.SubElement(contacts, "pair", geom1="tool_shape", geom2=name, condim="1",
                      solref="0.004 0.4", solimp="0.95 0.99 0.0002")

    model, _ = make_line_model(calibration, snapshot, include_table=True, scene=scene)
    # The table is level. A small tilt in its taught pose should not roll idle balls.
    model.opt.gravity[:] = -9.81 * calibration["T_base_from_cad"][:3, 2]
    return model


def simulate_replay(model, joint_states, times):
    """Prescribe the verified arm states and integrate ball contacts between display frames."""
    data = mujoco.MjData(model)
    joints = model.actuator_trnid[:, 0]
    qpos = model.jnt_qposadr[joints]
    qvel = model.jnt_dofadr[joints]
    dt = model.opt.timestep
    frame_stride = round(0.02 / dt)
    # Keep rendering during the last second so balls can finish rolling after the arm stops.
    steps = int(np.ceil((times[-1] + 1.0) / (dt * frame_stride))) * frame_stride
    step_times = dt * np.arange(steps + 1)
    positions = np.column_stack([np.interp(step_times, times, joint) for joint in joint_states.T])
    velocities = np.diff(positions, axis=0) / dt
    frames = np.empty((steps // frame_stride + 1, model.nq))
    data.qpos[qpos] = positions[0]
    frames[0] = data.qpos
    for step, (velocity, next_position) in enumerate(zip(velocities, positions[1:]), 1):
        data.qvel[qvel] = velocity
        data.ctrl[:] = positions[step - 1]
        mujoco.mj_step(model, data)
        data.qpos[qpos] = next_position
        if step % frame_stride == 0:
            frames[step // frame_stride] = data.qpos
    return frames, step_times[::frame_stride]


def show_replay(calibration, snapshot, centers, joint_states, times, *, text):
    from indy_sim.display import replay_states

    model = contact_model(calibration, snapshot, centers)
    frames, frame_times = simulate_replay(model, joint_states, times)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = model.body("mini_pool_table").pos + [0, 0, .15]
    camera.distance, camera.azimuth, camera.elevation = 1.65, 125, -34
    replay_states(model, frames, frame_times, camera, text=text)
