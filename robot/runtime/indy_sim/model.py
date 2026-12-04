"""Build the MuJoCo scene from the pinned Neuromeka Indy7 URDF and local meshes."""

from copy import deepcopy
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from src.utils.config import ASSETS

ROBOT = ASSETS / "indy7"
SCENE = ASSETS / "scene.xml"
MINI_POOL_SCENE = ASSETS / "mini_pool_table.xml"
URDF = ROBOT / "indy7.urdf"

# Simulation servo parameters. URDF supplies the torque limits and viscous damping.
KP = (3500, 5000, 3200, 750, 560, 240)
KV = (130, 260, 140, 24, 22, 6)
ARMATURE = (0.1, 0.15, 0.1, 0.035, 0.035, 0.025)


def _numbers(values):
    return " ".join(format(value, ".16g") for value in values)


def _vector(values, size, label):
    array = np.asarray(values, dtype=float)
    if array.shape != (size,) or not np.isfinite(array).all():
        raise ValueError(f"{label} must contain {size} finite numbers")
    return array


def _quat(rpy, *, degrees=False):
    # URDF RPY about fixed axes: Rz(yaw) @ Ry(pitch) @ Rx(roll).
    xyzw = Rotation.from_euler("xyz", rpy, degrees=degrees).as_quat()
    return _numbers(xyzw[[3, 0, 1, 2]])


def _origin(element):
    return {
        "pos": _numbers(np.fromstring(element.get("xyz"), sep=" ")),
        "quat": _quat(np.fromstring(element.get("rpy"), sep=" ")),
    }


def _add_link(body, link, assets, files, materials):
    inertia = link.find("inertial/inertia")
    origin = link.find("inertial/origin")
    # All inertial origins in the pinned description are aligned with their link.
    if np.any(np.fromstring(origin.get("rpy"), sep=" ")):
        raise ValueError(f"Unconverted inertial rotation on {link.get('name')}")
    ET.SubElement(
        body, "inertial", pos=origin.get("xyz"),
        mass=link.find("inertial/mass").get("value"),
        fullinertia=" ".join(inertia.get(k) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")),
    )
    for kind in ("visual", "collision"):
        shape = link.find(kind)
        mesh = shape.find("geometry/mesh")
        filename = Path(mesh.get("filename")).name
        mesh_name = f"{kind}_{link.get('name')}"
        key = mesh_name + ".stl"
        files[key] = (ROBOT / kind / filename).read_bytes()
        ET.SubElement(assets, "mesh", name=mesh_name, file=key, scale=mesh.get("scale", "1 1 1"))
        if kind == "visual":
            style = dict(group="1", contype="0", conaffinity="0",
                         rgba=materials[shape.find("material").get("name")])
        else:
            # Default viewer hides group 3. Collide with external objects but skip self-contact.
            style = dict(group="3", contype="2", conaffinity="1", rgba="0.2 0.6 0.3 0.4")
        ET.SubElement(body, "geom", type="mesh", name=mesh_name, mesh=mesh_name,
                      **_origin(shape.find("origin")), **style)


def _attach_tool(flange, config, assets):
    shape = config["type"]
    if shape not in ("box", "capsule", "cylinder", "mesh"):
        raise ValueError("tool.type must be box, cylinder, capsule, or mesh")
    mass = float(config.get("mass_kg", 0.0))
    if not np.isfinite(mass) or mass < 0:
        raise ValueError("tool mass must be finite and nonnegative")
    color = _vector(config.get("rgba", [0.7, 0.45, 0.18, 1]), 4, "tool.rgba")
    if ((color < 0) | (color > 1)).any():
        raise ValueError("tool.rgba components must be in [0, 1]")
    tool = ET.SubElement(flange, "body", name="tool",
        pos=_numbers(_vector(config.get("xyz_m", [0, 0, 0]), 3, "tool.xyz_m")),
        quat=_quat(_vector(config.get("rpy_deg", [0, 0, 0]), 3, "tool.rpy_deg"), degrees=True))
    if shape == "mesh":
        ET.SubElement(assets, "mesh", name="tool_visual_mesh", file=config["visual_file"], inertia="shell")
        ET.SubElement(tool, "geom", name="tool_visual", type="mesh", mesh="tool_visual_mesh",
                      group="1", mass="0", rgba=_numbers(color), contype="0", conaffinity="0")
        parts = config["collision_meshes"]
        weights = _vector([weight for _, weight in parts], len(parts), "tool collision mesh weights")
        if not len(weights) or np.any(weights <= 0):
            raise ValueError("tool needs collision meshes with positive weights")
        weight_sum = weights.sum()
        for index, (filename, weight) in enumerate(parts):
            name = "tool_shape" if index == 0 else f"tool_shape_{index}"
            ET.SubElement(assets, "mesh", name=name, file=filename, inertia="convex")
            ET.SubElement(tool, "geom", name=name, type="mesh", mesh=name, group="3",
                          mass=str(mass * weight / weight_sum), rgba="0 0 0 0",
                          contype="2", conaffinity="1")
        return

    size = _vector(config["size_m"], 3 if shape == "box" else 2, "tool.size_m")
    if (size <= 0).any():
        raise ValueError("tool dimensions must be positive")
    ET.SubElement(tool, "geom", name="tool_shape", type=shape, size=_numbers(size),
                  mass=str(mass), rgba=_numbers(color), contype="2", conaffinity="1")


def add_mini_pool_table(scene, position, rotation=None):
    """Place the CAD with its origin at the centre of the cloth."""
    table = ET.parse(MINI_POOL_SCENE).getroot()
    scene.find("asset").extend(table.find("asset"))
    body = table.find("worldbody/body")
    body.set("pos", _numbers(_vector(position, 3, "table position")))
    if rotation is not None:
        xyzw = Rotation.from_matrix(rotation).as_quat()
        body.set("quat", _numbers(xyzw[[3, 0, 1, 2]]))
    scene.find("worldbody").append(body)


def load_model(config=None, *, scene=None):
    """Add the robot to an MJCF scene. TCP and tool offsets use flange coordinates."""
    config = {} if config is None else config
    unknown = set(config) - {"tcp_xyz_m", "tcp_rpy_deg", "tool"}
    if unknown:
        raise ValueError(f"Unknown model options: {sorted(unknown)}")
    scene = ET.parse(SCENE).getroot() if scene is None else deepcopy(scene)
    urdf = ET.parse(URDF).getroot()
    links = {item.get("name"): item for item in urdf.findall("link")}
    materials = {item.get("name"): item.find("color").get("rgba") for item in urdf.findall("material")}
    bodies = {"world": scene.find("worldbody")}
    assets = scene.find("asset")
    files = {}
    for joint in urdf.findall("joint"):
        child = joint.find("child").get("link")
        parent = bodies[joint.find("parent").get("link")]
        body = ET.SubElement(parent, "body", name="flange" if child == "tcp" else child,
                             **_origin(joint.find("origin")))
        bodies[child] = body
        if links[child].find("inertial") is not None:
            _add_link(body, links[child], assets, files, materials)
        if joint.get("type") == "revolute":
            name = joint.get("name")
            index = int(name.removeprefix("joint"))
            limit = joint.find("limit")
            limits = f"{limit.get('lower')} {limit.get('upper')}"
            ET.SubElement(body, "joint", name=name, type="hinge", axis=joint.find("axis").get("xyz"),
                          range=limits, armature=str(ARMATURE[index]),
                          damping=joint.find("dynamics").get("damping"))
            effort = float(limit.get("effort"))
            ET.SubElement(scene.find("actuator"), "position", name=f"servo{index}", joint=name,
                          kp=str(KP[index]), kv=str(KV[index]),
                          forcerange=f"{-effort} {effort}")
    flange = bodies["tcp"]
    ET.SubElement(flange, "site", name="tcp", type="sphere", size="0.006", rgba="0 0.6 0.8 1",
        pos=_numbers(_vector(config.get("tcp_xyz_m", [0, 0, 0]), 3, "tcp_xyz_m")),
        quat=_quat(_vector(config.get("tcp_rpy_deg", [0, 0, 0]), 3, "tcp_rpy_deg"), degrees=True))
    if config.get("tool") is not None:
        _attach_tool(flange, config["tool"], assets)
    # VFS keys avoid locale-dependent C-library file handling on Windows.
    for asset in assets:
        filename = asset.get("file")
        if filename and filename not in files:
            files[filename] = (ASSETS / filename).read_bytes()
    return mujoco.MjModel.from_xml_string(ET.tostring(scene, encoding="unicode"), assets=files)
