"""Compute the outer reach of the Indy7 at the calibrated strike height."""

import mujoco
import numpy as np

from . import settings as cfg


def arm_workspace_outline(model, transform, impact_z):
    """Bound cue-ball centers for every strike direction with the tool facing down."""
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    base, shoulder, _, _, wrist, last_joint = data.xanchor
    tcp = data.site("tcp").xpos
    # At full elbow extension the arm length and lateral offset bound the
    # wrist reach. The TCP's axial offset points down for all shot headings.
    arm_radius_sq = (wrist[2] - shoulder[2])**2 + (last_joint[1] - base[1])**2
    center_base = np.r_[base[:2], shoulder[2] - (tcp[2] - wrist[2])]
    rotation = transform[:3, :3]
    center_pool = rotation.T @ (center_base - transform[:3, 3])
    tip_offset = np.linalg.norm(tcp[:2] - last_joint[:2])

    # Enclose all yaw orientations, including the height change due to table
    # tilt. The ball contact offset lies entirely in the Pool XY plane.
    height_offset = np.linalg.norm(rotation[:2, 2]) * tip_offset
    height = max(0.0, abs(impact_z - center_pool[2]) - height_offset)
    if height**2 >= arm_radius_sq:
        return []
    radius = np.sqrt(arm_radius_sq - height**2) + tip_offset + cfg.BALL_RADIUS_M
    angles = np.linspace(0, 2 * np.pi, 181)
    unit_circle = np.column_stack((np.cos(angles), np.sin(angles)))
    return (center_pool[:2] + radius * unit_circle).tolist()
