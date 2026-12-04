"""Pool-frame geometry shared by the live GUI and the robot planner."""

import numpy as np


def stroke_xy(cue, phi_deg, approach_m, brake_m, radius_m):
    angle = np.deg2rad(phi_deg)
    direction = np.stack((np.cos(angle), np.sin(angle)), axis=-1)
    hit = np.asarray(cue) - radius_m * direction
    return hit - approach_m * direction, hit, hit + brake_m * direction, direction


def brake_lift_fraction(progress):
    # Position and its first three derivatives join the straight stroke at impact.
    u = progress
    return u**4 * (35 + u * (-84 + u * (70 - 20 * u)))
