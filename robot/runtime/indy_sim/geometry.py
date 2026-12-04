"""SI pose math. Rotations map TCP-frame column vectors into the base frame."""

import numpy as np
from scipy.spatial.transform import Rotation


def vector(value, size, name):
    try:
        array = np.array(value, dtype=float, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must contain {size} finite numbers") from exc
    if array.shape != (size,) or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain {size} finite numbers")
    return array


def rotation_matrix(value):
    matrix = np.array(value, dtype=float, copy=True)
    if (matrix.shape != (3, 3) or not np.all(np.isfinite(matrix))
            or not np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-7)
            or not np.isclose(np.linalg.det(matrix), 1.0, atol=1e-7)):
        raise ValueError("expected a proper 3x3 rotation matrix")
    return matrix


def rotation_error(target, current):
    """Shortest rotation vector in base axes, consistent with mj_jacSite."""
    return Rotation.from_matrix(target @ current.T).as_rotvec()


def interpolate_rotation(start, relative_rotvec, fraction):
    return Rotation.from_rotvec(fraction * relative_rotvec).as_matrix() @ start
