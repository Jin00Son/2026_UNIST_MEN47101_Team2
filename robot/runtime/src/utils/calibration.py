"""Fit Pool coordinates and convert flange measurements to the active tip."""
import numpy as np
from scipy.spatial.transform import Rotation

from src.utils.config import CALIBRATION_DIR

CAD_CLOTH_CENTER_TABLE_M = [0.355, 0.2075, 0.0]
LEGACY_TIP_OFFSET_M = [0.0, 0.0, 0.113]
CAD_RAIL_TOP_M = 0.020
TRANSFORM_FILE = CALIBRATION_DIR / "table_calib_points.npz"


def latest_points_file(directory=None):
    directory = CALIBRATION_DIR if directory is None else directory
    return max(directory.glob("table_calib_points_*.npz"),
               default=directory / "table_calib_points.npz")


def point_in_frame(transform, point):
    return transform[:3, :3] @ point + transform[:3, 3]


def finite_vector(value, size, label):
    vector = np.asarray(value, dtype=float)
    if vector.shape != (size,) or not np.isfinite(vector).all():
        raise ValueError(f"{label} requires {size} finite numbers")
    return vector


def fit_calibration(path=None, cad_center=None, *, center_cad_on_points=False, rail_top_origin=False):
    """Fit a proper rotation and translation, then express the centred CAD frame."""
    with np.load(latest_points_file() if path is None else path, allow_pickle=False) as data:
        table_points = np.asarray(data["table_points_m"], dtype=float)
        tip_points = np.asarray(data["tip_points_base_m"], dtype=float)
        tip_offset = data.get("tip_offset_tcp_m", LEGACY_TIP_OFFSET_M)
        saved_cad_center = data.get("cad_cloth_center_table_m", CAD_CLOTH_CENTER_TABLE_M)
        snapshots = {key: np.asarray(data[key], dtype=float)
                     for key in ("joint_positions_deg", "tcp_poses_base_m_deg")
                     if key in data}

    for points, label in ((table_points, "table points"), (tip_points, "measured tip points")):
        if (points.ndim != 2 or points.shape[1] != 3 or len(points) < 3
                or not np.isfinite(points).all()):
            raise ValueError(f"{label} must contain at least three finite XYZ rows in metres")
        if np.linalg.matrix_rank(points - points.mean(axis=0)) < 2:
            raise ValueError(f"{label} must contain non-collinear points")
    if table_points.shape != tip_points.shape:
        raise ValueError("each table point needs a corresponding tip point in capture order")
    if cad_center is None:
        cad_center = finite_vector(saved_cad_center, 3, "CAD centre").copy()
        if center_cad_on_points:
            xy = table_points[:, :2]
            cad_center[:2] = (xy.min(axis=0) + xy.max(axis=0)) / 2
        if rail_top_origin:
            cad_center[2] = -CAD_RAIL_TOP_M
    cad_center = np.asarray(cad_center, dtype=float)
    tip_offset = np.asarray(tip_offset, dtype=float)
    if (cad_center.shape != (3,) or tip_offset.shape != (3,)
            or not np.isfinite([cad_center, tip_offset]).all()):
        raise ValueError("CAD centre and TCP-to-tip offset must be finite XYZ vectors in metres")
    for key, snapshot in snapshots.items():
        if snapshot.shape != (len(table_points), 6) or not np.isfinite(snapshot).all():
            raise ValueError(f"{key} must contain six finite values per teaching point")

    table_center, tip_center = table_points.mean(axis=0), tip_points.mean(axis=0)
    rotation, _ = Rotation.align_vectors(tip_points - tip_center, table_points - table_center)
    T_base_from_table = np.eye(4)
    T_base_from_table[:3, :3] = rotation.as_matrix()
    T_base_from_table[:3, 3] = tip_center - rotation.apply(table_center)
    if T_base_from_table[2, 2] <= 0:
        raise ValueError("the fitted cloth normal points down in Base. Check the teaching point order")

    T_base_from_cad = T_base_from_table.copy()
    T_base_from_cad[:3, 3] += rotation.apply(cad_center)
    fitted = rotation.apply(table_points) + T_base_from_table[:3, 3]
    return dict(T_base_from_table=T_base_from_table,
                T_table_from_base=np.linalg.inv(T_base_from_table),
                T_base_from_cad=T_base_from_cad, cad_cloth_center_table_m=cad_center,
                table_points_m=table_points, tip_points_base_m=tip_points,
                fitted_tip_points_base_m=fitted, tip_offset_tcp_m=tip_offset,
                point_errors_mm=1000 * np.linalg.norm(fitted - tip_points, axis=1),
                **snapshots)


def print_fit(calibration):
    errors = calibration["point_errors_mm"]
    print("CAD centre in Base (m)", calibration["T_base_from_cad"][:3, 3])
    print("Residual per teaching point (mm)", np.round(errors, 2))
    print(f"Fit RMS {np.sqrt(np.mean(errors**2)):.2f} mm, max {max(errors):.2f} mm")


def tool_rotation_for_heading(heading):
    return Rotation.from_euler("xz", [np.pi, np.arctan2(heading[1], heading[0])]).as_matrix()


def flange_tip_offset(offset_m, rotation_deg, recorded_offset=None):
    if offset_m is None:
        return np.asarray(LEGACY_TIP_OFFSET_M if recorded_offset is None else recorded_offset, dtype=float)
    return Rotation.from_euler("z", rotation_deg, degrees=True).apply(offset_m)


def flange_to_tip(pose, offset):
    return np.asarray(pose[:3]) + Rotation.from_euler("xyz", pose[3:], degrees=True).apply(offset)
