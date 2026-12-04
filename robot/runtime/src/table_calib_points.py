"""Record corresponding table points and base-frame tool tip positions."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.calibration import CAD_CLOTH_CENTER_TABLE_M, flange_tip_offset, latest_points_file as _latest_points
from src.utils.config import CALIBRATION_DIR, ROBOT_IP, TCP_OFFSET_M, TCP_Z_ROT_DEG
from src.utils.robot import check_base_flange, indy_dcp_module, read_pose

TABLE_POINTS_M = [
    [0, 0, 0],
    [0, 0.448, 0 ],
    [0.507, 0.448, 0], 
    [0.507, 0, 0] 
]  # At least 3 non-collinear [x, y, z] points in capture order. [m] scale. points are numbered CW from the origin point 1.
TIP_OFFSET_TCP_M = flange_tip_offset(TCP_OFFSET_M, TCP_Z_ROT_DEG)
KST = timezone(timedelta(hours=9))


def latest_points_file():
    return _latest_points(CALIBRATION_DIR)


def save_points(poses, joints, measured_at, *, directory=None):
    tcp_poses = np.asarray(poses, dtype=float)
    tcp_rotation = Rotation.from_euler("xyz", tcp_poses[:, 3:], degrees=True)
    tip_points = tcp_poses[:, :3] + tcp_rotation.apply(TIP_OFFSET_TCP_M)
    stamp = measured_at.strftime("%Y%m%d_%H%M%S_%f")
    directory = CALIBRATION_DIR if directory is None else Path(directory)
    output = directory / f"table_calib_points_{stamp}.npz"
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as folder:
        temporary = Path(folder) / output.name
        np.savez(temporary, table_points_m=TABLE_POINTS_M, tcp_poses_base_m_deg=tcp_poses,
                 tip_points_base_m=tip_points, tip_offset_tcp_m=TIP_OFFSET_TCP_M,
                 joint_positions_deg=joints, cad_cloth_center_table_m=CAD_CLOTH_CENTER_TABLE_M,
                 measured_at_kst=measured_at.isoformat())
        temporary.replace(output)
    return output


def main(*, directory=None, labels=None):
    if not ROBOT_IP or len(TABLE_POINTS_M) < 3 or len(TIP_OFFSET_TCP_M) != 3:
        print("Fill in ROBOT_IP, TABLE_POINTS_M and TIP_OFFSET_TCP_M.")
        return

    indy = indy_dcp_module().IndyDCPClient(ROBOT_IP, "NRMK-Indy7")
    indy.set_timeout_sec(2)
    if not indy.connect():
        return

    poses = []
    joints = []
    try:
        for index, point in enumerate(TABLE_POINTS_M, 1):
            label = f"P{index}" if labels is None else labels[index - 1]
            input(f"{label} {point} m: touch with the tool tip, hold still, and press Enter. ")
            check_base_flange(indy)
            sample = read_pose(indy)
            poses.append(sample.tcp_pose_m_deg)
            joints.append(sample.joints_deg)
        measured_at = datetime.now(KST)
    finally:
        indy.disconnect()

    output = save_points(poses, joints, measured_at, directory=directory)
    print(f"Saved {len(poses)} points to {output}")
    return output


if __name__ == "__main__":
    main()
