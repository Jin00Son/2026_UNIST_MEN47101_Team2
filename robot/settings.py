"""Shared deployment paths and values in Pool coordinates."""

import json
from pathlib import Path
import sys

DEPLOYMENT = Path(__file__).resolve().parents[1]
RUNTIME = Path(__file__).resolve().parent / "runtime"
sys.path.insert(0, str(RUNTIME))
# Keep an existing lab SDK discoverable when running from the full project layout.
for root in DEPLOYMENT.parents:
    if (root / "src" / "indy_utils" / "indydcp_client.py").is_file():
        sys.path.append(str(root))
        break

CALIBRATION = DEPLOYMENT / "calibration"
OUTBOX = DEPLOYMENT / "gui" / "outbox"
_local_path = CALIBRATION / "settings.local.json"
_local = json.loads(_local_path.read_text(encoding="utf-8-sig")) if _local_path.is_file() else {}
TABLE_CORRECTION_CENTER_M = (0.2535, 0.224, 0.0)
TABLE_POSITION_CORRECTION_M = tuple(_local.get("TABLE_POSITION_CORRECTION_M", (0.0, 0.0, 0.0)))
TABLE_YAW_CORRECTION_DEG = _local.get("TABLE_YAW_CORRECTION_DEG", 0.0)
TABLE_CORRECTIONS_BY_FILE = _local.get("TABLE_CORRECTIONS_BY_FILE", {})
BALL_RADIUS_M = 0.0125
# TCP Jacobian with a 0.30 m rotational scale, matching the IK solver.
WORKSPACE_ROTATION_SCALE_M = 0.30
MIN_WORKSPACE_SIGMA = 0.040
SPEED_M_S_BY_LEVEL = (0.30, 0.50, 0.60, 0.70, 0.80)
TCP_JERK_WARNING_M_S3 = 100.0
APPROACH_M = 0.090
BRAKE_M = 0.100
RECORD_LEAD_IN_S = 0.5
STROKE_Z_M = _local.get("STROKE_Z_M", 0.0)
HOVER_ABOVE_START_M = 0.060
TRANSIT_Z_M = 0.160
POST_STRIKE_LIFT_M = 0.025
TASK_LEVEL = 2
LIFT_TASK_LEVEL = 5
WAIT_POSES_M = {
    "near": (0.2535, 0.500, 0.120),
    "high": (0.2535, 0.500, 0.220),
    "side": (0.1600, 0.500, 0.120),
}
DEFAULT_WAIT = "near"
# Offline placement checks start on the same elbow and wrist branch as the nominal waiting pose.
WORKSPACE_WAIT_SEED_DEG = (-70, 0, -115, 0, -70, 115)
ROUTES = ("direct", "center", "raised")


def recent_teaching_files(directory=CALIBRATION):
    """Return the most recent saved file from each of the last two measured days."""
    files = sorted(directory.glob("table_calib_points_*.npz"))
    by_date = {file.name.removeprefix("table_calib_points_").split("_")[0]: file for file in files}
    return list(by_date.values())[-2:]
