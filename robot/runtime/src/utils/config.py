"""Shared paths, calibration and active TCP settings."""
import os
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[4]
ASSETS = ROOT / "assets"
CALIBRATION_DIR = ROOT / "calibration"
CALIB_POINTS_FILE = CALIBRATION_DIR / "table_calib_points.npz"
ROBOT_IP = os.environ.get("INDY_ROBOT_IP", "")
TCP_OFFSET_M = (0.0185, 0.0, 0.100)  # Metres in the rotated Tool axes.
TCP_Z_ROT_DEG = 0
