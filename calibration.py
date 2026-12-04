"""Teach the four GUI marker points and save a timestamped Pool calibration."""

from robot.settings import CALIBRATION
from src.table_calib_points import main as record_points
from src.utils.calibration import fit_calibration, print_fit


if __name__ == "__main__":
    print("GUI T frame: marker 2 is the origin, +X points to marker 3, +Y to marker 0.", flush=True)
    path = record_points(directory=CALIBRATION, labels=("Marker 2", "Marker 0", "Marker 1", "Marker 3"))
    if path is None:
        raise SystemExit("Calibration capture was not completed.")
    print_fit(fit_calibration(path, center_cad_on_points=True, rail_top_origin=True))
