"""Evaluate shot coverage offline from a rough table pose or a taught calibration."""

import argparse
from contextlib import redirect_stdout
import csv
from datetime import datetime
import io
import json
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
import numpy as np

from . import settings as cfg
from .aiming import AimingConstraints
from .fsm import CHECK_ERRORS, add_planning_arguments, planning_parameters
from .motion import Planner, Shot, WorkspaceMarginError


def sample_positions(cushions, grid_m):
    """Sample ball centers between the inner cushion faces, including the far side."""
    centers = cushions.mean(axis=1)
    for axis in range(2):
        lo = cushions[centers[:, axis].argmin(), 1, axis] + cfg.BALL_RADIUS_M
        hi = cushions[centers[:, axis].argmax(), 0, axis] - cfg.BALL_RADIUS_M
        half_intervals = max(1, int(np.ceil((hi - lo) / (2 * grid_m))))
        yield np.linspace(lo, hi, 2 * half_intervals + 1)


def check_heading(planner, shot, routes, rail_reason):
    if rail_reason:
        return False, "", None, False, f"Tip clearance: {rail_reason}"
    errors = []
    rejected_sigmas = []
    for route in routes:
        try:
            with redirect_stdout(io.StringIO()):
                checked = planner.check(shot, route)
        except CHECK_ERRORS as error:
            if isinstance(error, WorkspaceMarginError):
                rejected_sigmas.append(error.sigma)
            errors.append(f"{route}: {error}")
        else:
            return True, route, round(checked.min_workspace_sigma, 6), False, ""
    sigma = round(max(rejected_sigmas), 6) if rejected_sigmas else None
    return False, "", sigma, bool(rejected_sigmas), " | ".join(errors)


def plot_coverage(out, cushions, xs, ys, passed, singular, headings):
    fig = Figure(figsize=(9, 5.4), layout="constrained")
    ax = fig.subplots()
    for lo, hi in 1000 * cushions[:, :, :2]:
        ax.add_patch(Rectangle(lo, *(hi - lo), facecolor="#c4cdd3", edgecolor="#7c8a95"))
    x, y = np.meshgrid(1000 * xs, 1000 * ys)
    counts = ax.scatter(x, y, c=passed, cmap="RdYlGn", vmin=0, vmax=len(headings), s=95, zorder=2)
    if np.any(singular):
        ax.scatter(x[singular], y[singular], s=190, facecolors="none", edgecolors="#84263b",
                   linewidths=1.4, label="Blocked by near singularity in at least one heading")
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.17), frameon=False)
    if x.size <= 80:
        for px, py, count in zip(x.flat, y.flat, passed.flat):
            ax.annotate(f"{count}/{len(headings)}", (px, py), xytext=(0, 8), textcoords="offset points",
                        ha="center", fontsize=8, zorder=3)
    ax.set(xlabel="Pool X (mm)", ylabel="Pool Y (mm)", title="Indy7 table shot coverage", aspect="equal")
    fig.colorbar(counts, ax=ax, label="Passing headings per ball position")
    fig.savefig(out / "coverage.png", dpi=160)


def evaluate(planner, args, routes, out):
    aims = AimingConstraints(**planner.aiming_setup(planner.avoidance_m))
    xs, ys = sample_positions(aims.cushions, args.grid_mm / 1000)
    headings = np.arange(0, 360, args.heading_step_deg)
    passed = np.zeros((len(ys), len(xs)), dtype=int)
    singular = np.zeros_like(passed, dtype=bool)
    near_singular_count = 0
    transform = planner.transform
    mode = int(planner.avoidance_m > 0)
    fields = ("pool_x_mm", "pool_y_mm", "base_radius_mm", "heading_deg", "passed", "route",
              "min_workspace_sigma_m_per_rad", "near_singularity", "reason")
    with (out / "coverage.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        for row, y in enumerate(ys):
            print(f"Pool Y {y * 1000:.1f} mm | row {row + 1}/{len(ys)}", flush=True)
            for col, x in enumerate(xs):
                cue = np.array([x, y])
                base = transform[:3, :3] @ [x, y, planner.ball_z] + transform[:3, 3]
                radius_mm = round(np.linalg.norm(base[:2]) * 1000, 2)
                rail_reasons = aims.reasons(cue, headings, planner.approach_m, planner.brake_m, ())[:, mode]
                for heading, rail_reason in zip(headings, rail_reasons):
                    shot = Shot(cue, int((heading + 180) % 360 - 180), args.level, ())
                    ok, route, sigma, near, reason = check_heading(planner, shot, routes, rail_reason)
                    writer.writerow((round(1000 * x, 2), round(1000 * y, 2), radius_mm, heading, ok,
                                     route, sigma, near, reason))
                    passed[row, col] += ok
                    singular[row, col] |= near
                    near_singular_count += near

    summary = {
        "table_pose_source": "rough measured center and yaw, level table" if args.center_base_mm is not None else str(args.points),
        "base_from_pool": transform.tolist(),
        "wait": args.wait,
        "routes_tried": list(routes),
        "level": args.level,
        "hit_speed_m_s": cfg.SPEED_M_S_BY_LEVEL[args.level - 1],
        "approach_mm": args.approach_mm,
        "brake_mm": args.brake_mm,
        "brake_lift_mm": args.avoidance,
        "manual_z_mm": args.manual_z_mm,
        "min_workspace_sigma_m_per_rad": cfg.MIN_WORKSPACE_SIGMA,
        "ball_positions": int(passed.size),
        "grid_shape_xy": [len(xs), len(ys)],
        "headings_deg": headings.tolist(),
        "passed_shots": int(passed.sum()),
        "sampled_shots": int(passed.size * len(headings)),
        "shots_blocked_with_near_singularity": near_singular_count,
        "positions_with_all_headings": int(np.count_nonzero(passed == len(headings))),
        "positions_with_no_heading": int(np.count_nonzero(passed == 0)),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    plot_coverage(out, aims.cushions, xs, ys, passed, singular, headings)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_planning_arguments(parser)
    parser.set_defaults(avoidance=25)
    parser.add_argument("--center-base-mm", nargs=3, type=float, metavar=("X", "Y", "Z"),
                        help="rail-top table center measured in Robot Base, before teaching")
    parser.add_argument("--yaw-deg", type=float, help="angle from Base +X to Pool +X about Base +Z")
    parser.add_argument("--level", type=int, choices=range(1, len(cfg.SPEED_M_S_BY_LEVEL) + 1), default=3)
    parser.add_argument("--grid-mm", type=float, default=150, help="maximum XY grid spacing")
    parser.add_argument("--heading-step-deg", type=int, default=45, help="sample headings from 0 to 359 degrees")
    parser.add_argument("--route", choices=cfg.ROUTES, help="default tries direct, then raised")
    parser.add_argument("--out", type=Path, help="directory for the report")
    args = parser.parse_args(argv)
    rough = args.center_base_mm is not None
    if rough != (args.yaw_deg is not None) or (rough and args.points is not None):
        parser.error("Use --center-base-mm and --yaw-deg together, or use --points.")
    if rough and not np.isfinite([*args.center_base_mm, args.yaw_deg]).all():
        parser.error("Center and yaw must be finite.")
    if not np.isfinite(args.grid_mm) or args.grid_mm <= 0 or not 1 <= args.heading_step_deg <= 360:
        parser.error("Grid spacing must be positive and heading step must be 1 to 360 degrees.")

    parameters = planning_parameters(parser, args, require_points=not rough)
    args.points = None if rough else parameters[0].resolve()
    table_pose = (np.asarray(args.center_base_mm) / 1000, args.yaw_deg) if rough else None
    routes = (args.route,) if args.route else ("direct", "raised")
    out = args.out or cfg.DEPLOYMENT / "workspace_reports" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    if any((out / name).exists() for name in ("coverage.csv", "summary.json", "coverage.png")):
        parser.error(f"Use a new output directory. A coverage report already exists in {out}.")
    try:
        planner = Planner(*parameters, table_pose=table_pose)
        out.mkdir(parents=True, exist_ok=True)
        center = planner.transform[:3, :3] @ [*planner.center_xy, 0.0] + planner.transform[:3, 3]
        print(f"Rail-top center in Base (mm) {np.round(1000 * center, 2)} | Offline coverage", flush=True)
        summary = evaluate(planner, args, routes, out)
    except CHECK_ERRORS as error:
        parser.error(str(error))

    print(f"{summary['passed_shots']}/{summary['sampled_shots']} sampled shots passed"
          f" | {summary['shots_blocked_with_near_singularity']} blocked with near singularity")
    print(f"Coverage report {out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
