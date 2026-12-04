"""Watch the unchanged GUI outbox, validate a shot, and run only a confirmed route."""

import argparse
from collections import deque
import json
from pathlib import Path
from time import monotonic, sleep

from . import settings as cfg
from .motion import Planner, Shot

import numpy as np
from src.utils.robot import read_start
from src.utils.simulation import make_line_model

COMMAND = cfg.OUTBOX / "shot_command.json"
JOURNAL = cfg.OUTBOX / "shot_log.jsonl"
CHECK_ERRORS = (OSError, RuntimeError, ValueError, TypeError, KeyError)


def shot_from_record(payload):
    distances = payload.get("distances_mm")
    clearance = payload.get("clearance")
    if distances is None and isinstance(clearance, dict) and {"approach_mm", "brake_mm"} <= clearance.keys():
        distances = clearance["approach_mm"], clearance["brake_mm"]
    return Shot.parse(payload.get("command", payload), payload.get("table_state"), distances_mm=distances)


def revision():
    try:
        stat = COMMAND.stat()
        return stat.st_mtime_ns, stat.st_size
    except FileNotFoundError:
        return None


def receive(previous):
    while True:
        current = revision()
        if current is not None and current != previous:
            break
        sleep(.15)
    # The GUI writes the command before appending the companion table snapshot.
    deadline = monotonic() + 2.0
    while monotonic() < deadline and revision() == current:
        try:
            payload = COMMAND.read_bytes()
            command = json.loads(payload)
            with JOURNAL.open(encoding="utf-8") as log:
                latest = json.loads(deque(log, maxlen=1)[-1])
            if (isinstance(latest, dict) and latest.get("command") == command and latest.get("table_state") is not None
                    and float(latest["stamp"]) >= current[0] / 1e9 - .01
                    and revision() == current):
                return current, payload, shot_from_record(latest)
        except (FileNotFoundError, IndexError, json.JSONDecodeError):
            pass
        sleep(.05)
    return current, None, None


def inspect_routes(planner, shot, route, *, snapshot=None):
    print("[CHECK]", flush=True)
    checked = {}
    for name in (cfg.ROUTES if route is None else (route,)):
        try:
            checked[name] = planner.check(shot, name, snapshot)
        except CHECK_ERRORS as error:
            print(f"{name} | unavailable | {error}", flush=True)
    return checked


def decide(planner, checked, real):
    print("Available routes", ", ".join(checked))
    print("Use preview <route>, skip or quit." + (" Use send <route> to confirm robot motion." if real else ""))
    while True:
        parts = input("> ").lower().split()
        if parts in (["skip"], ["quit"]):
            return parts[0], None
        if len(parts) == 2 and parts[1] in checked:
            if parts[0] == "preview":
                planner.preview(checked[parts[1]])
                continue
            if parts[0] == "send" and real:
                return "send", checked[parts[1]]
        print("Choose an available route or skip.")


def recover(error):
    print(f"[RECOVERY] {error}", flush=True)
    print("Use Conty to place the robot near the waiting pose. Exit direct teaching when done.")
    input("Press Enter to start recognition again. ")


def watch(planner, route, real):
    if real:
        try:
            planner.move_to_wait()
        except CHECK_ERRORS as error:
            recover(error)
    previous = revision()
    while True:
        if real:
            try:
                planner.validate_wait(read_start())
            except CHECK_ERRORS as error:
                recover(error)
                previous = revision()
                continue
        print("[WAITING] Send a new shot from the GUI.", flush=True)
        try:
            previous, payload, shot = receive(previous)
            if shot is None:
                print("Send the shot again to provide a complete command and table state.")
                continue
            checked = inspect_routes(planner, shot, route, snapshot=read_start() if real else None)
            if not checked:
                continue
            print("[CONFIRM]", flush=True)
            action, selected = decide(planner, checked, real)
            if action == "quit":
                return
            if action == "skip":
                continue
            if revision() != previous or COMMAND.read_bytes() != payload:
                print("A newer command arrived during review. Checking the latest shot.")
                continue
        except CHECK_ERRORS as error:
            # Skip malformed or superseded input. Never execute a partial command.
            previous = revision()
            print(f"Check failed: {error}", flush=True)
            continue

        try:
            planner.execute(selected)
            print("[DONE] Returned to waiting pose.", flush=True)
        except CHECK_ERRORS as error:
            recover(error)
        previous = revision()


def add_planning_arguments(parser):
    parser.add_argument("--points", type=Path, help="teaching NPZ. The latest deployment calibration is the default")
    parser.add_argument("--wait", choices=cfg.WAIT_POSES_M, default=cfg.DEFAULT_WAIT)
    parser.add_argument("--approach-mm", type=float, default=1000 * cfg.APPROACH_M)
    parser.add_argument("--brake-mm", type=float, default=1000 * cfg.BRAKE_M)
    parser.add_argument("--avoidance", type=float, nargs="?", const=25, default=0, metavar="LIFT_MM")
    parser.add_argument("--manual-z-mm", type=float, default=0, help="height correction applied to the strike and model table")


def planning_parameters(parser, args, *, require_points=True):
    if (not np.isfinite([args.approach_mm, args.brake_mm, args.avoidance, args.manual_z_mm]).all()
            or min(args.approach_mm, args.brake_mm) <= 0 or args.avoidance < 0):
        parser.error("Approach and brake must be positive. Avoidance must be non-negative.")
    points = args.points
    if points is None and require_points:
        recent = cfg.recent_teaching_files()
        if not recent:
            parser.error("Run calibration.py or specify a teaching NPZ using --points.")
        points = recent[-1]
    return points, args.wait, args.approach_mm / 1000, args.brake_mm / 1000, args.avoidance / 1000, args.manual_z_mm / 1000


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--real", action="store_true", help="move to the waiting pose on startup and enable confirmed shots")
    mode.add_argument("--check", type=Path, help="check a JSON command or one GUI journal record offline")
    mode.add_argument("--pose-info", action="store_true", help="show the waiting pose and its modeled joint angles")
    add_planning_arguments(parser)
    parser.add_argument("--route", choices=cfg.ROUTES, help="check one approach and return route")
    parser.add_argument("--viewer", action="store_true", help="replay each passing route in offline --check")
    args = parser.parse_args(argv)
    if args.viewer and args.check is None:
        parser.error("Use preview <route> after inspection in the interactive mode")
    parameters = planning_parameters(parser, args)
    try:
        planner = Planner(*parameters)
        model, _ = make_line_model(planner.calibration, None, include_table=True)
        wait_q = np.rad2deg(planner.waiting_joints(model))
        print("Calibration", parameters[0].resolve())
        print(f"Waiting pose {args.wait} | Pool TCP {planner.wait_pool} m | heading 0 deg")
        print("Modeled waiting joints (deg)", wait_q.round(2), flush=True)
        print("Waiting flange goal in Base (m, deg)", np.round(planner.wait.flange_pose(planner.tip_in_tool), 5))
        if args.pose_info:
            return 0
        if args.check:
            payload = json.loads(args.check.read_text(encoding="utf-8-sig"))
            if not isinstance(payload, dict):
                raise ValueError("Expected a GUI command or journal object")
            shot = shot_from_record(payload)
            checked = inspect_routes(planner, shot, args.route)
            if args.viewer:
                for result in checked.values():
                    planner.preview(result)
            return 0 if checked else 1
        watch(planner, args.route, args.real)
        return 0
    except (KeyboardInterrupt, EOFError):
        return 0
    except CHECK_ERRORS as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
