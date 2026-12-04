"""Run the robot planner and FSM for the GUI over a line-delimited JSON pipe."""

import argparse
from contextlib import redirect_stdout
from io import StringIO
from itertools import product
import json
from math import isfinite
from pathlib import Path
import sys

from . import settings as cfg
from .arm_workspace import arm_workspace_outline
from .fsm import CHECK_ERRORS, add_planning_arguments, planning_parameters
from .motion import Planner, Shot, UnreachableError, WorkspaceMarginError
from src.utils.robot import read_start

PREPARATION_ROUTES = ("direct", "raised")


class Worker:
    def __init__(self, planner, real, emit):
        self.planner = planner
        self.lifts = {"cut": 0.0, "smooth": planner.avoidance_m or cfg.POST_STRIKE_LIFT_M}
        self.real = real
        self.emit = emit
        self.phase = "starting"
        self.shot_id = 0
        self.checked = {}
        self.prepared = None

    def state(self, phase, message=""):
        self.phase = phase
        self.emit("state", phase=phase, message=message)

    def wait(self, *, move_robot=False):
        self.checked.clear()
        self.prepared = None
        if self.real:
            try:
                if move_robot:
                    recovering = self.phase == "recovery"
                    self.state("moving_to_wait")
                    self.planner.move_to_wait(alternate_yaw=recovering)
                else:
                    self.planner.validate_wait(read_start())
            except Exception as error:
                self.state("recovery", str(error))
                return
        self.state("waiting")

    def check(self, request):
        self.checked.clear()
        self.shot_id = request["shot_id"]
        self.state("checking")
        try:
            if not isinstance(request["table_state"], dict):
                raise ValueError("Missing table state for this shot")
            shot = Shot.parse(request["command"], request["table_state"], distances_mm=request.get("distances_mm"))
            lift = float(request.get("smooth_lift_mm", 1000 * self.lifts["smooth"])) / 1000
            if not isfinite(lift) or lift <= 0:
                raise ValueError("감속 중 상승량은 양수여야 합니다.")
        except CHECK_ERRORS as error:
            self.state("review", str(error))
            return
        try:
            snapshot = read_start() if self.real else None
            if self.real:
                self.planner.validate_wait(snapshot)
        except Exception as error:
            self.state("recovery", str(error))
            return

        lifts = {"cut": 0.0, "smooth": lift}
        for route, mode in product(PREPARATION_ROUTES, lifts):
            selection = route, mode
            report = StringIO()
            failure = ""
            with redirect_stdout(report):
                try:
                    self.checked[selection] = self.planner.check(shot, route, snapshot, avoidance_m=lifts[mode])
                except CHECK_ERRORS as error:
                    failure = str(error) or type(error).__name__
            self.emit("route", shot_id=self.shot_id, route=route, avoidance=mode, ok=selection in self.checked,
                      report=report.getvalue().strip(), failure=failure)
        self.state("review")

    def check_workspace(self, request):
        event = {"workspace_id": request.get("workspace_id"), "status": "error"}
        if self.phase not in ("waiting", "review"):
            event["reason"] = "The shot planner is busy"
        else:
            try:
                shot = Shot.parse(request["command"])
                with redirect_stdout(StringIO()):
                    margin = self.planner.check_impact_workspace(shot)
            except WorkspaceMarginError as error:
                event.update(status="singularity", reason=str(error), sigma=error.sigma)
            except UnreachableError as error:
                event.update(status="unreachable", reason=str(error))
            except CHECK_ERRORS as error:
                event["reason"] = str(error)
            else:
                event.update(status="ok", sigma=margin)
        self.emit("workspace", **event)

    def handle(self, request):
        action = request.get("action")
        shot_id = request.get("shot_id")
        if action == "workspace":
            self.check_workspace(request)
            return
        if action == "move_to_wait" and self.real and self.phase == "recovery":
            self.wait(move_robot=True)
            return
        if (action == "check" and self.phase in ("waiting", "review")
                and type(shot_id) is int and shot_id > self.shot_id):
            self.check(request)
            return
        current_shot = type(shot_id) is int and shot_id == self.shot_id
        if self.phase == "review" and current_shot:
            if action == "skip":
                self.wait()
                return
            route, mode = request.get("route"), request.get("avoidance")
            selected = self.checked.get((route, mode))
            if selected is not None and action == "preview":
                self.state("previewing")
                try:
                    self.planner.preview(selected)
                except Exception as error:
                    self.state("review", f"MuJoCo: {error}")
                else:
                    self.state("review")
                return
            if selected is not None and action == "prepare" and self.real:
                self.checked.clear()
                self.state("approaching", f"{route} / {mode}")
                try:
                    prepared = self.planner.prepare(selected)
                except Exception as error:
                    self.state("recovery", str(error))
                else:
                    self.prepared = (route, mode), prepared
                    self.state("awaiting_approval")
                return
        if self.phase == "awaiting_approval" and current_shot and self.prepared is not None:
            selection, prepared = self.prepared
            if action == "skip":
                self.prepared = None
                self.state("recovery", "타격을 취소했습니다. 대기 자세로 이동을 누르세요.")
                return
            if action == "strike" and self.real and selection == (request.get("route"), request.get("avoidance")):
                folder = request.get("recording_dir")
                if folder is not None:
                    folder = Path(folder)
                    if not folder.is_absolute() or not folder.is_dir():
                        self.state("awaiting_approval", f"Recording folder is unavailable: {folder}")
                        return
                self.prepared = None
                self.state("executing", f"{selection[0]} / {selection[1]}")
                try:
                    if folder is None:
                        self.planner.strike(prepared)
                    else:
                        self.planner.strike(prepared, recording_dir=folder)
                except Exception as error:
                    self.state("recovery", str(error))
                else:
                    self.state("waiting", "Returned to the waiting pose.")
                return
        self.state(self.phase, "Request rejected. Check the active shot, preparation route and avoidance mode.")


def emit(event, **data):
    print("@robot " + json.dumps({"event": event, **data}), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real", action="store_true")
    add_planning_arguments(parser)
    args = parser.parse_args(argv)
    parameters = planning_parameters(parser, args)
    try:
        planner = Planner(*parameters)
        worker = Worker(planner, args.real, emit)
        aiming = planner.aiming_setup(worker.lifts["smooth"])
        arm_outline = arm_workspace_outline(planner.impact_model, planner.transform, planner.impact_z)
    except CHECK_ERRORS as error:
        parser.exit(1, f"{error}\n")
    emit("setup", points=str(parameters[0].resolve()), wait=args.wait, routes=PREPARATION_ROUTES,
         distances_mm=[1000 * value for value in parameters[2:4]], aiming=aiming, arm_outline=arm_outline,
         lift_mm={"cut": 1000 * cfg.POST_STRIKE_LIFT_M, "smooth": 1000 * worker.lifts["smooth"]})
    worker.wait(move_robot=True)
    for line in sys.stdin:
        worker.handle(json.loads(line))


if __name__ == "__main__":
    main()
