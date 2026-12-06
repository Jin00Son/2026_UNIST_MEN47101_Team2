"""Launch the original billiards GUI with the robot review dock."""

import argparse
from functools import partial
import json
import math
from pathlib import Path

import numpy as np
from PySide6.QtCore import QProcess, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QShortcut
from PySide6.QtWidgets import QMessageBox

from run import app
from robot import settings as cfg
from robot.aiming import AimingConstraints
from robot.gui_panel import ARM_LIMIT_COLOR, DISTANCE_COLORS, RobotDock
from src.utils.stroke_geometry import stroke_xy

class ShotTableView(app.TableView):
    approach_mm = 1000 * cfg.APPROACH_M
    brake_mm = 1000 * cfg.BRAKE_M
    aiming = None
    _aim_context = None
    _aim_arcs = ()
    workspace_blocked = False
    arm_outline = None

    def set_arm_outline(self, outline):
        self.arm_outline = outline
        self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        if not self.arm_outline:
            return
        tg = app.tg
        cloth = QRectF(self.to_px(tg.X0, tg.Y0), self.to_px(tg.X1, tg.Y1)).normalized()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setClipRect(cloth)
        self._polyline(painter, self.arm_outline, self._pen(QColor(ARM_LIMIT_COLOR), 1.3, Qt.DashLine))
        painter.end()

    def set_aiming(self, data):
        self.aiming = AimingConstraints(**data)
        self._aim_context = None
        self.setToolTip("조준 원에서 초록은 두 회피 모드 통과, 주황은 한 가지만 통과, 빨강은 충돌 판정입니다.")

    def set_distances(self, approach_mm, brake_mm, *, smooth_lift_mm=None):
        self.approach_mm, self.brake_mm = approach_mm, brake_mm
        if self.aiming is not None and smooth_lift_mm is not None:
            self.aiming.smooth_lift = smooth_lift_mm / 1000
            self._aim_context = None
        self.update_clearance()
        self.shotChanged.emit()
        self.update()

    def back_radius(self):
        return self.approach_mm / 1000 + cfg.BALL_RADIUS_M

    def _reasons(self, headings):
        cue = self.cue
        xy = round(cue.x, 4), round(cue.y, 4)
        others = [(round(x, 4), round(y, 4), label) for x, y, label in self._others()]
        return self.aiming.reasons(xy, np.round(headings, 2), self.approach_mm / 1000, self.brake_mm / 1000, others)

    def update_clearance(self):
        if self.aiming is None:
            return super().update_clearance()
        cue = self.cue
        if cue is None:
            self._aim_context, self._aim_arcs, self.clear = None, (), []
            return
        scene = (cue.x, cue.y, tuple(self._others()), self.approach_mm, self.brake_mm)
        if scene == self._aim_context:
            return
        self._aim_context = scene
        headings = np.arange(-180, 180, app.clr.STEP)
        blocked = np.count_nonzero(self._reasons(headings) != "", axis=1)
        edges = np.r_[0, np.flatnonzero(blocked[1:] != blocked[:-1]) + 1, len(blocked)]
        self._aim_arcs = [(-180 + i * app.clr.STEP, -180 + j * app.clr.STEP, blocked[i])
                          for i, j in zip(edges, edges[1:])]
        self.clear = [(a, b, blocked_modes < 2) for a, b, blocked_modes in self._aim_arcs]

    def aim_reasons(self, phi=None):
        phi = self.phi if phi is None else phi
        if self.aiming is not None and self.cue is not None and phi is not None:
            return self._reasons([phi])[0]
        return None

    def swing_block(self, phi=None):
        reasons = self.aim_reasons(phi)
        if reasons is None:
            return super().swing_block(phi)
        cut, smooth = reasons
        if not cut or not smooth:
            return False, None
        return True, cut if cut == smooth else f"{cut} · {smooth}"

    def shot_blocked(self, phi, level):
        # Auto-aim asks with the same rule that enables the send button. Tip clearance does not depend on level.
        return self.swing_block(phi)

    def keyPressEvent(self, event):
        key = event.key()
        if (key not in (Qt.Key_Left, Qt.Key_Right) or not self.has_shot or self.dragging
                or self.aiming is None):
            return super().keyPressEvent(event)
        step = .1 if event.modifiers() & Qt.ShiftModifier else .5
        sign = 1 if key == Qt.Key_Left else -1
        desired = self.phi + sign * step
        if not self.swing_block(desired)[0]:
            self.set_shot(desired, self.level)
            return
        headings = self.phi + sign * step * np.arange(1, round(360 / step) + 1)
        valid = (self._reasons(headings) == "").any(axis=1)
        if np.any(valid):
            self.set_shot(headings[np.argmax(valid)], self.level)
        else:
            self.notice.emit("팁이 공이나 쿠션에 닿지 않는 방향을 찾지 못했습니다.", True)

    def clearance_info(self):
        info = super().clearance_info()
        if info is not None:
            info.update(approach_mm=self.approach_mm, brake_mm=self.brake_mm)
        return info

    def _draw_clearance(self, painter, cue, scale):
        if cue is None:
            return
        painter.save()
        painter.setBrush(Qt.NoBrush)
        center = self.to_px(cue.x, cue.y)
        if self.workspace_blocked:
            painter.setPen(self._pen(app.BLOCK_COLOR, 3))
            radius = cfg.BALL_RADIUS_M * scale + 7
            painter.drawEllipse(center, radius, radius)
        if self._aim_arcs:
            r = self.back_radius() * scale + 4
            rect = QRectF(center.x() - r, center.y() - r, 2 * r, 2 * r)
            sx, sy = self.screen_dir(-1, 0)
            zero = math.degrees(math.atan2(-sy, sx))
            colors = app.FREE_COLOR, QColor("#CC7E12"), app.BLOCK_COLOR
            for a, b, blocked_modes in self._aim_arcs:
                painter.setPen(self._pen(colors[blocked_modes], 2))
                painter.drawArc(rect, round(16 * (a + zero)), round(16 * (b - a)))
        impact = center
        if self.phi is not None:
            start_xy, hit_xy, stop_xy, direction = stroke_xy(
                (cue.x, cue.y), self.phi, self.approach_mm / 1000, self.brake_mm / 1000, cfg.BALL_RADIUS_M,
            )
            start, impact, stop = (self.to_px(*xy) for xy in (start_xy, hit_xy, stop_xy))
        for length, color, style, width in zip((self.approach_mm, self.brake_mm), DISTANCE_COLORS,
                                               (Qt.SolidLine, Qt.DashLine), (3, 2)):
            r = length * scale / 1000
            painter.setPen(self._pen(QColor(color), width, style))
            painter.drawEllipse(impact, r, r)
        if self.phi is not None:
            blocked = self.workspace_blocked or self.swing_block()[0]
            path_color = app.BLOCK_COLOR if blocked else QColor("#334155")
            painter.setPen(self._pen(path_color, 2, Qt.DotLine))
            painter.drawLine(start, stop)
            if self.aiming is not None:
                dx, dy = direction
                across = np.array([dy, -dx])
                edge_a, edge_b = (self.to_px(*(start_xy + width * across)) for width in self.aiming.head[:, 1])
                painter.setPen(self._pen(path_color, 3))
                painter.drawLine(edge_a, edge_b)
            painter.setPen(self._pen(QColor("#FFFFFF"), 1))
            start_color, stop_color = ((app.BLOCK_COLOR,) * 2 if blocked else
                                       tuple(QColor(color) for color in DISTANCE_COLORS))
            for point, color, radius in ((start, start_color, 5), (impact, QColor("#242424"), 3), (stop, stop_color, 5)):
                painter.setBrush(color)
                painter.drawEllipse(point, radius, radius)
        painter.restore()


class RecordingVisionLink(app.VisionLink):
    recording = Signal(dict)
    _partial_line = ""

    def start(self, dev, windows=True):
        if not self.running():
            self._partial_line = ""
        super().start(dev, windows)

    def record(self, folder, *, stop=False):
        if self.proc is None or self.proc.state() != QProcess.ProcessState.Running:
            return False
        request = {"action": "record_stop" if stop else "record", "folder": str(folder)}
        return self.proc.write((json.dumps(request) + "\n").encode("utf-8")) >= 0

    def _on_out(self):
        received = self._partial_line + self._dec.decode(bytes(self.proc.readAllStandardOutput()))
        lines, newline, self._partial_line = received.rpartition("\n")
        if not newline:
            return
        ordinary = []
        for line in (lines + newline).splitlines(keepends=True):
            if line.startswith("@record "):
                self.recording.emit(json.loads(line.removeprefix("@record ")))
            else:
                ordinary.append(line)
        text = "".join(ordinary)
        for match in self.MESSAGE_RE.finditer(text):
            self.message.emit("비전: " + match.group(1).strip())
        got = self.stream.feed(text)
        if got:
            self.frame.emit(*got)


class RobotWindow(app.MainWindow):
    def __init__(self, *args, robot_python, robot_args=(), real=False, **kwargs):
        super().__init__(*args, **kwargs)
        flags = ["--real", *robot_args] if real else robot_args
        self.robot_dock = RobotDock(self, robot_python, flags, real)
        self.robot_dock.workspaceChanged.connect(self.on_shot_changed)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.robot_dock)
        self.resize(1530, 820)
        self.resizeDocks([self.robot_dock], [330], Qt.Orientation.Horizontal)
        self.on_shot_changed()

    @staticmethod
    def _workspace_message(result):
        if result is None:
            return "공 위치 접근 점검 중"
        return {
            "ok": "",
            "singularity": "공 위치 접근 불가 · 특이점 여유 부족",
            "unreachable": "공 위치 접근 불가 · 타격점 IK 해 없음",
            "error": "공 위치 접근 점검 실패",
        }[result["status"]]

    def auto_allowed(self, automatic):
        # Aiming while a submitted shot is being prepared or struck would show one shot and execute another.
        dock = getattr(self, "robot_dock", None)
        if dock is None:
            return True, None
        if dock.phase == "waiting" or (dock.phase == "review" and not automatic):
            return True, None
        return False, dock.status.text() or "로봇이 대기 상태가 아닙니다."

    def on_send(self):
        focus = self.focusWidget()
        if focus is not None and isinstance(self.sender(), QShortcut):
            for field in (self.robot_dock.approach_mm, self.robot_dock.brake_mm,
                          self.robot_dock.smooth_lift, self.robot_dock.strength):
                if focus is field or field.isAncestorOf(focus):
                    field.interpretText()
                    return
        command = self.command()
        if command is None:
            super().on_send()
            return
        if not self.robot_dock.accepts_shot:
            self.say(self.robot_dock.status.text(), True)
            return
        message = self._workspace_message(self.robot_dock.workspace_result(command.to_dict()))
        if message:
            self.say(message, True)
            return
        table_state = self.view.state.to_dict()
        super().on_send()
        if not self.view.has_shot:
            self.robot_dock.submit(command.to_dict(), table_state)

    def on_shot_changed(self):
        super().on_shot_changed()
        reasons = self.view.aim_reasons()
        self.val["swing"].setToolTip("")
        if reasons is not None:
            cut, smooth = reasons
            if not cut and not smooth:
                self.val["swing"].setText("가능 · 두 회피 모드")
            elif not smooth:
                self.val["swing"].setText("가능 · 감속 중 상승")
            elif not cut:
                self.val["swing"].setText("가능 · 정지 후 상승")
            self.val["swing"].setToolTip("\n".join(filter(None, (cut, smooth))))
        if not hasattr(self, "robot_dock"):
            return
        command = self.command()
        result = self.robot_dock.workspace_result(command.to_dict() if command is not None else None)
        blocked = result is not None and result["status"] in ("singularity", "unreachable")
        if blocked != self.view.workspace_blocked:
            self.view.workspace_blocked = blocked
            self.view.update()
        if blocked and self.auto_set is not None:
            # The arm cannot reach this auto-aimed shot. Try the next candidate once this update has finished.
            aimed, message = self.auto_set, self._workspace_message(result)
            QTimer.singleShot(0, lambda: self.auto_skip(message) if self.auto_set == aimed else None)
        if command is not None:
            message = self._workspace_message(result) if self.robot_dock.accepts_shot else self.robot_dock.status.text()
            if message:
                self.btn_send.setEnabled(False)
                self.val["swing"].setText(message)
                self.val["swing"].setStyleSheet(f"color: {app.BLOCK_COLOR.name()}" if blocked else "")
                self.val["swing"].setToolTip(result.get("reason", "") if result is not None else "")
        self.robot_dock._show_selection()

    def closeEvent(self, event):
        if self.robot_dock.real and self.robot_dock.phase in (
                "starting", "moving_to_wait", "approaching", "recording", "executing"):
            event.ignore()
            QMessageBox.information(self, "Indy7 시작 또는 이동 중", "시작 점검과 로봇 이동이 끝나면 창을 닫을 수 있습니다.")
            return
        self.robot_dock.shutdown()
        super().closeEvent(event)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="run_with_robot.py", add_help=False, allow_abbrev=False)
    parser.add_argument("--real", action="store_true", help="move Indy7 to the waiting pose on startup and enable confirmed shots")
    parser.add_argument("--robot-python", type=Path, help="Python executable with robot dependencies")
    parser.add_argument("--points", type=Path, help="select table calibration NPZ")
    parser.add_argument("--wait", help="waiting pose (near, high, side)")
    parser.add_argument("--approach-mm", help="acceleration distance in mm")
    parser.add_argument("--brake-mm", help="braking distance in mm")
    parser.add_argument("--avoidance", nargs="?", const="25", help="smooth avoidance lift in mm (default 25)")
    parser.add_argument("--manual-z-mm", help="table height correction in mm")
    options, gui_args = parser.parse_known_args(argv)
    if "--help" in gui_args or "-h" in gui_args:
        parser.print_help()
        app.main(gui_args)
        return
    if options.robot_python is None:
        parser.error("Specify --robot-python with the Python executable from the robot environment.")
    worker_args = []
    if options.points is not None:
        worker_args.extend(("--points", str(options.points.expanduser().resolve())))
    for name in ("wait", "approach_mm", "brake_mm", "avoidance", "manual_z_mm"):
        value = getattr(options, name)
        if value is not None:
            worker_args.extend(("--" + name.replace("_", "-"), value))
    app.TableView = ShotTableView
    app.VisionLink = RecordingVisionLink
    app.MainWindow = partial(RobotWindow, robot_python=options.robot_python.expanduser().resolve(),
                             robot_args=worker_args, real=options.real)
    app.main(gui_args)


if __name__ == "__main__":
    main()
