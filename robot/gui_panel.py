"""Dock the route review and execution controls beside the original GUI."""

from datetime import datetime
import json
import os
from pathlib import Path
import time

from PySide6.QtCore import QProcess, QProcessEnvironment, QSignalBlocker, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDockWidget, QDoubleSpinBox, QFileDialog, QFormLayout, QHeaderView, QHBoxLayout,
    QLabel, QMessageBox, QPlainTextEdit, QPushButton, QSpinBox, QTabWidget, QTreeWidget, QTreeWidgetItem,
    QVBoxLayout, QWidget,
)

from . import settings as cfg

DISTANCE_COLORS = ("#287BCA", "#F9A347")
ARM_LIMIT_COLOR = "#727982"
PHASE_TEXT = {
    "starting": "로봇 점검 프로세스를 시작하는 중",
    "moving_to_wait": "대기 자세로 이동 및 도착 확인 중",
    "waiting": "대기 중 · 샷을 정하고 ‘보내기’를 누르세요",
    "checking": "준비 자세와 회피 모드 조합 점검 중",
    "review": "준비 자세와 회피 모드를 선택하세요",
    "previewing": "MuJoCo 재생 중",
    "approaching": "타격 시작점으로 이동 및 도착 점검 중",
    "awaiting_approval": "타격 시작점 도착 · 최종 승인을 기다립니다",
    "recording": "카메라 녹화 시작 확인 중",
    "executing": "로봇 실행 중 · 타격 및 복귀",
    "recovery": "Conty 상태를 확인한 뒤 대기 자세로 이동하세요.",
    "stopped": "로봇 점검 프로세스가 종료됐습니다",
}
ROUTE_TEXT = {"direct": "바로 접근", "raised": "상승 후 회전·접근"}
AVOIDANCE_TEXT = {"cut": "정지 후 수직 상승", "smooth": "감속 중 상승"}
MODE_COLUMN = {mode: index for index, mode in enumerate(AVOIDANCE_TEXT, start=1)}


class RobotDock(QDockWidget):
    workspaceChanged = Signal()

    def __init__(self, parent, python, arguments, real):
        super().__init__("로봇 샷 점검", parent)
        self.setFeatures(self.DockWidgetFeature.DockWidgetMovable | self.DockWidgetFeature.DockWidgetFloatable)
        self.real = real
        self.shot_id = 0
        self.rows = {}
        self.results = {}
        self.view, self.vision = parent.view, parent.vision
        self._current_command = parent.command
        self._workspace_key = None
        self._workspace_command = None
        self._workspace_result = None
        self._workspace_pending = None
        self._workspace_id = 0
        self._workspace_timer = QTimer(self, singleShot=True, interval=100)
        self._workspace_timer.timeout.connect(self._check_workspace)
        self.shot_data = None
        self.record_root = cfg.DEPLOYMENT / "logs"
        self.camera_folder = None
        self.record_timer = QTimer(self, singleShot=True, interval=5000)
        self.record_timer.timeout.connect(self._camera_timeout)
        self.vision.recording.connect(self._camera_event)
        self.vision.runningChanged.connect(self._camera_running)

        content = QWidget()
        layout = QVBoxLayout(content)
        mode = "실기 모드 (Indy7)" if real else "시뮬레이션 모드"
        layout.addWidget(QLabel(f"<b>{mode}</b>"))
        self.calibration = QLabel("캘리브레이션 불러오는 중")
        self.calibration.setWordWrap(True)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.shot = QLabel()
        self.shot.setWordWrap(True)
        layout.addWidget(self.calibration)
        arm_legend = QLabel(f'<span style="color:{ARM_LIMIT_COLOR}">┄┄</span> 팔 전개 한계')
        arm_legend.setToolTip("흰 공 중심 기준입니다. 선의 바깥쪽은 타격 방향을 바꿔도 팔이 닿지 않는 범위입니다.")
        layout.addWidget(arm_legend)
        layout.addWidget(self.status)
        layout.addWidget(self.shot)

        inputs = QFormLayout()
        self.approach_mm = QDoubleSpinBox(decimals=2, minimum=.01, maximum=9999.99, suffix=" mm")
        self.brake_mm = QDoubleSpinBox(decimals=2, minimum=.01, maximum=9999.99, suffix=" mm")
        for label, color, field, value in zip(("가속 거리", "감속 거리 (XY)"), DISTANCE_COLORS,
                                              (self.approach_mm, self.brake_mm),
                                              (cfg.APPROACH_M, cfg.BRAKE_M)):
            field.setValue(1000 * value)
            field.setKeyboardTracking(False)
            field.valueChanged.connect(self._distances_changed)
            inputs.addRow(QLabel(f'<span style="color:{color}">●</span> {label}'), field)
        self.smooth_lift = QDoubleSpinBox(decimals=2, minimum=.01, maximum=9999.99, suffix=" mm")
        self.smooth_lift.setValue(1000 * cfg.POST_STRIKE_LIFT_M)
        self.smooth_lift.setKeyboardTracking(False)
        self.smooth_lift.valueChanged.connect(self._distances_changed)
        inputs.addRow("감속 중 상승량", self.smooth_lift)
        self.strength = QSpinBox(minimum=1, maximum=len(cfg.SPEED_M_S_BY_LEVEL), value=3)
        self.strength.setKeyboardTracking(False)
        self.strength.setToolTip("흰 공을 조준한 뒤 숫자로 세기를 조절합니다.")
        self.strength.valueChanged.connect(self._set_strength)
        self.view.shotChanged.connect(self._sync_strength)
        self.speed = QLabel()
        strength_row = QHBoxLayout()
        strength_row.addWidget(self.strength)
        strength_row.addWidget(self.speed)
        inputs.addRow("타격 세기", strength_row)
        layout.addLayout(inputs)
        self.changed = QLabel("조준 또는 설정을 변경했습니다. 샷을 다시 점검하세요.")
        self.changed.setWordWrap(True)
        layout.addWidget(self.changed)

        self.routes = QTreeWidget()
        self.routes.setHeaderLabels(["타격 준비 자세", *AVOIDANCE_TEXT])
        self.routes.setRootIsDecorated(False)
        self.routes.setSelectionMode(QTreeWidget.SelectionMode.NoSelection)
        header = self.routes.header()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.routes.setFixedHeight(86)
        layout.addWidget(self.routes)

        self.preparation = QComboBox()
        self.avoidance = QComboBox()
        selectors = QFormLayout()
        for label, selector in (("1. 타격 준비 자세", self.preparation), ("2. 회피 모드", self.avoidance)):
            selector.setPlaceholderText("선택")
            selector.currentIndexChanged.connect(self._show_selection)
            selectors.addRow(label, selector)
        layout.addLayout(selectors)

        self.details = QPlainTextEdit(readOnly=True)
        self.details.setPlaceholderText("검증된 경로의 점검 결과가 표시됩니다.")
        self.log = QPlainTextEdit(readOnly=True)
        self.log.setMaximumBlockCount(400)
        self.tabs = QTabWidget()
        self.tabs.addTab(self.details, "선택 조합 상세")
        self.tabs.addTab(self.log, "동작 로그")
        layout.addWidget(self.tabs, 1)

        self.preview = QPushButton("MuJoCo 미리보기")
        self.prepare = QPushButton("준비 자세로 이동")
        self.approve = QPushButton("타격 최종 승인")
        if not real:
            for button in (self.prepare, self.approve):
                button.setToolTip("Indy7를 연결하고 --real 옵션으로 실행하세요.")
        self.skip = QPushButton("샷 건너뛰기")
        self.move_to_wait = QPushButton("대기 자세로 이동")
        self.preview.clicked.connect(lambda: self._route_action("preview", "previewing"))
        self.prepare.clicked.connect(self._prepare)
        self.approve.clicked.connect(self._confirm_strike)
        self.skip.clicked.connect(self._skip)
        self.move_to_wait.clicked.connect(self._move_to_wait)
        for buttons in ((self.preview, self.prepare), (self.approve, self.skip), (self.move_to_wait,)):
            row = QHBoxLayout()
            for button in buttons:
                row.addWidget(button)
            layout.addLayout(row)
        self.record_video = QCheckBox("카메라 녹화")
        self.record_video.setChecked(real)
        self.choose_folder = QPushButton("저장 폴더…")
        self.choose_folder.setToolTip(str(self.record_root))
        self.choose_folder.clicked.connect(self._choose_folder)
        if real:
            row = QHBoxLayout()
            row.addWidget(self.record_video)
            row.addWidget(self.choose_folder)
            layout.addLayout(row)
        self.setWidget(content)

        self.process = QProcess(self)
        self.process.setProgram(str(python))
        self.process.setArguments(["-B", "-u", "-m", "robot.gui_worker", *arguments])
        self.process.setWorkingDirectory(str(Path(__file__).resolve().parents[1]))
        environment = QProcessEnvironment.systemEnvironment()
        environment.insert("PYTHONIOENCODING", "utf-8")
        prefix = Path(python).parent
        if os.name == "nt" and (prefix / "conda-meta").is_dir():
            # Match the DLL search path of an activated Windows Conda environment.
            directories = [str(prefix / name) for name in ("", "Library/mingw-w64/bin", "Library/usr/bin", "Library/bin", "Scripts")]
            environment.insert("PATH", os.pathsep.join([*directories, environment.value("PATH")]))
        self.process.setProcessEnvironment(environment)
        self.process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self.process.readyReadStandardOutput.connect(self._read_output)
        self.process.finished.connect(self._finished)
        self.process.errorOccurred.connect(self._process_error)
        self._start()

    @property
    def accepts_shot(self):
        return self.phase in ("waiting", "review")

    def _start(self):
        self._set_phase("starting")
        self.process.start()

    def workspace_result(self, command):
        key = (tuple(command["cue_pos_m"]), command["phi_deg"]) if command is not None else None
        if key != self._workspace_key:
            self._workspace_key = key
            self._workspace_result = None
            self._workspace_timer.stop()
        self._workspace_command = command
        self._schedule_workspace()
        return self._workspace_result

    def _schedule_workspace(self):
        if (self.accepts_shot and self._workspace_command is not None and self._workspace_result is None
                and self._workspace_pending is None and not self._workspace_timer.isActive()):
            self._workspace_timer.start()

    def _check_workspace(self):
        self._workspace_id += 1
        if self.accepts_shot and self._workspace_command is not None and self._request(
                "workspace", workspace_id=self._workspace_id, command=self._workspace_command):
            self._workspace_pending = self._workspace_id, self._workspace_key

    def _receive_workspace(self, event):
        pending = self._workspace_pending
        if pending is None or pending[0] != event["workspace_id"]:
            return
        self._workspace_pending = None
        if pending[1] == self._workspace_key:
            self._workspace_result = event
        self._schedule_workspace()
        self.workspaceChanged.emit()

    def _selected(self):
        return self.preparation.currentData(), self.avoidance.currentData()

    def _distances(self):
        return self.approach_mm.value(), self.brake_mm.value()

    def _distances_changed(self):
        smooth = self.avoidance.findData("smooth")
        if smooth >= 0:
            self.avoidance.setItemText(smooth, f"smooth · {AVOIDANCE_TEXT['smooth']} {self.smooth_lift.value():g} mm")
        self.view.set_distances(*self._distances(), smooth_lift_mm=self.smooth_lift.value())
        self._show_selection()

    def _set_strength(self, level):
        if self.view.has_shot:
            self.view.set_shot(self.view.phi, level)

    def _sync_strength(self):
        self.strength.setEnabled(self.accepts_shot and self.view.has_shot)
        level = self.view.level
        if level is not None:
            with QSignalBlocker(self.strength):
                self.strength.setValue(level)
        self.speed.setText("조준 후 입력" if level is None else f"{cfg.SPEED_M_S_BY_LEVEL[level - 1]:.2f} m/s")

    def _choose_folder(self):
        chosen = QFileDialog.getExistingDirectory(self, "시연 기록 저장 폴더", str(self.record_root))
        if chosen:
            self.record_root = Path(chosen)
            self.choose_folder.setToolTip(chosen)

    def matches_aim(self):
        command = self._current_command()
        return (self.shot_data is not None and command is not None
                and command.to_dict() == self.shot_data["command"]
                and self.view.state.to_dict() == self.shot_data["table_state"])

    def _show_selection(self):
        result = self.results.get(self._selected())
        if result is None:
            self.details.clear()
        else:
            self.details.setPlainText("\n\n".join(filter(None, (result["failure"], result["report"]))))
        changed = (self.phase == "review" and self.shot_data is not None
                   and (self.shot_data["distances_mm"] != self._distances()
                        or self.shot_data["smooth_lift_mm"] != self.smooth_lift.value()
                        or (self.view.has_shot and not self.matches_aim())))
        self.changed.setVisible(changed)
        available = self.phase == "review" and not changed and result is not None and result["ok"]
        self.preview.setEnabled(available)
        self.prepare.setEnabled(available and self.real)
        self.approve.setEnabled(self.real and self.phase == "awaiting_approval" and result is not None and result["ok"])

    def _set_phase(self, phase, message=""):
        if phase in ("awaiting_approval", "waiting", "recovery", "stopped"):
            self._stop_camera()
        self.phase = phase
        status = PHASE_TEXT[phase]
        if phase == "review" and self.results:
            passed = sum(result["ok"] for result in self.results.values())
            status = f"{passed}/{len(self.results)} 조합 통과 · {status}"
        if message:
            self.log.appendPlainText(message)
            status = "실행 완료 · 대기 자세 복귀" if phase == "waiting" else f"{status}\n{message}"
        self.status.setText(status)
        self.skip.setEnabled(phase in ("review", "awaiting_approval"))
        self.skip.setText("타격 취소" if phase == "awaiting_approval" else "샷 건너뛰기")
        self.move_to_wait.setEnabled(phase == "stopped" or (self.real and phase == "recovery"))
        self.move_to_wait.setText("다시 시작" if phase == "stopped" else "대기 자세로 이동")
        self.preparation.setEnabled(phase == "review")
        self.avoidance.setEnabled(phase == "review")
        self.approach_mm.setEnabled(self.accepts_shot)
        self.brake_mm.setEnabled(self.accepts_shot)
        self.smooth_lift.setEnabled(self.accepts_shot)
        self._sync_strength()
        can_set_recording = phase in ("waiting", "review", "awaiting_approval", "recovery")
        self.record_video.setEnabled(can_set_recording)
        self.choose_folder.setEnabled(can_set_recording)
        self._show_selection()
        if phase in ("starting", "stopped"):
            self._workspace_result = self._workspace_pending = None
        if self.accepts_shot:
            self._schedule_workspace()
        else:
            self._workspace_timer.stop()
        self.workspaceChanged.emit()

    def _request(self, action, phase=None, **data):
        if self.process.state() != QProcess.ProcessState.Running:
            return False
        request = {"action": action, "shot_id": self.shot_id, **data}
        if self.process.write((json.dumps(request) + "\n").encode("utf-8")) < 0:
            return False
        if phase is not None:
            self._set_phase(phase)
        return True

    def submit(self, command, table_state):
        self.shot_id += 1
        self.shot_data = dict(command=command, table_state=table_state, distances_mm=self._distances(),
                              smooth_lift_mm=self.smooth_lift.value())
        self.results.clear()
        self.preparation.setCurrentIndex(-1)
        self.avoidance.setCurrentIndex(-1)
        for item in self.rows.values():
            for column in MODE_COLUMN.values():
                item.setText(column, "대기")
                item.setToolTip(column, "")
        self._show_shot()
        self.tabs.setCurrentWidget(self.details)
        return self._request("check", "checking", **self.shot_data)

    def _show_shot(self):
        command = self.shot_data["command"]
        x, y = command["cue_pos_m"]
        label = f"흰 공 ({x:.4f}, {y:.4f}) m · {command['phi_deg']:+.2f}° · 레벨 {command['stroke_level']}"
        approach, brake = self.shot_data["distances_mm"]
        label += f"\n가속 {approach:g} mm · 감속 {brake:g} mm (XY)"
        self.shot.setText(label)

    def _route_action(self, action, phase, **data):
        route, mode = self._selected()
        return self._request(action, phase, route=route, avoidance=mode, **data)

    def _prepare(self):
        if not self.prepare.isEnabled():
            return
        self.tabs.setCurrentWidget(self.log)
        self._route_action("prepare", "approaching")

    def _skip(self):
        self._request("skip", "checking")

    def _confirm_strike(self):
        shot_id, selection = self.shot_id, self._selected()
        route, mode = selection
        timing = f"정지 관절을 {cfg.RECORD_LEAD_IN_S:g}초 기록한 뒤 타격합니다."
        if self.record_video.isChecked():
            timing = f"카메라 첫 프레임 확인 후 {timing}"
        answer = QMessageBox.question(
            self, "Indy7 타격 최종 승인",
            f"타격 시작점에 도착했습니다. {route} / {mode} 조합으로 타격할까요?\n{self.shot.text()}\n\n{timing}",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No,
        )
        if (answer == QMessageBox.StandardButton.Yes and self.approve.isEnabled()
                and (shot_id, selection) == (self.shot_id, self._selected())):
            self.tabs.setCurrentWidget(self.log)
            self._record_and_strike(route, mode)

    def _record_and_strike(self, route, mode):
        video = self.record_video.isChecked()
        if video and not self.vision.running():
            self._set_phase("awaiting_approval", "비전 시작으로 카메라를 켠 뒤 승인하세요.")
            return
        folder = self.record_root / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        try:
            folder.mkdir(parents=True)
            data = dict(self.shot_data, route=route, avoidance=mode, video=video,
                        calibration_file=self.calibration.toolTip(), approved_unix_ns=time.time_ns(),
                        lead_in_s=cfg.RECORD_LEAD_IN_S)
            (folder / "shot.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        except OSError as error:
            self._set_phase("awaiting_approval", f"기록 폴더를 만들 수 없습니다. {error}")
            return
        self.log.appendPlainText(f"시연 기록 폴더 {folder}")
        if not video:
            self._start_strike(folder)
            return
        self.camera_folder = folder
        self._set_phase("recording")
        if self.vision.record(folder):
            self.record_timer.start()
        else:
            self._camera_timeout()

    def _start_strike(self, folder):
        if not self._route_action("strike", "executing", recording_dir=str(folder)):
            self._set_phase("stopped", "로봇 워커에 타격 요청을 보낼 수 없습니다.")

    def _stop_camera(self):
        self.record_timer.stop()
        if self.camera_folder is not None:
            self.vision.record(self.camera_folder, stop=True)
            self.camera_folder = None

    def _camera_timeout(self):
        if self.phase == "recording":
            self._set_phase("awaiting_approval", "카메라에서 첫 프레임 저장 응답을 받지 못했습니다. 비전을 확인하세요.")

    def _camera_event(self, event):
        if event["event"] == "saved":
            self.log.appendPlainText(f"카메라 영상 저장 · {event['frames']}프레임 · {event['folder']}")
        elif event["event"] == "error":
            message = f"카메라 녹화 오류 · {event['message']}"
            if self.phase == "recording" and str(self.camera_folder) == event["folder"]:
                self._set_phase("awaiting_approval", message)
            else:
                self.log.appendPlainText(message)
        elif (event["event"] == "started" and self.phase == "recording"
              and str(self.camera_folder) == event["folder"]):
            self.record_timer.stop()
            self.log.appendPlainText("카메라 첫 프레임 저장 · 관절 기록 및 타격 준비")
            self._start_strike(self.camera_folder)

    def _camera_running(self, running):
        if not running and self.camera_folder is not None:
            if self.phase == "recording":
                self._camera_timeout()
            else:
                self.log.appendPlainText("타격 중 카메라가 종료됐습니다.")

    def _move_to_wait(self):
        if self.phase == "stopped":
            self._start()
        elif self.real and self.phase == "recovery":
            self.tabs.setCurrentWidget(self.log)
            self._request("move_to_wait", "moving_to_wait")

    def _save_preparation_error(self, message):
        route, mode = self._selected()
        entry = dict(self.shot_data, time=datetime.now().isoformat(), route=route, avoidance=mode,
                     calibration_file=self.calibration.toolTip(), failure=message)
        try:
            self.record_root.mkdir(parents=True, exist_ok=True)
            with (self.record_root / "preparation_errors.jsonl").open("a", encoding="utf-8") as log:
                log.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except OSError as error:
            self.log.appendPlainText(f"준비 이동 오류를 저장하지 못했습니다. {error}")

    def _read_output(self):
        while self.process.canReadLine():
            line = bytes(self.process.readLine()).decode("utf-8", errors="replace").rstrip()
            if not line.startswith("@robot "):
                self.log.appendPlainText(line)
                continue
            event = json.loads(line.removeprefix("@robot "))
            if event["event"] == "setup":
                self.calibration.setText(f"{Path(event['points']).name}\n대기 자세 {event['wait']}")
                self.calibration.setToolTip(event["points"])
                for field, value in zip((self.approach_mm, self.brake_mm), event["distances_mm"]):
                    with QSignalBlocker(field):
                        field.setValue(value)
                with QSignalBlocker(self.smooth_lift):
                    self.smooth_lift.setValue(event["lift_mm"]["smooth"])
                self.view.set_aiming(event["aiming"])
                self.view.set_arm_outline(event["arm_outline"])
                self._distances_changed()
                self.results.clear()
                self.routes.clear()
                self.rows.clear()
                self.preparation.clear()
                self.avoidance.clear()
                for route in event["routes"]:
                    self.rows[route] = QTreeWidgetItem(self.routes, [route, "대기", "대기"])
                    self.preparation.addItem(f"{route} · {ROUTE_TEXT[route]}", route)
                for mode, label in AVOIDANCE_TEXT.items():
                    lift = event["lift_mm"][mode]
                    self.avoidance.addItem(f"{mode} · {label} {lift:g} mm", mode)
            elif event["event"] == "workspace":
                self._receive_workspace(event)
            elif event["event"] == "route" and event["shot_id"] == self.shot_id:
                route, mode = event["route"], event["avoidance"]
                self.results[route, mode] = event
                column = MODE_COLUMN[mode]
                warnings = "\n".join(line for line in event["report"].splitlines() if "WARNING" in line)
                status = "통과 · 경고" if warnings else "통과"
                self.rows[route].setText(column, status if event["ok"] else "불가")
                self.rows[route].setToolTip(column, event["failure"] or warnings)
            elif event["event"] == "state":
                if self.phase == "approaching" and event["phase"] == "recovery" and self.shot_data is not None:
                    self._save_preparation_error(event["message"])
                self._set_phase(event["phase"], event["message"])

    def _process_error(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            self._set_phase("stopped", f"{self.process.program()}\n{self.process.errorString()}")

    def _finished(self, exit_code, _exit_status):
        self._read_output()
        tail = bytes(self.process.readAllStandardOutput()).decode("utf-8", errors="replace").strip()
        if tail:
            self.log.appendPlainText(tail)
        active = self.phase in ("moving_to_wait", "approaching", "awaiting_approval", "recording", "executing")
        message = "로봇 작업 중 워커가 종료됐습니다. Conty에서 로봇 상태를 확인하세요." if active else ""
        self._set_phase("stopped", message or (f"종료 코드 {exit_code} · 동작 로그를 확인하세요" if exit_code else ""))

    def shutdown(self):
        self._stop_camera()
        self.process.closeWriteChannel()
        if not self.process.waitForFinished(1500):
            self.process.kill()
            self.process.waitForFinished(1000)
