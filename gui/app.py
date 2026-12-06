"""
app.py - MEN471 당구 샷 시스템 GUI (PySide6). 보통은 상위 폴더의 run.py로 실행한다.

  python ../run.py --dev "USB Camera"        # 비전 트래커를 바로 켜고 실시간으로 받기 (= 시스템 실행)
  python app.py                              # sample_tracker.txt (비전 트래커 출력 예시)로 시작, 비전은 버튼으로
  python app.py --state vision_log.txt       # 비전 출력 파일 (여러 프레임이면 마지막 것)
  python app.py --state vision_log.txt --follow   # 파일이 바뀌면 자동으로 다시 읽기
  python app.py --random                     # 가짜 비전 (무작위 배치)
  python app.py --screenshot out.png --demo-shot 10 3      # 창 없이 그림만 저장 (PHI, 세기 레벨 1~5)
  python app.py --view opposite              # 맞은편에서 본 화면으로 시작 (robot / right / opposite / left)
  python app.py --auto-aim                   # 시작할 때 가장 넣기 쉬운 공으로 자동 조준 (A 키와 같음)
  python app.py --llm claude-cli             # "5번 공 넣어줘" 같은 요청을 AI가 후보 중에서 고르게 (llm_pick.py)

비전 넣는 법 (비전 = ../vision/ball_tracker.py, 공 이름은 트래커 규칙 그대로: messages.py 참고)
  - [비전 시작] 버튼 / --dev: GUI가 트래커를 실행하고 표준출력을 실시간으로 받는다 (VisionLink).
    트래커의 카메라 창(balls, top view)은 따로 뜬다. GUI를 닫거나 [비전 멈춤]이면 트래커도 끝난다 (밝기 복구 포함).
  - 터미널 출력을 복사해서 Ctrl+V (붙여넣기 버튼)
  - 비전 출력을 파일로 받기 ->  --state vision_log.txt --follow
      Linux  : python3 ball_tracker.py | tee vision_log.txt
      Windows: cmd /c "python ball_tracker.py > vision_log.txt"   (PowerShell 5.1의 > 나 Tee-Object는 UTF-8이 아니라 못 읽음)
  - 조준 중(샷이 정해져 있을 때)에는 새 프레임을 보류했다가 샷을 보내거나 Esc로 취소하면 바로 반영한다.
    보낸 뒤에는 샷을 비우고 실시간 갱신으로 돌아간다 (같은 샷을 두 번 보내지 않게).

조작
  흰 공을 누른 채 뒤로 당겼다 놓기: 당긴 반대 방향으로 나가고, 당긴 길이 3 cm마다 세기(스트로크 레벨) +1 (1~5)
  흰 공이 여러 개 검출되면 누른 흰 공을 친다
  ← →  방향 0.5° (Shift 0.1°)     ↑ ↓  세기 레벨 ±1 (1~5 밖으로는 안 감)
  Enter  보내기 (outbox/shot_command.json)     Esc  샷 취소
  A  자동 조준: 흰 공으로 가장 넣기 쉬운 공을 계산해 조준만 한다 (shot_select.py). N  다음 후보
    보내기는 사람이 Enter로 한다. 공이 움직이는 중이거나 안 보이는 공이 있으면 조준하지 않는다 (정지 상태에서만).
    [공이 멈추면 자동으로 조준]을 켜면 실시간 비전에서 공이 멈출 때마다 알아서 조준해 둔다.
  보는 위치 (테이블 위 버튼, 또는 테이블을 누르고 V): 내가 선 쪽이 화면 아래로 오게 90°씩 돌린다.
    위에서 내려다본 그림이라 돌리기만 하고 거울처럼 뒤집지는 않는다. 좌표·출력({T})은 그대로.
  출력에는 스트로크 길이가 없다 (로봇 제어 파트가 정함). 레벨은 항상 1~5 정수.

샷을 로봇이 칠 수 있는지는 아직 판단하지 않는다 (캘리브레이션 뒤에 플래너 쪽에서 할 일).
"""

import argparse
import codecs
import math
import os
import re
import sys
import threading
import time

import shiboken6
from PySide6.QtCore import (QFileSystemWatcher, QObject, QPointF, QProcess, QProcessEnvironment, QRectF, Qt,
                            Signal)
from PySide6.QtGui import (QColor, QFont, QFontDatabase, QKeySequence, QPainter, QPainterPath, QPen,
                           QPolygonF, QShortcut)
from PySide6.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QComboBox, QFileDialog, QGridLayout,
                               QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QPlainTextEdit,
                               QProgressBar, QPushButton, QSizePolicy, QVBoxLayout, QWidget)

import clearance as clr
import llm_pick
import messages as msg
import physics
import shot_select as sel
import table_geometry as tg

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLE_STATE = os.path.join(HERE, 'sample_tracker.txt')   # 트래커 실제 출력 (예전 형식 예시: sample_vision.txt)
VISION_DIR = os.path.normpath(os.path.join(HERE, '..', 'vision'))
TRACKER = os.path.join(VISION_DIR, 'ball_tracker.py')
DEFAULT_DEV = '0' if sys.platform.startswith('win') else '/dev/video0'
PRINT_EVERY = 0.5      # 트래커가 공 목록을 내보내는 간격 [s]

DRAG_PER_LEVEL = 0.03  # 흰 공을 이만큼 [m] 더 당길 때마다 스트로크 레벨 +1 (3 cm = 1, ... 15 cm 이상 = 5)
DRAG_MIN = 0.004       # 이보다 덜 당기면 샷 없음
CUE_DRAW_LEN = 0.25    # 그림에 그릴 큐 길이 [m] (표시용)
BLACK = QColor('#111111')
GRAY = QColor('#888780')
WARN = QColor('#C62828')
FREE_COLOR = QColor('#2E9E5B')    # 칠 수 있는 방향 호
BLOCK_COLOR = QColor('#D7263D')   # 칠 수 없는 방향 호
AUTO_HINT = '자동 조준 (A): 흰 공으로 가장 넣기 쉬운 공을 찾아 조준만 해요. 보내기는 Enter'

# 보는 위치 = 테이블 어느 쪽에 서서 내려다본 화면인가: (key, 이름, 가까운 마커, 화면 위쪽이 가리키는 {T} 방향)
#   그 사람이 바라보는 쪽이 화면 위, 그 사람의 오른쪽이 화면 오른쪽. 순서 = 테이블을 한 바퀴 도는 순서 (V 키).
#   위에서 내려다보는 그림이라 돌리기만 한다 (거울처럼 뒤집으면 배치가 실제와 좌우 반대가 되고 ← → 회전도 반대).
VIEWS = (
    ('robot', '로봇 쪽', '0·1번', (0.0, -1.0)),          # 기본: 화면 아래 = 로봇 = +y_T
    ('right', '로봇 오른쪽 끝', '0·2번', (1.0, 0.0)),     # x_T 최소 쪽 짧은 쿠션
    ('opposite', '맞은편', '2·3번', (0.0, 1.0)),          # 로봇 건너편 긴 쿠션
    ('left', '로봇 왼쪽 끝', '1·3번', (-1.0, 0.0)),       # x_T 최대 쪽 짧은 쿠션
)
VIEW_KEYS = [v[0] for v in VIEWS]


def norm_deg(a):
    return (a + 180.0) % 360.0 - 180.0


# ===========================================================================
# 비전 연결: 트래커(../vision/ball_tracker.py)를 자식 프로세스로 실행하고 표준출력을 받는다
# ===========================================================================
class VisionLink(QObject):
    frame = Signal(object, list)     # (TableState, 경고) - 새 프레임이 다 들어올 때마다
    status = Signal(str, bool)       # (문구, 경고인가)
    runningChanged = Signal(bool)
    camerasFound = Signal(list)      # [(dev, 이름), ...]
    message = Signal(str)            # 트래커 창에서 누른 키의 결과 ('[카메라 설정] ...', '저장: ...')
    MESSAGE_RE = re.compile(r'^(\[카메라 설정\].*|저장: .*)$', re.M)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.proc = None
        self.stream = None
        self.err = ''
        self.dev = None
        self._dec = None

    def running(self):
        return self.proc is not None and self.proc.state() != QProcess.NotRunning

    def _process(self, args):
        p = QProcess(self)
        env = QProcessEnvironment.systemEnvironment()
        env.insert('PYTHONIOENCODING', 'utf-8')      # 트래커 출력 = UTF-8 (camio.setup_console도 같음)
        env.insert('PYTHONUNBUFFERED', '1')
        p.setProcessEnvironment(env)
        p.setWorkingDirectory(VISION_DIR)
        p.setProgram(sys.executable)
        p.setArguments(['-u', TRACKER] + args)
        return p

    def start(self, dev, windows=True):
        if self.running():
            return
        if not os.path.exists(TRACKER):
            self.status.emit('비전 트래커가 없음: %s' % TRACKER, True)
            return
        args = ['--dev', dev, '--stdin-control', '--print-every', str(PRINT_EVERY)]
        if not windows:
            args.append('--no-gui')
        self.dev = dev
        self.stream = msg.VisionStream()
        self.err = ''
        self._dec = codecs.getincrementaldecoder('utf-8')('replace')   # 글자가 조각나서 와도 안 깨지게
        self.proc = self._process(args)
        self.proc.readyReadStandardOutput.connect(self._on_out)
        self.proc.readyReadStandardError.connect(self._on_err)
        self.proc.finished.connect(self._on_finished)
        self.proc.errorOccurred.connect(self._on_error)
        self.proc.start()
        self.runningChanged.emit(True)
        self.status.emit('비전 켜는 중: --dev %s' % dev, False)

    def stop(self, wait_ms=5000):
        """트래커에 q를 보내 스스로 끝나게 한다 (밝기 복구). 안 끝나면 강제 종료."""
        p = self.proc
        if p is None or p.state() == QProcess.NotRunning:
            return
        p.write(b'q\n')
        p.closeWriteChannel()
        if not p.waitForFinished(wait_ms):
            p.kill()
            p.waitForFinished(1000)

    def _on_out(self):
        text = self._dec.decode(bytes(self.proc.readAllStandardOutput()))
        for m in self.MESSAGE_RE.finditer(text):         # 트래커는 줄 단위로 내보내서 한 줄이 쪼개져 오는 일은 드묾
            self.message.emit('비전: ' + m.group(1).strip())
        got = self.stream.feed(text)
        if got:
            self.frame.emit(*got)

    def _on_err(self):
        self.err = (self.err + bytes(self.proc.readAllStandardError()).decode('utf-8', 'replace'))[-4000:]

    def _on_error(self, err):
        if err == QProcess.FailedToStart:
            self.status.emit('비전 트래커를 실행하지 못함: %s' % sys.executable, True)

    def _on_finished(self, code, _exit_status):
        lines = [l.strip() for l in self.err.splitlines() if l.strip() and 'WARN' not in l]
        self.proc.deleteLater()
        self.proc = None
        self.runningChanged.emit(False)
        if code != 0 and lines:
            self.status.emit('비전 멈춤: %s' % lines[-1], True)
        else:
            self.status.emit('비전 멈춤', False)

    def list_cameras(self):
        """ball_tracker.py --list-cams 결과 -> camerasFound"""
        p = self._process(['--list-cams'])
        p.finished.connect(lambda *_: self._on_list(p))
        p.start()

    def _on_list(self, p):
        out = bytes(p.readAllStandardOutput()).decode('utf-8', 'replace')
        cams = [(d, n.strip()) for d, n in re.findall(r'--dev\s+(\S+)\s*(.*)', out) if '열기 실패' not in n]
        if not cams:                                    # Linux: v4l2-ctl --list-devices 출력
            cams = [(d, '') for d in dict.fromkeys(re.findall(r'(/dev/video\d+)', out))]
        p.deleteLater()
        self.camerasFound.emit(cams)
        if not cams:
            self.status.emit('카메라를 못 찾음: %s' % (out.strip().splitlines() or ['-'])[-1], True)


# ===========================================================================
# 테이블 그림 + 입력
# ===========================================================================
class TableView(QWidget):
    shotChanged = Signal()
    notice = Signal(str, bool)       # (문구, 경고인가)
    viewChanged = Signal(str)        # 보는 위치 key (VIEWS)
    autoRequested = Signal(int)      # 자동 조준 요청 (0 = 가장 쉬운 샷, 1 = 다음 후보)

    def __init__(self):
        super().__init__()
        self.view_key = VIEWS[0][0]
        self.view_up = VIEWS[0][3]   # 화면 위쪽 = {T}에서 이 방향
        self.state = None
        self.phys = {}               # 궤적 계산용 위치 {key: (x, y)} (쿠션에 박힌 공은 안쪽으로 옮김)
        self.cue_key = None          # 칠 흰 공
        self.phi = None
        self.level = None            # 세기 = 스트로크 레벨 1~5
        self.pred = None
        self.pull = None             # 드래그 중 포인터 위치 {T}
        self.clear = []              # 흰 공 뒤쪽 통로(clearance.back_dist(레벨)) 기준 칠 수 있는/없는 phi 구간 (clearance.phi_intervals)
        self.dragging = False
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMinimumSize(640, 340)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    # ---- 보는 위치 ----
    def set_view(self, key):
        """보는 위치를 바꾼다 (VIEWS의 key). 공·샷·출력은 그대로, 그림만 돌아간다"""
        for k, _, _, up in VIEWS:
            if k == key:
                break
        else:
            raise ValueError('보는 위치를 모름: %r (%s)' % (key, ', '.join(VIEW_KEYS)))
        if key == self.view_key:
            return
        self.view_key, self.view_up = key, up
        self.viewChanged.emit(key)
        self.update()

    def next_view(self):
        """테이블을 한 바퀴 도는 순서로 다음 위치 (V 키)"""
        self.set_view(VIEW_KEYS[(VIEW_KEYS.index(self.view_key) + 1) % len(VIEW_KEYS)])

    @property
    def view_name(self):
        return next(name for k, name, _, _ in VIEWS if k == self.view_key)

    # ---- 좌표: {T} [m] <-> 화면 픽셀 ----
    # 화면 = 보는 위치에서 내려다본 테이블. 기본(로봇 쪽): 아래 = 로봇 쪽 = +y_T, 오른쪽 = 로봇 오른쪽 = -x_T
    # ({T}를 180° 돌린 것). 다른 위치는 여기서 90°씩 더 돌린 것.
    def screen_dir(self, dx, dy):
        """{T} 방향·변위 (dx, dy) -> 화면 (오른쪽, 아래) 성분 [m]. 화면 오른쪽 = 위쪽을 시계 방향으로 90°
        (z_T가 화면 밖을 향하게 내려다봄: 돌리기만 하고 뒤집지 않음)"""
        ux, uy = self.view_up
        return dx * uy - dy * ux, -(dx * ux + dy * uy)

    def _end_view(self):
        """짧은 쿠션 쪽에서 보면 테이블이 화면에 세로로 길게 놓인다"""
        return self.view_up[1] == 0

    def _fit(self):
        m, top, bottom = 16, 40, 44     # 위: 먼 쪽 마커 자리, 아래: 가까운 쪽 마커와 '... 본 화면' 글씨 자리
        side = 40 if self._end_view() else 0   # 짧은 쿠션 쪽에서 볼 때: 옆으로 나온 마커와 '로봇' 글씨 자리
        x0, y0, x1, y1 = tg.outer_rect()
        W, H = (y1 - y0, x1 - x0) if self._end_view() else (x1 - x0, y1 - y0)   # 화면 위에서의 가로, 세로
        s = min((self.width() - 2 * m - 2 * side) / W, (self.height() - top - bottom - 2 * m) / H)
        cx = self.width() / 2
        cy = top + m + (self.height() - top - bottom - 2 * m) / 2
        return s, cx, cy, (x0 + x1) / 2, (y0 + y1) / 2

    def to_px(self, x, y):
        s, cx, cy, xc, yc = self._fit()
        sx, sy = self.screen_dir(x - xc, y - yc)
        return QPointF(cx + sx * s, cy + sy * s)

    def to_T(self, p):
        s, cx, cy, xc, yc = self._fit()
        sx, sy = (p.x() - cx) / s, (p.y() - cy) / s
        ux, uy = self.view_up                     # screen_dir의 역: 화면 오른쪽 = (uy, -ux), 위 = (ux, uy)
        return xc + sx * uy - sy * ux, yc - sx * ux - sy * uy

    def pocket_name(self, pk):
        """포켓 이름을 지금 화면 기준으로 ('왼쪽 아래', '가운데 위', 끝에서 보면 '오른쪽 가운데' 등).
        로봇 쪽 화면이면 Pocket.name과 같다 (로그에는 Pocket.name이 남음)."""
        sx, sy = self.screen_dir(pk.x - tg.CLOTH_XC, pk.y - tg.CLOTH_YC)
        h = '가운데' if abs(sx) < 1e-6 else ('왼쪽' if sx < 0 else '오른쪽')
        v = '가운데' if abs(sy) < 1e-6 else ('위' if sy < 0 else '아래')
        return '%s %s' % (h, v)

    # ---- 상태 ----
    @property
    def has_shot(self):
        return self.pred is not None

    @property
    def cue(self):
        return self.state.by_key.get(self.cue_key) if self.state and self.cue_key else None

    def set_state(self, state):
        prev = self.cue_key
        self.state = state
        self.phys, _ = state.physics_positions()
        keys = state.cue_keys
        if len(keys) == 1:
            self.cue_key = keys[0]
        elif prev in keys and prev.startswith('#'):          # 트래커 추적 번호면 다음 프레임에도 같은 공
            self.cue_key = prev
        else:
            self.cue_key = None                               # 여러 개면 사용자가 누른 것
        self.update_clearance()
        self.clear_shot()

    # ---- 칠 수 있는 각도 (흰 공 뒤쪽 안의 공·쿠션) ----
    def _others(self):
        """칠 흰 공 말고 다른 공들 [(x, y, 이름)] - 로봇에 보내는 원본 좌표"""
        return [(b.x, b.y, b.label) for b in self.state.balls if b.key != self.cue_key] if self.state else []

    def update_clearance(self):
        """칠 흰 공, 공 배치, 세기 레벨이 바뀔 때마다 구간을 다시 계산 (레벨이 클수록 큐가 더 뒤에서 출발해 더 멀리까지 검사)"""
        cue = self.cue
        self.clear = clr.phi_intervals((cue.x, cue.y), self._others(), radius=self.back_radius()) if cue else []

    def back_radius(self):
        """지금 세기 레벨에서 큐가 출발하는 뒤쪽 거리 = 검사 거리 [m] (샷이 없으면 최솟값)"""
        return clr.back_dist(self.level)

    def swing_block(self, phi=None):
        """phi(기본: 지금 샷)를 칠 수 없나 -> (막혔나, 이유). 샷이 없으면 (False, None)"""
        phi = self.phi if phi is None else phi
        cue = self.cue
        if phi is None or cue is None:
            return False, None
        return clr.blocked_phi((cue.x, cue.y), self._others(), phi, radius=self.back_radius())

    def shot_blocked(self, phi, level):
        """자동 조준용: 방향 phi를 세기 level로 칠 수 없나 -> (막혔나, 이유).
        지금 정해 둔 샷과 상관없이, 그 레벨에서 큐가 출발하는 거리로 검사한다"""
        cue = self.cue
        if cue is None:
            return False, None
        return clr.blocked_phi((cue.x, cue.y), self._others(), phi, radius=clr.back_dist(level))

    def clearance_info(self):
        """shot_log용: 칠 수 있는 phi 구간. 흰 공이 없으면 None"""
        if self.cue is None:
            return None
        return {'radius_m': self.back_radius(), 'level': self.level, 'free_phi_deg': clr.free_ranges(self.clear)}

    def clear_shot(self):
        self.phi = self.level = self.pred = None
        self.pull = None
        self.update_clearance()                              # 샷이 없으면 검사 거리는 최솟값
        self.shotChanged.emit()
        self.update()

    def set_shot(self, phi, level):
        """방향 phi [deg] {T}, 세기 level (1~5 밖이면 가장 가까운 레벨로)"""
        if not self.state or not self.state.has_cue:
            return
        if self.cue_key is None:
            self.cue_key = self.state.cue_keys[0]
            self.update_clearance()
        self.phi = norm_deg(phi)
        self.level = physics.clamp_level(level)
        self.update_clearance()                              # 레벨이 바뀌면 큐 출발 거리(검사 거리)도 바뀜
        self.pred = physics.predict_level(self.phys, self.phi, self.level,
                                          cue_id=self.cue_key, names=self.state.labels())
        self.shotChanged.emit()
        self.update()

    def _ball_at(self, x, y):
        s = self._fit()[0]
        pick = max(2.2 * tg.BALL_R, 14 / s)
        best, bd = None, pick
        for b in self.state.balls:
            d = math.hypot(b.x - x, b.y - y)
            if d < bd:
                best, bd = b, d
        return best

    # ---- 마우스 ----
    def mousePressEvent(self, e):
        if e.button() != Qt.LeftButton or not self.state:
            return
        self.setFocus()
        x, y = self.to_T(e.position())
        ball = self._ball_at(x, y)
        if ball is not None and ball.is_cue:
            if ball.key != self.cue_key:
                self.cue_key = ball.key
                self.update_clearance()
                self.clear_shot()
            self.dragging = True
            self.pull = (x, y)
            self.notice.emit('당긴 반대 방향으로 나가요', False)
        elif ball is not None:
            self.notice.emit('포켓볼 규칙이라 흰 공만 칠 수 있어요 (%s)' % ball.label, True)
        else:
            self.clear_shot()

    def mouseMoveEvent(self, e):
        if not self.dragging:
            return
        x, y = self.to_T(e.position())
        dx, dy = x - self.cue.x, y - self.cue.y
        L = math.hypot(dx, dy)
        self.pull = (x, y)
        if L < DRAG_MIN:
            self.phi = self.level = self.pred = None
            self.update_clearance()
            self.shotChanged.emit()
            self.update()
        else:
            self.set_shot(math.degrees(math.atan2(-dy, -dx)), math.ceil(L / DRAG_PER_LEVEL))
            blocked, why = self.swing_block()
            if blocked:                                       # 샷은 두고 이유만 알림 (방향키로 옮길 수 있게)
                self.notice.emit('이 방향은 못 쳐요: %s' % why, True)

    def mouseReleaseEvent(self, e):
        if not self.dragging:
            return
        self.dragging = False
        self.pull = None
        self.update()
        blocked, why = self.swing_block()
        if self.has_shot and blocked:
            self.notice.emit('이 방향은 못 쳐요: %s. 화살표 키로 초록 구간으로 옮기세요' % why, True)
        elif self.has_shot:
            self.notice.emit('샷이 정해졌어요. 화살표 키로 미세 조정, Enter로 보내기', False)
        else:
            self.notice.emit('더 길게 당겨 주세요', True)

    # ---- 키보드 미세 조정 ----
    def keyPressEvent(self, e):
        if e.key() == Qt.Key_V and not self.dragging:     # 보는 위치 돌리기 (샷은 그대로)
            self.next_view()
            self.notice.emit('보는 위치: %s (V로 다음 위치)' % self.view_name, False)
            return
        if e.key() in (Qt.Key_A, Qt.Key_N) and not self.dragging:     # 자동 조준 / 다음 후보
            self.autoRequested.emit(0 if e.key() == Qt.Key_A else 1)
            return
        if not self.has_shot or self.dragging:
            return super().keyPressEvent(e)
        fine = bool(e.modifiers() & Qt.ShiftModifier)
        dphi = 0.1 if fine else 0.5
        k = e.key()
        if k in (Qt.Key_Left, Qt.Key_Right):
            sign = 1 if k == Qt.Key_Left else -1
            new = self.phi + sign * dphi
            if self.cue is not None and self.swing_block(new)[0]:     # 못 치는 구간은 건너뜀
                free = clr.next_free_phi((self.cue.x, self.cue.y), self._others(), self.phi, sign, dphi,
                                         radius=self.back_radius())
                if free is None:
                    self.notice.emit('어느 방향도 칠 수 없어요 (흰 공 뒤쪽 %d cm 안이 막힘)'
                                     % round(100 * self.back_radius()), True)
                    return
                new = free
            self.set_shot(new, self.level)
        elif k == Qt.Key_Up:
            self.set_shot(self.phi, self.level + 1)          # 5에서 더 올려도 5
        elif k == Qt.Key_Down:
            self.set_shot(self.phi, self.level - 1)          # 1에서 더 내려도 1
        elif k == Qt.Key_Escape:
            self.clear_shot()
        else:
            super().keyPressEvent(e)

    # ---- 그리기 ----
    def _pen(self, color=BLACK, w=1.5, style=Qt.SolidLine):
        pen = QPen(color, w, style)
        pen.setCapStyle(Qt.RoundCap)
        return pen

    def _polyline(self, p, pts, pen):
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)
        p.drawPolyline(QPolygonF([self.to_px(x, y) for x, y in pts]))   # 한 번에 그려야 점선이 이어짐

    def _draw_ball(self, p, b, R):
        """단색 = 색으로 채움, 줄무늬 = 흰 공에 색 띠, 가운데 흰 원에 번호"""
        c = self.to_px(b.x, b.y)
        color, stripe = tg.class_style(b.cls)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor('#FFFFFF' if stripe else color))
        p.drawEllipse(c, R, R)
        if stripe:
            clip = QPainterPath()
            clip.addEllipse(c, R, R)
            p.save()
            p.setClipPath(clip)
            p.setBrush(QColor(color))
            p.drawRect(QRectF(c.x() - R, c.y() - 0.55 * R, 2 * R, 1.1 * R))
            p.restore()
        if b.number is not None:
            r = 0.5 * R
            p.setBrush(QColor('#FFFFFF'))
            p.drawEllipse(c, r, r)
            p.setPen(BLACK)
            f = QFont(self.font().family())
            f.setPixelSize(max(7, int(0.75 * R)))
            p.setFont(f)
            p.drawText(QRectF(c.x() - R, c.y() - R, 2 * R, 2 * R), Qt.AlignCenter, str(b.number))
        p.setPen(self._pen(BLACK, 1.2))
        p.setBrush(Qt.NoBrush)
        p.drawEllipse(c, R, R)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), Qt.white)
        s = self._fit()[0]
        R = tg.BALL_R * s

        # 바깥 틀
        x0, y0, x1, y1 = tg.outer_rect()
        outer = QRectF(self.to_px(x0, y0), self.to_px(x1, y1)).normalized()
        p.setPen(self._pen(BLACK, 1.5))
        p.setBrush(Qt.NoBrush)
        p.drawRect(outer)

        # 포켓 (판정 원) - 틀 안쪽만
        p.save()
        p.setClipRect(outer)
        potted = self.pred.potted if self.pred else None
        for pk in tg.POCKETS:
            p.setPen(self._pen(BLACK, 3.0 if pk is potted else 1.2))
            p.drawEllipse(self.to_px(pk.x, pk.y), pk.r * s, pk.r * s)
        p.restore()

        # 쿠션
        p.setPen(self._pen(BLACK, 2.5))
        for x0, y0, x1, y1 in tg.cushion_segments():
            p.drawLine(self.to_px(x0, y0), self.to_px(x1, y1))

        # 마커 4개 (+) 와 {T} 원점·축 (2번 마커)
        p.setPen(self._pen(GRAY, 1.0))
        p.setFont(QFont(self.font().family(), 8))
        fm = p.fontMetrics()
        mid_c = outer.center()
        axis_x, axis_y = self.screen_dir(1, 0), self.screen_dir(0, 1)    # x_T, y_T가 화면에서 가는 쪽
        horiz, vert = (axis_x, axis_y) if abs(axis_x[0]) > 0.5 else (axis_y, axis_x)
        for mid, (mx, my) in tg.MARKERS.items():
            c = self.to_px(mx, my)
            p.drawLine(c + QPointF(-5, 0), c + QPointF(5, 0))
            p.drawLine(c + QPointF(0, -5), c + QPointF(0, 5))
            text = '%d번 마커' % mid + (' = {T} 원점' if mid == 2 else '')
            tw = fm.horizontalAdvance(text)
            if self._end_view():                             # 마커가 테이블 옆으로 나옴: 글씨도 바깥 옆에
                right, dy = c.x() > mid_c.x(), 4             # (2번도 바깥쪽 = y_T 축 반대쪽)
            elif mid == 2:                                   # 원점: 글씨를 두 축이 나가는 반대쪽에
                right, dy = horiz[0] < 0, (-8 if vert[1] > 0 else 16)
            else:                                            # 마커가 위아래로 나옴: 바깥쪽 위/아래, 가로는 안쪽으로
                right, dy = c.x() < mid_c.x(), (-8 if c.y() < mid_c.y() else 16)
            x = c.x() + (8 if right else -tw - 8)
            x = min(max(x, 2.0), self.width() - tw - 2.0)    # 화면 밖으로 안 나가게
            p.drawText(QPointF(x, c.y() + dy), text)
        o = self.to_px(0, 0)
        p.setPen(self._pen(GRAY, 1.2))
        th = fm.height()
        for name, (ax, ay), (dx, dy) in (('x_T', (0.06, 0), axis_x), ('y_T', (0, 0.06), axis_y)):
            e = self.to_px(ax, ay)
            p.drawLine(o, e)                                 # x_T: 2 -> 3번 마커, y_T: 2 -> 0번 마커
            tw = fm.horizontalAdvance(name)
            gap = 4 + (tw / 2 if abs(dx) > 0.5 else th / 2)  # 축 끝 바로 너머에 글씨
            q = e + QPointF(dx * gap, dy * gap)
            p.drawText(QRectF(q.x() - tw / 2 - 2, q.y() - th / 2, tw + 4, th), Qt.AlignCenter, name)

        # 보는 사람 (화면 아래) 과 로봇 쪽 (+y_T) 표시
        p.setPen(self._pen(GRAY, 1.0))
        rdx, rdy = self.screen_dir(0, 1)
        below = QRectF(outer.left(), outer.bottom() + 3, outer.width(), 18)
        if rdy > 0.5:
            p.drawText(below, Qt.AlignHCenter | Qt.AlignTop, '로봇 (이쪽에서 본 화면)')
        else:
            p.drawText(below, Qt.AlignHCenter | Qt.AlignTop, '%s (이쪽에서 본 화면)' % self.view_name)
            if rdy < -0.5:                                   # 로봇이 화면 위
                p.drawText(QRectF(outer.left(), outer.top() - 21, outer.width(), 18),
                           Qt.AlignHCenter | Qt.AlignBottom, '로봇')
            elif rdx > 0.5:                                  # 로봇이 화면 오른쪽
                p.drawText(QRectF(outer.right() + 6, outer.center().y() - 9, 60, 18),
                           Qt.AlignLeft | Qt.AlignVCenter, '로봇')
            else:                                            # 로봇이 화면 왼쪽
                p.drawText(QRectF(outer.left() - 66, outer.center().y() - 9, 60, 18),
                           Qt.AlignRight | Qt.AlignVCenter, '로봇')

        if not self.state:
            p.setPen(BLACK)
            p.drawText(self.rect(), Qt.AlignCenter, '비전 데이터가 없어요')
            return

        pred = self.pred
        cue = self.cue

        # 예측 궤적
        if pred and cue:
            self._polyline(p, pred.cue_before.points, self._pen(BLACK, 1.5, Qt.DashLine))
            if pred.target_id:
                cx, cy = pred.contact
                p.setPen(self._pen(BLACK, 1.0, Qt.DotLine))
                p.setBrush(Qt.NoBrush)
                p.drawEllipse(self.to_px(cx, cy), R, R)          # ghost ball
                self._polyline(p, pred.cue_after.points, self._pen(BLACK, 1.0, Qt.DotLine))
                col, _ = tg.class_style(self.state.by_key[pred.target_id].cls)
                self._polyline(p, pred.obj_path.points, self._pen(QColor(col), 3.0))

            # 큐: 방향만 보여 주는 그림. 레벨이 높을수록 조금 더 뒤로 (실제 스트로크 길이는 로봇 제어 파트가 정함)
            ux, uy = math.cos(math.radians(self.phi)), math.sin(math.radians(self.phi))
            gap = tg.BALL_R + 0.01 * self.level
            p.setPen(self._pen(BLACK, 5.0))
            p.drawLine(self.to_px(cue.x - gap * ux, cue.y - gap * uy),
                       self.to_px(cue.x - (gap + CUE_DRAW_LEN) * ux, cue.y - (gap + CUE_DRAW_LEN) * uy))

        # 당기는 선 (드래그 중)
        if self.dragging and self.pull and cue:
            p.setPen(self._pen(GRAY, 1.0, Qt.DashLine))
            p.drawLine(self.to_px(cue.x, cue.y), self.to_px(*self.pull))

        # 공
        for b in self.state.balls:
            self._draw_ball(p, b, R)

        if cue and (self.dragging or pred):
            p.setPen(self._pen(BLACK, 1.0, Qt.DashLine))
            p.drawEllipse(self.to_px(cue.x, cue.y), R + 4, R + 4)
        if pred and pred.target_id:
            t = self.state.by_key[pred.target_id]
            p.setPen(self._pen(BLACK, 1.2))
            p.drawEllipse(self.to_px(t.x, t.y), R + 4, R + 4)
            p.drawEllipse(self.to_px(t.x, t.y), R + 7, R + 7)

        self._draw_clearance(p, cue, s)                          # 공 위에 덮어 그려서 안 가려지게

    def _draw_clearance(self, p, cue, s):
        """흰 공 둘레의 원(반지름 = 지금 세기에서 큐가 출발하는 거리)을 띠로 그린다: 빨강 = 못 치는 자리, 초록 = 칠 수 있는 자리 (원 안쪽은 칠하지 않음).
        띠는 큐가 들어오는 뒤쪽(phi + 180)에 칠한다 = 장애물이 있는 자리 그대로. 지금 샷이 있으면 큐가 들어오는 자리에 점을 찍는다."""
        if not cue or not self.clear:
            return
        c = self.to_px(cue.x, cue.y)
        rr = self.back_radius() * s
        band = 9.0
        rect = QRectF(c.x() - rr, c.y() - rr, 2 * rr, 2 * rr)
        sx0, sy0 = self.screen_dir(1.0, 0.0)                     # phi = 0 이 화면에서 가리키는 각 (Qt: 반시계 +, 3시 방향 = 0)
        off = math.degrees(math.atan2(-sy0, sx0)) + 180.0        # +180: 뒤쪽
        p.save()
        p.setBrush(Qt.NoBrush)
        for a, b, ok in self.clear:
            pen = QPen(QColor(FREE_COLOR if ok else BLOCK_COLOR), band, Qt.SolidLine)
            pen.setCapStyle(Qt.FlatCap)                          # 끝이 번지지 않게: 각도 범위 그대로
            p.setPen(pen)
            p.drawArc(rect, int(round((a + off) * 16)), int(round((b - a) * 16)))
        p.setPen(self._pen(BLACK, 1.0))                          # 띠 안팎 경계선
        p.drawEllipse(c, rr - band / 2, rr - band / 2)
        p.drawEllipse(c, rr + band / 2, rr + band / 2)
        if self.phi is not None:                                 # 지금 큐가 들어오는 자리
            ang = math.radians(self.phi + off)
            q = QPointF(c.x() + rr * math.cos(ang), c.y() - rr * math.sin(ang))
            blocked = self.swing_block()[0]
            p.setPen(self._pen(BLACK, 2.0))
            p.setBrush(QColor('#FFFFFF'))
            p.drawEllipse(q, 7, 7)
            if blocked:                                          # 빨간 X = 여기서는 큐가 못 들어옴
                p.setPen(self._pen(BLOCK_COLOR, 2.0))
                p.drawLine(q + QPointF(-3.5, -3.5), q + QPointF(3.5, 3.5))
                p.drawLine(q + QPointF(-3.5, 3.5), q + QPointF(3.5, -3.5))
            else:                                                # 초록 점 = 큐가 들어올 수 있음
                p.setPen(Qt.NoPen)
                p.setBrush(QColor(FREE_COLOR))
                p.drawEllipse(q, 3.5, 3.5)
        p.restore()


# ===========================================================================
# 창
# ===========================================================================
def _value_label():
    lab = QLabel('-')
    f = lab.font()
    f.setPointSize(f.pointSize() + 2)
    f.setBold(True)
    lab.setFont(f)
    return lab


class MainWindow(QMainWindow):
    llmDone = Signal(object, object)         # (llm_pick.Choice, 물어볼 때의 상황) - 다른 스레드에서 옴

    def __init__(self, state=None, warnings=(), follow=False, dev=None, llm=None):
        super().__init__()
        self.setWindowTitle('MEN471 당구 샷 시스템')
        self.view = TableView()
        self.llm = llm                       # llm_pick.pick에 넘길 값 {'backend', 'model', 'base_url'} (None = AI 안 씀)
        self.auto_shots = []                 # 마지막 자동 조준의 후보 (쉬운 순, 큐 자리가 없는 것은 뺌)
        self.auto_all = []                   # 그때의 후보 전부 (AI에게 보여 줄 때 씀)
        self.auto_index = 0
        self.auto_for = None                 # 후보를 계산한 (TableState, 흰 공 key)
        self.auto_set = None                 # 자동 조준이 정한 (phi, 레벨). 사람이 샷을 바꾸면 None
        self.auto_hold = None                # 사람이 샷을 보내거나 비운 때의 TableState: 공이 움직여야 다시 자동 조준
        self.still = sel.StillGate()         # 실시간 프레임이 멈췄나
        self._had_shot = False
        self._loading = False                # 새 공 배치를 넣는 중 (샷이 비워져도 사람이 비운 것이 아님)
        self._llm_busy = False
        self.llmDone.connect(self.on_llm_done)
        self.outbox = None                   # 보내기 폴더 (None = gui/outbox). 테스트에서 바꿈
        self.watcher = QFileSystemWatcher(self)
        self.watcher.fileChanged.connect(self.on_file_changed)
        self.pending = None                  # 조준 중에 들어온 새 입력: (TableState, 경고) 또는 파일 경로
        self.vision = VisionLink(self)
        self.vision.frame.connect(self.on_vision_frame)
        self.vision.status.connect(self.on_vision_status)
        self.vision.runningChanged.connect(self.on_vision_running)
        self.vision.camerasFound.connect(self.on_cameras)
        self.vision.message.connect(self.say)

        panel = QWidget()
        panel.setFixedWidth(330)
        v = QVBoxLayout(panel)

        g = QGroupBox('비전 (카메라)')
        gl = QVBoxLayout(g)
        row = QHBoxLayout()
        self.cmb_dev = QComboBox()
        self.cmb_dev.setEditable(True)
        self.cmb_dev.setToolTip('카메라 번호 또는 이름 일부 (Windows) / /dev/videoN (Linux)')
        self.cmb_dev.addItem(dev or DEFAULT_DEV, dev or DEFAULT_DEV)
        self.cmb_dev.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        b_find = QPushButton('찾기')
        b_find.setToolTip('카메라 목록 (ball_tracker.py --list-cams)')
        b_find.clicked.connect(self.on_find_cameras)
        row.addWidget(QLabel('카메라'))
        row.addWidget(self.cmb_dev, 1)
        row.addWidget(b_find)
        gl.addLayout(row)
        row = QHBoxLayout()
        self.btn_vision = QPushButton('비전 시작')
        self.btn_vision.clicked.connect(self.on_vision_button)
        self.chk_camwin = QCheckBox('카메라 창 띄우기')
        self.chk_camwin.setChecked(True)
        self.chk_camwin.setToolTip('트래커의 카메라 화면(balls, top view) 창. 키: q 종료, s 저장, c 카메라 설정')
        row.addWidget(self.btn_vision, 1)
        row.addWidget(self.chk_camwin)
        gl.addLayout(row)
        self.lbl_vision = QLabel('비전 꺼짐')
        self.lbl_vision.setWordWrap(True)
        self.lbl_vision.setStyleSheet('color: #5F5E5A')
        gl.addWidget(self.lbl_vision)
        v.addWidget(g)

        g = QGroupBox('입력 (공 배치)')
        gl = QVBoxLayout(g)
        self.lbl_src = QLabel('-')
        self.lbl_src.setWordWrap(True)
        self.lbl_warn = QPlainTextEdit()       # 경고가 여러 줄이어도 패널이 안 밀리게 스크롤 칸
        self.lbl_warn.setReadOnly(True)
        self.lbl_warn.setFixedHeight(4 * self.lbl_warn.fontMetrics().lineSpacing() + 12)
        self.lbl_warn.setStyleSheet('color: %s' % WARN.name())
        self.lbl_warn.setPlaceholderText('경고 없음')
        grid = QGridLayout()
        b_paste = QPushButton('붙여넣기 (Ctrl+V)')
        b_open = QPushButton('파일 열기')
        b_reload = QPushButton('다시 읽기')
        b_rand = QPushButton('새 배치 (가짜)')
        for i, b in enumerate((b_paste, b_open, b_reload, b_rand)):
            grid.addWidget(b, i // 2, i % 2)
        b_paste.clicked.connect(self.on_paste)
        b_open.clicked.connect(self.on_open)
        b_reload.clicked.connect(self.on_reload)
        b_rand.clicked.connect(lambda: self.load_state(msg.random_table_state(), []))
        self.chk_follow = QCheckBox('파일이 바뀌면 자동으로 다시 읽기')
        self.chk_follow.setChecked(follow)
        self.chk_follow.toggled.connect(self._watch)
        gl.addWidget(self.lbl_src)
        gl.addWidget(self.lbl_warn)
        gl.addLayout(grid)
        gl.addWidget(self.chk_follow)
        v.addWidget(g)

        g = QGroupBox('샷')
        grid = QGridLayout(g)
        self.val = {}
        rows = (('target', '목표 공'), ('phi', '방향 φ ({T})'),
                ('level', '세기 (스트로크 레벨)'), ('dist', '굴러갈 거리'),
                ('cut', '두께 (cut)'), ('result', '예상 결과'), ('swing', '큐 자리 (뒤쪽 통로)'))
        for i, (key, name) in enumerate(rows):
            grid.addWidget(QLabel(name), i, 0, Qt.AlignTop)
            lab = _value_label() if key not in ('result', 'swing') else QLabel('-')
            lab.setWordWrap(True)
            if key in ('result', 'swing'):
                lab.setMinimumHeight(2 * lab.fontMetrics().lineSpacing() + 4)
            grid.addWidget(lab, i, 1)
            self.val[key] = lab
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(8)
        grid.addWidget(self.bar, len(rows), 0, 1, 2)
        v.addWidget(g)

        g = QGroupBox('출력 (shot_command)')
        gl = QVBoxLayout(g)
        self.out = QPlainTextEdit()
        self.out.setReadOnly(True)
        fixed = QFontDatabase.systemFont(QFontDatabase.FixedFont)     # 고정폭 (Windows Consolas, Linux DejaVu Sans Mono 등)
        fixed.setPointSize(9)
        self.out.setFont(fixed)
        self.out.setMinimumHeight(150)
        self.out.setPlaceholderText('흰 공을 당겨 샷을 정하면 여기에 출력값이 나와요')
        self.btn_send = QPushButton('보내기 (Enter)')
        self.btn_send.clicked.connect(self.on_send)
        gl.addWidget(self.out)
        gl.addWidget(self.btn_send)
        v.addWidget(g)

        help_ = QLabel('흰 공을 누른 채 뒤로 당겼다 놓기 (3 cm마다 세기 +1)\n← → 방향 0.5° (Shift 0.1°)\n'
                       '↑ ↓ 세기 레벨 ±1 (%d~%d)\nEnter 보내기 (보내면 샷을 비우고 실시간으로)   Esc 취소\n'
                       'A 자동 조준 · N 다음 후보 · V 보는 위치 돌리기' % (physics.LEVEL_MIN, physics.LEVEL_MAX))
        help_.setStyleSheet('color: #5F5E5A')
        v.addWidget(help_)
        v.addStretch(1)

        # 보는 위치 (테이블 그림 위): 내가 선 쪽을 누르면 그쪽이 화면 아래로 온다
        bar = QHBoxLayout()
        bar.addWidget(QLabel('보는 위치'))
        self.view_group = QButtonGroup(self)
        self.view_group.setExclusive(True)
        for i, (key, name, marks, _) in enumerate(VIEWS):
            b = QPushButton('%s (%s)' % (name, marks))
            b.setCheckable(True)
            b.setChecked(key == self.view.view_key)
            b.setFocusPolicy(Qt.NoFocus)                 # 눌러도 테이블이 키보드(← → ↑ ↓)를 계속 받게
            b.setToolTip('%s 마커 쪽에 서서 내려다본 화면 (그쪽이 화면 아래)' % marks)
            self.view_group.addButton(b, i)
            bar.addWidget(b)
        bar.addStretch(1)
        hint = QLabel('V: 다음 위치')
        hint.setStyleSheet('color: #5F5E5A')
        bar.addWidget(hint)
        self.view_group.idClicked.connect(lambda i: self.view.set_view(VIEWS[i][0]))
        self.view.viewChanged.connect(self.on_view_changed)

        # 자동 조준 (테이블 그림 위 둘째 줄): 오른쪽 패널은 이미 화면 높이를 다 쓰므로 여기에 둔다
        auto_bar = QHBoxLayout()
        self.btn_auto = QPushButton('자동 조준 (A)')
        self.btn_auto.setToolTip('흰 공으로 가장 넣기 쉬운 공을 계산해 조준만 해요 (shot_select.py). 보내기는 Enter')
        self.btn_next = QPushButton('다음 후보 (N)')
        self.chk_auto = QCheckBox('공이 멈추면 자동으로 조준')
        self.chk_auto.setToolTip('실시간 비전에서 공이 모두 멈출 때마다 가장 쉬운 샷으로 조준해 둬요. 보내기는 Enter')
        for b in (self.btn_auto, self.btn_next, self.chk_auto):
            b.setFocusPolicy(Qt.NoFocus)                 # 눌러도 테이블이 키보드를 계속 받게
            auto_bar.addWidget(b)
        self.btn_auto.clicked.connect(lambda: self.auto_aim(0))
        self.btn_next.clicked.connect(lambda: self.auto_aim(1))
        auto_bar.addStretch(1)
        self.edit_ask = self.btn_ask = None
        if llm:
            self.edit_ask = QLineEdit()
            self.edit_ask.setPlaceholderText('AI에게 요청 (예: 5번 공 넣어줘)')
            self.edit_ask.setMinimumWidth(220)
            self.edit_ask.setFocusPolicy(Qt.ClickFocus)  # 눌렀을 때만 글자 입력: 처음 키보드는 테이블이 받게
            self.edit_ask.returnPressed.connect(self.on_ask_llm)
            self.btn_ask = QPushButton('AI 선택')
            self.btn_ask.setToolTip('AI(%s)가 계산된 후보 중 하나를 골라요. 각도·세기는 계산값 그대로' % llm['backend'])
            self.btn_ask.setFocusPolicy(Qt.NoFocus)
            self.btn_ask.clicked.connect(self.on_ask_llm)
            auto_bar.addWidget(self.edit_ask)
            auto_bar.addWidget(self.btn_ask)
        self.lbl_auto = QLabel(AUTO_HINT)
        self.lbl_auto.setWordWrap(True)
        self.lbl_auto.setStyleSheet('color: #5F5E5A')
        self.lbl_auto.setFixedHeight(2 * self.lbl_auto.fontMetrics().lineSpacing() + 4)
        self.lbl_auto.setAlignment(Qt.AlignLeft | Qt.AlignTop)

        left = QVBoxLayout()
        left.addLayout(bar)
        left.addLayout(auto_bar)
        left.addWidget(self.lbl_auto)
        left.addWidget(self.view, 1)
        central = QWidget()
        h = QHBoxLayout(central)
        h.addLayout(left, 1)
        h.addWidget(panel)
        self.setCentralWidget(central)

        self.view.shotChanged.connect(self.on_shot_changed)
        self.view.notice.connect(self.say)
        self.view.autoRequested.connect(self.auto_aim)
        for key in (Qt.Key_Return, Qt.Key_Enter):
            QShortcut(QKeySequence(key), self, activated=self.on_send)
        QShortcut(QKeySequence.Paste, self, activated=self.on_paste)

        if state is not None:
            self.load_state(state, warnings)
        self.resize(1200, 820)
        self.view.setFocus()                             # ← → ↑ ↓ Enter A N V 는 테이블이 받는다

    def closeEvent(self, e):
        self.vision.stop()                   # 트래커도 끝냄 (밝기 복구까지)
        super().closeEvent(e)

    # ---- 보는 위치 ----
    def on_view_changed(self, key):
        b = self.view_group.button(VIEW_KEYS.index(key))
        if not b.isChecked():
            b.setChecked(True)
        if self.view.pred is not None:                   # '왼쪽 아래 포켓' 같은 이름을 새 화면 기준으로
            self.val['result'].setText(self.view.pred.describe(self.view.pocket_name))

    # ---- 상태 표시줄 ----
    def say(self, text, warn=False):
        self.statusBar().setStyleSheet('color: %s' % (WARN.name() if warn else '#111111'))
        self.statusBar().showMessage(text)

    # ---- 비전 ----
    def current_dev(self):
        text = self.cmb_dev.currentText().strip()
        i = self.cmb_dev.currentIndex()
        if i >= 0 and self.cmb_dev.itemText(i) == text and self.cmb_dev.itemData(i):
            return str(self.cmb_dev.itemData(i))
        return text or DEFAULT_DEV

    def start_vision(self):
        self.vision.start(self.current_dev(), self.chk_camwin.isChecked())

    def on_vision_button(self):
        if self.vision.running():
            self.vision.stop()
        else:
            self.start_vision()

    def on_vision_running(self, on):
        self.btn_vision.setText('비전 멈춤' if on else '비전 시작')
        self.cmb_dev.setEnabled(not on)
        self.chk_camwin.setEnabled(not on)

    def on_vision_status(self, text, warn):
        self.lbl_vision.setText(text)
        self.lbl_vision.setStyleSheet('color: %s' % (WARN.name() if warn else '#5F5E5A'))
        if warn:
            self.say(text, True)

    def on_vision_frame(self, state, warnings):
        s = self.vision.stream
        cam = s.camera or ('--dev %s' % self.vision.dev)
        if len(cam) > 44:                            # 동영상 파일 경로처럼 긴 것은 뒤쪽만
            cam = '…' + cam[-43:]
        self.lbl_vision.setStyleSheet('color: #1B5E20')
        self.lbl_vision.setText('비전 켜짐 · %s\n프레임 %s · 공 %d개 · 받은 프레임 %d'
                                % (cam, state.stamp or '-', len(state.balls), s.frames))
        self.offer_state(state, warnings)

    def on_find_cameras(self):
        self.say('카메라 찾는 중...')
        self.vision.list_cameras()

    def on_cameras(self, cams):
        cur = self.cmb_dev.currentText()
        self.cmb_dev.clear()
        for d, name in cams:
            self.cmb_dev.addItem('%s: %s' % (d, name) if name else d, d)
        if not cams:
            self.cmb_dev.addItem(cur, cur)
        self.say('카메라 %d개: 골라서 [비전 시작]' % len(cams) if cams else '카메라를 못 찾음', not cams)

    # ---- 입력 ----
    def offer_state(self, state, warnings):
        """새 입력(실시간 비전·자동 갱신 파일). 조준 중이면 보류했다가 샷을 취소하면 반영"""
        still = self.still.feed(state)
        auto = self.chk_auto.isChecked()
        if (auto and self.auto_set is not None and self.view.has_shot and not self.view.dragging
                and sel.moved(state, self.view.state)):
            self._loading = True                         # 자동으로 잡아 둔 샷인데 공이 움직였음: 샷을 버리고 새 프레임을 따라감
            self.view.clear_shot()
            self._loading = False
            self.say('공이 움직여서 자동 조준을 취소했어요. 멈추면 다시 조준해요', False)
        if self.view.dragging or self.view.has_shot:
            self.pending = (state, warnings)
            self.say('새 비전 프레임이 있어요. Esc로 샷을 취소하면 갱신돼요', False)
        else:
            self.load_state(state, warnings, quiet=True)
            if auto and still and (self.auto_hold is None or sel.moved(state, self.auto_hold)):
                self.auto_aim(0, quiet=True)

    def load_state(self, state, warnings, quiet=False):
        self.pending = None
        self._loading = True
        self.view.set_state(state)
        self._loading = False
        name = os.path.basename(state.source) or state.source
        frame = ('프레임 %s · ' % state.stamp) if state.stamp else ''
        self.lbl_src.setText('출처: %s\n%s공 %d개 (흰 공 %d개)' % (name, frame, len(state.balls),
                                                            len(state.cue_keys)))
        self.lbl_warn.setPlainText('\n'.join(warnings))
        self._watch()
        many = len(state.cue_keys) > 1 and self.view.cue_key is None
        if not quiet or many:
            self.say('비전 데이터를 불러왔어요' + (' (흰 공이 여러 개: 칠 흰 공을 누르세요)' if many else ''))

    def _source_file(self):
        src = self.view.state.source if self.view.state else ''
        return src if src and os.path.isfile(src) else None

    def _watch(self):
        """자동 갱신이 켜져 있으면 지금 출처 파일만 지켜본다"""
        if self.watcher.files():
            self.watcher.removePaths(self.watcher.files())
        path = self._source_file()
        if self.chk_follow.isChecked() and path:
            self.watcher.addPath(path)

    def on_file_changed(self, path):
        if os.path.exists(path) and path not in self.watcher.files():
            self.watcher.addPath(path)      # 파일을 통째로 바꿔 쓰는 프로그램이면 감시가 풀림
        if self.view.dragging or self.view.has_shot:
            self.pending = path             # 조준 중에는 공이 움직이지 않게
            self.say('새 비전 프레임이 있어요. Esc로 샷을 취소하면 갱신돼요', False)
        else:
            self._load_path(path, quiet=True)

    def on_paste(self):
        text = QApplication.clipboard().text()
        if not text.strip():
            self.say('클립보드가 비어 있어요. 비전 출력을 복사한 뒤 다시 누르세요', True)
            return
        try:
            state, warnings = msg.parse_any(text, source='클립보드')
        except ValueError as e:
            self.say('붙여넣은 내용을 읽지 못함: %s' % e, True)
            return
        self.load_state(state, warnings)

    def on_open(self):
        path, _ = QFileDialog.getOpenFileName(self, '비전 출력 열기', HERE,
                                              '비전 출력 (*.txt *.log *.json);;모든 파일 (*)')
        if path:
            self._load_path(path)

    def on_reload(self):
        path = self._source_file()
        if path:
            self._load_path(path)
        else:
            self.say('다시 읽을 파일이 없어요 (붙여넣기·가짜 배치는 파일이 아님)', True)

    def _load_path(self, path, quiet=False):
        try:
            state, warnings = msg.load_state(path)
        except (OSError, ValueError) as e:
            self.say('읽지 못함: %s' % e, True)
            return
        self.load_state(state, warnings, quiet)

    # ---- 자동 조준 ----
    def _auto_candidates(self, quiet=False):
        """지금 공 배치의 후보를 계산해 둔다 (같은 배치·같은 흰 공이면 다시 계산하지 않음). 계산할 수 없으면 False"""
        view = self.view
        if view.state is None or view.dragging:
            return False
        problems = sel.still_problems(view.state)
        if not problems and view.cue_key is None:
            problems = ['흰 공이 여러 개: 칠 흰 공을 먼저 누르세요']
        if problems:
            self.lbl_auto.setText('조준 안 함: %s' % '; '.join(problems))
            self.lbl_auto.setStyleSheet('color: %s' % WARN.name())
            if not quiet:
                self.say('자동 조준 불가 (공이 멈춘 뒤 다시): %s' % '; '.join(problems), True)
            return False
        key = (view.state, view.cue_key)
        if self.auto_for is None or self.auto_for[0] is not key[0] or self.auto_for[1] != key[1]:
            self.auto_all = sel.rank_shots(view.state, cue_key=view.cue_key, blocked=view.shot_blocked)
            self.auto_shots = [sh for sh in self.auto_all if sh.status != sel.BLOCKED]
            self.auto_for, self.auto_index = key, 0
        return True

    def auto_allowed(self, automatic):
        """지금 자동 조준을 해도 되나 -> (되나, 안 되는 이유). automatic = 사람이 누른 것이 아니라 [공이 멈추면 자동으로]가 부름.
        로봇 통합 GUI(run_with_robot.RobotWindow)가 로봇 상태에 따라 막는다"""
        return True, None

    def auto_aim(self, step=0, quiet=False):
        """가장 넣기 쉬운 샷으로 조준만 한다 (step = 1: 다음 후보). 보내기는 사람이 Enter. 조준했으면 True"""
        ok, why = self.auto_allowed(automatic=quiet)
        if not ok:
            if not quiet:
                self.say('지금은 자동 조준을 할 수 없어요: %s' % why, True)
            return False
        if self.view.dragging:
            return False
        if self.pending is not None and self.view.has_shot:
            self._loading = True                         # 조준 중이라 보류해 둔 새 프레임이 있음: 그 배치로 계산
            self.view.clear_shot()                       # (on_shot_changed가 보류한 프레임을 불러옴)
            self._loading = False
        fresh = self.auto_for is None or self.auto_for[0] is not self.view.state
        if not self._auto_candidates(quiet):
            return False
        if not self.auto_shots:
            n = len(self.auto_all)
            text = ('바로 넣을 수 있는 공이 없어요' if not n else
                    '넣을 수 있는 공 %d개 모두 큐가 들어갈 자리가 없어요' % n)
            self.lbl_auto.setText(text)
            self.lbl_auto.setStyleSheet('color: %s' % WARN.name())
            if not quiet:
                self.say(text, True)
            return False
        if step == 0 or fresh:
            self.auto_index = 0
        else:
            self.auto_index = (self.auto_index + 1) % len(self.auto_shots)
        self._apply_auto()
        return True

    def _apply_auto(self, note=''):
        sh = self.auto_shots[self.auto_index]
        self.view.set_shot(sh.phi, sh.level)
        self.auto_set = (self.view.phi, self.view.level)
        text = '%d / %d · %s → %s 포켓 · 성공 %d%% · 여유 ±%.2f° · 두께 %.0f°' % (
            self.auto_index + 1, len(self.auto_shots), sh.label, self.view.pocket_name(sh.pocket),
            round(100 * sh.prob), sh.margin_deg, sh.cut_deg)
        if not sh.ok:
            text += ' · 주의: %s%s' % (sel.STATUS_KR[sh.status], (' (%s)' % sh.note) if sh.note else '')
        if note:
            text += '\n' + note
        self.lbl_auto.setText(text)
        self.lbl_auto.setStyleSheet('color: %s' % (FREE_COLOR if sh.ok else WARN).name())
        self.say('자동 조준: %s. Enter로 보내기, N으로 다음 후보' % sh.label, not sh.ok)

    def auto_skip(self, why):
        """지금 자동 조준한 후보를 쓸 수 없음 (로봇이 그 자리에 못 감 등): 후보에서 빼고 다음 후보로 조준"""
        if self.auto_set is None or not self.auto_shots or self.view.dragging:
            return
        sh = self.auto_shots.pop(self.auto_index)
        if not self.auto_shots:
            self._loading = True
            self.view.clear_shot()
            self._loading = False
            text = '자동 조준한 샷을 칠 수 없어요 (%s: %s). 남은 후보 없음' % (sh.label, why)
            self.lbl_auto.setText(text)
            self.lbl_auto.setStyleSheet('color: %s' % WARN.name())
            self.say(text, True)
            return
        self.auto_index %= len(self.auto_shots)
        self._apply_auto('앞 후보 제외 (%s: %s)' % (sh.label, why))

    def on_ask_llm(self):
        """AI가 계산된 후보 중 하나를 고른다 (다른 스레드에서 물어보고 답이 오면 on_llm_done)"""
        ok, why = self.auto_allowed(automatic=False)
        if not ok:
            self.say('지금은 자동 조준을 할 수 없어요: %s' % why, True)
            return
        if self.llm is None or self._llm_busy or not self._auto_candidates():
            return
        if not any(sh.ok for sh in self.auto_all):
            self.say('AI에게 줄 후보가 없어요 (칠 수 있는 샷 없음)', True)
            return
        shots, ask = list(self.auto_all), self.edit_ask.text()
        asked = (self.view.state, self.view.cue_key, self.view.phi, self.view.level)    # 물어볼 때의 상황
        self._llm_busy = True
        self.btn_ask.setEnabled(False)
        self.say('AI(%s)가 후보를 고르는 중...' % self.llm['backend'])

        def work():
            try:
                choice = llm_pick.pick(shots, ask, **self.llm)
            except Exception as e:                       # 무슨 일이 나도 답은 돌려준다 (버튼이 잠긴 채 남지 않게)
                top = next((sh for sh in shots if sh.ok), None)
                choice = llm_pick.Choice(top, '계산 1순위 (가장 쉬운 샷)', 'fallback', '%s: %s' % (type(e).__name__, e))
            try:
                self.llmDone.emit(choice, asked)
            except RuntimeError:                         # 그 사이 창이 닫혔음
                pass
        threading.Thread(target=work, daemon=True).start()

    def on_llm_done(self, choice, asked):
        self._llm_busy = False
        self.btn_ask.setEnabled(True)
        view = self.view
        now = (view.state, view.cue_key, view.phi, view.level)
        same = all(a is b or a == b for a, b in zip(asked, now))     # 공 배치, 칠 흰 공, 그때 화면의 샷이 그대로인가
        if (not same or view.dragging or self.auto_for is None or self.auto_for[0] is not view.state
                or self.auto_for[1] != view.cue_key or not self.auto_allowed(automatic=False)[0]):
            self.say('그 사이 공 배치·조준·로봇 상태가 바뀌어서 AI 답을 버렸어요. 다시 물어보세요', True)
            return
        if choice.shot is None or choice.shot not in self.auto_shots:
            self.lbl_auto.setText('AI: %s' % choice.reason)
            self.lbl_auto.setStyleSheet('color: %s' % WARN.name())
            self.say('AI가 고른 샷이 없어요: %s' % choice.reason, True)
            return
        self.auto_index = self.auto_shots.index(choice.shot)
        self.view.setFocus()                             # 이제 Enter는 보내기
        note = ('AI: %s' % choice.reason) if choice.source == 'llm' else 'AI 실패 → 계산 1순위 (%s)' % choice.error
        self._apply_auto(note)

    # ---- 샷 ----
    def command(self):
        """지금 샷의 shot_command (샷이 없으면 None)"""
        pred, cue = self.view.pred, self.view.cue
        if pred is None or cue is None:
            return None
        return msg.ShotCommand((cue.x, cue.y), pred.phi, pred.level)

    def on_shot_changed(self):
        pred = self.view.pred
        had, self._had_shot = self._had_shot, pred is not None
        if self.auto_set is not None and (pred is None or (self.view.phi, self.view.level) != self.auto_set):
            self.auto_set = None                         # 사람이 샷을 바꾸거나 비웠음: 이제 자동 조준한 샷이 아님
            self.lbl_auto.setText(AUTO_HINT)
            self.lbl_auto.setStyleSheet('color: #5F5E5A')
        if pred is None and had and not self._loading:
            self.auto_hold = self.view.state             # 사람이 샷을 보내거나 비웠음: 공이 움직이기 전에는 다시 조준 안 함
        if pred is None:
            for lab in self.val.values():
                lab.setText('-')
            self.bar.setValue(0)
            self.out.clear()
            self.val['swing'].setStyleSheet('')
            self.btn_send.setEnabled(True)               # 샷이 없을 때는 눌러서 안내를 보게 둠
            if self.pending is not None and not self.view.dragging:
                pending, self.pending = self.pending, None
                if isinstance(pending, str):
                    self._load_path(pending, quiet=True)
                else:
                    self.load_state(*pending, quiet=True)
            return
        target = self.view.state.by_key.get(pred.target_id) if pred.target_id else None
        self.val['target'].setText(target.label if target else '없음')
        self.val['phi'].setText('%.1f°' % pred.phi)
        self.val['level'].setText('%d / %d' % (pred.level, physics.LEVEL_MAX))
        self.val['dist'].setText('%.2f m' % physics.roll_distance(pred.level))
        self.val['cut'].setText('-' if pred.cut_deg is None else '%.0f°' % pred.cut_deg)
        self.val['result'].setText(pred.describe(self.view.pocket_name))
        self.bar.setValue(int(1000 * pred.level / physics.LEVEL_MAX))
        self.out.setPlainText(self.command().to_json())
        blocked, why = self.view.swing_block()
        dist = round(100 * self.view.back_radius())
        self.val['swing'].setText('불가: %s' % why if blocked else '가능 (뒤쪽 %d cm 비어 있음)' % dist)
        self.val['swing'].setStyleSheet('color: %s' % (BLOCK_COLOR if blocked else FREE_COLOR).name())
        self.btn_send.setEnabled(not blocked)

    def on_send(self):
        if (self.edit_ask is not None and self.edit_ask.hasFocus()
                and isinstance(self.sender(), QShortcut)):      # 요청 칸에서 누른 Enter는 보내기가 아니라 AI에게 묻기
            self.on_ask_llm()
            return
        cmd = self.command()
        if cmd is None:
            self.say('흰 공을 먼저 당겨서 샷을 정하세요 (A: 자동 조준)', True)
            return
        blocked, why = self.view.swing_block()
        if blocked:                                      # 큐가 들어갈 자리가 없는 방향은 보내지 않음
            self.say('보낼 수 없어요: 이 방향은 못 쳐요 (%s)' % why, True)
            return
        path = msg.write_outbox(cmd, self.view.pred, self.view.state, outbox=self.outbox,
                                clearance=self.view.clearance_info())
        self.out.setPlaceholderText('마지막으로 보낸 샷 (%s)\n%s\n\n흰 공을 당겨 다음 샷을 정하세요'
                                    % (time.strftime('%H:%M:%S'), cmd.to_json()))
        # 보낸 샷은 비운다: 보류해 둔 새 비전 프레임이 바로 반영되고 실시간 갱신으로 돌아감 (Enter 두 번에 두 번 안 나감)
        self.view.clear_shot()
        live = self.vision.running() or (self.chk_follow.isChecked() and self._source_file())
        self.say('보냄: %s  ->  %s' % (path, '실시간 비전으로 돌아감' if live else '샷을 비웠어요'))


# ===========================================================================
def close_window(w):
    """창(C++ 객체)을 QApplication보다 먼저 확실히 지운다.
    버튼 람다·단축키가 창을 참조하고 있어서 `del w`로는 안 지워지고, 그대로 두면 종료할 때
    Python이 죽는다 (0xC0000005)."""
    shiboken6.delete(w)


KOREAN_FONT_FILES = (r'C:\Windows\Fonts\malgun.ttf', '/mnt/c/Windows/Fonts/malgun.ttf',
                     '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
                     '/usr/share/fonts/truetype/nanum/NanumGothic.ttf')


def setup_korean_font(app):
    """한글 글꼴을 직접 등록해 앱 글꼴로 쓴다 (창 없이 그릴 때, 한글 글꼴이 없는 WSL/Linux에서 글자가 네모로 깨지지 않게).
    Windows -> WSL(/mnt/c) -> Linux Noto CJK -> 나눔고딕 순서로 찾는다. 등록한 글꼴 이름 (없으면 None)"""
    for path in KOREAN_FONT_FILES:
        if os.path.exists(path):
            fid = QFontDatabase.addApplicationFont(path)
            fams = QFontDatabase.applicationFontFamilies(fid) if fid >= 0 else []
            if fams:
                app.setFont(QFont(fams[0], 9))
                return fams[0]
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description='MEN471 당구 샷 시스템 (비전 + GUI)')
    ap.add_argument('--dev', help='이 카메라로 비전을 바로 켬 (번호 또는 이름 일부, Linux는 /dev/videoN). '
                                  '없으면 버튼으로 켬')
    ap.add_argument('--no-camera-window', action='store_true', help='트래커의 카메라 창을 띄우지 않음')
    ap.add_argument('--state', help='비전 출력 파일 (.txt 텍스트 또는 .json). 기본: sample_tracker.txt')
    ap.add_argument('--follow', action='store_true', help='파일이 바뀌면 자동으로 다시 읽기')
    ap.add_argument('--random', action='store_true', help='가짜 비전: 무작위 배치')
    ap.add_argument('--screenshot', help='창을 띄우지 않고 그림만 이 파일로 저장')
    ap.add_argument('--demo-shot', nargs=2, type=float, metavar=('PHI', 'LEVEL'),
                    help='시작할 때 샷 지정 (방향 deg, 세기 레벨 1~5)')
    ap.add_argument('--view', choices=VIEW_KEYS, default=VIEW_KEYS[0],
                    help='보는 위치: robot = 로봇 쪽 (기본), right = 로봇 오른쪽 끝, opposite = 맞은편, '
                         'left = 로봇 왼쪽 끝. 창에서 버튼이나 V로도 바꿈')
    ap.add_argument('--auto-aim', action='store_true', help='시작할 때 가장 넣기 쉬운 공으로 자동 조준 (A 키와 같음)')
    ap.add_argument('--auto', action='store_true', help='[공이 멈추면 자동으로 조준]을 켜고 시작 (실시간 비전)')
    ap.add_argument('--llm', choices=llm_pick.BACKENDS,
                    help='AI가 후보 중 하나를 고르는 칸을 켬 (예: claude-cli, ollama, gemini). 없으면 계산만')
    ap.add_argument('--llm-model', help='AI 모델 이름 (백엔드마다 기본값 있음)')
    ap.add_argument('--llm-url', help='OpenAI 호환 서버 주소 (예: http://localhost:11434/v1)')
    a = ap.parse_args(argv)

    if a.screenshot:
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    app = QApplication(sys.argv)
    setup_korean_font(app)

    live = a.dev is not None and not a.screenshot
    if a.random:
        state, warnings = msg.random_table_state(), []
    elif live and not a.state:
        state, warnings = None, []                   # 실시간 비전: 예시 배치와 헷갈리지 않게 빈 테이블로 시작
    else:
        try:
            state, warnings = msg.load_state(a.state or SAMPLE_STATE)
        except (OSError, ValueError) as e:
            print('비전 데이터를 읽지 못해 가짜 배치로 시작: %s' % e)
            state, warnings = msg.random_table_state(), []

    llm = dict(backend=a.llm, model=a.llm_model, base_url=a.llm_url) if a.llm else None
    w = MainWindow(state, warnings, follow=a.follow, dev=a.dev, llm=llm)
    w.chk_camwin.setChecked(not a.no_camera_window)
    w.chk_auto.setChecked(a.auto)
    w.view.set_view(a.view)
    if a.demo_shot:
        w.view.set_shot(*a.demo_shot)
    elif a.auto_aim:
        w.auto_aim(0)
    if a.screenshot:
        w.show()
        app.processEvents()
        w.grab().save(a.screenshot)
        print('저장:', a.screenshot)
        w.close()
        code = 0
    else:
        w.show()
        if live:
            w.start_vision()
        code = app.exec()
    close_window(w)
    del w
    sys.exit(code)


if __name__ == '__main__':
    main()
