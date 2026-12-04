"""
messages.py - 모듈 사이에 주고받는 데이터. GUI 안에서는 전부 {T}, 단위 m, 각도 deg.

{T} = 2번 마커 프레임 (table_geometry.py): 원점 = 2번 마커 중심, x_T = 2->3번 마커(로봇 왼쪽), y_T = 2->0번(로봇 쪽).
비전 트래커 좌표와 같고(단위만 cm -> m), 로봇 3점 보정(table_calib.py: p0 = 2번, p1 = 3번, p2 = 0번 마커)과도 같다.

비전 출력 (Vision -> GUI): 비전 트래커(../vision/ball_tracker.py)가 터미널에 찍는 텍스트를 그대로 읽는다
  (시스템 실행(run.py)에서는 GUI가 트래커를 직접 실행하고 표준출력을 VisionStream으로 받는다)
    [17:17:24] 공 15개  (x, y cm / 원점 = 2번 마커)
      #3    2  blue-solid     x= 21.17  y= 19.72
      #9   11  red-stripe     x= 26.58  y= 18.97  이동
      #14   -  ?              x= 17.67  y= 22.13  미검출
      #5    -  cue            x= 27.25  y= 14.22
    = 추적 번호, 공 번호(없으면 -), 클래스, x, y, 상태(이동 / 미검출 / 없음)
  - 공 이름은 트래커 규칙 그대로 (table_geometry.CLASS_NUMBER): '<색>-solid', '<색>-stripe', 'black', 'cue',
    '?'(색을 못 정한 공: 회색, 충돌 계산에는 넣음).
  - 공 key = 트래커 추적 번호 '#3' (프레임이 바뀌어도 같은 공이면 같은 번호). 화면 이름 = '2번 파랑 #3'.
  - 이동 = 트래커가 움직이는 중으로 본 공, 미검출 = 이번 프레임엔 안 보여서 이전 위치를 유지한 공 -> 경고.
  - 한 파일에 프레임이 여러 개면 마지막 것을 쓴다 (출력을 계속 이어 쓰는 로그 파일도 됨).
    마지막 프레임이 아직 다 안 쓰였으면(줄 수 < 'N개') 그 앞 프레임을 쓴다.
  - 단위는 머리줄에서 읽는다 (cm / mm / m, 없으면 cm). 비전 좌표 = {T} 이므로 단위만 m로 바꾼다.
  - 같은 클래스가 여러 번 검출돼도 받는다 (경고). 흰 공이 둘 이상이면 GUI에서 칠 공을 고른다.
  - 추적 번호가 없는 예전 형식('  2  blue-solid  x= .. y= ..', sample_vision.txt)도 읽는다.
    이때 key = 클래스, 같은 클래스가 또 나오면 'blue-solid#2', 'blue-solid#3' (나온 순서).

JSON (table_state)도 읽는다. 이건 이미 {T}, m 이라고 본다 (track_id는 없어도 됨):
    {"type": "table_state", "balls": [{"class": "red-stripe", "number": 11, "track_id": 9, "x": 0.4783, "y": 0.2605, "conf": 0.9}, ...]}

shot_command (GUI -> Planner): 로봇이 치는 데 필요한 값만
    {
      "type": "shot_command",
      "frame": "T",                    # 2번 마커 프레임
      "cue_pos_m": [0.2725, 0.1422],   # 칠 흰 공 중심 {T} (= 비전 위치 / 100) = cue_pose.plan_shot의 ball_xy
      "phi_deg": 12.5,                 # 흰 공을 보낼 방향, x_T(2->3번 마커 = 로봇 왼쪽)에서 반시계 = plan_shot의 phi
      "stroke_level": 3                # 세기 = 스트로크 속도 레벨, 정수 1~5 (= set_task_vel_level)
    }
스트로크 길이는 로봇 제어 파트가 정하므로 보내지 않는다.
목표 공·두께·비전 프레임 시각 같은 평가용 값은 보낼 때 outbox/shot_log.jsonl에만 남긴다 (write_outbox).
"""

import json
import os
import random
import re
import time

import physics
import table_geometry as tg

OUTBOX = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'outbox')

# ---------------------------------------------------------------------------
# 테이블 상태
# ---------------------------------------------------------------------------
class Ball:
    def __init__(self, key, cls, number, x, y, conf=1.0, track_id=None, status=''):
        self.key = key          # GUI·계산용 고유 이름: 트래커 추적 번호 '#3' (없으면 클래스, 'blue-solid#2')
        self.cls = cls          # 비전 클래스 (트래커 이름 규칙)
        self.number = number    # 공 번호 (흰 공, '?'는 None)
        self.x, self.y = x, y   # {T} [m]
        self.conf = conf
        self.track_id = track_id    # 트래커 추적 번호 (없으면 None)
        self.status = status        # 트래커 상태: '' | '이동' | '미검출'

    @property
    def is_cue(self):
        return self.cls == tg.CUE_ID

    @property
    def label(self):
        """화면 이름: '2번 파랑 #3' (트래커 번호), 예전 형식은 '2번 파랑 (2)' (같은 클래스 중 몇 번째)"""
        name = tg.class_label(self.cls, self.number)
        if self.track_id is not None:
            return '%s #%d' % (name, self.track_id)
        return name + (' (%s)' % self.key.split('#')[1] if '#' in self.key else '')


class TableState:
    def __init__(self, balls, stamp=None, source=''):
        self.balls = list(balls)
        self.by_key = {b.key: b for b in self.balls}
        self.stamp = stamp      # 비전 프레임 시각 (머리줄의 [22:12:19])
        self.source = source    # 출처 (파일 경로, '클립보드', '가짜 비전', '비전 (실시간)')
        self.complete = True    # 머리줄의 'N개'만큼 공 줄이 다 있었나

    @property
    def cue_keys(self):
        return [b.key for b in self.balls if b.is_cue]

    @property
    def has_cue(self):
        return bool(self.cue_keys)

    def labels(self):
        return {b.key: b.label for b in self.balls}

    def physics_positions(self):
        """궤적 계산용 위치 {key: (x, y)}. 쿠션 안쪽(중심이 R 안)으로 들어가 있는 공은
        천 안으로 옮긴다 (그대로 두면 처음부터 쿠션에 박혀 있는 것으로 계산됨). 반환: (위치, 옮긴 key 목록)"""
        R = tg.BALL_R
        pos, moved = {}, []
        for b in self.balls:
            x = min(max(b.x, tg.CLOTH_X0 + R), tg.CLOTH_X1 - R)
            y = min(max(b.y, tg.CLOTH_Y0 + R), tg.CLOTH_Y1 - R)
            if (x, y) != (b.x, b.y):
                moved.append(b.key)
            pos[b.key] = (x, y)
        return pos, moved

    def to_dict(self):
        return {'type': 'table_state', 'frame': 'T', 'stamp': self.stamp,
                'balls': [{'class': b.cls, 'number': b.number, 'track_id': b.track_id,
                           'x': round(b.x, 4), 'y': round(b.y, 4), 'conf': b.conf} for b in self.balls]}


def _make_state(rows, stamp, source):
    """rows = [(cls, number, x, y, conf[, track_id, status])] {T} m -> (TableState, 경고)
    key = 트래커 추적 번호 '#3'. 번호가 없으면 클래스 (같은 클래스가 또 나오면 'blue-solid#2')"""
    balls, seen, used = [], {}, set()
    for cls, number, x, y, conf, *extra in rows:
        track_id, status = (list(extra) + [None, ''])[:2]
        if track_id is not None:
            key = '#%d' % track_id
        else:
            seen[cls] = seen.get(cls, 0) + 1
            key = cls if seen[cls] == 1 else '%s#%d' % (cls, seen[cls])
        while key in used:                  # 같은 추적 번호가 두 번 나오는 일은 없지만 혹시 몰라
            key += "'"
        used.add(key)
        if number is None:
            number = tg.CLASS_NUMBER.get(cls)
        balls.append(Ball(key, cls, number, x, y, conf, track_id, status or ''))
    state = TableState(balls, stamp, source)
    return state, check_state(state)


def check_state(state):
    """경고 목록 (문제가 있어도 GUI는 그대로 그린다)"""
    w = []
    counts = {}
    for b in state.balls:
        counts[b.cls] = counts.get(b.cls, 0) + 1
    for cls, n in counts.items():
        if cls == tg.UNKNOWN_ID:
            w.append('색을 못 정한 공 %d개: 회색으로 표시 (충돌 계산에는 넣음)' % n)
            continue
        if cls not in tg.CLASS_NUMBER:
            w.append('모르는 클래스 "%s" (회색으로 표시)' % cls)
        if n > 1:
            w.append('%s %d개 검출%s' % (tg.class_label(cls), n,
                                       ': 칠 공을 눌러서 고르세요' if cls == tg.CUE_ID else ''))
    if not state.has_cue:
        w.append('흰 공이 없음: 칠 수 없음')
    moving = [b.label for b in state.balls if b.status == '이동']
    lost = [b.label for b in state.balls if b.status == '미검출']
    if moving:
        w.append('움직이는 중: %s (멈춘 뒤 다시 읽기)' % ', '.join(moving))
    if lost:
        w.append('이번 프레임에 안 보임 (트래커가 이전 위치 유지): %s' % ', '.join(lost))
    R = tg.BALL_R
    for b in state.balls:
        if not tg.inside_cloth(b.x, b.y, -0.01):
            w.append('천 밖: %s (%.1f, %.1f cm)' % (b.label, b.x * 100, b.y * 100))
        elif not tg.inside_cloth(b.x, b.y, R):
            w.append('쿠션에 박힘: %s (%.1f, %.1f cm), 궤적 계산 때만 안쪽으로 옮김'
                     % (b.label, b.x * 100, b.y * 100))
    for i, a in enumerate(state.balls):
        for b in state.balls[i + 1:]:
            if (a.x - b.x) ** 2 + (a.y - b.y) ** 2 < (1.8 * R) ** 2:
                w.append('겹침: %s, %s (검출 확인)' % (a.label, b.label))
    return w


# ---------------------------------------------------------------------------
# 비전 텍스트 읽기
# ---------------------------------------------------------------------------
HEADER_RE = re.compile(r'^\s*\[(?P<time>[^\]]*)\]\s*공\s*(?P<count>\d+)\s*개(?P<rest>.*)$')
ROW_RE = re.compile(r'^\s*(?:#(?P<tid>\d+)\s+)?(?P<num>\d+|-)\s+(?P<cls>\?|[A-Za-z][\w-]*)\s+'
                    r'x\s*=\s*(?P<x>[-+]?\d+(?:\.\d+)?)\s+y\s*=\s*(?P<y>[-+]?\d+(?:\.\d+)?)'
                    r'(?:\s+(?P<status>이동|미검출))?')
UNIT_RE = re.compile(r'(?<![A-Za-z])(mm|cm|m)(?![A-Za-z])')
UNITS = {'mm': 0.001, 'cm': 0.01, 'm': 1.0}


def parse_vision_text(text, source=''):
    """비전 출력 텍스트 -> (TableState, 경고). 공 줄이 하나도 없으면 ValueError."""
    frames, cur = [], None
    for line in text.splitlines():
        h = HEADER_RE.match(line)
        if h:
            u = UNIT_RE.search(h['rest'])
            cur = {'time': h['time'].strip(), 'count': int(h['count']),
                   'unit': UNITS[u.group(1)] if u else 0.01, 'rows': []}
            frames.append(cur)
            continue
        m = ROW_RE.match(line)
        if m:
            if cur is None:        # 머리줄 없이 공 줄만 붙여 넣은 경우
                cur = {'time': None, 'count': None, 'unit': 0.01, 'rows': []}
                frames.append(cur)
            cur['rows'].append(m)
    frames = [f for f in frames if f['rows'] or f['count'] == 0]
    if not frames:
        raise ValueError('비전 출력에서 공 줄("#추적번호 번호 클래스 x= .. y= ..")을 찾지 못함')

    warnings = []
    frame = frames[-1]
    if frame['count'] is not None and len(frame['rows']) < frame['count'] and len(frames) > 1:
        frame = frames[-2]        # 마지막 프레임은 아직 쓰는 중
    if frame['count'] is not None and len(frame['rows']) != frame['count']:
        warnings.append('머리줄은 공 %d개인데 %d줄만 있음' % (frame['count'], len(frame['rows'])))

    rows = []
    for m in frame['rows']:
        x, y = float(m['x']) * frame['unit'], float(m['y']) * frame['unit']    # 비전 좌표 = {T}
        num = None if m['num'] == '-' else int(m['num'])
        tid = None if m['tid'] is None else int(m['tid'])
        rows.append((m['cls'].lower(), num, x, y, 1.0, tid, m['status'] or ''))
    state, w = _make_state(rows, frame['time'], source)
    state.complete = frame['count'] is None or len(frame['rows']) == frame['count']
    return state, warnings + w


class VisionStream:
    """비전 트래커 표준출력을 받는 대로 넣으면(feed), 새 프레임이 다 들어왔을 때만 (TableState, 경고)를 돌려준다.
    GUI가 트래커를 직접 실행할 때 쓴다 (app.VisionLink). 같은 내용이 다시 오면 None."""
    KEEP = 20000                                     # 이만큼만 남기고 앞은 버림 (최근 프레임 몇 개)
    CAMERA_RE = re.compile(r'^\[카메라\]\s*(.*)$', re.M)

    def __init__(self, source='비전 (실시간)'):
        self.source = source
        self.buf = ''
        self.camera = None                           # 트래커가 처음에 찍는 '[카메라] ...' 줄
        self.frames = 0                              # 지금까지 돌려준 프레임 수
        self._last = None

    def feed(self, text):
        self.buf += text
        if len(self.buf) > self.KEEP:
            cut = self.buf.find('\n[', len(self.buf) - self.KEEP // 2)
            if cut > 0:
                self.buf = self.buf[cut + 1:]
        done = self.buf[:self.buf.rfind('\n') + 1]   # 다 들어온 줄만 (줄 중간에서 잘리면 'y= 2'처럼 읽힘)
        cams = self.CAMERA_RE.findall(done)
        if cams:
            self.camera = cams[-1].strip()
        try:
            state, warnings = parse_vision_text(done, self.source)
        except ValueError:
            return None
        if not state.complete:                       # 첫 프레임이 아직 쓰이는 중
            return None
        sig = (state.stamp, tuple((b.key, b.cls, round(b.x, 4), round(b.y, 4), b.status) for b in state.balls))
        if sig == self._last:
            return None
        self._last = sig
        self.frames += 1
        return state, warnings


def parse_table_state(d, source=''):
    """JSON table_state ({T}, m) -> (TableState, 경고). 형식이 틀리면 ValueError."""
    if d.get('type') != 'table_state':
        raise ValueError('type이 "table_state"가 아님: %r' % d.get('type'))
    if d.get('frame', 'T') != 'T':
        raise ValueError('frame이 "T"가 아님: %r' % d.get('frame'))
    rows = []
    for i, b in enumerate(d.get('balls', [])):
        try:
            cls = str(b.get('class', b.get('id'))).lower()
            tid = b.get('track_id')
            rows.append((cls, b.get('number'), float(b['x']), float(b['y']), float(b.get('conf', 1.0)),
                         None if tid is None else int(tid)))
        except (KeyError, TypeError, ValueError):
            raise ValueError('balls[%d]에 class, x, y가 없음: %r' % (i, b))
    return _make_state(rows, d.get('stamp'), source)


def parse_any(text, source=''):
    """JSON이면 table_state, 아니면 비전 텍스트로 읽는다"""
    if text.lstrip().startswith('{'):
        return parse_table_state(json.loads(text), source)
    return parse_vision_text(text, source)


def load_state(path):
    with open(path, encoding='utf-8', errors='replace') as f:
        return parse_any(f.read(), source=path)


def random_table_state(n=8, seed=None):
    """가짜 비전 입력: 흰 공 + 번호 공 n개를 겹치지 않게 아무 데나 놓는다"""
    rng = random.Random(seed)
    classes = [tg.CUE_ID] + rng.sample([c for c in tg.CLASS_NUMBER if c != tg.CUE_ID], n)
    R, m = tg.BALL_R, 0.02
    rows, placed = [], []
    for cls in classes:
        for _ in range(500):
            x = rng.uniform(tg.CLOTH_X0 + R + m, tg.CLOTH_X1 - R - m)
            y = rng.uniform(tg.CLOTH_Y0 + R + m, tg.CLOTH_Y1 - R - m)
            if all((x - a) ** 2 + (y - b) ** 2 > (3 * R) ** 2 for a, b in placed):
                break
        placed.append((x, y))
        rows.append((cls, None, x, y, 1.0))
    state, _ = _make_state(rows, time.strftime('%H:%M:%S'), '가짜 비전 (무작위)')
    return state


# ---------------------------------------------------------------------------
# shot_command
# ---------------------------------------------------------------------------
class ShotCommand:
    """로봇에 넘기는 값: 흰 공 위치, 방향 ({T} = 2번 마커 프레임), 스트로크 레벨 1~5.
    스트로크 길이는 로봇 제어 파트가 정하므로 넣지 않는다. 레벨이 1~5 정수가 아니면 ValueError."""

    def __init__(self, cue_pos, phi_deg, stroke_level):
        self.cue_pos = (float(cue_pos[0]), float(cue_pos[1]))
        self.phi_deg = float(phi_deg)
        self.stroke_level = physics.check_level(stroke_level)

    def to_dict(self):
        return {
            'type': 'shot_command', 'frame': 'T',
            'cue_pos_m': [round(self.cue_pos[0], 4), round(self.cue_pos[1], 4)],
            'phi_deg': round(self.phi_deg, 2),
            'stroke_level': self.stroke_level,
        }

    def to_json(self, indent=2):
        """키마다 한 줄, 배열은 한 줄로 (화면과 파일에서 한눈에 보이게)"""
        d = self.to_dict()
        if indent is None:
            return json.dumps(d, ensure_ascii=False)
        pad = ' ' * indent
        return '{\n' + ',\n'.join('%s"%s": %s' % (pad, k, json.dumps(v, ensure_ascii=False))
                                  for k, v in d.items()) + '\n}'


def write_outbox(cmd, prediction=None, state=None, outbox=None, clearance=None):
    """'보내기': outbox/shot_command.json에 명령을 쓰고 (다음 모듈이 읽음),
    outbox/shot_log.jsonl에 평가용 값(보낸 시각, 비전 프레임, 목표 공, 예측 궤적, 입력 상태)과 함께 한 줄 추가
    (나중에 실제 궤적과 비교할 때 씀)."""
    outbox = outbox or OUTBOX
    os.makedirs(outbox, exist_ok=True)
    path = os.path.join(outbox, 'shot_command.json')
    with open(path, 'w', encoding='utf-8') as f:
        f.write(cmd.to_json())
    t = None
    if prediction is not None and state is not None and prediction.target_id:
        t = state.by_key.get(prediction.target_id)
    log = {'stamp': time.time(),
           'vision_time': None if state is None else state.stamp,
           'command': cmd.to_dict(),
           'target': None if t is None else {'key': t.key, 'class': t.cls, 'number': t.number,
                                             'track_id': t.track_id, 'pos_m': [round(t.x, 4), round(t.y, 4)]},
           'prediction': None if prediction is None else prediction.to_dict(),
           'table_state': None if state is None else state.to_dict(),
           'clearance': clearance}      # 흰 공 둘레 기준 칠 수 있는 phi 구간 (clearance.py). shot_command에는 넣지 않음
    with open(os.path.join(outbox, 'shot_log.jsonl'), 'a', encoding='utf-8') as f:
        f.write(json.dumps(log, ensure_ascii=False) + '\n')
    return path
