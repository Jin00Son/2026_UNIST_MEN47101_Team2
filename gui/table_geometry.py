"""
table_geometry.py - 당구대와 공 치수

좌표계 {T} = 2번 마커 프레임 (비전 트래커 좌표 그대로, 단위만 m)
  원점 = 2번 마커 중심 (로봇이 볼 때 먼 쪽 오른쪽 모서리 근처)
  x_T = 2번 -> 3번 마커 (로봇이 볼 때 왼쪽으로),  y_T = 2번 -> 0번 마커 (로봇 쪽으로),  z_T = 위
  로봇 3점 보정(table_calib.py)도 같은 마커로 잡는다: p0 = 2번, p1 = 3번, p2 = 0번 마커 중심.
  그래서 비전 좌표 -> {T}는 cm -> m 말고는 바꿀 게 없고, 쿠션 위치 값이 틀려도 로봇이 겨누는 위치는 안 틀린다
  (쿠션·포켓은 GUI 궤적 예측에만 쓰임).

GUI 화면은 기본으로 로봇 쪽에서 본 그대로 그린다 (화면 아래 = 로봇 = +y_T, 화면 오른쪽 = -x_T). {T}를 180° 돌린 것.
GUI의 [보는 위치] 버튼으로 맞은편·짧은 쿠션 쪽에서 본 화면으로 돌릴 수 있다 (app.VIEWS). 좌표·출력은 그대로.
"""

import math

# ---------------------------------------------------------------------------
# 마커 (ball_tracker.py --dx --dy 와 같아야 함)
# ---------------------------------------------------------------------------
MARKER_DX = 0.507          # 2번 <-> 3번 마커 중심 거리 (x_T)
MARKER_DY = 0.448          # 2번 <-> 0번 마커 중심 거리 (y_T)
MARKERS = {2: (0.0, 0.0), 3: (MARKER_DX, 0.0), 0: (0.0, MARKER_DY), 1: (MARKER_DX, MARKER_DY)}

# ---------------------------------------------------------------------------
# 천(쿠션 안쪽)이 {T}에서 차지하는 범위 [m]
#   비전 화면에서 천과 쿠션 경계를 잰 값 (2026-11-24, vision/docs/ball_tracker_example.png, ±3 mm).
#   플래너(indydcp_example/cue_shot_demo.py TABLE_RECT)에도 같은 값이 있다. 바꾸면 같이 바꿀 것.
#   다시 재는 법: 공을 쿠션에 붙이고 비전 값을 읽는다 (R = 1.25 cm)
#     CLOTH_X0 = x - R (로봇 오른쪽 쿠션),  CLOTH_X1 = x + R (왼쪽),  CLOTH_Y0 = y - R (먼 쪽),  CLOTH_Y1 = y + R (로봇 쪽)
#   비전으로 보면 쿠션 사이가 70.5 x 37.4 cm로 줄자 실측(68.5 x 35)보다 크다 -> 비전 축척(--dx --dy) 확인할 것.
#   로봇 3점 보정에서 잰 마커 사이 거리와 MARKER_DX, MARKER_DY를 비교하면 된다.
# ---------------------------------------------------------------------------
CLOTH_X0 = -0.0995         # 로봇 오른쪽 짧은 쿠션 (x 최소)
CLOTH_X1 = 0.6055          # 로봇 왼쪽 짧은 쿠션 (x 최대)
CLOTH_Y0 = 0.0358          # 먼 쪽 긴 쿠션 (y 최소)
CLOTH_Y1 = 0.4102          # 로봇 쪽 긴 쿠션 (y 최대)
CLOTH_W = CLOTH_X1 - CLOTH_X0      # 천 가로 0.705 (줄자 0.685)
CLOTH_H = CLOTH_Y1 - CLOTH_Y0      # 천 세로 0.374 (줄자 0.35)
CLOTH_XC = (CLOTH_X0 + CLOTH_X1) / 2
CLOTH_YC = (CLOTH_Y0 + CLOTH_Y1) / 2

# ---------------------------------------------------------------------------
# 당구대 실물 치수 (줄자, 2026-11-24 사진. 그림·포켓 입구에만 씀)
# ---------------------------------------------------------------------------
TAPE_CLOTH_W = 0.685       # 천 가로 (사진 68.5)
TAPE_CLOTH_H = 0.35        # 천 세로 (사진 35)
OUTER_W = 0.745            # 바깥 틀 가로 (사진 74.5)
OUTER_H = 0.38             # 바깥 틀 세로 (사진 38)
RAIL_X = (OUTER_W - TAPE_CLOTH_W) / 2   # 왼쪽·오른쪽 틀 두께 0.030
RAIL_Y = (OUTER_H - TAPE_CLOTH_H) / 2   # 위·아래 틀 두께 0.015
RAIL_HEIGHT = 0.02         # 쿠션 높이 (사진 '깊이 2'를 쿠션 높이로 봄)  <- 확인 필요

SIDE_MOUTH = 0.07          # 사이드 포켓 입구 폭 (사진 7)
CORNER_TO_SIDE = 0.265     # 코너 포켓 쪽 쿠션 끝 ~ 사이드 포켓 입구 (사진 26.5)
# 긴 쿠션 = 코너 입구 + 26.5 + 7 + 26.5 + 코너 입구 = 68.5  ->  코너에서 쿠션이 시작하는 거리
CORNER_MOUTH = (TAPE_CLOTH_W - SIDE_MOUTH) / 2 - CORNER_TO_SIDE   # 0.0425

# ---------------------------------------------------------------------------
# 공
# ---------------------------------------------------------------------------
BALL_R = 0.0125            # 반지름 (지름 2.5 cm)  <- 확인 필요

# 비전 클래스 이름 = 비전 트래커(../vision/ball_tracker.py)의 ball_label 규칙 그대로
#   '<색>-solid'  = 색 번호 (1~7)        색 번호 (ball_tracker.COLOR_NUM): yellow 1, blue 2, red 3,
#   '<색>-stripe' = 색 번호 + 8 (9~15)                                   purple 4, orange 5, green 6, maroon 7
#   'black' = 8,  'cue' = 흰 공 (번호 없음),  '?' = 색을 못 정한 공 (번호 없음)
# 트래커는 공마다 추적 번호(#3)를 붙인다 -> GUI에서도 공 key = '#3' (messages.Ball)
CUE_ID = 'cue'
UNKNOWN_ID = '?'
CLASS_NUMBER = {
    'yellow-solid': 1, 'blue-solid': 2, 'red-solid': 3, 'purple-solid': 4,
    'orange-solid': 5, 'green-solid': 6, 'maroon-solid': 7, 'black': 8,
    'yellow-stripe': 9, 'blue-stripe': 10, 'red-stripe': 11, 'purple-stripe': 12,
    'orange-stripe': 13, 'green-stripe': 14, 'maroon-stripe': 15, 'cue': None,
}
COLOR_HEX = {
    'yellow': '#F2C12E', 'blue': '#1F5FBF', 'red': '#D7263D', 'purple': '#6A3D9A',
    'orange': '#F28C28', 'green': '#1E8449', 'maroon': '#7B241C', 'black': '#111111',
}
COLOR_KR = {
    'yellow': '노랑', 'blue': '파랑', 'red': '빨강', 'purple': '보라',
    'orange': '주황', 'green': '초록', 'maroon': '밤색', 'black': '검정',
}
UNKNOWN_COLOR = '#B4B2A9'  # '?' 또는 목록에 없는 클래스


def class_style(cls):
    """클래스 -> (화면 색, 줄무늬인가). 'red-stripe' -> ('#D7263D', True)"""
    if cls == CUE_ID:
        return '#FFFFFF', False
    color, _, kind = cls.partition('-')
    return COLOR_HEX.get(color, UNKNOWN_COLOR), kind == 'stripe'


def class_label(cls, number=None):
    """클래스 -> 화면 이름. 'red-stripe' -> '11번 빨강 줄무늬', '?' -> '미확인 공'"""
    if cls == CUE_ID:
        return '흰 공'
    if cls == UNKNOWN_ID:
        return '미확인 공'
    color, _, kind = cls.partition('-')
    name = COLOR_KR.get(color, cls) + (' 줄무늬' if kind == 'stripe' else '')
    n = number if number is not None else CLASS_NUMBER.get(cls)
    return '%d번 %s' % (n, name) if n is not None else name


# ---------------------------------------------------------------------------
# 포켓: 공 중심이 판정 원 안에 들어가면 "들어갔다"고 본다 (근사)
# ---------------------------------------------------------------------------
class Pocket:
    def __init__(self, name, x, y, r):
        self.name, self.x, self.y, self.r = name, x, y, r

    def __repr__(self):
        return 'Pocket(%s, %.4f, %.4f, r=%.4f)' % (self.name, self.x, self.y, self.r)


# 코너: 쿠션을 따라 굴러가는 공(중심이 쿠션에서 R)이 쿠션 끝(모서리에서 CORNER_MOUTH)을 지나면 들어감
CORNER_CAPTURE_R = math.hypot(CORNER_MOUTH, BALL_R)
# 사이드: 공 중심이 입구 폭에서 반지름 절반만큼 안쪽에 들어오면 들어감
SIDE_CAPTURE_R = math.hypot(SIDE_MOUTH / 2 - BALL_R / 2, BALL_R)

# 이름 = GUI 기본 화면(로봇 쪽에서 본 그림) 기준. 왼쪽 = 로봇 왼쪽 = +x_T, 아래 = 로봇 쪽 = +y_T
# (로그에는 이 이름이 남는다. 보는 위치를 바꾸면 GUI 표시만 그 화면 기준으로 부름: app.TableView.pocket_name)
X0, X1, Y0, Y1, XC = CLOTH_X0, CLOTH_X1, CLOTH_Y0, CLOTH_Y1, CLOTH_XC
POCKETS = (
    Pocket('왼쪽 아래', X1, Y1, CORNER_CAPTURE_R),
    Pocket('가운데 아래', XC, Y1, SIDE_CAPTURE_R),
    Pocket('오른쪽 아래', X0, Y1, CORNER_CAPTURE_R),
    Pocket('왼쪽 위', X1, Y0, CORNER_CAPTURE_R),
    Pocket('가운데 위', XC, Y0, SIDE_CAPTURE_R),
    Pocket('오른쪽 위', X0, Y0, CORNER_CAPTURE_R),
)


def cushion_segments():
    """쿠션 선분 [(x0, y0, x1, y1), ...] {T}. 포켓 입구 자리는 비어 있다 (그리기용)."""
    c, s = CORNER_MOUTH, SIDE_MOUTH / 2
    return [
        (X0 + c, Y1, XC - s, Y1), (XC + s, Y1, X1 - c, Y1),    # 로봇 쪽 긴 쿠션
        (X0 + c, Y0, XC - s, Y0), (XC + s, Y0, X1 - c, Y0),    # 먼 쪽 긴 쿠션
        (X0, Y0 + c, X0, Y1 - c), (X1, Y0 + c, X1, Y1 - c),    # 로봇 오른쪽, 왼쪽 짧은 쿠션
    ]


def outer_rect():
    """바깥 틀 (x_min, y_min, x_max, y_max) {T} (그리기용)"""
    return X0 - RAIL_X, Y0 - RAIL_Y, X1 + RAIL_X, Y1 + RAIL_Y


def inside_cloth(x, y, margin=0.0):
    return X0 + margin <= x <= X1 - margin and Y0 + margin <= y <= Y1 - margin
