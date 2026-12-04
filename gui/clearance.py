"""
clearance.py - 흰 공 뒤쪽 통로(큐가 출발하는 거리까지)가 비어 있는가 (칠 수 있는 각도 / 없는 각도)

로봇 큐는 흰 공 '뒤쪽'(치는 방향 phi의 반대, psi = phi + 180)에서 들어온다. 그래서 뒤쪽 psi 방향에 장애물이 있으면
그 phi는 칠 수 없다 (공이 있는 쪽으로 치는 것이 아니라, 공이 있는 쪽의 반대로 치는 것이 막힌다).
흰 공은 중심 한 점으로 보고, 다른 공과 쿠션은 부피가 있는 것으로 본다 (큐 두께는 고려하지 않는다).
큐는 흰 공 뒤 최소 CLEAR_R(10 cm), 세기에 따라 더 먼 곳(back_dist: 레벨별 BACK_DIST_BY_LEVEL)에서 출발한다. 그래서 흰 공 중심에서
psi 방향으로 쏜 반직선이 그 거리 radius **미만**에서 아래 둘 중 하나에 닿으면 막힌 것이다 (정확히 radius 거리는 칠 수 있다:
10 cm 출발이면 9 cm 는 못 치고 10 cm 는 침). 모든 함수의 radius 기본값은 최솟값 CLEAR_R 이고, GUI는 back_dist(레벨)을 넘긴다.
  1) 공: 다른 공 = 반지름 BALL_R 인 원판. 공 표면이 CLEAR_R 안에 닿으면 된다 (중심이 원 밖이어도 공이 걸치면 막힘).
         반직선이 원판과 처음 만나는 거리 t <= CLEAR_R (t = d cos(a) - sqrt(R^2 - (d sin a)^2), a = 공 방향과 phi의 차).
         흰 공이 이미 다른 공과 겹쳐 있으면 (d < BALL_R) 그 공이 있는 쪽 반평면이 모두 막힘.
  2) 당구판 밖: 직사각형 천(CLOTH_X0..X1, Y0..Y1) 가장자리까지 거리. 쿠션의 두께는 면 바깥쪽에 있어 닿는 거리는 같다.
         **판을 벗어나는 방향은 모두 막힘 - 포켓 입구 쪽도 판 밖이므로 막힌다.**

각도는 모두 {T}의 x_T(2번 -> 3번 마커)에서 반시계로 잰 도(deg), 위치는 {T} [m] (physics, shot_command와 같음).
Qt를 쓰지 않는 순수 계산이다.
"""

import math

import table_geometry as tg

CLEAR_R = 0.10          # 큐가 흰 공 뒤 최소 이만큼은 떨어져서 출발한다 = 검사 거리의 최솟값 [m]
# 세기 레벨별 검사 거리 [m]: 큐가 흰 공 뒤 이 거리에서 출발한다고 보고, 흰 공에서 거기까지의 뒤쪽 통로가 비어 있어야 친다.
# 세기가 클수록 뒤로 더 빼서 출발.  <- 임시값. 로봇 제어 파트의 실제 스트로크(큐 시작 거리)로 바꿀 것
BACK_DIST_BY_LEVEL = {1: 0.10, 2: 0.15, 3: 0.20, 4: 0.25, 5: 0.30}
STEP = 0.5              # 구간을 나눌 때 각도 간격 [deg] (GUI 방향키 한 칸과 같음)
_EPS = 1e-9


def back_dist(level=None):
    """세기 레벨 -> 큐가 출발하는 뒤쪽 거리 = 검사 거리 [m]. 레벨이 없으면 최솟값 CLEAR_R"""
    if level is None:
        return CLEAR_R
    return BACK_DIST_BY_LEVEL[int(min(max(round(level), 1), max(BACK_DIST_BY_LEVEL)))]


def wrap(a):
    """각도 -> [-180, 180)"""
    return ((a + 180.0) % 360.0) - 180.0


def _wall_dist(cue_xy, psi_deg):
    """cue에서 psi 방향 반직선이 처음 만나는 쿠션까지 거리 [m] (없으면 None)"""
    cx, cy = cue_xy
    ux, uy = math.cos(math.radians(psi_deg)), math.sin(math.radians(psi_deg))
    best = None
    for x0, y0, x1, y1 in tg.cushion_segments():
        ex, ey = x1 - x0, y1 - y0
        den = ux * ey - uy * ex                      # u x e
        if abs(den) < 1e-12:                         # 평행
            continue
        wx, wy = x0 - cx, y0 - cy
        t = (wx * ey - wy * ex) / den                # 반직선 위 거리
        s = (wx * uy - wy * ux) / den                # 선분 위 위치 0..1
        if t >= 0.0 and -_EPS <= s <= 1.0 + _EPS and (best is None or t < best):
            best = t
    return best


def back_dir(phi_deg):
    """칠 방향 phi -> 큐가 들어오는 뒤쪽 방향 psi"""
    return wrap(phi_deg + 180.0)


def _edge_dist(cue_xy, psi_deg):
    """cue에서 psi 방향 반직선이 당구판(천 직사각형 CLOTH_X0..X1, Y0..Y1)을 벗어나는 거리 [m].
    포켓 입구 자리도 판 가장자리로 본다. cue가 이미 판 밖이면 0"""
    x, y = cue_xy
    if not tg.inside_cloth(x, y):
        return 0.0
    ux, uy = math.cos(math.radians(psi_deg)), math.sin(math.radians(psi_deg))
    ts = []
    if ux > 1e-12:
        ts.append((tg.CLOTH_X1 - x) / ux)
    elif ux < -1e-12:
        ts.append((tg.CLOTH_X0 - x) / ux)
    if uy > 1e-12:
        ts.append((tg.CLOTH_Y1 - y) / uy)
    elif uy < -1e-12:
        ts.append((tg.CLOTH_Y0 - y) / uy)
    return min(ts)


def blocked_dir(cue_xy, others, psi_deg, radius=CLEAR_R):
    """psi 방향(흰 공에서 본 그 방향)에 공이나 쿠션이 CLEAR_R 안에 있나 -> (있나, 이유 or None).
    others = [(x, y, 이름), ...] 흰 공 말고 다른 공들. 이유는 가장 가까운 것."""
    cx, cy = cue_xy
    R = tg.BALL_R
    hits = []                                        # (표면까지 거리, 이유)
    for x, y, name in others:
        d = math.hypot(x - cx, y - cy)
        if d == 0.0 or d - R >= radius - _EPS:       # 표면까지 CLEAR_R 이상 (또는 같은 자리라 방향이 없음)
            continue
        a = math.radians(wrap(psi_deg - math.degrees(math.atan2(y - cy, x - cx))))
        if abs(a) >= math.pi / 2:                    # 공이 반대쪽
            continue
        perp = d * math.sin(abs(a))
        if perp > R + _EPS:                          # 반직선이 공을 비켜 감
            continue
        t = max(0.0, d * math.cos(a) - math.sqrt(max(0.0, R * R - perp * perp)))   # 공 표면까지 거리
        if t < radius - _EPS:                        # CLEAR_R 미만만 막힘 (정확히 CLEAR_R 는 칠 수 있음)
            hits.append((t, '뒤쪽 %.1f cm에 %s' % (100 * t, name)))
    w = _edge_dist(cue_xy, psi_deg)                  # 당구판(직사각형)을 벗어나는 거리: 판 밖은 막힘
    if w < radius - _EPS:
        seg = _wall_dist(cue_xy, psi_deg)            # 쿠션 선분에 닿으면 '쿠션', 포켓 입구로 나가면 '포켓 쪽 판 가장자리'
        kind = '쿠션' if seg is not None and seg <= w + 1e-6 else '포켓 쪽 판 가장자리'
        hits.append((w, '뒤쪽 %.1f cm에 %s' % (100 * w, kind)))
    if not hits:
        return False, None
    return True, min(hits)[1]


def blocked_phi(cue_xy, others, phi_deg, radius=CLEAR_R):
    """칠 방향 phi를 칠 수 없나 (큐가 들어오는 뒤쪽 psi = phi + 180 이 막혔나) -> (막혔나, 이유 or None)"""
    return blocked_dir(cue_xy, others, back_dir(phi_deg), radius)


def phi_intervals(cue_xy, others, step=STEP, radius=CLEAR_R):
    """phi(치는 방향) 전체를 step 간격으로 훑어 같은 상태끼리 합친 구간 [(시작, 끝, 칠 수 있나), ...].
    한 바퀴를 빈틈·겹침 없이 덮는다 (구간 i의 끝 = 구간 i+1의 시작, 360도 차이는 같은 각도로 봄. 폭의 합 = 360).
    -180/180 선에서 같은 상태가 이어지면 하나로 합치므로 첫 구간의 끝이 180을 넘을 수 있다
    (예: (170, 190, False) = 170~180 + -180~-170)."""
    n = int(round(360.0 / step))
    ok = [not blocked_phi(cue_xy, others, -180.0 + k * step, radius)[0] for k in range(n)]
    out = []
    start = 0
    for k in range(1, n + 1):
        if k == n or ok[k] != ok[start]:
            out.append([-180.0 + start * step, -180.0 + k * step, ok[start]])
            start = k
    if len(out) > 1 and out[0][2] == out[-1][2]:    # 180도 선에서 끊기지 않게 마지막 + 첫 구간을 하나로
        last = out.pop()
        out[0] = [last[0], out[0][1] + 360.0, last[2]]
    return [tuple(r) for r in out]


def free_ranges(intervals):
    """칠 수 있는 구간만 [[시작, 끝], ...] (로그용, 소수 둘째 자리)"""
    return [[round(a, 2), round(b, 2)] for a, b, ok in intervals if ok]


def next_free_phi(cue_xy, others, phi, direction, step=STEP, radius=CLEAR_R):
    """phi에서 direction(+1 = 반시계, -1 = 시계) 쪽으로 step씩 가면서 처음 만나는 칠 수 있는 phi.
    한 바퀴를 다 돌아도 없으면 None"""
    for k in range(1, int(round(360.0 / step)) + 1):
        cand = wrap(phi + direction * k * step)
        if not blocked_phi(cue_xy, others, cand, radius)[0]:
            return cand
    return None
