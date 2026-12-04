"""
physics.py - 샷 궤적 예측 (GUI에 그릴 간단한 모델)

가정 (전부 근사. 실제 공을 굴려 보고 아래 상수를 맞출 것):
  - 공은 일정한 감속도 ROLL_DECEL로 느려진다 (구름 마찰). 멈출 때까지 거리 = v^2 / (2 a)
  - 쿠션: 거울 반사. 쿠션에 수직인 속도 성분에만 CUSHION_E를 곱한다
  - 첫 충돌: 같은 질량, 탄성, 회전 없음(stun). 충돌 순간 두 중심을 잇는 단위벡터를 n이라 하면
        목적구 속도 = (v . n) n,   수구 속도 = v - (v . n) n        ('Cue Pose Planning' 1번 ghost ball과 같은 가정)
    cut angle = 수구 진행 방향과 n 사이 각
  - 두 번째 충돌부터는 무시한다 (충돌 뒤 두 공은 쿠션과 포켓만 본다)
  - 포켓: 공 중심이 table_geometry.POCKETS의 판정 원에 들어가면 들어간 것

방향 phi는 {T}의 x_T(2번 -> 3번 마커)에서 반시계로 잰 각 [deg]로, cue_pose.py의 phi와 같다.
천 범위 = table_geometry.CLOTH_X0..X1, CLOTH_Y0..Y1 ({T} = 2번 마커 프레임).

세기 = 스트로크 레벨 1~5 (팀 약속: GUI는 레벨만 정하고, 스트로크 길이는 로봇 제어 파트가 정한다)
  궤적 모양은 공 출발 속도 v0로만 정해지고, v0^2 = 2 a_roll d 라서 "그 레벨로 쳤을 때 굴러갈 거리 d"만 알면 된다.
  -> ROLL_DIST_BY_LEVEL 표 하나. 재는 법: 레벨마다 몇 번 쳐서 (쿠션에 안 닿게) 공이 멈춘 거리를 재 평균을 넣는다.
  지금 값은 모델로 계산한 예시 (로봇 제어 파트의 스트로크 길이를 0.10 m로 가정):
    큐 속도 v_cue = sqrt(a S) (삼각형 속도 곡선, 공은 스트로크 가운데, a = 0.09 x 레벨 [m/s^2], 11/17 추정)
    공 속도 v0 = (1 + e) v_cue (e = 0.8),  d = v0^2 / (2 a_roll) = (1 + e)^2 a S / (2 a_roll) = 0.097 m x 레벨
"""

import math

import table_geometry as tg

ROLL_DECEL = 0.15      # 구름 감속도 a_roll [m/s^2]  <- 측정 전 예시값
CUSHION_E = 0.8        # 쿠션 반발 계수 (수직 성분)  <- 측정 전 예시값

LEVEL_MIN, LEVEL_MAX = 1, 5     # 출력하는 스트로크 레벨 범위 (팀 약속)
# 레벨별로 공이 굴러갈 거리 [m] (아무것도 안 맞고 쿠션에 안 닿을 때)  <- 레벨마다 쳐서 잰 값으로 바꿀 것
ROLL_DIST_BY_LEVEL = {1: 0.097, 2: 0.194, 3: 0.292, 4: 0.389, 5: 0.486}
V_STOP = 0.003         # 이보다 느리면 멈춘 것으로 봄 [m/s]
DT = 0.001             # 적분 간격 [s]  (0.5 m/s에서 한 칸 0.5 mm)
T_MAX = 20.0           # 최대 시뮬레이션 시간 [s]
SAMPLE_EVERY = 5       # 경로 점을 몇 칸마다 저장할지


class Roll:
    """공 하나가 굴러간 결과. event = 'stop' | 'pocket' | 'hit'"""

    def __init__(self, ball_id, points, event, pocket=None, hit_id=None, at=None, vel=None):
        self.ball_id = ball_id
        self.points = points       # [(x, y), ...] {T}
        self.event = event
        self.pocket = pocket       # event == 'pocket'일 때 Pocket
        self.hit_id = hit_id       # event == 'hit'일 때 맞은 공 id
        self.at = at               # event == 'hit'일 때 충돌 순간 이 공의 중심 (= ghost ball 위치)
        self.vel = vel             # event == 'hit'일 때 충돌 직전 속도

    @property
    def end(self):
        return self.points[-1]


def check_level(level):
    """스트로크 레벨이 정수 1~5인지. 아니면 ValueError"""
    if isinstance(level, bool) or not isinstance(level, int) or not LEVEL_MIN <= level <= LEVEL_MAX:
        raise ValueError('스트로크 레벨은 %d~%d 정수: %r' % (LEVEL_MIN, LEVEL_MAX, level))
    return level


def clamp_level(level):
    """아무 숫자 -> 가장 가까운 레벨 1~5"""
    return int(min(max(round(level), LEVEL_MIN), LEVEL_MAX))


def roll_distance(level):
    """스트로크 레벨 -> 아무것도 안 맞을 때 굴러갈 거리 [m]"""
    return ROLL_DIST_BY_LEVEL[check_level(level)]


def speed_from_level(level):
    """스트로크 레벨 -> 공 출발 속도 v0 [m/s] (궤적 계산용, v0^2 = 2 a_roll d)"""
    return math.sqrt(2 * ROLL_DECEL * roll_distance(level))


class Prediction:
    def __init__(self, phi, speed, cue_before, target_id=None, cut_deg=None,
                 cue_after=None, obj_path=None):
        self.phi = phi
        self.speed = speed             # 공 출발 속도 v0 [m/s]
        self.level = None              # predict_level로 만들었으면 스트로크 레벨 (1~5)
        self.names = {}                # {공 key: 화면 이름} (describe용)
        self.cue_before = cue_before   # 수구: 처음 ~ 첫 충돌(또는 멈춤/포켓)
        self.target_id = target_id     # 처음 맞는 공 (없으면 None)
        self.cut_deg = cut_deg
        self.cue_after = cue_after     # 수구: 첫 충돌 뒤
        self.obj_path = obj_path       # 목적구: 첫 충돌 뒤

    @property
    def contact(self):
        return self.cue_before.at

    @property
    def scratch(self):
        return self.cue_before.event == 'pocket' or (
            self.cue_after is not None and self.cue_after.event == 'pocket')

    @property
    def potted(self):
        """목적구가 들어간 포켓 (없으면 None)"""
        if self.obj_path is not None and self.obj_path.event == 'pocket':
            return self.obj_path.pocket
        return None

    def describe(self, pocket_name=None):
        """결과 한 줄. pocket_name(Pocket) -> 이름: GUI가 화면 방향에 맞춘 이름을 줄 때 (없으면 Pocket.name =
        로봇 쪽에서 본 화면 기준, 로그에 남는 이름)"""
        pname = pocket_name or (lambda pk: pk.name)
        if self.cue_before.event == 'pocket':
            return '흰 공이 %s 포켓에 들어감 (스크래치)' % pname(self.cue_before.pocket)
        if self.target_id is None:
            return '아무 공도 안 맞음 (파울)'
        name = self.names.get(self.target_id, self.target_id)
        text = '%s 맞힘, ' % name
        text += ('%s 포켓 인' % pname(self.potted)) if self.potted else '포켓 실패'
        if self.cue_after is not None and self.cue_after.event == 'pocket':
            text += ', 흰 공 스크래치'
        return text

    def to_dict(self, nd=4):
        def path(r):
            return None if r is None else [[round(x, nd), round(y, nd)] for x, y in r.points]
        return {
            'phi_deg': round(self.phi, 3),
            'stroke_level': self.level,
            'roll_dist_m': None if self.level is None else roll_distance(self.level),
            'speed_mps': round(self.speed, 4),
            'target_id': self.target_id,
            'cut_deg': None if self.cut_deg is None else round(self.cut_deg, 2),
            'contact': None if self.contact is None else [round(v, nd) for v in self.contact],
            'potted': None if self.potted is None else self.potted.name,
            'scratch': self.scratch, 'summary': self.describe(),
            'cue_before': path(self.cue_before), 'cue_after': path(self.cue_after),
            'obj_path': path(self.obj_path),
        }


def _pocket_at(x, y):
    for p in tg.POCKETS:
        if math.hypot(x - p.x, y - p.y) < p.r:
            return p
    return None


def _first_contact(p0, p1, others, R):
    """p0 -> p1로 가는 동안 처음 닿는 공. 반환 (s, id, (ox, oy)), s = 0~1 비율. 없으면 None.
    |p0 + s (p1 - p0) - o| = 2R 의 작은 근."""
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    a = dx * dx + dy * dy
    if a == 0.0:
        return None
    best = None
    for oid, (ox, oy) in others.items():
        fx, fy = p0[0] - ox, p0[1] - oy
        c = fx * fx + fy * fy - (2 * R) ** 2
        if c < 0:              # 처음부터 겹쳐 있음 (붙어 있는 공): 판정하지 않음
            continue
        b = 2 * (fx * dx + fy * dy)
        disc = b * b - 4 * a * c
        if disc < 0:
            continue
        s = (-b - math.sqrt(disc)) / (2 * a)
        if 0.0 <= s <= 1.0 and (best is None or s < best[0]):
            best = (s, oid, (ox, oy))
    return best


def roll(ball_id, start, vel, others=None, R=tg.BALL_R):
    """공 하나를 굴린다. others = {id: (x, y)} 멈춰 있는 다른 공 (첫 충돌에서 멈춤)."""
    others = others or {}
    x, y = start
    vx, vy = vel
    xlo, xhi = tg.CLOTH_X0 + R, tg.CLOTH_X1 - R       # 공 중심이 갈 수 있는 범위
    ylo, yhi = tg.CLOTH_Y0 + R, tg.CLOTH_Y1 - R
    pts = [(x, y)]
    n = int(T_MAX / DT)
    for i in range(n):
        sp = math.hypot(vx, vy)
        if sp < V_STOP:
            break
        k = max(0.0, sp - ROLL_DECEL * DT) / sp
        vx, vy = vx * k, vy * k
        nx, ny = x + vx * DT, y + vy * DT

        hit = _first_contact((x, y), (nx, ny), others, R)
        if hit is not None:
            s, oid, _ = hit
            cx, cy = x + s * (nx - x), y + s * (ny - y)
            pts.append((cx, cy))
            return Roll(ball_id, pts, 'hit', hit_id=oid, at=(cx, cy), vel=(vx, vy))

        x, y = nx, ny
        pocket = _pocket_at(x, y)
        if pocket is not None:
            pts.append((x, y))
            return Roll(ball_id, pts, 'pocket', pocket=pocket)

        bounced = False
        if x < xlo:
            x, vx, bounced = 2 * xlo - x, -vx * CUSHION_E, True
        elif x > xhi:
            x, vx, bounced = 2 * xhi - x, -vx * CUSHION_E, True
        if y < ylo:
            y, vy, bounced = 2 * ylo - y, -vy * CUSHION_E, True
        elif y > yhi:
            y, vy, bounced = 2 * yhi - y, -vy * CUSHION_E, True

        if bounced or i % SAMPLE_EVERY == 0:
            pts.append((x, y))
    if pts[-1] != (x, y):
        pts.append((x, y))
    return Roll(ball_id, pts, 'stop')


def predict_shot(balls, phi, speed, cue_id=tg.CUE_ID, R=tg.BALL_R, names=None):
    """balls = {key: (x, y)} {T}, phi [deg], speed [m/s], cue_id = 칠 흰 공의 key -> Prediction"""
    pred = _predict(balls, phi, speed, cue_id, R)
    pred.names = dict(names or {})
    return pred


def _predict(balls, phi, speed, cue_id, R):
    cx, cy = balls[cue_id]
    ux, uy = math.cos(math.radians(phi)), math.sin(math.radians(phi))
    others = {k: v for k, v in balls.items() if k != cue_id}
    first = roll(cue_id, (cx, cy), (ux * speed, uy * speed), others, R)
    if first.event != 'hit':
        return Prediction(phi, speed, first)

    ox, oy = balls[first.hit_id]
    ax, ay = first.at
    d = math.hypot(ox - ax, oy - ay)
    nx, ny = (ox - ax) / d, (oy - ay) / d
    vx, vy = first.vel
    vn = vx * nx + vy * ny
    v = math.hypot(vx, vy)
    cut = math.degrees(math.acos(max(-1.0, min(1.0, vn / v))))
    cue_after = roll(cue_id, first.at, (vx - vn * nx, vy - vn * ny), None, R)
    obj_path = roll(first.hit_id, (ox, oy), (vn * nx, vn * ny), None, R)
    return Prediction(phi, speed, first, first.hit_id, cut, cue_after, obj_path)


def predict_level(balls, phi, level, cue_id=tg.CUE_ID, R=tg.BALL_R, names=None):
    """세기를 스트로크 레벨(1~5)로 받는 predict_shot"""
    pred = predict_shot(balls, phi, speed_from_level(level), cue_id, R, names)
    pred.level = level
    return pred
