"""
shot_select.py - 자동 샷 선택: 흰 공을 쳐서 "가장 넣기 쉬운 (목적구, 포켓)"을 계산으로 고른다.

LLM 없이 순수 기하 계산이다 (Qt·numpy도 안 씀). 결과는 GUI가 쓰는 것과 같은 (phi, 스트로크 레벨) 이다.
쓰는 가정은 physics.py와 같다: ghost ball(회전 없음, 같은 질량), 포켓 = table_geometry.POCKETS의 판정 원.

방법
  1) 포켓 창: 목적구 중심에서 쿠션에 닿지 않고 곧장 포켓 판정 원에 들어가는 출발 방향 구간 (pocket_window).
  2) 흰 공 방향 phi를 PHI_STEP 간격으로 훑는다. phi마다
       - 흰 공이 그 목적구를 "처음" 맞히는가 (가는 길에 다른 공·쿠션이 없는가)
       - 충돌 뒤 목적구가 나가는 방향(두 중심을 잇는 선)이 포켓 창 안인가
       - 목적구가 포켓까지 가는 길에 다른 공이 없는가   <- physics.py는 두 번째 충돌을 무시하므로 여기서 본다
     이 셋을 모두 만족하는 phi가 이어진 구간이 "넣을 수 있는 phi 구간"이다.
  3) 구간 가운데를 phi로 쓴다. 구간 반폭(margin) = 조준이 그만큼 틀려도 들어감 = 쉬운 정도.
     성공 확률(추정) = P(|조준 오차| < margin), 조준 오차 ~ 정규분포
       표준편차^2 = AIM_SIGMA_DEG^2 + (POS_SIGMA_M / 흰 공이 가는 거리)^2      (로봇 방향 오차 + 비전 위치 오차)
     이 두 상수는 추정값이다 (실제로 쳐 보고 맞출 것). 후보 사이의 순서는 상수에 크게 좌우되지 않는다.
  4) 세기: 필요한 굴러갈 거리 = 흰 공 거리 + 목적구 거리 / cos^2(cut) (physics.py의 감속 모델에서 바로 나옴).
     얇게 맞을수록 목적구가 느리게 나가므로, 레벨마다 "힘이 닿는 phi"만 남긴 구간을 다시 구한다 (POWER_SAFETY 만큼 여유).
     구간이 줄지 않는(0.9배 이상) 가장 낮은 레벨에서 한 단계 더 세게 치고 (LEVEL_MARGIN, 마찰 값이 불확실하므로),
     그 레벨·phi를 physics.predict_level로 확인한다 (포켓 인, 스크래치 없음).
  5) 큐 자리: 구간 가운데 방향으로 큐가 못 들어오면 (blocked), 구간 안에서 큐가 들어올 수 있는 가장 가까운 방향으로 옮긴다.
     이때 margin = 그 방향에서 구간 양 끝까지 거리 중 작은 쪽. 구간 안 어디에도 자리가 없으면 '큐 자리 없음'.
     blocked(phi, level)은 GUI가 넘겨 준다: 기본 GUI = clearance.py, 로봇 통합 GUI = 팁이 공·쿠션에 닿는지 (robot/aiming.py).

정지 상태: 공이 움직이는 중이거나 안 보이는 공이 있으면 고르지 않는다 (still_problems, StillGate).

쿠션을 쓰는 샷(뱅크)·공으로 공을 넣는 샷(콤비)은 다루지 않는다. 가장 쉬운 직접 샷만 찾는다.
각도는 모두 {T}의 x_T에서 반시계로 잰 도(deg), 위치는 {T} [m] (physics, shot_command와 같음).
"""

import math
import time

import clearance as clr
import messages as msg
import physics
import table_geometry as tg

PHI_STEP = 0.02         # phi를 훑는 간격 [deg]
MAX_CUT_DEG = 75.0      # 이보다 얇게 맞혀야 하는 샷은 버림 (목적구가 거의 안 나감)
AIM_SIGMA_DEG = 0.5     # 로봇이 치는 방향의 오차 표준편차 [deg]  <- 추정값
POS_SIGMA_M = 0.0015    # 비전 공 위치 오차 표준편차 [m]         <- 추정값
LEVEL_MARGIN = 1        # 구간이 줄지 않는 가장 낮은 레벨보다 이만큼 더 세게 (될 때만)
POWER_SAFETY = 1.1      # 레벨의 굴러갈 거리가 필요한 거리의 이 배수 이상이어야 그 레벨로 친다
KEEP_MARGIN = 0.9       # 레벨을 낮춰도 구간 반폭이 가장 넓은 레벨의 이 비율 이상이면 낮은 레벨을 쓴다
FREE_STEP = 0.25        # 구간 가운데가 막혔을 때 큐가 들어올 방향을 찾는 간격 [deg]
SCRATCH_CHECK = (0.3, 0.6, 0.9)   # 여유 구간의 이 비율만큼 틀렸을 때도 흰 공 스크래치가 없는지 확인
VERIFY_TOP = 12         # 확률이 높은 순으로 이만큼만 시뮬레이션으로 확인 (나머지는 버림)
_EPS = 1e-9

# 후보 상태 (좋은 순서)
OK, SCRATCH, WEAK, BLOCKED = 'ok', 'scratch', 'weak', 'blocked'
_STATUS_ORDER = {OK: 0, SCRATCH: 1, WEAK: 2, BLOCKED: 3}
STATUS_KR = {OK: '가능', SCRATCH: '흰 공 스크래치', WEAK: '세기 부족', BLOCKED: '큐 자리 없음'}


def _wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def _ray_hit(px, py, ux, uy, ox, oy, rr):
    """(px, py)에서 단위벡터 (ux, uy) 방향 반직선이 중심 (ox, oy), 반지름 rr 원에 처음 닿는 거리.
    안 닿거나 원이 뒤쪽이면 None. 시작점이 이미 원 안이어도 None (physics._first_contact와 같음: 따로 판정)."""
    fx, fy = ox - px, oy - py
    c = fx * fx + fy * fy - rr * rr
    if c < 0.0:
        return None
    b = fx * ux + fy * uy
    if b <= 0.0:
        return None
    disc = b * b - c
    if disc < 0.0:
        return None
    return b - math.sqrt(disc)


def _enters_pocket(px, py, ux, uy, dist, skip):
    """(px, py)에서 (ux, uy) 방향으로 dist까지 가는 동안 skip이 아닌 포켓 판정 원에 들어가나"""
    for pk in tg.POCKETS:
        if pk is skip:
            continue
        t = _ray_hit(px, py, ux, uy, pk.x, pk.y, pk.r)
        if t is not None and t < dist:
            return True
    return False


def _inside(x, y, R):
    """공 중심이 갈 수 있는 범위(쿠션에서 R 안쪽) 안인가"""
    return (tg.CLOTH_X0 + R - _EPS <= x <= tg.CLOTH_X1 - R + _EPS
            and tg.CLOTH_Y0 + R - _EPS <= y <= tg.CLOTH_Y1 - R + _EPS)


def pocket_window(obj_xy, pocket, R=tg.BALL_R, n=240):
    """목적구 중심 obj_xy에서 쿠션에 닿지 않고 곧장 pocket 판정 원에 들어가는 출발 방향 구간.
    반환 (center, lo, hi) [deg]: center = 포켓 중심 방향, lo <= hi 는 center 근처에서 이어진 값 (±180을 넘을 수 있음).
    방향 th가 구간 안인가 = lo <= center + wrap(th - center) <= hi.  갈 수 없으면 None."""
    ox, oy = obj_xy
    d = math.hypot(pocket.x - ox, pocket.y - oy)
    if d <= pocket.r:                       # 이미 판정 원 안 (포켓 입구에 걸친 공): 방향을 정할 수 없음
        return None
    alpha = math.degrees(math.asin(pocket.r / d))
    center = math.degrees(math.atan2(pocket.y - oy, pocket.x - ox))
    best, start = None, None
    for i in range(-n, n + 2):
        ok = False
        if i <= n:
            th = math.radians(center + alpha * i / n)
            ux, uy = math.cos(th), math.sin(th)
            t = _ray_hit(ox, oy, ux, uy, pocket.x, pocket.y, pocket.r)
            # 판정 원에 들어가는 점이 공이 갈 수 있는 범위 안 = 그 전에 쿠션에 안 닿음 (범위가 볼록이라 선분 전체가 안쪽)
            ok = t is not None and _inside(ox + t * ux, oy + t * uy, R)
        if ok and start is None:
            start = i
        elif not ok and start is not None:
            if best is None or (i - 1 - start) > (best[1] - best[0]):
                best = (start, i - 1)
            start = None
    if best is None or best[0] == best[1]:
        return None
    return center, center + alpha * best[0] / n, center + alpha * best[1] / n


class Shot:
    """후보 샷 하나. status = 'ok' | 'scratch' | 'weak' | 'blocked' (STATUS_KR)"""

    def __init__(self, target, label, pocket, phi, margin_deg, cut_deg, cue_dist, obj_dist, prob):
        self.id = None                  # 순위 매긴 뒤 1, 2, 3, ... (LLM·화면에서 부르는 번호)
        self.target = target            # 목적구 key ('#3')
        self.label = label              # 화면 이름 ('2번 파랑 #3')
        self.pocket = pocket            # table_geometry.Pocket
        self.phi = phi                  # 흰 공을 보낼 방향 [deg] = 넣을 수 있는 구간의 가운데
        self.margin_deg = margin_deg    # phi가 이만큼 틀려도 들어감 (구간 반폭)
        self.cut_deg = cut_deg          # 두께 (0 = 정면)
        self.cue_dist = cue_dist        # 흰 공이 목적구에 닿을 때까지 가는 거리 [m]
        self.obj_dist = obj_dist        # 목적구가 포켓 판정 원까지 가는 거리 [m]
        self.prob = prob                # 성공 확률 추정 (0~1)
        self.need_dist = cue_dist + obj_dist / max(math.cos(math.radians(cut_deg)) ** 2, 1e-6)
        self.level = None               # 고른 스트로크 레벨 (1~5)
        self.levels_ok = []             # 포켓 인 + 스크래치 없음 + 큐 자리 있음인 레벨
        self.status = None
        self.note = ''                  # 상태 설명 (막힌 이유 등)
        self.pred = None                # 고른 레벨의 physics.Prediction
        self._run = ()                  # 넣을 수 있는 phi 구간의 표본 [(i, phi, cut, 흰 공 거리, 목적구 거리), ...]

    @property
    def ok(self):
        return self.status == OK

    def describe(self, pocket_name=None):
        """한 줄 설명. pocket_name(Pocket) -> 이름: GUI가 화면 방향에 맞춘 이름을 줄 때"""
        pname = pocket_name(self.pocket) if pocket_name else self.pocket.name
        text = '%s -> %s 포켓 · φ %.1f° · 세기 %s · 두께 %.0f° · 여유 ±%.2f° · 성공 %d%%' % (
            self.label, pname, self.phi, self.level if self.level else '-', self.cut_deg,
            self.margin_deg, round(100 * self.prob))
        if self.status != OK:
            text += ' · %s%s' % (STATUS_KR[self.status], (' (%s)' % self.note) if self.note else '')
        elif self.note:
            text += ' · %s' % self.note
        return text

    def to_dict(self):
        return {
            'id': self.id, 'target': self.target, 'label': self.label, 'pocket': self.pocket.name,
            'phi_deg': round(self.phi, 2), 'stroke_level': self.level, 'levels_ok': list(self.levels_ok),
            'cut_deg': round(self.cut_deg, 1), 'margin_deg': round(self.margin_deg, 3),
            'success_prob': round(self.prob, 3),
            'cue_dist_m': round(self.cue_dist, 4), 'obj_dist_m': round(self.obj_dist, 4),
            'need_roll_m': round(self.need_dist, 4), 'status': self.status, 'note': self.note,
        }


def success_prob(margin_deg, cue_dist, aim_sigma=AIM_SIGMA_DEG, pos_sigma=POS_SIGMA_M):
    """조준 오차(정규분포)가 margin 안에 들어올 확률. 위치 오차는 흰 공이 가는 거리로 나눠 각도로 바꾼다"""
    sigma = math.hypot(aim_sigma, math.degrees(pos_sigma / max(cue_dist, 0.02)))
    if sigma <= 0.0:
        return 1.0 if margin_deg > 0.0 else 0.0
    return math.erf(margin_deg / (sigma * math.sqrt(2.0)))


def _scan_target(cue_xy, key, balls, cue_id, windows, R, step, max_cut):
    """목적구 key를 맞히는 phi를 훑는다 -> {포켓 번호: [(i, phi, cut, 흰 공 거리, 목적구 거리), ...]} (i = 칸 번호)"""
    cx, cy = cue_xy
    ox, oy = balls[key]
    d = math.hypot(ox - cx, oy - cy)
    if d <= 2 * R + _EPS:                  # 흰 공과 붙어 있는 공: 방향을 못 정함
        return {}
    if any(math.hypot(pk.x - cx, pk.y - cy) <= pk.r for pk in tg.POCKETS):
        return {}                          # 흰 공이 이미 포켓 판정 원 안: 굴리자마자 들어간 것으로 계산됨
    rest = [(x, y) for k, (x, y) in balls.items() if k != cue_id and k != key]
    # 흰 공·목적구와 겹쳐 검출된 공 (2R 안): 그쪽 반평면으로 가는 길은 막힌 것으로 본다
    near_cue = [(x - cx, y - cy) for x, y in rest if math.hypot(x - cx, y - cy) < 2 * R]
    near_obj = [(x - ox, y - oy) for x, y in rest if math.hypot(x - ox, y - oy) < 2 * R]
    beta = math.degrees(math.asin(min(1.0, 2 * R / d)))
    phic = math.degrees(math.atan2(oy - cy, ox - cx))
    n = int(math.ceil(beta / step))
    out = {}
    for i in range(-n, n + 1):
        phi = phic + i * step
        ux, uy = math.cos(math.radians(phi)), math.sin(math.radians(phi))
        s = _ray_hit(cx, cy, ux, uy, ox, oy, 2 * R)
        if s is None:
            continue
        if any(dx * ux + dy * uy > 0.0 for dx, dy in near_cue):
            continue
        blocked = False
        for bx, by in rest:                 # 다른 공을 먼저 맞히나
            t = _ray_hit(cx, cy, ux, uy, bx, by, 2 * R)
            if t is not None and t < s:
                blocked = True
                break
        if blocked:
            continue
        gx, gy = cx + s * ux, cy + s * uy   # ghost ball (충돌 순간 흰 공 중심)
        if not _inside(gx, gy, R):          # 목적구에 닿기 전에 쿠션에 닿음
            continue
        if _enters_pocket(cx, cy, ux, uy, s, None):      # 목적구에 닿기 전에 흰 공이 포켓에 들어감
            continue
        vx, vy = (ox - gx) / (2 * R), (oy - gy) / (2 * R)     # 목적구가 나가는 방향
        th = math.degrees(math.atan2(vy, vx))
        cut = abs(_wrap(th - phi))
        if cut > max_cut:
            continue
        for pi, win in windows.items():
            center, lo, hi = win
            if not lo <= center + _wrap(th - center) <= hi:
                continue
            pk = tg.POCKETS[pi]
            t_in = _ray_hit(ox, oy, vx, vy, pk.x, pk.y, pk.r)
            if t_in is None:
                continue
            if any(dx * vx + dy * vy > 0.0 for dx, dy in near_obj):
                continue
            if _enters_pocket(ox, oy, vx, vy, t_in, pk):      # 가는 길에 다른 포켓에 먼저 들어감
                continue
            clear = True
            for bx, by in rest:             # 목적구가 포켓까지 가는 길에 다른 공
                t = _ray_hit(ox, oy, vx, vy, bx, by, 2 * R)
                if t is not None and t <= t_in:
                    clear = False
                    break
            if clear:
                out.setdefault(pi, []).append((i, phi, cut, s, t_in))
    return out


def _best_run(samples):
    """이어진 칸(i가 연속)끼리 묶어 가장 긴 구간의 표본 목록 (없으면 [])"""
    if not samples:
        return []
    best, run = [], [samples[0]]
    for smp in samples[1:] + [None]:
        if smp is not None and smp[0] == run[-1][0] + 1:
            run.append(smp)
            continue
        if len(run) > len(best):
            best = run
        run = [smp]
    return best


def _need_dist(smp):
    """표본 하나에서 필요한 굴러갈 거리 [m] = 흰 공 거리 + 목적구 거리 / cos^2(cut)"""
    _, _, cut, s, t_in = smp
    return s + t_in / max(math.cos(math.radians(cut)) ** 2, 1e-6)


def _window(run, step):
    """표본 목록 -> (가운데 phi, 반폭, 가운데 표본)"""
    mid = run[len(run) // 2]
    return (run[0][1] + run[-1][1]) / 2.0, max((run[-1][1] - run[0][1]) / 2.0, step / 2.0), mid


def default_blocked(state, cue_key):
    """큐가 들어올 자리(흰 공 뒤쪽 통로) 검사 = 기본 GUI와 같은 규칙 (clearance.py, 세기 레벨별 거리).
    반환: blocked(phi, level) -> (막혔나, 이유)"""
    cue = state.by_key[cue_key]
    others = [(b.x, b.y, b.label) for b in state.balls if b.key != cue_key]

    def blocked(phi, level):
        return clr.blocked_phi((cue.x, cue.y), others, phi, radius=clr.back_dist(level))
    return blocked


def _matches(ball, tokens):
    """공이 조건 중 하나에 맞나. 조건: 공 번호(5, '5'), key('#3'), 클래스('red-solid'), 'solid'/'stripe', 색('red')"""
    color, _, kind = ball.cls.partition('-')
    for tok in tokens:
        t = str(tok).strip().lower()
        if not t:
            continue
        if t.isdigit():
            if ball.number is not None and int(t) == ball.number:
                return True
        elif t in (ball.key.lower(), ball.cls, color) or (kind and t == kind):
            return True
    return False


def _free_phi(run, lv, blocked, step):
    """구간(run) 안에서 큐가 들어올 수 있는 phi 중 가운데에 가장 가까운 것 -> (phi, margin, 표본, 막힌 이유).
    가운데가 비어 있으면 그대로 (margin = 반폭). 구간 안 어디에도 자리가 없으면 phi = None"""
    lo, hi = run[0][1], run[-1][1]
    center = (lo + hi) / 2.0
    half = max((hi - lo) / 2.0, step / 2.0)
    is_blocked, why = blocked(center, lv) if blocked else (False, None)
    if not is_blocked:
        return center, half, run[len(run) // 2], None
    k = 1
    while k * FREE_STEP < half:
        for phi in (center + k * FREE_STEP, center - k * FREE_STEP):
            if not blocked(phi, lv)[0]:
                smp = run[min(len(run) - 1, max(0, int(round((phi - lo) / step))))]
                return phi, min(phi - lo, hi - phi), smp, None
        k += 1
    return None, half, run[len(run) // 2], why


def _pick_level(shot, balls, cue_id, blocked, level_margin, step, aim_sigma, pos_sigma):
    """레벨마다 힘이 닿는 phi 구간을 구해 시뮬레이션으로 확인하고, shot의 phi / margin / level / status를 정한다"""
    rows = []                               # (등급, 레벨, phi, margin, 표본, 예측, 막힌 이유)
    for lv in range(physics.LEVEL_MIN, physics.LEVEL_MAX + 1):
        reach = physics.roll_distance(lv) / POWER_SAFETY
        run = _best_run([smp for smp in shot._run if _need_dist(smp) <= reach])
        if not run:
            continue
        phi, margin, mid, why = _free_phi(run, lv, blocked, step)
        tier = 0
        if phi is None:                     # 큐 자리가 없음: 구간 가운데로 남겨 둠
            phi, tier = (run[0][1] + run[-1][1]) / 2.0, 1
        pred = physics.predict_level(balls, phi, lv, cue_id=cue_id)
        if pred.target_id != shot.target or pred.potted is not shot.pocket:
            continue
        if pred.scratch:
            tier = 2
        rows.append((tier, lv, phi, margin, mid, pred, why))

    if not rows:
        reach = physics.roll_distance(physics.LEVEL_MAX) / POWER_SAFETY
        if any(_need_dist(smp) <= reach for smp in shot._run):
            return False                    # 힘은 닿는데 시뮬레이션에서 안 들어감: 후보에서 뺌
        # 어느 레벨도 힘이 안 닿음: 가장 센 레벨로 남겨 둠 (큐 자리가 있는 방향으로)
        shot.level, shot.status = physics.LEVEL_MAX, WEAK
        shot.note = '%.2f m 굴러야 하는데 레벨 %d은 %.2f m' % (
            shot.need_dist, physics.LEVEL_MAX, physics.roll_distance(physics.LEVEL_MAX))
        phi, margin, mid, why = _free_phi(shot._run, shot.level, blocked, step)
        if phi is None:
            shot.status, shot.note = BLOCKED, why or ''
            return True
        shot.phi, shot.margin_deg = _wrap(phi), margin
        _, _, shot.cut_deg, shot.cue_dist, shot.obj_dist = mid
        shot.prob = success_prob(margin, shot.cue_dist, aim_sigma, pos_sigma)
        return True
    best_tier = min(r[0] for r in rows)
    tier_rows = [r for r in rows if r[0] == best_tier]
    widest = max(r[3] for r in tier_rows)
    good = [r for r in tier_rows if r[3] >= KEEP_MARGIN * widest]      # 레벨 순서
    by_level = {r[1]: r for r in good}
    pick = by_level.get(good[0][1] + level_margin, good[0])
    _, shot.level, phi, shot.margin_deg, mid, shot.pred, why = pick
    shot.phi = _wrap(phi)
    _, _, shot.cut_deg, shot.cue_dist, shot.obj_dist = mid
    shot.need_dist = _need_dist(mid)
    shot.prob = success_prob(shot.margin_deg, shot.cue_dist, aim_sigma, pos_sigma)
    shot.levels_ok = [r[1] for r in rows if r[0] == 0]
    shot.status = (OK, BLOCKED, SCRATCH)[best_tier]
    shot.note = (why or '') if best_tier == 1 else ''
    if best_tier == 0:
        # 가운데에서는 스크래치가 없어도 조준이 조금 틀리면 흰 공이 포켓에 들어갈 수 있다: 여유 구간 양쪽을 확인해
        # 스크래치가 나는 쪽이 있으면 여유를 그 안쪽으로 줄인다. 조금만 틀려도 스크래치면 스크래치 샷으로 본다.
        safe = 0.0
        for frac in SCRATCH_CHECK:
            if any(physics.predict_level(balls, phi + sign * frac * shot.margin_deg, shot.level,
                                         cue_id=cue_id).scratch for sign in (1, -1)):
                break
            safe = frac
        if safe == 0.0:
            shot.status, shot.levels_ok = SCRATCH, []
        elif safe < SCRATCH_CHECK[-1]:
            shot.margin_deg *= safe
            shot.note = '조준이 더 틀리면 흰 공 스크래치'
        shot.prob = success_prob(shot.margin_deg, shot.cue_dist, aim_sigma, pos_sigma)
    return True


def rank_shots(state, cue_key=None, blocked=None, only=None, exclude=None, step=PHI_STEP,
               max_cut=MAX_CUT_DEG, aim_sigma=AIM_SIGMA_DEG, pos_sigma=POS_SIGMA_M,
               level_margin=LEVEL_MARGIN, verify_top=VERIFY_TOP):
    """state(messages.TableState)에서 직접 넣을 수 있는 샷을 쉬운 순서로 -> [Shot, ...] (id = 1, 2, ...).
    cue_key: 칠 흰 공 (기본: 첫 번째 흰 공).  blocked(phi, level) -> (막혔나, 이유): 큐 자리 검사 (기본: clearance.py).
    only / exclude: 목적구 조건 (공 번호, key, 클래스, 'solid'/'stripe', 색). 맨 앞이 가장 쉬운 샷."""
    if cue_key is None:
        cue_key = state.cue_keys[0] if state.cue_keys else None
    if cue_key is None or cue_key not in state.by_key:
        return []
    if blocked is None:
        blocked = default_blocked(state, cue_key)
    balls, _ = state.physics_positions()
    R = tg.BALL_R
    cue_xy = balls[cue_key]
    labels = state.labels()

    shots = []
    for b in state.balls:
        if b.key == cue_key or b.is_cue:
            continue
        if only and not _matches(b, only):
            continue
        if exclude and _matches(b, exclude):
            continue
        windows = {}
        for pi, pk in enumerate(tg.POCKETS):
            win = pocket_window(balls[b.key], pk, R)
            if win is not None:
                windows[pi] = win
        if not windows:
            continue
        for pi, samples in _scan_target(cue_xy, b.key, balls, cue_key, windows, R, step, max_cut).items():
            run = _best_run(samples)
            phi, margin, mid = _window(run, step)
            _, _, cut, s, t_in = mid
            shot = Shot(b.key, labels[b.key], tg.POCKETS[pi], _wrap(phi), margin, cut, s, t_in,
                        success_prob(margin, s, aim_sigma, pos_sigma))
            shot._run = run
            shots.append(shot)

    shots.sort(key=lambda sh: -sh.prob)
    shots = shots[:verify_top]
    shots = [sh for sh in shots
             if _pick_level(sh, balls, cue_key, blocked, level_margin, step, aim_sigma, pos_sigma)]
    shots.sort(key=lambda sh: (_STATUS_ORDER[sh.status], -sh.prob))
    for i, sh in enumerate(shots):
        sh.id = i + 1
    return shots


def best_shot(state, **kw):
    """가장 쉬운 '가능' 샷 (없으면 None)"""
    for sh in rank_shots(state, **kw):
        if sh.ok:
            return sh
    return None


def command_for(state, shot, cue_key=None):
    """Shot -> messages.ShotCommand (GUI의 MainWindow.command와 같은 값: 흰 공 원본 위치, phi, 레벨)"""
    cue = state.by_key[cue_key or state.cue_keys[0]]
    return msg.ShotCommand((cue.x, cue.y), shot.phi, shot.level)


# ---------------------------------------------------------------------------
# 정지 상태 판정
# ---------------------------------------------------------------------------
def still_problems(state):
    """이 프레임으로 샷을 정하면 안 되는 이유 목록 (비어 있으면 정지 상태로 봄)"""
    out = []
    if not state.complete:
        out.append('프레임이 덜 들어옴')
    if not state.has_cue:
        out.append('흰 공이 없음')
    moving = [b.label for b in state.balls if b.status == '이동']
    lost = [b.label for b in state.balls if b.status == '미검출']
    if moving:
        out.append('움직이는 중: %s' % ', '.join(moving))
    if lost:
        out.append('안 보이는 공 (이전 위치 유지): %s' % ', '.join(lost))
    return out


def moved(state, ref, tol=0.005):
    """두 프레임 사이에 공이 움직였나: 공 구성이 다르거나, 어느 공이든 tol [m] 넘게 옮겨졌으면 True"""
    a = {b.key: (b.x, b.y) for b in state.balls}
    b = {b.key: (b.x, b.y) for b in ref.balls}
    return a.keys() != b.keys() or any(math.hypot(x - b[k][0], y - b[k][1]) > tol for k, (x, y) in a.items())


class StillGate:
    """실시간 프레임을 차례로 넣으면(feed) 공이 모두 멈췄을 때 True.
    조건: 연속 frames개 이상의 프레임이 seconds 초 이상에 걸쳐, 공 구성이 같고, 모든 공이 처음 자리에서 tol [m] 안에
    있고, still_problems가 없음. 트래커의 '이동' 표시는 천천히 구르는 공(프레임당 1 mm 미만)을 놓치고 0.5초마다 한 장만
    보내므로, 표시만 믿지 않고 위치를 직접 비교한다. tol 2.5 mm = 멈춘 공의 검출 흔들림(0.8~1.7 mm)보다 조금 큼."""

    def __init__(self, frames=3, seconds=1.0, tol=0.0025):
        self.frames, self.seconds, self.tol = frames, seconds, tol
        self._ref, self._count, self._since = None, 0, 0.0

    def reset(self):
        self._ref, self._count = None, 0

    def feed(self, state, now=None):
        now = time.monotonic() if now is None else now
        if still_problems(state):
            self.reset()
            return False
        here = {b.key: (b.x, b.y) for b in state.balls}
        same = (self._ref is not None and here.keys() == self._ref.keys() and all(
            math.hypot(x - self._ref[k][0], y - self._ref[k][1]) <= self.tol for k, (x, y) in here.items()))
        if same:
            self._count += 1
        else:
            self._ref, self._count, self._since = here, 1, now
        return self._count >= self.frames and now - self._since >= self.seconds
