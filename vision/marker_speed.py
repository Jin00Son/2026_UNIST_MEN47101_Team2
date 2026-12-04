#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
marker_speed.py: 로봇에 붙인 ArUco 마커(기본 4번)를 추적해 샷 한 번의 속도 분포를 측정 (단독 실행 파일)

필요한 것: 이 파일 + camera_params.json (같은 폴더, vision/ 폴더, 또는 --params)
패키지: numpy, opencv-python (+ 그래프용 matplotlib. 없으면 CSV만 저장)

  python marker_speed.py --dev "USB Camera"   # 추적 시작 → 로봇 샷 → 움직임이 끝나면 자동 종료 → 그래프
  python marker_speed.py --dev 1 --manual     # 자동 종료 없이 q 로 끝냄
  python marker_speed.py --video marker_logs/20261130_153000.avi   # 저장한 영상 다시 분석 (--save-video 로 녹화했을 때)
  python marker_speed.py --list-cams

순서
  1) 실행 → 창에 테이블 마커 0~3과 로봇 마커가 보이는지 확인 (창 맨 위 줄)
  2) 시스템(GUI)에서 샷을 보냄 → 로봇이 움직임
  3) 마커가 --thr cm/s 보다 빨리 움직였다가 --still 초 동안 멈추면 자동 종료 (q / ESC / Ctrl+C 로도 끝남)
  4) marker_logs/<시각>.csv (프레임별 t, x, y, vx, vy, speed), <시각>_speed.png 저장, 그래프 창

※ 카메라는 한 프로그램만 열 수 있음. 비전 트래커(GUI [비전 시작])가 같은 카메라를 쓰고 있으면
  조준을 끝낸 뒤 GUI에서 [비전 멈춤] → 이 프로그램 실행 → GUI에서 Enter(보내기) 순서로.

좌표  {T}: 원점 = 2번 마커 중심, x = 2→3번, y = 2→0번, 단위 cm (ball_tracker.py와 같은 좌표, 같은 --dx --dy)
위치  카메라에서 로봇 마커 중심으로 가는 광선과 평면 z = --marker-z 의 교점 (기본 0 = 테이블 면에 사영).
      마커가 실제로 테이블 면보다 h cm 위에 있으면 --marker-z h 를 주면 그 높이에서의 실제 위치·속도가 나옴
      (z = 0 사영은 위치·속도가 카메라높이/(카메라높이 - h) 배 커짐)
테이블 자세  카메라 고정으로 보고 0~3번 마커 중심의 중앙값으로 계산 (로봇 팔이 중간에 마커를 가려도 됨)
속도  앞뒤 --win 프레임 위치를 시각에 대해 직선 맞춤한 기울기. 시각은 프레임을 받은 실제 시각
움직임 구간  속도가 --thr 넘는 연속 구간 중 최고 속도를 포함한 구간 → 시작·끝·최고/평균 속도·이동 거리
"""
import argparse
import csv
import json
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
IS_WIN = sys.platform.startswith("win")
WIN = "marker speed"
TABLE_IDS = (0, 1, 2, 3)


def args():
    p = argparse.ArgumentParser(description="로봇 ArUco 마커 속도 분포 측정")
    p.add_argument("--dev", default="0" if IS_WIN else "/dev/video0",
                   help="카메라: 번호(0, 1, ...), Windows는 이름 일부도 (pygrabber 필요), Linux는 /dev/videoN")
    p.add_argument("--list-cams", action="store_true", help="카메라 목록 출력 후 종료")
    p.add_argument("--video", help="카메라 대신 저장한 영상을 분석")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--params", help="camera_params.json (기본: 이 파일 옆, vision/, 현재 폴더 순으로 찾음)")
    p.add_argument("--id", type=int, default=4, help="로봇에 붙인 마커 ID")
    p.add_argument("--marker-z", type=float, default=0.0, help="로봇 마커 높이 cm (테이블 면 기준). 0 = 테이블 면에 사영")
    p.add_argument("--dx", type=float, default=50.7, help="2번↔3번 마커 중심 거리 cm (x축)")
    p.add_argument("--dy", type=float, default=44.8, help="2번↔0번 마커 중심 거리 cm (y축)")
    p.add_argument("--win", type=int, default=2, help="속도 계산: 앞뒤 프레임 수 (2 → 5프레임 직선 맞춤)")
    p.add_argument("--thr", type=float, default=2.0, help="움직임 판정 속도 cm/s")
    p.add_argument("--still", type=float, default=1.0, help="움직인 뒤 이만큼(초) 멈추면 자동 종료")
    p.add_argument("--max-time", type=float, default=60.0, help="최대 측정 시간 (초)")
    p.add_argument("--manual", action="store_true", help="자동 종료 끄기 (q 로 끝냄)")
    p.add_argument("--save-video", action="store_true", help="원본 영상도 저장 (나중에 --video 로 다시 분석)")
    p.add_argument("--out", default=os.path.join(HERE, "marker_logs"))
    p.add_argument("--no-show", action="store_true", help="창 없이 (그래프는 PNG로만)")
    return p.parse_args()


# ------------------------------------------------------------------ 카메라
def camera_names():
    if not IS_WIN:
        return None
    try:
        from pygrabber.dshow_graph import FilterGraph
        return list(FilterGraph().get_input_devices())
    except Exception:
        return None


def list_cams():
    names = camera_names()
    if names is not None:
        for i, n in enumerate(names):
            print(f"  --dev {i}   {n}")
        return
    for i in range(6):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW if IS_WIN else cv2.CAP_V4L2)
        ok = cap.isOpened() and cap.read()[0]
        cap.release()
        print(f"  --dev {i}   {'열림' if ok else '없음 / 사용 중'}")


def open_camera(a):
    dev = str(a.dev)
    fcc = cv2.VideoWriter_fourcc(*"MJPG")
    if os.path.isfile(dev):                             # 시험용: 영상 파일을 카메라처럼
        return cv2.VideoCapture(dev), True
    if IS_WIN:
        if dev.isdigit():
            idx = int(dev)
        else:
            names = camera_names()
            if names is None:
                sys.exit(f"[오류] --dev {dev}: 번호로 주세요 (이름으로 고르려면 pip install pygrabber)")
            hits = [i for i, n in enumerate(names) if dev.lower() in n.lower()]
            if len(hits) != 1:
                sys.exit(f"[오류] --dev {dev}: 맞는 카메라 {len(hits)}개 → --list-cams 로 번호 확인")
            idx = hits[0]
        # DirectShow는 열 때 FOURCC·해상도를 같이 줘야 MJPG로 열림 (안 그러면 1280x720에서 느림)
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW, [cv2.CAP_PROP_FOURCC, fcc,
                                                    cv2.CAP_PROP_FRAME_WIDTH, a.width,
                                                    cv2.CAP_PROP_FRAME_HEIGHT, a.height])
    else:
        cap = cv2.VideoCapture(int(dev) if dev.isdigit() else dev, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, fcc)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a.height)
    if not cap.isOpened():
        sys.exit(f"[오류] 카메라 열기 실패: {dev} (비전 트래커·카메라 앱 등이 쓰는 중인지, --list-cams 로 번호 확인)")
    return cap, False


# ------------------------------------------------------------------ 마커 → {T} 좌표
class Table:
    def __init__(self, params, dx, dy):
        with open(params, encoding="utf-8") as f:
            cp = json.load(f)
        self.K = np.array(cp["mtx"], float)
        self.D = np.array(cp["dist_k1_k2_p1_p2_k3"], float)
        self.size = tuple(cp["image_size_wh"])
        self.world = {2: (0.0, 0.0), 3: (dx, 0.0), 0: (0.0, dy), 1: (dx, dy)}
        d = cv2.aruco
        prm = d.DetectorParameters()
        prm.cornerRefinementMethod = d.CORNER_REFINE_SUBPIX
        self.det = d.ArucoDetector(d.getPredefinedDictionary(d.DICT_4X4_50), prm)
        self.R = self.C = None
        self.err = None

    def detect(self, frame):
        """→ {id: 정규화 좌표 중심} (같은 ID가 둘 이상이면 뺌), 그림용 (corners, ids)"""
        corners, ids, _ = self.det.detectMarkers(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        out = {}
        if ids is not None:
            flat = ids.ravel()
            for c, i in zip(corners, flat):
                if (flat == i).sum() == 1:
                    out[int(i)] = self._center_norm(c)
        return out, (corners, ids)

    def _center_norm(self, c):
        """마커 중심 = 왜곡 보정한 정규화 좌표에서 대각선 교점 (ball_tracker.py와 같은 방법)"""
        u = cv2.undistortPoints(c.reshape(-1, 1, 2), self.K, self.D).reshape(4, 2)
        a, b, c2, d2 = u
        t = np.linalg.solve(np.array([c2 - a, -(d2 - b)]).T, b - a)[0]
        return a + t * (c2 - a)

    def solve(self, obs):
        """obs = {0: [중심, ...], ...} → 중앙값으로 자세 한 번. 성공하면 True"""
        if any(not obs[i] for i in TABLE_IDS):
            return False
        order = [2, 3, 0, 1]
        obj = np.array([[*self.world[i], 0.0] for i in order])
        img = np.array([np.median(obs[i], 0) for i in order]).reshape(-1, 1, 2)
        ok, rv, tv = cv2.solvePnP(obj, img, np.eye(3), None, flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            return False
        rv, tv = cv2.solvePnPRefineLM(obj, img, np.eye(3), None, rv, tv)
        pr, _ = cv2.projectPoints(obj, rv, tv, np.eye(3), None)
        self.err = float(np.abs(pr.reshape(-1, 2) - img.reshape(-1, 2)).max() * self.K[0, 0])
        R, _ = cv2.Rodrigues(rv)
        self.R, self.C = R, -R.T @ tv.ravel()
        return True

    def to_plane(self, n, z):
        """정규화 좌표 n 광선과 평면 Z = z 의 교점 → (x, y) cm"""
        d = self.R.T @ np.array([n[0], n[1], 1.0])
        s = (z - self.C[2]) / d[2]
        return self.C[0] + s * d[0], self.C[1] + s * d[1]


# ------------------------------------------------------------------ 측정
def measure(a, tab):
    """프레임마다 마커 중심 기록. → (프레임 시각 배열, 테이블 관측, [(프레임, 로봇 마커 중심)], 영상 경로)"""
    os.makedirs(a.out, exist_ok=True)
    name = time.strftime("%Y%m%d_%H%M%S")
    base = os.path.join(a.out, name)
    if a.video:
        cap, is_file = cv2.VideoCapture(a.video), True
        if not cap.isOpened():
            sys.exit(f"[오류] 영상 열기 실패: {a.video}")
        base = os.path.splitext(a.video)[0]
    else:
        cap, is_file = open_camera(a)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    times_file = load_times(a.video) if a.video else None
    live = not a.video
    gui = not a.no_show

    writer = None
    table_obs = {i: [] for i in TABLE_IDS}
    robot = []                                    # (프레임 번호, 정규화 중심)
    ts = []
    live_xy = []                                  # (t, x, y) 자동 종료 판정용
    moved_at = None
    t0 = time.monotonic()
    n = 0
    stop_why = "영상 끝"
    if live:
        print(f"[측정] 로봇 마커 {a.id}번 추적 중 — 샷을 보내세요. "
              + ("q 로 끝" if a.manual else f"움직였다가 {a.still:g}초 멈추면 자동 종료 (q 로도 끝)"))
    try:
        while True:
            ok, fr = cap.read()
            if not ok:
                if live and not is_file:
                    stop_why = "카메라 프레임 읽기 실패"
                break
            if is_file:
                t = times_file[n] if times_file is not None and n < len(times_file) else n / fps
            else:
                t = time.monotonic() - t0
            if (fr.shape[1], fr.shape[0]) != tab.size:
                sys.exit(f"[오류] 영상 {fr.shape[1]}x{fr.shape[0]} ≠ 캘리브레이션 {tab.size[0]}x{tab.size[1]}")
            if a.save_video and live:
                if writer is None:
                    writer = cv2.VideoWriter(base + ".avi", cv2.VideoWriter_fourcc(*"MJPG"), 30.0, tab.size)
                writer.write(fr)
            ts.append(t)
            cen, drawn = tab.detect(fr)
            for i in TABLE_IDS:
                if i in cen:
                    table_obs[i].append(cen[i])
            if a.id in cen:
                robot.append((n, cen[a.id]))
            n += 1

            if live:
                # 테이블 자세: 처음 0~3번이 다 보인 뒤로 계속 중앙값 갱신 (처음 30번까지)
                if tab.R is None or min(len(v) for v in table_obs.values()) <= 30:
                    tab.solve(table_obs)
                pos, spd = None, None
                if tab.R is not None and a.id in cen:
                    pos = tab.to_plane(cen[a.id], a.marker_z)
                    live_xy.append((t, *pos))
                    spd = recent_speed(live_xy, 0.2)
                    if spd is not None and spd > a.thr and moved_at is None:
                        moved_at = t
                        print(f"[측정] 움직임 시작 감지 (t = {t:.2f} s)")
                if not a.manual and moved_at is not None and t - moved_at > a.still:
                    if still_for(live_xy, a.still, 0.3):
                        stop_why = f"움직임 후 {a.still:g}초 정지 → 자동 종료"
                        break
                if t > a.max_time:
                    stop_why = f"최대 시간 {a.max_time:g}초"
                    break
                if gui:
                    vis = draw_live(fr, drawn, cen, a, tab, t, n, pos, spd, moved_at)
                    cv2.imshow(WIN, vis)
                    k = cv2.waitKey(1)
                    if k in (ord("q"), ord("Q"), 27):
                        stop_why = "q"
                        break
                    if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                        stop_why = "창 닫음"
                        break
    except KeyboardInterrupt:
        stop_why = "Ctrl+C"
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if gui:
            cv2.destroyAllWindows()
    if writer is not None:
        with open(base + "_t.csv", "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["frame", "t_s"])
            wr.writerows((i, f"{t:.4f}") for i, t in enumerate(ts))
        print(f"[영상] {base}.avi (+ _t.csv)")
    if live:
        print(f"[측정 끝] {stop_why}, {n}프레임, {ts[-1] if ts else 0:.1f}초"
              f" ({(n - 1) / ts[-1] if n > 1 and ts[-1] > 0 else 0:.1f} fps)")
    return np.array(ts), table_obs, robot, base


def load_times(video):
    tpath = os.path.splitext(video)[0] + "_t.csv"
    if not os.path.isfile(tpath):
        return None
    with open(tpath, newline="") as f:
        return [float(r["t_s"]) for r in csv.DictReader(f)]


def recent_speed(xy, dt):
    """최근 dt초 동안의 평균 속도 cm/s"""
    t1, x1, y1 = xy[-1]
    old = [p for p in xy if t1 - p[0] >= dt]
    if not old:
        return None
    t0, x0, y0 = old[-1]
    return float(np.hypot(x1 - x0, y1 - y0) / (t1 - t0))


def still_for(xy, dt, tol):
    """최근 dt초 동안 tol cm 안에 있었나"""
    t1 = xy[-1][0]
    rec = np.array([p[1:] for p in xy if t1 - p[0] <= dt])
    if len(rec) < 3 or t1 - xy[0][0] < dt:
        return False
    return float(np.ptp(rec[:, 0])) < tol and float(np.ptp(rec[:, 1])) < tol


def draw_live(fr, drawn, cen, a, tab, t, n, pos, spd, moved_at):
    vis = fr.copy()
    corners, ids = drawn
    if ids is not None:
        cv2.aruco.drawDetectedMarkers(vis, corners, ids)
    seen = sorted(cen)
    miss = [i for i in TABLE_IDS if i not in seen]
    lines = [f"{t:5.1f}s  markers {seen}" + (f"  (table missing {miss})" if miss and tab.R is None else "")]
    if tab.R is None:
        lines.append("NO TABLE POSE: markers 0-3 must be visible")
    elif pos is None:
        lines.append(f"robot marker {a.id} not visible")
    else:
        lines.append(f"marker {a.id}: x={pos[0]:6.1f} y={pos[1]:6.1f} cm  v={spd or 0:5.1f} cm/s")
    lines.append("MOVING / waiting for stop" if moved_at is not None else "waiting for motion (send the shot)")
    for k, s in enumerate(lines):
        o = (10, 25 + 24 * k)
        cv2.putText(vis, s, o, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
        cv2.putText(vis, s, o, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
    return cv2.resize(vis, None, fx=0.75, fy=0.75)


# ------------------------------------------------------------------ 분석
def velocity(t, x, y, frames, k):
    """앞뒤 k 프레임(그 사이에 있는 것만)으로 직선 맞춤한 기울기"""
    vx, vy = np.full(len(t), np.nan), np.full(len(t), np.nan)
    for i in range(len(t)):
        sel = np.abs(frames - frames[i]) <= k
        if sel.sum() < 3:
            continue
        A = np.c_[t[sel] - t[i], np.ones(sel.sum())]
        vx[i] = np.linalg.lstsq(A, x[sel], rcond=None)[0][0]
        vy[i] = np.linalg.lstsq(A, y[sel], rcond=None)[0][0]
    return vx, vy


def motion_segment(sp, thr):
    """속도 > thr 연속 구간 중 최고 속도를 포함한 구간 → (시작, 끝) 또는 None"""
    if not np.isfinite(sp).any() or np.nanmax(sp) <= thr:
        return None
    s = e = int(np.nanargmax(sp))
    while s > 0 and sp[s - 1] > thr:
        s -= 1
    while e < len(sp) - 1 and sp[e + 1] > thr:
        e += 1
    return s, e


def analyze(a, tab, tall, table_obs, robot, base):
    if len(tall) == 0:
        sys.exit("[오류] 프레임이 없음")
    if not tab.solve(table_obs):
        miss = [i for i in TABLE_IDS if not table_obs[i]]
        sys.exit(f"[오류] 테이블 마커 {miss}번을 한 번도 못 찾음 (0~3번이 다 보여야 좌표를 잡음)")
    cam_h = float(tab.C[2])
    print(f"[테이블] 0~3번 마커 중앙값 자세, 재투영 오차 {tab.err:.2f}px, 카메라 높이 {cam_h:.1f}cm")
    print(f"[마커 {a.id}] {len(robot)}/{len(tall)} 프레임에서 보임, 사영 평면 z = {a.marker_z:g} cm")
    if len(robot) < 3:
        sys.exit(f"[오류] 마커 {a.id}번이 거의 안 보임 ({len(robot)}프레임)")

    frames = np.array([r[0] for r in robot])
    t = tall[frames]
    xy = np.array([tab.to_plane(r[1], a.marker_z) for r in robot])
    x, y = xy[:, 0], xy[:, 1]
    vx, vy = velocity(t, x, y, frames, a.win)
    sp = np.hypot(vx, vy)
    seg = motion_segment(sp, a.thr)

    with open(base + ".csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["frame", "t_s", "x_cm", "y_cm", "vx_cm_s", "vy_cm_s", "speed_cm_s", "moving"])
        for i in range(len(t)):
            mv = seg is not None and seg[0] <= i <= seg[1]
            wr.writerow([frames[i], f"{t[i]:.4f}", f"{x[i]:.3f}", f"{y[i]:.3f}",
                         f"{vx[i]:.3f}", f"{vy[i]:.3f}", f"{sp[i]:.3f}", int(mv)])

    summary = [f"marker {a.id}, plane z = {a.marker_z:g} cm, {len(robot)}/{len(tall)} frames, camera h {cam_h:.0f} cm"]
    if seg is None:
        print(f"[결과] 움직임 없음 (속도가 {a.thr:g} cm/s 를 넘은 적 없음)")
        summary.append(f"no motion (> {a.thr:g} cm/s)")
    else:
        s, e = seg
        ip = s + int(np.nanargmax(sp[s:e + 1]))
        path = float(np.sum(np.hypot(np.diff(x[s:e + 1]), np.diff(y[s:e + 1]))))
        net = float(np.hypot(x[e] - x[s], y[e] - y[s]))
        dur = float(t[e] - t[s])
        ang = float(np.degrees(np.arctan2(vy[ip], vx[ip])))
        print(f"[움직임] {t[s]:.2f} ~ {t[e]:.2f} s ({dur:.2f} s)")
        print(f"   최고 속도 {sp[ip]:.1f} cm/s (t = {t[ip]:.2f} s, 방향 φ = {ang:.1f}°), "
              f"평균 {path / dur if dur > 0 else 0:.1f} cm/s")
        print(f"   이동 경로 {path:.1f} cm, 시작→끝 {net:.1f} cm  ({x[s]:.1f}, {y[s]:.1f}) → ({x[e]:.1f}, {y[e]:.1f})")
        summary.append(f"motion {t[s]:.2f}-{t[e]:.2f} s ({dur:.2f} s), peak {sp[ip]:.1f} cm/s @ {t[ip]:.2f} s "
                       f"(phi {ang:.0f} deg), path {path:.1f} cm")
    png = plot(a, t, x, y, vx, vy, sp, seg, summary, base + "_speed.png")
    print(f"[저장] {base}.csv, {png}")


def plot(a, t, x, y, vx, vy, sp, seg, summary, png):
    try:
        import matplotlib
        if a.no_show:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[경고] matplotlib 없음 → 그래프 없이 CSV만 저장 (pip install matplotlib)")
        return "(그래프 없음)"
    fig = plt.figure(figsize=(12, 7))
    gs = fig.add_gridspec(2, 2, width_ratios=[2, 1])
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[1, 0], sharex=ax1)
    ax3 = fig.add_subplot(gs[:, 1])
    ax1.plot(t, sp, "k-", lw=1.8, label="speed |v|")
    ax1.plot(t, vx, "-", color="tab:red", lw=1, alpha=0.7, label="vx")
    ax1.plot(t, vy, "-", color="tab:green", lw=1, alpha=0.7, label="vy")
    ax1.axhline(a.thr, color="gray", ls=":", lw=1)
    ax1.set_ylabel("velocity [cm/s]")
    ax1.legend(loc="upper right")
    ax1.grid(alpha=0.3)
    ax2.plot(t, x, ".-", color="tab:red", ms=3, label="x")
    ax2.plot(t, y, ".-", color="tab:green", ms=3, label="y")
    ax2.set_xlabel("time [s]")
    ax2.set_ylabel("position {T} [cm]")
    ax2.legend(loc="upper right")
    ax2.grid(alpha=0.3)
    sc = ax3.scatter(x, y, c=np.nan_to_num(sp), cmap="viridis", s=12, zorder=3)
    ax3.plot(x, y, "-", color="gray", lw=0.5)
    fig.colorbar(sc, ax=ax3, label="speed [cm/s]")
    ax3.set_xlabel("x {T} [cm]")
    ax3.set_ylabel("y {T} [cm]")
    ax3.set_aspect("equal", adjustable="datalim")
    ax3.grid(alpha=0.3)
    ax3.set_title("path (origin = marker 2)")
    if seg is not None:
        s, e = seg
        for ax in (ax1, ax2):
            ax.axvspan(t[s], t[e], color="orange", alpha=0.15)
        ip = s + int(np.nanargmax(sp[s:e + 1]))
        ax1.annotate(f"{sp[ip]:.1f} cm/s", (t[ip], sp[ip]), textcoords="offset points", xytext=(5, 5))
        ax3.plot([x[s]], [y[s]], "go", label="start", zorder=4)
        ax3.plot([x[e]], [y[e]], "rs", label="end", zorder=4)
        ax3.legend()
    fig.suptitle("\n".join(summary), fontsize=10)
    fig.tight_layout()
    fig.savefig(png, dpi=120)
    if not a.no_show:
        plt.show()
    plt.close(fig)
    return png


def find_params(a):
    for p in ([a.params] if a.params else []) + [os.path.join(HERE, "camera_params.json"),
                                                  os.path.join(HERE, "vision", "camera_params.json"),
                                                  "camera_params.json", os.path.join("vision", "camera_params.json")]:
        if p and os.path.isfile(p):
            return p
    sys.exit("[오류] camera_params.json 을 못 찾음 → 이 파일을 vision/ 폴더에 두거나 --params 로 지정")


def main():
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
        except (AttributeError, ValueError):
            pass
    a = args()
    if a.list_cams:
        list_cams()
        return
    tab = Table(find_params(a), a.dx, a.dy)
    tall, table_obs, robot, base = measure(a, tab)
    analyze(a, tab, tall, table_obs, robot, base)


if __name__ == "__main__":
    main()
