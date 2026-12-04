#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
당구공 위치 + 색 실시간 표시

  보통은 시스템으로 실행:  python ../run.py --dev "USB Camera"   (GUI가 이 트래커를 실행하고 출력을 받음)
  단독 실행:
  Linux  : source ~/camcal/bin/activate; python3 ball_tracker.py
  Windows: python ball_tracker.py --dev "USB Camera"   (카메라 번호/이름은 --list-cams로 확인)
  python ball_tracker.py --image frame.png      # 사진 한 장으로 테스트

터미널 출력(공 목록)이 GUI 입력 형식이다 (gui/messages.py). 형식을 바꾸면 GUI 읽기도 같이 바꿀 것.

좌표계: ArUco(DICT_4X4_50) 2번 마커 중심 = 원점, x축 = 2→3번, y축 = 2→0번, 단위 cm
  --dx 50.7 (2↔3 중심 거리), --dy 44.8 (2↔0 중심 거리)
좌표는 공 '중심' 위치 (공 반지름 높이에서 계산 → 원근 오차 보정)

처리 순서
  1) camera_params.json(mtx, dist)로 렌즈 왜곡 보정
  2) 마커 0~3 → 테이블 평면 자세 (마커 4개가 보일 때마다 갱신, 가려지면 마지막 값 유지)
  3) 공 중심 높이 평면을 위에서 본 영상(top view, 1cm = --ppc px)으로 펴기
  4) 초록 천에서 공 크기 원 검출 (HoughCircles + 천과 다른 색 비율로 검증)
  5) 공 번호: 공마다 특징값(ball_features: 색 hue·채도·밝기, 흰 공 정도, 줄무늬 점수)을 재고, 추적 중인 공은
     최근 프레임 중앙값으로. 그리고 보이는 공 전체를 번호 자리(흰 공, 8번, 색마다 단색·줄무늬)에 한 번에 배정
     (assign_labels, 비용 합 최소 = 헝가리안). 한 세트에 번호마다 공이 하나뿐이라는 것을 쓰는 것:
     - 색 = 기준 색(이 카메라에서 잰 값, calib_colors.py → ball_colors.json)과의 거리. 노랑/주황처럼 가까운 색도 서로 비교
     - 같은 색 둘이면 줄무늬 점수가 높은 쪽이 줄무늬 (같은 조명이라 노출이 바뀌어도 순서는 그대로)
     - 밝기는 천 밝기로 환산 (자동노출로 화면 전체가 밝아지거나 어두워져도 같은 값)
     ※ 조명·카메라가 바뀌면 기준 색을 다시 잴 것 (vision/README.md "공 색 맞추기")

위치 버퍼 (프레임 간 추적)
  정지 중: 최근 --buffer(5)개 위치의 중앙값 → 한 프레임 튀는 값 무시
  움직임: 최근 2프레임이 모두 이전 위치에서 --move-thr 이상 벗어나면 이동으로 판단하고
          최근 --move-buffer(3)개로 직선 맞춤(시간 기준) → 현재 시각 값 사용 (지연 거의 없음)
  잠깐 안 보이는 공은 --max-miss 프레임까지 유지, 색/번호는 최근 15프레임 다수결

카메라: 자동노출 유지 + brightness -30 (--brightness), 종료 시 원래 값으로 복구
  Linux = V4L2 + v4l2-ctl, Windows = DirectShow + OpenCV 속성 (camio.py)

키: q/ESC 종료 | s 사진+CSV 저장 | g 축/눈금 on/off | t top view 창 on/off | d 디버그 마스크 on/off
    c 카메라 설정 창 (Windows: 노출 자동/수동·밝기 확인. 다른 창 뒤에 뜰 수 있음)
    한/영 상태·Caps Lock과 상관없이 먹는다 (창마다 입력기를 끔: camio.disable_ime). 누르면 화면 왼쪽 위에 결과 표시
"""
import argparse
import csv
import json
import os
import sys
import threading
import time
from collections import deque

import camio  # cv2보다 먼저 (Windows MSMF 설정)
import cv2
import numpy as np
from shot_recording import ShotRecorder

COLOR_NUM = {"yellow": 1, "blue": 2, "red": 3, "purple": 4, "orange": 5, "green": 6, "maroon": 7}
FELT_V_REF = 151.0       # 밝기를 환산하는 기준 천 밝기 (HSV V 중앙값). 기준 색(DEFAULT_COLORS)의 V도 이 기준
DRAW_BGR = {"yellow": (0, 230, 255), "blue": (255, 80, 0), "red": (0, 0, 255), "purple": (200, 0, 160),
            "orange": (0, 140, 255), "green": (0, 160, 0), "maroon": (40, 40, 130), "black": (40, 40, 40),
            "white": (255, 255, 255), "?": (128, 128, 128)}


def args():
    p = argparse.ArgumentParser()
    p.add_argument("--dev", default=camio.DEFAULT_DEV, help=camio.DEV_HELP)
    p.add_argument("--backend", default="auto", choices=camio.BACKEND_CHOICES,
                   help="auto = Linux v4l2, Windows dshow (DirectShow)")
    p.add_argument("--list-cams", action="store_true", help="카메라 목록 출력 후 종료")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--image", help="카메라 대신 사진 한 장으로 테스트")
    p.add_argument("--params", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "camera_params.json"))
    p.add_argument("--dx", type=float, default=50.7, help="2번↔3번 마커 중심 거리 cm (x축)")
    p.add_argument("--dy", type=float, default=44.8, help="2번↔0번 마커 중심 거리 cm (y축)")
    p.add_argument("--ball-d", type=float, default=2.5, help="공 지름 cm")
    p.add_argument("--colors", help="공 기준 색 파일 (calib_colors.py가 만듦). 기본: ball_colors.json, 없으면 코드 기본값")
    p.add_argument("--ppc", type=float, default=12.0, help="top view 해상도 (px/cm)")
    p.add_argument("--print-every", type=float, default=1.0, help="터미널 출력 간격 (초), 0 = 끔")
    p.add_argument("--out", default="ball_logs", help="s 키 저장 폴더")
    p.add_argument("--brightness", type=int, default=-30,
                   help="카메라 brightness (자동노출 유지, 기본 -30: 공 색이 하얗게 날아가는 것 방지). 종료 시 원래 값 복구")
    p.add_argument("--buffer", type=int, default=5, help="정지 중 위치 버퍼 길이 (중앙값)")
    p.add_argument("--move-buffer", type=int, default=3, help="움직일 때 위치 버퍼 길이 (직선 맞춤)")
    p.add_argument("--move-thr", type=float, default=0.3, help="이동 판정 거리 cm")
    p.add_argument("--gate", type=float, default=4.0, help="프레임 간 같은 공으로 볼 최대 거리 cm (예측 위치 기준)")
    p.add_argument("--max-miss", type=int, default=5, help="검출이 끊겨도 유지할 프레임 수")
    p.add_argument("--grid", type=float, default=10.0, help="눈금 간격 cm")
    p.add_argument("--no-gui", action="store_true", help="창 없이 터미널 출력만")
    p.add_argument("--frames", type=int, default=0, help="이 프레임 수만큼 처리 후 종료 (0 = 무한)")
    p.add_argument("--stdin-control", action="store_true",
                   help="표준입력으로 q가 오거나 입력이 닫히면 종료 (GUI가 실행할 때. 밝기 복구까지 하고 끝남)")
    return p.parse_args()


def watch_stdin(stop, recorder):
    """Accept camera recording requests and stop when the GUI closes stdin."""
    try:
        for line in sys.stdin:
            if line.strip().lower() in ("q", "quit", "stop"):
                break
            if line.startswith("{"):
                try:
                    request = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if request.get("action") in ("record", "record_stop") and isinstance(request.get("folder"), str):
                    recorder.requests.put(request)
    except (OSError, ValueError):
        pass
    stop.set()


# ------------------------------------------------------------------ 테이블 자세 (ArUco)
class TablePose:
    def __init__(self, K, D, dx, dy):
        self.K, self.D = K, D
        self.world = {2: (0.0, 0.0), 3: (dx, 0.0), 0: (0.0, dy), 1: (dx, dy)}
        d = cv2.aruco
        prm = d.DetectorParameters()
        prm.cornerRefinementMethod = d.CORNER_REFINE_SUBPIX
        self.det = d.ArucoDetector(d.getPredefinedDictionary(d.DICT_4X4_50), prm)
        self.rvec = self.tvec = None
        self.err = None

    def _center_norm(self, c):
        """마커 중심 = 왜곡 보정한 정규화 좌표에서 대각선 교점"""
        u = cv2.undistortPoints(c.reshape(-1, 1, 2), self.K, self.D).reshape(4, 2)
        a, b, c2, d2 = u
        t = np.linalg.solve(np.array([c2 - a, -(d2 - b)]).T, b - a)[0]
        return a + t * (c2 - a)

    def update(self, gray):
        corners, ids, _ = self.det.detectMarkers(gray)
        found = {}
        if ids is not None:
            for c, i in zip(corners, ids.ravel()):
                if int(i) in self.world:
                    found.setdefault(int(i), []).append(self._center_norm(c))
        self.seen = sorted(found)
        if len(found) < 4:
            return False
        # 같은 ID가 여러 개 보이면(여분 마커) 재투영 오차가 가장 작은 조합 사용
        best = None
        for c0 in found[0]:
            for c1 in found[1]:
                for c2 in found[2]:
                    for c3 in found[3]:
                        pts = {0: c0, 1: c1, 2: c2, 3: c3}
                        order = [2, 3, 0, 1]
                        obj = np.array([[*self.world[i], 0.0] for i in order])
                        img = np.array([pts[i] for i in order]).reshape(-1, 1, 2)
                        ok, rv, tv = cv2.solvePnP(obj, img, np.eye(3), None, flags=cv2.SOLVEPNP_IPPE)
                        if not ok:
                            continue
                        rv, tv = cv2.solvePnPRefineLM(obj, img, np.eye(3), None, rv, tv)
                        pr, _ = cv2.projectPoints(obj, rv, tv, np.eye(3), None)
                        e = float(np.abs(pr.reshape(-1, 2) - img.reshape(-1, 2)).max() * self.K[0, 0])
                        if best is None or e < best[0]:
                            best = (e, rv, tv)
        if best is None or best[0] > 15:          # px. 마커가 엉뚱하게 잡히면 무시
            return False
        self.err, self.rvec, self.tvec = best
        return True

    def project(self, xyz):
        p, _ = cv2.projectPoints(np.asarray(xyz, float).reshape(-1, 3), self.rvec, self.tvec, self.K, self.D)
        return p.reshape(-1, 2)

    def camera_height(self):
        R, _ = cv2.Rodrigues(self.rvec)
        return float((-R.T @ self.tvec.ravel())[2])


# ------------------------------------------------------------------ top view
class TopView:
    """공 중심 높이(z = r) 평면을 위에서 본 영상. 픽셀 (u, v) ↔ 월드 (x, y)"""
    def __init__(self, pose, ppc, z, x0, x1, y0, y1):
        self.ppc, self.x0, self.y1 = ppc, x0, y1
        W, H = int((x1 - x0) * ppc), int((y1 - y0) * ppc)
        uu, vv = np.meshgrid(np.arange(W), np.arange(H))
        X = x0 + (uu + 0.5) / ppc
        Y = y1 - (vv + 0.5) / ppc                     # 영상 위쪽 = +y
        pts = np.stack([X.ravel(), Y.ravel(), np.full(X.size, z)], 1)
        m = pose.project(pts).reshape(H, W, 2).astype(np.float32)
        self.mapx, self.mapy = cv2.convertMaps(m[..., 0], m[..., 1], cv2.CV_16SC2)
        self.size = (W, H)

    def warp(self, frame):
        return cv2.remap(frame, self.mapx, self.mapy, cv2.INTER_LINEAR, borderValue=(0, 0, 0))

    def to_world(self, u, v):
        return self.x0 + (u + 0.5) / self.ppc, self.y1 - (v + 0.5) / self.ppc

    def to_px(self, x, y):
        return (x - self.x0) * self.ppc - 0.5, (self.y1 - y) * self.ppc - 0.5


# ------------------------------------------------------------------ 천 / 공 검출
def table_region(hsv):
    """초록 천(+쿠션) 마스크, 테이블 영역(천 안의 구멍 = 공 포함), 천 기준 hue
    포켓은 테이블 바깥으로 뚫린 홈이라 영역에서 빠짐"""
    h, s, v = [c.astype(np.int16) for c in cv2.split(hsv)]
    H, W = h.shape
    c = hsv[H // 4:3 * H // 4, W // 4:3 * W // 4].reshape(-1, 3)
    sel = (c[:, 1] > 120) & (c[:, 0] > 50) & (c[:, 0] < 100)
    if sel.sum() < 100:
        return None
    hf = int(np.median(c[sel, 0]))
    # 그림자(어두운 초록)까지 천으로, 초록 공(청록)은 천에서 제외. 실측: 천 84 (99% 86 이하), 초록 공 86~90
    # → 위쪽 경계 +2 (+4였을 때 초록 공이 천으로 잡혀 빠짐, 2026-11-25 캡처)
    felt = ((h >= hf - 25) & (h <= hf + 2) & (s >= 90) & (v >= 25)).astype(np.uint8) * 255
    n, lab, st, _ = cv2.connectedComponentsWithStats(felt)
    if n < 2:
        return None
    reg = (lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8) * 255
    holes = cv2.bitwise_not(reg)
    cv2.floodFill(holes, np.zeros((H + 2, W + 2), np.uint8), (0, 0), 0)
    region = cv2.erode(cv2.bitwise_or(reg, holes), np.ones((5, 5), np.uint8))
    return felt, region, hf


def detect_balls(top, r_px):
    """→ (공 목록, 천이 아닌 곳 마스크, 천 밝기 V). 테이블을 못 찾으면 ([], None, None)"""
    hsv = cv2.cvtColor(top, cv2.COLOR_BGR2HSV)
    tr = table_region(hsv)
    if tr is None:
        return [], None, None
    felt, region, _ = tr
    notfelt = cv2.bitwise_and(cv2.bitwise_not(felt), region)
    # 노출 보정: 천 밝기가 기준의 몇 배인가 → 밝기 기준(흰색·검정·밤색)도 그만큼 (감마가 있어도 V 비율은 그대로)
    felt_v = float(np.median(hsv[..., 2][(felt > 0) & (region > 0)]))
    vk = float(np.clip(felt_v / FELT_V_REF, 0.5, 2.0))

    # 천 색과의 차이 영상(밝기 차이는 1/2 가중 → 그림자 둔감)에서 원 검출
    L = cv2.cvtColor(top, cv2.COLOR_BGR2LAB).astype(np.float32)
    ref = np.median(L[(felt > 0) & (region > 0)], 0)
    d = np.sqrt(0.25 * (L[..., 0] - ref[0]) ** 2 + (L[..., 1] - ref[1]) ** 2 + (L[..., 2] - ref[2]) ** 2)
    d8 = np.clip(d * 2, 0, 255).astype(np.uint8)
    d8[region == 0] = 0
    g = cv2.GaussianBlur(d8, (5, 5), 1.5)
    circles = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, dp=1.0, minDist=r_px * 1.5, param1=60, param2=12,
                               minRadius=int(r_px * 0.75), maxRadius=int(r_px * 1.25))
    balls = []
    if circles is None:
        return balls, notfelt, felt_v
    H, W = region.shape
    disk = np.zeros((H, W), np.uint8)
    for x, y, _ in circles[0]:
        cx, cy = int(round(x)), int(round(y))
        if not (0 <= cx < W and 0 <= cy < H) or region[cy, cx] == 0:
            continue
        disk[:] = 0
        cv2.circle(disk, (cx, cy), int(r_px * 0.8), 255, -1)
        nf = float((notfelt[disk > 0] > 0).mean())
        if nf < 0.5:                                   # 대부분 천 색이면 공 아님
            continue
        balls.append({"u": float(x), "v": float(y), "nf": nf, "feat": ball_features(hsv, x, y, r_px, vk)})
    return balls, notfelt, felt_v


def dominant_hue(hc):
    """hue 값들(0~180, 빨강은 0/180 양쪽) 중 가장 많이 모인 쪽의 원형 평균.
    전체 평균은 반사광·그림자·이웃 공 픽셀 몇 개에도 끌려가서 (주황+파랑 → 엉뚱한 값) 봉우리만 쓴다."""
    ang = hc * (2 * np.pi / 180)
    hist, _ = np.histogram(hc % 180, bins=45, range=(0, 180))      # 4 단위 칸
    hist = hist + np.roll(hist, 1) + np.roll(hist, -1)             # 이웃 칸까지 (봉우리가 칸 경계에 걸려도)
    peak = (np.argmax(hist) + 0.5) * 4
    near = np.abs((hc - peak + 90) % 180 - 90) <= 10                # 봉우리 ±10 안 (원형 거리)
    a = ang[near]
    return (np.degrees(np.arctan2(np.sin(a).mean(), np.cos(a).mean())) / 2) % 180


def ball_features(hsv, u, v, r_px, vk=1.0):
    """공 하나의 특징값 (top view HSV, 중심 (u, v), 반지름 r_px, vk = 천 밝기 / FELT_V_REF)
      hue, S, V : 공 색 (반지름 70% 안 색 픽셀의 hue 봉우리, 채도·밝기 중앙값. 밝기는 기준 노출로 환산). 색이 없으면 None
      pure      : 거의 흰 픽셀 비율 (흰 공),  s40 : 조금이라도 색이 있는 픽셀 비율 (흰 공이면 0)
      stripe    : 줄무늬 점수 = 테두리(반지름 45~95%)를 8칸으로 나눠, 가장 흰 칸의 맞은편(±1칸) 흰색 + 테두리 평균 흰색.
                  단색 공의 번호 원은 한쪽에만, 줄무늬 공은 띠 양쪽 끝이 흼. 흰색 = 공 색 채도의 45% 미만 (연한 노랑 공도)"""
    R = int(np.ceil(r_px)) + 1
    cx, cy = int(round(u)), int(round(v))
    H, W = hsv.shape[:2]
    y0, y1, x0, x1 = max(cy - R, 0), min(cy + R + 1, H), max(cx - R, 0), min(cx + R + 1, W)
    patch = hsv[y0:y1, x0:x1].astype(np.float32)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    dx, dy = xx - u, yy - v
    rr = np.hypot(dx, dy) / r_px
    h, s, vn = patch[..., 0], patch[..., 1], patch[..., 2] / vk
    disk = rr <= 0.7
    f = {"pure": float(((s < 35) & (vn > 150))[disk].mean()), "s40": float((s >= 40)[disk].mean()),
         "hue": None, "S": None, "V": None}
    sel = disk & (s >= 80) & (vn >= 50)
    if sel.sum() < 8:                                  # 연한 노랑처럼 채도가 낮은 공
        sel = disk & (s >= 40) & (vn >= 40)
    if sel.sum() >= 8:
        f.update(hue=float(dominant_hue(h[sel])), S=float(np.median(s[sel])), V=float(np.median(vn[sel])))
    col = disk & (s >= 80) & (vn >= 60)
    s_col = float(np.median(s[col])) if col.sum() >= 8 else 120.0
    white = (s < np.clip(0.45 * s_col, 35, 60)) & (vn > 150)
    ring = (rr >= 0.45) & (rr <= 0.95)
    sector = ((np.degrees(np.arctan2(dy, dx)) % 360) // 45).astype(int)
    w = np.array([white[ring & (sector == k)].mean() if (ring & (sector == k)).any() else 0.0 for k in range(8)])
    k1 = int(np.argmax(w))
    f["stripe"] = float(max(w[(k1 + 4 + d) % 8] for d in (-1, 0, 1)) + w.mean())
    return f


# ------------------------------------------------------------------ 공 번호 정하기 (기준 색 + 한 번에 짝짓기)
# 기준 색 = 이 카메라·조명에서 색마다 잰 (hue, S, V)와 색마다 줄무늬 점수 기준. calib_colors.py로 다시 재면
# ball_colors.json에 저장되고 그 값을 쓴다. 아래 기본값 = color_calib/ 의 2026-11-25 캡처 3장 (번호 붙은 공 45개,
# calib_colors.py로 잰 값. 한 장씩 빼고 맞춰 보기: 16/16, 16/16, 10/13 — 틀린 3개는 굴려 놓은 사진의 단색/줄무늬)
#   이 카메라에서는 빨강(3·11)이 주황, 주황(5·13)이 노랑, 보라(4·12)가 남색으로 보인다 → hue 경계를 손으로 정하면 안 맞음
DEFAULT_COLORS = {
    "proto": {
        "yellow": {"hue": 29.0, "S": 78.5, "V": 224.3}, "orange": {"hue": 26.3, "S": 97.9, "V": 224.9},
        "red": {"hue": 13.2, "S": 133.6, "V": 210.4}, "maroon": {"hue": 177.9, "S": 116.8, "V": 119.9},
        "green": {"hue": 88.4, "S": 228.1, "V": 131.8}, "blue": {"hue": 104.9, "S": 210.2, "V": 143.4},
        "purple": {"hue": 111.7, "S": 149.6, "V": 97.5}, "black": {"hue": 101.0, "S": 113.3, "V": 69.0},
    },
    "stripe": {"yellow": 0.96, "orange": 0.60, "red": 0.46, "maroon": 0.31, "green": 0.13, "blue": 0.17,
               "purple": 0.22},
    "source": "코드 기본값 (color_calib/ 2026-11-25 캡처 3장)",
}
COLORS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ball_colors.json")
SIGMA = {"hue": 2.0, "S": 25.0, "V": 18.0}   # 기준 색과의 거리 단위 (hue는 노랑/주황이 3 차이라 좁게)
NO_COLOR_COST = 50.0    # 색 픽셀이 없는 공을 색 자리에 넣는 비용
UNKNOWN_COST = 40.0     # 어느 자리에도 안 맞으면 '?' (이보다 비싸면)


def load_colors(path=None):
    """기준 색: path(없으면 ball_colors.json)가 있으면 그것, 없으면 DEFAULT_COLORS"""
    path = path or COLORS_FILE
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            c = json.load(f)
        missing = [k for k in list(COLOR_NUM) + ["black"] if k not in c.get("proto", {})]
        if missing:
            raise SystemExit(f"[오류] {path}에 기준 색이 없음: {missing} (calib_colors.py로 다시 만들 것)")
        c.setdefault("stripe", {})
        c["source"] = path
        return c
    return DEFAULT_COLORS


def _hue_dist(a, b):
    return abs((a - b + 90) % 180 - 90)


def color_cost(f, p):
    """공 특징 f와 기준 색 p의 거리² (SIGMA 단위)"""
    if f["hue"] is None:
        return NO_COLOR_COST
    return ((_hue_dist(f["hue"], p["hue"]) / SIGMA["hue"]) ** 2 + ((f["S"] - p["S"]) / SIGMA["S"]) ** 2
            + ((f["V"] - p["V"]) / SIGMA["V"]) ** 2)


# 색 자리: 흰 공 1, 8번 1, 색마다 2 (단색·줄무늬는 색을 정한 뒤에 그 색 안에서 가름)
SLOTS = [("white", "cue"), ("black", "eight")] + [(c, "colored") for c in COLOR_NUM for _ in range(2)]


def slot_cost(f, slot, colors):
    color, kind = slot
    if kind == "cue":                                   # 흰 공: 거의 다 흰색이고 색 픽셀이 없음
        return ((1 - f["pure"]) / 0.05) ** 2 + (f["s40"] / 0.02) ** 2
    return color_cost(f, colors["proto"][color])


def hungarian(C):
    """정사각 비용 행렬 C의 최소 비용 배정 → 행마다 열 번호 (Kuhn-Munkres, O(n³))"""
    n = C.shape[0]
    u, v = np.zeros(n + 1), np.zeros(n + 1)
    p, way = np.zeros(n + 1, int), np.zeros(n + 1, int)
    for i in range(1, n + 1):
        p[0], j0 = i, 0
        minv = np.full(n + 1, np.inf)
        used = np.zeros(n + 1, bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            cur = C[i0 - 1] - u[i0] - v[1:]
            free = ~used[1:]
            upd = free & (cur < minv[1:])
            minv[1:][upd] = cur[upd]
            way[1:][upd] = j0
            cand = np.where(free, minv[1:], np.inf)
            j1 = int(np.argmin(cand)) + 1
            delta = cand[j1 - 1]
            u[p[used]] += delta
            v[used] -= delta
            minv[1:][free] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
    out = np.zeros(n, int)
    for j in range(1, n + 1):
        if p[j]:
            out[p[j] - 1] = j - 1
    return out


def assign_labels(feats, colors):
    """feats = {key: ball_features} → {key: (color, kind)}. 한 세트에는 번호마다 공이 하나뿐이다.
    1) 공 전체를 색 자리(흰 공 1, 8번 1, 색마다 2)에 한 번에 배정 (기준 색과의 거리 합 최소 = 헝가리안)
       → 노랑/주황처럼 가까운 색도 서로 비교해서 나뉘고, 연한 노랑 공이 흰 공 자리를 뺏지 못함.
         자리가 다 찼거나 어디에도 안 맞으면 ('?', '?')
    2) 색마다: 공이 둘이면 줄무늬 점수가 높은 쪽이 줄무늬 (같은 조명이라 둘의 순서는 노출과 무관),
       하나면 그 색의 줄무늬 기준과 비교 (기준을 2)에서만 써서 색 고르기에 영향을 주지 않음)"""
    keys = list(feats)
    if not keys:
        return {}
    n, m = len(keys), len(SLOTS)
    N = m + n                                           # 공마다 '?' 자리 하나씩
    C = np.zeros((N, N))
    for i, key in enumerate(keys):
        C[i, :m] = [slot_cost(feats[key], s, colors) for s in SLOTS]
        C[i, m:] = UNKNOWN_COST
    a = hungarian(C)
    out, by_color = {}, {}
    for i, key in enumerate(keys):
        color, kind = SLOTS[a[i]] if a[i] < m else ("?", "?")
        if kind == "colored":
            by_color.setdefault(color, []).append(key)
        else:
            out[key] = (color, kind)
    for color, ks in by_color.items():
        if len(ks) == 2:
            lo, hi = sorted(ks, key=lambda k: feats[k]["stripe"])
            out[lo], out[hi] = (color, "solid"), (color, "stripe")
        else:
            t = colors["stripe"].get(color, 0.3)
            out[ks[0]] = (color, "stripe" if feats[ks[0]]["stripe"] > t else "solid")
    return out


def ball_label(b):
    if b["kind"] == "cue":
        return "cue", None
    if b["kind"] == "eight":
        return "black", 8
    n = COLOR_NUM.get(b["color"])
    if n is None:
        return b["color"], None
    return f"{b['color']}-{b['kind']}", n + (8 if b["kind"] == "stripe" else 0)


# ------------------------------------------------------------------ 축 / 눈금 표시
def grid_ranges(a):
    """눈금 범위: x는 테이블이 마커보다 넓으므로 양쪽으로 한 칸 더, y는 마커 사이"""
    g = a.grid
    xs = np.arange(-g, a.dx + g + 1e-6, g)
    ys = np.arange(0, a.dy + 1e-6, g)
    return xs, ys


def draw_grid(img, pose, a):
    """테이블 면(z=0)에 x/y축과 눈금. 렌즈 왜곡 때문에 직선도 점을 촘촘히 투영해서 그림"""
    xs, ys = grid_ranges(a)
    x0, x1, y0, y1 = xs[0], xs[-1], ys[0], ys[-1]

    def line(p, q, col, th):
        t = np.linspace(0, 1, 40)[:, None]
        pts = pose.project(np.c_[(1 - t) * np.array(p) + t * np.array(q), np.zeros(len(t))])
        cv2.polylines(img, [np.int32(pts)], False, col, th, cv2.LINE_AA)

    for x in xs:
        if abs(x) > 1e-6:
            line((x, y0), (x, y1), (200, 200, 200), 1)
    for y in ys:
        if abs(y) > 1e-6:
            line((x0, y), (x1, y), (200, 200, 200), 1)
    # 축 (원점 = 2번 마커)
    line((x0, 0), (x1 + 3, 0), (0, 0, 255), 2)
    line((0, y0), (0, y1 + 3), (0, 200, 0), 2)
    for tip, base, col in [((x1 + 3, 0), (x1 + 1, 0), (0, 0, 255)), ((0, y1 + 3), (0, y1 + 1), (0, 200, 0))]:
        p = pose.project([[*tip, 0]])[0]
        b = pose.project([[*base, 0]])[0]
        cv2.arrowedLine(img, tuple(np.int32(b)), tuple(np.int32(p)), col, 2, cv2.LINE_AA, tipLength=0.8)
    font = cv2.FONT_HERSHEY_SIMPLEX

    def text(s_, xy, col, dx=0, dy=0):
        p = pose.project([[*xy, 0]])[0]
        o = (int(p[0]) + dx, int(p[1]) + dy)
        cv2.putText(img, s_, o, font, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, s_, o, font, 0.45, col, 1, cv2.LINE_AA)

    for x in xs:                                         # x 눈금 숫자 (x축 아래)
        text(f"{x:g}", (x, 0), (255, 255, 255), -8, 18)
    for y in ys:                                         # y 눈금 숫자 (y축 왼쪽)
        if abs(y) > 1e-6:
            text(f"{y:g}", (0, y), (255, 255, 255), -30, 5)
    text("x [cm]", (x1 + 3, 0), (0, 0, 255), 6, 5)
    text("y [cm]", (0, y1 + 3), (0, 200, 0), -20, -8)


def draw_grid_top(img, top, a):
    xs, ys = grid_ranges(a)
    P = lambda x, y: tuple(int(round(v)) for v in top.to_px(x, y))
    for x in xs:
        cv2.line(img, P(x, ys[0]), P(x, ys[-1]), (0, 0, 255) if abs(x) < 1e-6 else (200, 200, 200), 2 if abs(x) < 1e-6 else 1)
    for y in ys:
        cv2.line(img, P(xs[0], y), P(xs[-1], y), (0, 200, 0) if abs(y) < 1e-6 else (200, 200, 200), 2 if abs(y) < 1e-6 else 1)


# ------------------------------------------------------------------ 프레임 간 추적 + 위치 버퍼
class Track:
    def __init__(self, tid, b, t, n_buf, n_move):
        self.id = tid
        self.hist = deque(maxlen=max(n_buf, n_move))     # (t, x, y)
        self.feats = deque(maxlen=15)                    # 최근 프레임 특징값 (ball_features)
        self.n_buf, self.n_move = n_buf, n_move
        self.hits, self.miss = 0, 0
        self.moving = False
        self.add(b, t)

    def add(self, b, t):
        self.hist.append((t, b["x"], b["y"]))
        self.feats.append(b["feat"])
        self.hits += 1
        self.miss = 0

    def features(self):
        """최근 프레임 특징값의 중앙값 (hue는 원형 평균). 색이 잡힌 프레임이 절반이 안 되면 hue = None"""
        fs = list(self.feats)
        out = {k: float(np.median([f[k] for f in fs])) for k in ("pure", "s40", "stripe")}
        col = [f for f in fs if f["hue"] is not None]
        if len(col) * 2 < len(fs):
            out.update(hue=None, S=None, V=None)
            return out
        ang = np.radians([2 * f["hue"] for f in col])
        out["hue"] = float((np.degrees(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())) / 2) % 180)
        out["S"] = float(np.median([f["S"] for f in col]))
        out["V"] = float(np.median([f["V"] for f in col]))
        return out

    def _fit(self, pts, t):
        """최근 점들로 x(t), y(t) 직선 맞춤 → 시각 t 값"""
        a = np.array(pts)
        if len(a) < 2 or np.ptp(a[:, 0]) < 1e-6:
            return a[-1, 1], a[-1, 2]
        A = np.c_[a[:, 0] - a[-1, 0], np.ones(len(a))]
        cx = np.linalg.lstsq(A, a[:, 1], rcond=None)[0]
        cy = np.linalg.lstsq(A, a[:, 2], rcond=None)[0]
        dt = t - a[-1, 0]
        return cx[0] * dt + cx[1], cy[0] * dt + cy[1]

    def predict(self, t):
        """다음 프레임 위치 예측 (연결용)"""
        return self._fit(list(self.hist)[-self.n_move:], t)

    def position(self, move_thr):
        h = list(self.hist)
        if len(h) < 3:
            return h[-1][1], h[-1][2]
        old = np.array(h[:-2])[:, 1:]
        ref = np.median(old[-self.n_buf:], 0)
        d1 = np.hypot(*(np.array(h[-1][1:]) - ref))
        d2 = np.hypot(*(np.array(h[-2][1:]) - ref))
        # 한 프레임만 튀면(d2 작음) 정지로 보고 중앙값, 2프레임 연속 벗어나면 이동
        self.moving = d1 > move_thr and d2 > move_thr * 0.5
        if self.moving:
            return self._fit(h[-self.n_move:], h[-1][0])
        a = np.array(h[-self.n_buf:])[:, 1:]
        return tuple(np.median(a, 0))

class Tracker:
    def __init__(self, a, min_hits=2, colors=None):
        self.a, self.min_hits = a, min_hits
        self.colors = colors or load_colors(getattr(a, "colors", None))
        self.tracks, self.next_id = [], 1

    def update(self, balls, t):
        a = self.a
        preds = [tr.predict(t) for tr in self.tracks]
        pairs = []
        for i, (px, py) in enumerate(preds):
            for j, b in enumerate(balls):
                d = np.hypot(b["x"] - px, b["y"] - py)
                if d < a.gate:
                    pairs.append((d, i, j))
        used_t, used_b = set(), set()
        for d, i, j in sorted(pairs):                     # 가까운 쌍부터 연결
            if i in used_t or j in used_b:
                continue
            used_t.add(i)
            used_b.add(j)
            self.tracks[i].add(balls[j], t)
        for i, tr in enumerate(self.tracks):
            if i not in used_t:
                tr.miss += 1
        self.tracks = [tr for tr in self.tracks if tr.miss <= a.max_miss]
        for j, b in enumerate(balls):
            if j not in used_b:
                self.tracks.append(Track(self.next_id, b, t, a.buffer, a.move_buffer))
                self.next_id += 1
        shown = [tr for tr in self.tracks if tr.hits >= self.min_hits]   # 한 프레임만 나타난 것은 표시 안 함
        feats = {tr.id: tr.features() for tr in shown}
        labels = assign_labels(feats, self.colors)                       # 보이는 공 전체를 한 번에
        out = []
        for tr in shown:
            x, y = tr.position(a.move_thr)
            col, kind = labels[tr.id]
            lab, num = ball_label({"kind": kind, "color": col})
            out.append({"id": tr.id, "x": float(x), "y": float(y), "label": lab, "num": num, "color": col,
                        "kind": kind, "feat": feats[tr.id], "moving": tr.moving, "lost": tr.miss > 0})
        out.sort(key=lambda b: (b["num"] is None, b["num"] or 0, b["x"]))
        return out


# ------------------------------------------------------------------ main
def main():
    camio.setup_console()
    a = args()
    if a.list_cams:
        camio.print_cameras()
        return
    with open(a.params, encoding="utf-8") as f:
        cp = json.load(f)
    K = np.array(cp["mtx"], float)
    D = np.array(cp["dist_k1_k2_p1_p2_k3"], float)
    pw, ph = cp["image_size_wh"]

    cam, old_br = None, None
    if a.image:
        frames = iter([camio.imread(a.image)])       # cv2.imread는 Windows 한글 경로에서 실패
    else:
        cam = camio.Camera(a.dev, a.width, a.height, "MJPG", backend=a.backend)
        if not cam.isOpened():
            raise SystemExit(f"[오류] 카메라 열기 실패: {a.dev} (다른 프로그램이 쓰고 있지 않은지 확인"
                             + (", 번호/이름은 --list-cams" if camio.IS_WIN else "") + ")")
        print(f"[카메라] {cam.describe()}")
        old_br = cam.get_ctrl("brightness")
        cam.keep_auto_exposure()                     # 이 카메라는 수동 노출이 너무 어두움 → 자동 유지
        cam.set_ctrl("brightness", a.brightness)

        def gen():
            while True:
                ok, fr = cam.read()
                if not ok:
                    return
                yield fr
        frames = gen()

    stop = threading.Event()
    recorder = ShotRecorder() if a.stdin_control else None
    if a.stdin_control:
        threading.Thread(target=watch_stdin, args=(stop, recorder), daemon=True).start()
    try:
        run(a, frames, cam, K, D, pw, ph, stop, recorder)
    except KeyboardInterrupt:
        pass
    finally:                                         # Ctrl+C로 끊어도 밝기 복구
        if recorder is not None:
            recorder.close()
        if cam is not None:
            if old_br is not None:
                cam.set_ctrl("brightness", old_br)
            cam.release()
        cv2.destroyAllWindows()


def run(a, frames, cam, K, D, pw, ph, stop=None, recorder=None):
    r_cm = a.ball_d / 2
    pose = TablePose(K, D, a.dx, a.dy)
    colors = load_colors(a.colors)
    print(f"[색 기준] {colors['source']}")
    tracker = Tracker(a, min_hits=1 if a.image else 2, colors=colors)
    top = None
    notfelt = None
    show_top, show_dbg, show_grid = True, False, True
    last_print = 0.0
    fps_t, fps = time.monotonic(), 0.0
    camera_fps = cam.get(cv2.CAP_PROP_FPS) if cam is not None and recorder is not None else 30.0
    n_frames = 0
    gui = not (a.no_gui or a.image)
    felt_v = None
    note, note_until = "", 0.0                          # 키를 눌렀을 때 화면에 잠깐 띄우는 결과 (영문만 됨)
    ime_off = set()                                     # 입력기를 끈 창

    def show(name, img):
        cv2.imshow(name, img)
        if name not in ime_off and camio.disable_ime(name):   # 한글 모드여도 c, t 같은 키가 먹게
            ime_off.add(name)

    def close(name):
        cv2.destroyWindow(name)
        ime_off.discard(name)

    def say(text):
        nonlocal note, note_until
        note, note_until = text, time.monotonic() + 3.0

    for frame in frames:
        if stop is not None and stop.is_set():          # --stdin-control: GUI가 멈추라고 함
            break
        n_frames += 1
        if frame is None:
            raise SystemExit("[오류] 사진을 읽지 못함")
        if (frame.shape[1], frame.shape[0]) != (pw, ph):
            raise SystemExit(f"[오류] 영상 {frame.shape[1]}x{frame.shape[0]} ≠ 캘리브레이션 {pw}x{ph}")
        if recorder is not None:
            recorder.capture(frame, fps if n_frames > 10 else camera_fps)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # 마커는 매 프레임 검출, 자세가 0.3cm 이상 바뀌면 top view 다시 계산
        prev_t = None if pose.tvec is None else pose.tvec.copy()
        if pose.update(gray) and (top is None or np.linalg.norm(pose.tvec - prev_t) > 0.3):
            m = 14.0                                        # 마커 바깥 여유 (cm): 테이블이 마커보다 넓음
            top = TopView(pose, a.ppc, r_cm, -m, a.dx + m, -m, a.dy + m)
        vis = frame.copy()
        if show_grid and pose.tvec is not None:
            draw_grid(vis, pose, a)
        balls = []
        if top is not None:
            tv = top.warp(frame)
            dets, notfelt, felt_v = detect_balls(tv, r_cm * a.ppc)
            if notfelt is not None:
                for b in dets:
                    b["x"], b["y"] = top.to_world(b["u"], b["v"])
                balls = tracker.update(dets, time.monotonic())   # 버퍼로 다듬은 위치 + 번호 (한 번에 짝짓기)
                # 원본 화면에 표시
                for b in balls:
                    c = pose.project([[b["x"], b["y"], r_cm]])[0]
                    rr = pose.project([[b["x"] + r_cm, b["y"], r_cm]])[0]
                    rad = int(np.linalg.norm(rr - c))
                    col = DRAW_BGR.get(b["color"], (128, 128, 128))
                    th = 1 if b["lost"] else 2                    # 얇은 원 = 이번 프레임에 안 보여서 유지 중
                    cv2.circle(vis, tuple(np.int32(c)), rad + 2, (0, 0, 0), th + 1)
                    cv2.circle(vis, tuple(np.int32(c)), rad + 2, col, th)
                    t = f"{b['num'] if b['num'] else b['label']} ({b['x']:.1f},{b['y']:.1f}){' >' if b['moving'] else ''}"
                    o = (int(c[0]) - 40, int(c[1]) - rad - 6)
                    cv2.putText(vis, t, o, cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3)
                    cv2.putText(vis, t, o, cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
                if show_top:
                    tvis = tv.copy()
                    if show_grid:
                        draw_grid_top(tvis, top, a)
                    for b in balls:
                        u, v = top.to_px(b["x"], b["y"])
                        cv2.circle(tvis, (int(u), int(v)), int(r_cm * a.ppc), DRAW_BGR.get(b["color"]), 1 if b["lost"] else 2)
                        cv2.putText(tvis, str(b["num"] or b["label"][:3]), (int(u) - 8, int(v) + 5),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
                    if gui:
                        show("top view (z = ball center)", tvis)
                if show_dbg and gui:
                    show("not-felt mask", notfelt)

        # 상태 표시
        now = time.monotonic()
        fps = 0.9 * fps + 0.1 / max(now - fps_t, 1e-3) if fps else 1 / max(now - fps_t, 1e-3)
        fps_t = now
        st = (f"markers {pose.seen}  " + (f"cam h {pose.camera_height():.1f}cm  " if pose.tvec is not None else
                                         "NO TABLE POSE (need markers 0-3)  ") + f"balls {len(balls)}  {fps:.0f}fps"
              + (f"  felt V {felt_v:.0f} (ref {FELT_V_REF:.0f})" if felt_v is not None else ""))   # 노출 변화 확인용
        cv2.putText(vis, st, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
        cv2.putText(vis, st, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        if note and now < note_until:
            cv2.putText(vis, note, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
            cv2.putText(vis, note, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        if a.print_every and (a.image or now - last_print >= a.print_every):
            last_print = now
            print(f"\n[{time.strftime('%H:%M:%S')}] 공 {len(balls)}개  (x, y cm / 원점 = 2번 마커)")
            for b in balls:
                st_ = "이동" if b["moving"] else ("미검출" if b["lost"] else "")
                print(f"  #{b['id']:<3} {str(b['num'] or '-'):>2}  {b['label']:<14} x={b['x']:6.2f}  y={b['y']:6.2f}  {st_}")

        if a.image:
            base = os.path.splitext(a.image)[0]
            camio.imwrite(base + "_balls.png", vis)
            if top is not None and notfelt is not None:
                camio.imwrite(base + "_top.png", tvis)
            print(f"\n저장: {base}_balls.png, {base}_top.png")
            break

        if a.frames and n_frames >= a.frames:
            break
        if not gui:
            continue
        show("balls", vis)
        k = camio.wait_key(1)                           # 대문자·한글 자모도 영문 소문자로
        if k in (ord("q"), 27):
            break
        if k == ord("g"):
            show_grid = not show_grid
            say(f"grid {'on' if show_grid else 'off'}")
        if k == ord("t"):
            show_top = not show_top
            if not show_top:
                close("top view (z = ball center)")
            say(f"top view {'on' if show_top else 'off'}")
        if k == ord("d"):
            show_dbg = not show_dbg
            if not show_dbg:
                close("not-felt mask")
            say(f"debug mask {'on' if show_dbg else 'off'}")
        if k == ord("c"):
            ok, msg = cam.open_settings() if cam is not None else (False, "카메라가 아님")
            print(f"[카메라 설정] {msg}")
            say("camera settings opened (may be behind other windows)" if ok else "camera settings: not available")
        if k == ord("s"):
            os.makedirs(a.out, exist_ok=True)
            ts = time.strftime("%Y%m%d_%H%M%S")
            camio.imwrite(os.path.join(a.out, f"{ts}.png"), frame)          # 원본 (표시 없음)
            if top is not None:
                camio.imwrite(os.path.join(a.out, f"{ts}_top.png"), tv)     # 편 영상 (표시 없음, 색 분류 조정용)
            say(f"saved {a.out}/{ts}.png")
            with open(os.path.join(a.out, f"{ts}.csv"), "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["track_id", "num", "label", "color", "kind", "x_cm", "y_cm", "moving", "lost"])
                for b in balls:
                    w.writerow([b["id"], b["num"] or "", b["label"], b["color"], b["kind"], f"{b['x']:.2f}",
                                f"{b['y']:.2f}", int(b["moving"]), int(b["lost"])])
            print(f"저장: {a.out}/{ts}.png, {ts}_top.png, {ts}.csv")


if __name__ == "__main__":
    main()
