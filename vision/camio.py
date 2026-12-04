# -*- coding: utf-8 -*-
"""
카메라 열기·설정, 콘솔 출력, 이미지 파일 입출력 — Linux와 Windows 공통
(ball_tracker.py, capture_calib.py, calib_tutorial.py가 사용. 이 파일은 cv2보다 먼저 import)

            백엔드       카메라 설정                              --dev 예
  Linux     V4L2         v4l2-ctl (sudo apt install v4l-utils)    /dev/video0, /dev/v4l/by-id/..., 0
  Windows   DirectShow   OpenCV 속성 + 드라이버 설정 창 (c 키)     0, 1, ... 또는 이름 일부 "USB Camera"
                                                                  (이름으로 고르기: pip install pygrabber)

Windows에서 따로 처리하는 것
  - cv2.imread/imwrite는 경로에 한글이 있으면 실패 (None / 저장 안 됨) → imread(), imwrite() 사용
  - 출력을 파일·파이프로 받으면 cp949로 인코딩돼 ⚠ 같은 글자에서 죽음 → setup_console()로 UTF-8
  - DirectShow는 열 때 FOURCC·해상도를 같이 넘겨야 MJPG로 열림
    (Linux 코드처럼 열고 나서 FOURCC → 해상도 순으로 set하면 YUY2로 열려 1280x720에서 10fps)
  - DirectShow에서는 FPS를 set하지 않음 (set하면 FOURCC 없이 다시 열려 YUY2로 돌아감)
  - 한국어 입력기가 한글 모드면 OpenCV 창에서 c를 눌러도 'ㅊ' 조합 중으로 잡혀 waitKey에 안 옴
    → 창마다 disable_ime(), 키는 wait_key()로 읽기 (대문자·한글 자모도 같은 영문 소문자로)
"""
import os
import re
import subprocess
import sys

# --backend msmf: 여는 데 20초 넘게 걸리는 문제 회피. cv2를 import하기 전에 설정해야 효과 있음
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

IS_WIN = sys.platform.startswith("win")
IS_LINUX = sys.platform.startswith("linux")
DEFAULT_DEV = "0" if IS_WIN else "/dev/video0"
BACKENDS = {"v4l2": cv2.CAP_V4L2, "dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF, "any": cv2.CAP_ANY}
BACKEND_CHOICES = ["auto"] + list(BACKENDS)
DEV_HELP = ("카메라. Linux: /dev/video0 또는 번호, Windows: 번호(0, 1, ...) 또는 이름 일부 "
            "(--list-cams로 확인)")

# Windows --ctrl 이름 → OpenCV 속성 (값은 드라이버 원래 단위. brightness는 Linux v4l2와 같은 값)
CTRL_PROPS = {
    "brightness": cv2.CAP_PROP_BRIGHTNESS, "contrast": cv2.CAP_PROP_CONTRAST,
    "saturation": cv2.CAP_PROP_SATURATION, "hue": cv2.CAP_PROP_HUE, "gamma": cv2.CAP_PROP_GAMMA,
    "sharpness": cv2.CAP_PROP_SHARPNESS, "gain": cv2.CAP_PROP_GAIN, "backlight": cv2.CAP_PROP_BACKLIGHT,
    "exposure": cv2.CAP_PROP_EXPOSURE,          # DirectShow: log2(초), 예 -6 = 1/64초. set하면 수동 노출
    "autofocus": cv2.CAP_PROP_AUTOFOCUS, "focus": cv2.CAP_PROP_FOCUS,
    "auto_wb": cv2.CAP_PROP_AUTO_WB, "wb_temperature": cv2.CAP_PROP_WB_TEMPERATURE,
    "zoom": cv2.CAP_PROP_ZOOM,
}
# Linux(v4l2) 이름으로 줘도 같은 설정으로
CTRL_ALIAS = {"focus_absolute": "focus", "focus_automatic_continuous": "autofocus", "focus_auto": "autofocus",
              "white_balance_automatic": "auto_wb", "white_balance_temperature": "wb_temperature",
              "backlight_compensation": "backlight", "zoom_absolute": "zoom"}


# ------------------------------------------------------------------ OpenCV 창 키 입력
# 두벌식 한글 자모 -> 같은 자리 영문 키 (입력기를 못 끈 경우에도 명령이 먹게)
HANGUL_KEYS = dict(zip("ㅂㅈㄷㄱㅅㅛㅕㅑㅐㅔㅁㄴㅇㄹㅎㅗㅓㅏㅣㅋㅌㅊㅍㅠㅜㅡ", "qwertyuiopasdfghjklzxcvbnm"))


def disable_ime(title):
    """Windows: 이 OpenCV 창(제목 title)에서 입력기(IME)를 끈다. 창을 만든 뒤(imshow 뒤) 한 번 부르면 된다.
    한국어 입력기가 한글 모드면 키가 조합 중인 글자로 잡혀 waitKey에 안 오기 때문.
    → 끝났으면 True (Windows가 아니면 할 일이 없으니 True), 창을 아직 못 찾았으면 False"""
    if not IS_WIN:
        return True
    import ctypes
    from ctypes import wintypes
    user32, imm32 = ctypes.windll.user32, ctypes.windll.imm32
    user32.FindWindowW.restype = wintypes.HWND
    user32.FindWindowW.argtypes = (wintypes.LPCWSTR, wintypes.LPCWSTR)
    imm32.ImmAssociateContextEx.restype = wintypes.BOOL
    imm32.ImmAssociateContextEx.argtypes = (wintypes.HWND, ctypes.c_void_p, wintypes.DWORD)
    hwnd = user32.FindWindowW("Main HighGUI class", title) or user32.FindWindowW(None, title)
    if not hwnd:
        return False
    imm32.ImmAssociateContextEx(hwnd, None, 1)        # 1 = IACE_CHILDREN: 그림이 그려지는 자식 창까지
    return True


def ime_enabled(title):
    """Windows: 이 프로세스의 이 창에 입력기가 붙어 있나 (테스트용. 다른 프로세스 창은 못 봄). 창이 없으면 None"""
    if not IS_WIN:
        return False
    import ctypes
    from ctypes import wintypes
    user32, imm32 = ctypes.windll.user32, ctypes.windll.imm32
    user32.FindWindowW.restype = wintypes.HWND
    user32.FindWindowW.argtypes = (wintypes.LPCWSTR, wintypes.LPCWSTR)
    user32.GetWindow.restype = wintypes.HWND
    user32.GetWindow.argtypes = (wintypes.HWND, wintypes.UINT)
    imm32.ImmGetContext.restype = ctypes.c_void_p
    imm32.ImmGetContext.argtypes = (wintypes.HWND,)
    imm32.ImmReleaseContext.argtypes = (wintypes.HWND, ctypes.c_void_p)
    hwnd = user32.FindWindowW("Main HighGUI class", title)
    if not hwnd:
        return None
    on = False
    for h in (hwnd, user32.GetWindow(hwnd, 5)):          # 5 = GW_CHILD (그림이 그려지는 창)
        ctx = imm32.ImmGetContext(h) if h else None
        if ctx:
            imm32.ImmReleaseContext(h, ctx)
            on = True
    return on


def wait_key(delay=1):
    """cv2.waitKey 대신. 글자 키는 영문 소문자 코드로 (Caps Lock·Shift 대문자, 한글 자모 'ㅊ' -> 'c').
    Esc = 27, 없으면 -1, 그 밖의 특수 키는 waitKeyEx 값 그대로"""
    k = cv2.waitKeyEx(delay)
    if k < 0:
        return -1
    if IS_WIN and 0x81 <= k <= 0xFE:
        # OpenCV 창은 ANSI 창이라 한글이 CP949 두 바이트(WM_CHAR 두 번)로 온다: 'ㅂ' = 0xA4 0xB2
        k2 = cv2.waitKeyEx(5)
        try:
            ch = bytes([k, k2]).decode("cp949") if 0 <= k2 <= 0xFF else ""
        except UnicodeDecodeError:
            ch = ""
    else:
        ch = chr(k) if k < 0x110000 else ""
    ch = HANGUL_KEYS.get(ch, ch)
    if len(ch) == 1 and ch.isascii():
        return ord(ch.lower())
    return k


# ------------------------------------------------------------------ 콘솔 / 이미지 파일
def setup_console():
    """Windows: 출력이 파일·파이프로 갈 때 기본 인코딩이 cp949라 ⚠·≠ 같은 글자에서 UnicodeEncodeError
    → UTF-8로 (GUI도 비전 출력을 UTF-8로 읽음). 공통: 줄 단위로 바로 내보냄 (GUI가 실시간으로 받음)"""
    for s in (sys.stdout, sys.stderr):
        try:
            if IS_WIN:
                s.reconfigure(encoding="utf-8", errors="replace")
            s.reconfigure(line_buffering=True)
        except (AttributeError, ValueError):
            pass


def imread(path, flags=cv2.IMREAD_COLOR):
    """cv2.imread와 같음. Windows에서 경로에 한글이 있어도 읽힘 (cv2.imread는 None)"""
    try:
        buf = np.fromfile(path, np.uint8)
    except OSError:
        return None
    return cv2.imdecode(buf, flags) if buf.size else None


def imwrite(path, img, params=()):
    """cv2.imwrite와 같음. Windows에서 경로에 한글이 있어도 저장됨 (cv2.imwrite는 저장 실패)"""
    ok, buf = cv2.imencode(os.path.splitext(path)[1] or ".png", img, list(params))
    if ok:
        buf.tofile(path)
    return bool(ok)


# ------------------------------------------------------------------ 카메라 찾기
def camera_names():
    """Windows DirectShow 카메라 이름 목록 (순서 = --dev 번호). pygrabber가 없거나 Windows가 아니면 None"""
    if not IS_WIN:
        return None
    try:
        from pygrabber.dshow_graph import FilterGraph
        return list(FilterGraph().get_input_devices())
    except Exception:                       # ImportError, COM 오류
        return None


def print_cameras():
    """--list-cams"""
    if not IS_WIN:
        ok, out = v4l2(None, "--list-devices", any_dev=True)
        print(out)
        return
    names = camera_names()
    print("[카메라 목록] (Windows DirectShow)")
    if names is not None:
        for i, n in enumerate(names):
            print(f"  --dev {i}   {n}")
        if not names:
            print("  (카메라 없음)")
        return
    print("  (이름을 보려면 pip install pygrabber — 지금은 번호를 하나씩 열어서 확인)")
    try:                                    # 없는 번호를 열 때 나오는 OpenCV 경고 숨기기
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
    except AttributeError:
        pass
    miss = 0
    for i in range(10):                     # OBS 가상 카메라처럼 열리지 않는 번호 뒤에도 카메라가 있을 수 있음
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        ok = cap.isOpened() and cap.read()[0]
        size = f"{int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}"
        cap.release()
        if ok:
            print(f"  --dev {i}   (기본 해상도 {size})")
            miss = 0
        else:
            print(f"  --dev {i}   열기 실패 (없음 / 다른 프로그램이 사용 중 / 가상 카메라)")
            miss += 1
            if miss >= 2:
                break


def resolve_device(dev):
    """--dev → (VideoCapture 소스, v4l2 장치 경로 또는 None, 파일 여부, 카메라 이름 또는 None)"""
    dev = str(dev)
    if IS_WIN:
        if dev.isdigit():
            names = camera_names()
            i = int(dev)
            return i, None, False, (names[i] if names and i < len(names) else None)
        if os.path.isfile(dev):
            return dev, None, True, None
        names = camera_names()
        if names is None:
            sys.exit(f"[오류] --dev {dev}: 번호(0, 1, ...)로 주세요. 이름으로 고르려면 pip install pygrabber")
        hits = [i for i, n in enumerate(names) if dev.lower() in n.lower()]
        exact = [i for i in hits if names[i].lower() == dev.lower()]
        if len(exact) == 1 or len(hits) == 1:
            i = (exact or hits)[0]
            return i, None, False, names[i]
        lst = "\n".join(f"  --dev {i}   {n}" for i, n in enumerate(names)) or "  (카메라 없음)"
        why = "같은 이름이 여러 개 → 번호로 지정" if hits else "이름이 맞는 카메라 없음"
        sys.exit(f"[오류] --dev {dev}: {why}\n{lst}")
    # Linux
    if dev.isdigit():
        return int(dev), f"/dev/video{dev}", False, None
    real = os.path.realpath(dev)
    m = re.fullmatch(r"/dev/video(\d+)", real)
    if m:
        return int(m.group(1)), real, False, None
    if os.path.isfile(dev):
        return dev, None, True, None
    sys.exit(f"[오류] 장치 없음: {dev}  (v4l2-ctl --list-devices 로 확인)")


# ------------------------------------------------------------------ Linux v4l2-ctl
def v4l2(devpath, *args, any_dev=False):
    """v4l2-ctl 실행 → (성공 여부, 출력)"""
    if devpath is None and not any_dev:
        return False, "(파일 입력 — v4l2 없음)"
    cmd = ["v4l2-ctl"] + ([] if devpath is None else ["-d", devpath]) + list(args)
    try:
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, timeout=5)
    except FileNotFoundError:
        return False, "v4l2-ctl 없음 → sudo apt install v4l-utils"
    except subprocess.TimeoutExpired:
        return False, "v4l2-ctl 응답 없음"
    out = (r.stdout + r.stderr).strip()
    ok = r.returncode == 0 and not re.search(r"(?i)unknown control|error|invalid|failed", out)
    return ok, out


def fourcc_str(v):
    v = int(v)
    if 0 <= v < 256:                        # MSMF는 FOURCC 대신 내부 번호를 돌려줌
        return str(v)
    return "".join(chr((v >> (8 * i)) & 0xFF) for i in range(4))


# ------------------------------------------------------------------ 카메라
class Camera:
    """VideoCapture + 카메라 설정 (Linux: v4l2-ctl, Windows: OpenCV 속성). 원래 VideoCapture는 .cap"""

    def __init__(self, dev, width=None, height=None, fourcc="MJPG", fps=None, backend="auto", buffersize=None):
        self.dev = str(dev)
        self.src, self.v4l2_dev, self.is_file, self.name = resolve_device(self.dev)
        if backend == "auto":
            backend = "dshow" if IS_WIN else ("v4l2" if IS_LINUX else "any")
        self.backend = "file" if self.is_file else backend
        self.cap = self._open(width, height, fourcc, fps, buffersize)

    def _open(self, w, h, fourcc, fps, buffersize):
        if self.is_file:
            return cv2.VideoCapture(self.src)
        if fourcc and IS_WIN and fourcc.upper() == "YUYV":
            fourcc = "YUY2"                                     # Windows에서의 이름
        fcc = cv2.VideoWriter_fourcc(*fourcc) if fourcc else None
        api = BACKENDS[self.backend]
        if self.backend == "dshow":
            params = ([cv2.CAP_PROP_FOURCC, fcc] if fcc else []) + \
                     ([cv2.CAP_PROP_FRAME_WIDTH, w, cv2.CAP_PROP_FRAME_HEIGHT, h] if w and h else [])
            cap = cv2.VideoCapture(self.src, api, params)
            if fcc and w and h and cap.isOpened() and int(cap.get(cv2.CAP_PROP_FOURCC)) != fcc:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)            # 다른 OpenCV 버전 대비: 해상도 → FOURCC 순서
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
                cap.set(cv2.CAP_PROP_FOURCC, fcc)
            return cap
        cap = cv2.VideoCapture(self.src, api)                   # V4L2 (원래 Linux 코드 순서 그대로) / MSMF
        if fcc and self.backend != "msmf":
            cap.set(cv2.CAP_PROP_FOURCC, fcc)
        if w:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        if h:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        if fps:
            cap.set(cv2.CAP_PROP_FPS, fps)
        if buffersize:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, buffersize)
        return cap

    # VideoCapture처럼 쓰기
    def isOpened(self):
        return self.cap.isOpened()

    def read(self):
        return self.cap.read()

    def get(self, prop):
        return self.cap.get(prop)

    def release(self):
        self.cap.release()

    def describe(self):
        if self.is_file:
            return f"파일 {self.src}"
        w, h = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        name = f" \"{self.name}\"" if self.name else ""
        dev = self.v4l2_dev or f"--dev {self.src}"
        return f"{dev}{name}  {w}x{h} {fourcc_str(self.cap.get(cv2.CAP_PROP_FOURCC))}  ({self.backend})"

    # ---- 설정
    def _prop(self, name):
        return CTRL_PROPS.get(CTRL_ALIAS.get(name, name))

    def get_ctrl(self, name):
        """설정값(정수). 못 읽으면 None"""
        if self.is_file:
            return None
        if self.v4l2_dev:
            ok, out = v4l2(self.v4l2_dev, "--get-ctrl", name)
            m = re.search(r":\s*(-?\d+)", out)
            return int(m.group(1)) if m else None
        prop = self._prop(name)
        return None if prop is None else int(round(self.cap.get(prop)))

    def set_ctrl(self, name, val):
        """설정 바꾸기 → (성공 여부, 메시지)"""
        if self.is_file:
            return False, "(파일 입력)"
        if self.v4l2_dev:
            return v4l2(self.v4l2_dev, "-c", f"{name}={val}")
        prop = self._prop(name)
        if prop is None:
            return False, f"모르는 설정 이름 {name} (가능: {', '.join(CTRL_PROPS)})"
        try:
            ok = self.cap.set(prop, float(val))
        except ValueError:
            return False, f"값이 숫자가 아님: {val}"
        return ok, "" if ok else "카메라/백엔드가 지원하지 않음"

    def set_ctrl_str(self, s):
        """--ctrl NAME=VAL"""
        if self.v4l2_dev:
            return v4l2(self.v4l2_dev, "-c", s)
        name, _, val = s.partition("=")
        return self.set_ctrl(name.strip(), val.strip())

    def list_ctrls(self):
        """→ (성공 여부, 설정 목록 텍스트)"""
        if self.v4l2_dev or self.is_file:
            return v4l2(self.v4l2_dev, "--list-ctrls")
        lines = []
        for name, prop in CTRL_PROPS.items():
            v = self.cap.get(prop)
            if v == -1 and name not in ("brightness", "hue", "exposure"):   # -1 = 지원 안 함
                continue
            lines.append(f"{name:<15} = {v:g}")
        lines.append("(자동노출 켜짐 여부는 OpenCV로 못 읽음 → c 키 설정 창에서 확인)")
        return True, "\n".join(lines)

    def keep_auto_exposure(self):
        """자동노출 유지 (이 카메라는 수동 노출이 너무 어두움)
        Linux: auto_exposure=3 (Aperture Priority = 자동)
        Windows: OpenCV로는 자동노출을 확실히 켤 방법이 없어 건드리지 않음 (기본이 자동).
                 화면이 검으면 c 키 → 설정 창에서 노출 '자동' 체크"""
        if self.v4l2_dev:
            return self.set_ctrl("auto_exposure", 3)
        return False, "건드리지 않음"

    def lock_focus(self):
        """AF 끄고 지금 초점으로 고정 → (성공 여부, 메시지)"""
        if self.v4l2_dev or self.is_file:
            for name in ("focus_automatic_continuous", "focus_auto"):
                ok, _ = v4l2(self.v4l2_dev, "-c", f"{name}=0")
                if ok:
                    ok2, val = v4l2(self.v4l2_dev, "-C", "focus_absolute")
                    v = val if ok2 else "focus_absolute 읽기 실패"
                    return True, f"{name}=0 적용, {v}  → 다음부턴 --ctrl {name}=0 --ctrl focus_absolute=<값>"
            return False, "AF 컨트롤 없음 (고정초점 카메라이거나 v4l2-ctl 없음)"
        if self.cap.set(cv2.CAP_PROP_AUTOFOCUS, 0):
            v = int(round(self.cap.get(cv2.CAP_PROP_FOCUS)))
            return True, f"autofocus=0 적용, focus={v}  → 다음부턴 --ctrl autofocus=0 --ctrl focus={v}"
        return False, "AF 컨트롤 없음 (고정초점 카메라)"

    def open_settings(self):
        """Windows: 카메라 드라이버 설정 창 (노출 자동/수동, 밝기, 초점 등)"""
        if self.backend == "dshow" and self.cap.set(cv2.CAP_PROP_SETTINGS, 1):
            return True, "카메라 설정 창 열림 (다른 창 뒤에 있을 수 있음)"
        if self.v4l2_dev:
            return False, f"Linux는 설정 창 없음 → v4l2-ctl -d {self.v4l2_dev} --list-ctrls"
        return False, "이 백엔드는 설정 창 없음 (--backend dshow 에서만)"
