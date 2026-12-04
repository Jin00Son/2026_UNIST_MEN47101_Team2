#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MEN471 당구 샷 시스템 실행: 비전(카메라 → 공 위치) + GUI(샷 정하기 → shot_command)

  python run.py --dev "USB Camera"     # 이 카메라로 비전을 바로 켬 (번호/이름은 찾기 버튼 또는 아래)
  python run.py                        # 예시 배치로 GUI만 켬. 비전은 [비전 시작] 버튼
  python run.py --dev 2 --no-camera-window      # 트래커 카메라 창 없이
  python vision/ball_tracker.py --list-cams     # 카메라 목록
  python gui/test_pool_gui.py                   # 테스트 (창 없음)

옵션은 gui/app.py와 같다 (python run.py -h). 구조와 좌표계는 README.md.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "gui"))

import app  # noqa: E402

if __name__ == "__main__":
    app.main()
