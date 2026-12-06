#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
자동 샷 선택 (창 없이): 공 배치 -> 흰 공으로 가장 넣기 쉬운 공 -> shot_command

  python auto_shot.py                                 # 예시 배치 (gui/sample_tracker.txt)
  python auto_shot.py --state vision_log.txt          # 비전 출력 파일 (.txt 텍스트 또는 .json, 마지막 프레임)
  python auto_shot.py --random 16                     # 가짜 배치 (숫자 = 난수 씨앗)
  python auto_shot.py --only 5 --exclude 8            # 목적구 조건 (공 번호, 색, solid / stripe)
  python auto_shot.py --back-cm 10.25                 # 큐 자리 검사 거리를 고정 (로봇 가속 거리 90 mm + 공 반지름)
  python auto_shot.py --json                          # 결과를 JSON으로 (다른 프로그램이 읽을 때)
  python auto_shot.py --send                          # gui/outbox/shot_command.json 에 쓰기 (GUI의 Enter와 같음)

계산만으로 고른다 (gui/shot_select.py, 무료, LLM 없음). 사람 말로 요청하려면 LLM을 붙인다 (gui/llm_pick.py):
  python auto_shot.py --llm claude-cli --ask "초록색 공 넣어줘"      # Claude Code 로그인 사용 (API 키 불필요)
  python auto_shot.py --llm ollama --ask "..."                         # 내 컴퓨터의 오픈소스 모델 (무료, 느림)
  python auto_shot.py --llm gemini --ask "..."                         # GEMINI_API_KEY (무료 한도)

공이 움직이는 중이거나 안 보이는 공이 있으면 고르지 않는다 (정지 상태에서만).
--send 로 보내도 로봇은 바로 움직이지 않는다: 로봇 쪽(robot/fsm.py, 통합 GUI)에서 사람이 경로를 확인하고 승인해야 친다.
창에서 쓰려면 run.py / run_with_robot.py 의 [자동 조준] 버튼 (A 키).
"""
import argparse
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'gui'))

import clearance as clr  # noqa: E402
import llm_pick  # noqa: E402
import messages as msg  # noqa: E402
import shot_select as sel  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description='자동 샷 선택: 가장 넣기 쉬운 공을 계산으로 고른다')
    ap.add_argument('--state', help='비전 출력 파일 (.txt 또는 .json). 기본: gui/sample_tracker.txt')
    ap.add_argument('--random', nargs='?', type=int, const=-1, metavar='SEED', help='가짜 배치 (씨앗 생략 = 매번 다름)')
    ap.add_argument('--cue', help='칠 흰 공의 key (흰 공이 여러 개일 때, 예: "#5")')
    ap.add_argument('--only', nargs='+', default=[], metavar='BALL', help='이 공만 노림 (번호, 색, solid, stripe)')
    ap.add_argument('--exclude', nargs='+', default=[], metavar='BALL', help='이 공은 안 노림')
    ap.add_argument('--back-cm', type=float, metavar='CM',
                    help='큐 자리 검사: 흰 공 뒤 이 거리가 비어 있어야 침 (기본: gui/clearance.py의 세기 레벨별 10~30 cm)')
    ap.add_argument('--top', type=int, default=5, help='보여 줄 후보 수 (기본 5)')
    ap.add_argument('--force', action='store_true', help='움직이는 공·안 보이는 공이 있어도 계산')
    ap.add_argument('--llm', choices=llm_pick.BACKENDS, help='LLM이 후보 중 하나를 고르게 함 (기본: 계산 1순위)')
    ap.add_argument('--llm-model', help='LLM 모델 이름 (백엔드마다 기본값 있음)')
    ap.add_argument('--llm-url', help='OpenAI 호환 서버 주소 (예: http://localhost:11434/v1)')
    ap.add_argument('--ask', default='', help='LLM에 전할 요청 (예: "5번 공 넣어줘")')
    ap.add_argument('--json', action='store_true', help='결과를 JSON으로 출력')
    ap.add_argument('--send', action='store_true', help='고른 샷을 gui/outbox/shot_command.json 에 쓴다')
    a = ap.parse_args(argv)
    if a.ask and not a.llm:
        ap.error('--ask 는 --llm 과 함께 쓴다 (계산만으로는 --only / --exclude)')
    if a.back_cm is not None and not (math.isfinite(a.back_cm) and a.back_cm >= 100 * clr.CLEAR_R):
        ap.error('--back-cm 은 %g 이상 (큐가 흰 공 뒤에서 출발하는 최소 거리)' % (100 * clr.CLEAR_R))

    result = {'error': None, 'source': None, 'vision_time': None, 'warnings': [], 'still_problems': [],
              'chosen': None, 'command': None, 'reason': None, 'chosen_by': None, 'llm_error': None,
              'candidates': [], 'sent': None}

    def finish(code, text):
        if a.json:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            print(text)
        return code

    if a.random is not None:
        state, warnings = msg.random_table_state(seed=None if a.random < 0 else a.random), []
    else:
        try:
            state, warnings = msg.load_state(a.state or os.path.join(HERE, 'gui', 'sample_tracker.txt'))
        except (OSError, ValueError) as e:
            result['error'] = '공 배치를 읽지 못함: %s' % e
            return finish(3, result['error'])
    result.update(source=state.source, vision_time=state.stamp, warnings=warnings,
                  still_problems=sel.still_problems(state))

    if result['still_problems'] and not a.force:
        return finish(2, '고르지 않음 (정지 상태가 아님): %s\n공이 멈춘 뒤 다시 실행하세요 (--force 로 무시)'
                      % '; '.join(result['still_problems']))
    if not state.has_cue:                            # --force 로도 흰 공 없이는 칠 수 없음
        result['reason'] = '흰 공이 없음'
        return finish(1, '고른 샷 없음: 흰 공이 없음')
    if a.cue and a.cue not in state.cue_keys:
        return finish(2, '흰 공 key "%s"가 없음 (있는 흰 공: %s)' % (a.cue, ', '.join(state.cue_keys) or '없음'))
    if not a.cue and len(state.cue_keys) > 1:
        return finish(2, '흰 공이 %d개 검출됨: --cue 로 칠 공을 고르세요 (%s)'
                      % (len(state.cue_keys), ', '.join(state.cue_keys)))

    blocked = None                                   # 기본: 기본 GUI와 같은 규칙 (세기 레벨별 거리)
    if a.back_cm is not None:
        cue = state.by_key[a.cue or state.cue_keys[0]]
        others = [(b.x, b.y, b.label) for b in state.balls if b.key != cue.key]

        def blocked(phi, level):
            return clr.blocked_phi((cue.x, cue.y), others, phi, radius=a.back_cm / 100.0)
    shots = sel.rank_shots(state, cue_key=a.cue, blocked=blocked, only=a.only, exclude=a.exclude)
    result['candidates'] = [sh.to_dict() for sh in shots]
    lines = ['공 %d개 · 출처 %s%s' % (len(state.balls), state.source,
                                  (' · 프레임 %s' % state.stamp) if state.stamp else '')]
    lines += ['  %d. %s' % (sh.id, sh.describe()) for sh in shots[:a.top]]
    if len(shots) > a.top:
        lines.append('  ... 후보 %d개 더' % (len(shots) - a.top))

    chosen = next((sh for sh in shots if sh.ok), None)
    reason, by = '계산 1순위 (가장 쉬운 샷)', 'calc'
    if a.llm and chosen is not None:
        choice = llm_pick.pick(shots, a.ask, backend=a.llm, model=a.llm_model, base_url=a.llm_url)
        chosen, reason = choice.shot, choice.reason
        by = a.llm if choice.source == 'llm' else 'calc'
        result['llm_error'] = choice.error
        if choice.error:
            lines.append('LLM 실패 -> 계산 1순위를 씀: %s' % choice.error)
    if chosen is None:
        result['reason'] = reason if by != 'calc' else '바로 넣을 수 있는 공이 없음'
        lines.append('고른 샷 없음: %s' % result['reason'])
        return finish(1, '\n'.join(lines))

    cmd = sel.command_for(state, chosen, a.cue)
    result.update(chosen=chosen.to_dict(), command=cmd.to_dict(), reason=reason, chosen_by=by)
    lines.append('고른 샷 (%s): %d. %s' % (by, chosen.id, chosen.describe()))
    if by != 'calc':
        lines.append('이유: %s' % reason)
    lines.append(cmd.to_json())
    if a.send:
        chosen.pred.names = state.labels()          # 로그의 예상 결과 문장에 공 이름이 나오게
        result['sent'] = msg.write_outbox(cmd, chosen.pred, state)
        lines.append('보냄: %s (로봇 쪽에서 경로 확인 후 승인해야 움직임)' % result['sent'])
    return finish(0, '\n'.join(lines))


if __name__ == '__main__':
    sys.exit(main())
