"""
llm_pick.py - (선택 기능) 계산으로 구한 후보 샷 중 하나를 LLM이 고른다.

샷의 각도·세기는 shot_select.py가 계산한다. LLM은 숫자를 만들지 않고 "후보 번호 하나"만 고른다:
  - 사람 말로 한 요청을 반영 ("5번 공 넣어줘", "8번은 빼고", "줄무늬만")
  - 고른 이유를 한두 문장으로 설명
LLM이 틀린 번호를 내거나, 응답이 없거나, 설치가 안 돼 있으면 계산 1순위 샷을 그대로 쓴다 (fallback).
그래서 LLM 없이도 시스템은 똑같이 돈다. 요청이 없으면 LLM을 부를 이유가 없다 (1순위 = 가장 쉬운 샷).

백엔드 (BACKENDS)
  claude-cli  Claude Code CLI (`claude -p`). Claude 구독 로그인을 그대로 쓴다. API 키 불필요.
  anthropic   Claude API (공식 SDK: pip install anthropic). ANTHROPIC_API_KEY 필요. 종량제.
  ollama      내 컴퓨터에서 도는 오픈소스 모델 (https://ollama.com). 무료, 인터넷 불필요, CPU만 있으면 느림.
  gemini / groq / openrouter   무료 등급이 있는 호스팅 API (각 사이트에서 키 발급, 아래 OPENAI_COMPATIBLE 참고).
  openai      그 밖의 OpenAI 호환 서버 (--llm-url 로 주소 지정)
뒤의 다섯은 모두 OpenAI 호환 /chat/completions 형식이라 같은 코드(표준 라이브러리 urllib)로 부른다.
"""

import http.client
import json
import os
import re
import shutil
import subprocess
import tempfile
import urllib.error
import urllib.request

SYSTEM = (
    'You pick one billiards shot for a robot arm. A geometry program has already computed every candidate '
    'shot and its numbers; you never compute angles or invent shots. You only choose one candidate id.\n'
    'Rules:\n'
    '- Choose only from the "candidates" list. Candidates are sorted easiest first (highest success_prob).\n'
    '- With no operator request, choose the first candidate.\n'
    '- With an operator request (for example a ball number, a colour, solids or stripes, or balls to avoid), '
    'choose the easiest candidate that satisfies it. Ball numbers: 1-7 are solid, 9-15 are striped, 8 is black.\n'
    '- If no candidate satisfies the request, answer choice 0 and say why. The "unavailable" list explains '
    'shots that exist geometrically but cannot be played (blocked cue, not enough power, cue ball scratch).\n'
    'Answer with JSON only: {"choice": <candidate id or 0>, "reason": "<one or two short sentences in Korean>"}'
)

SCHEMA = {
    'type': 'object',
    'properties': {
        'choice': {'type': 'integer', 'description': 'candidate id, or 0 if no candidate fits the request'},
        'reason': {'type': 'string', 'description': 'one or two short sentences in Korean'},
    },
    'required': ['choice', 'reason'],
    'additionalProperties': False,
}

# OpenAI 호환 서버: (주소, API 키 환경변수, 기본 모델). 2026-12-06에 각 공식 문서에서 확인한 값.
# 무료 모델 이름은 자주 바뀐다. 안 되면 --llm-model 로 지금 있는 모델을 지정할 것.
#   ollama      설치: curl -fsSL https://ollama.com/install.sh | sh  ->  ollama pull qwen3:4b-instruct-2507-q4_K_M (2.5 GB)
#               한국어 위주면 exaone3.5:2.4b (1.6 GB). GPU 없이 CPU로 돌면 한 번에 30초~2분 걸릴 수 있다 (추정).
#   gemini      https://aistudio.google.com 에서 키 발급 (카드 불필요). 무료 등급은 입력이 제품 개선에 쓰일 수 있음.
#   groq        https://console.groq.com 에서 키 발급. 무료 등급 한도는 계정 화면에서 확인.
#   openrouter  https://openrouter.ai 에서 키 발급. ':free' 모델은 결제 없이 하루 50회.
OPENAI_COMPATIBLE = {
    'ollama': ('http://localhost:11434/v1', None, 'qwen3:4b-instruct-2507-q4_K_M'),
    'gemini': ('https://generativelanguage.googleapis.com/v1beta/openai', 'GEMINI_API_KEY', 'gemini-2.5-flash-lite'),
    'groq': ('https://api.groq.com/openai/v1', 'GROQ_API_KEY', 'openai/gpt-oss-20b'),
    'openrouter': ('https://openrouter.ai/api/v1', 'OPENROUTER_API_KEY', 'google/gemma-4-31b-it:free'),
    'openai': (None, 'LLM_API_KEY', None),
}
DEFAULT_MODEL = {'claude-cli': 'haiku', 'anthropic': 'claude-haiku-5-5'}   # 후보 번호 하나만 고르므로 가장 싼 모델로 충분
BACKENDS = ('claude-cli', 'anthropic') + tuple(OPENAI_COMPATIBLE)
TIMEOUT_S = 90


class LlmError(Exception):
    """LLM을 못 불렀거나 응답을 못 읽음 (메시지는 화면에 그대로 보여 줄 수 있는 한 줄)"""


class Choice:
    def __init__(self, shot, reason, source, error=None):
        self.shot = shot          # 고른 shot_select.Shot (None = 요청에 맞는 샷이 없음)
        self.reason = reason      # 이유 (LLM이 쓴 문장, fallback이면 계산 설명)
        self.source = source      # 'llm' | 'fallback'
        self.error = error        # fallback이 된 이유 (없으면 None)


def build_prompt(shots, instruction=''):
    """후보 표 + 요청 -> LLM에 줄 사용자 메시지 (JSON 한 덩어리)"""
    def row(sh):
        d = sh.to_dict()
        return {k: d[k] for k in ('id', 'label', 'pocket', 'success_prob', 'margin_deg', 'cut_deg',
                                  'cue_dist_m', 'obj_dist_m', 'stroke_level')}
    payload = {
        'operator_request': instruction.strip() or None,
        'candidates': [row(sh) for sh in shots if sh.ok],
        'unavailable': [{'label': sh.label, 'pocket': sh.pocket.name, 'why': sh.status, 'note': sh.note}
                        for sh in shots if not sh.ok],
        'field_notes': {
            'label': 'ball name in Korean: "<number>번 <colour> [줄무늬 = striped] #<tracker id>"',
            'success_prob': 'estimated chance the ball drops (0-1)',
            'margin_deg': 'aim error the shot tolerates, degrees',
            'cut_deg': 'cut angle, 0 = straight',
        },
    }
    return json.dumps(payload, ensure_ascii=False, indent=1)


def parse_choice(text):
    """LLM 응답 텍스트 -> (choice, reason). JSON 앞뒤에 다른 글이 붙어 있어도 읽는다. 못 읽으면 LlmError"""
    if isinstance(text, dict):
        data = text
    elif not isinstance(text, str):
        raise LlmError('응답이 글자가 아님: %r' % (text,))
    else:
        data = None
        for m in re.finditer(r'\{', text):
            try:
                data, _ = json.JSONDecoder().raw_decode(text[m.start():])
            except ValueError:
                continue
            if isinstance(data, dict) and 'choice' in data:
                break
            data = None
        if data is None:
            raise LlmError('응답에서 JSON을 찾지 못함: %r' % (text or '')[:120])
    choice = data.get('choice')
    if isinstance(choice, str) and re.fullmatch(r'-?\d{1,9}', choice.strip()):
        choice = int(choice.strip())
    if isinstance(choice, bool) or not isinstance(choice, int):
        raise LlmError('choice가 정수가 아님: %r' % (choice,))
    return choice, str(data.get('reason') or '').strip()


# ---------------------------------------------------------------------------
# 백엔드
# ---------------------------------------------------------------------------
def _claude_cli(prompt, model, timeout):
    exe = shutil.which('claude')
    if exe is None:
        raise LlmError('claude CLI가 없음 (https://claude.com/claude-code 설치 후 `claude` 로 로그인)')
    # 도구·MCP·슬래시 명령을 모두 끄고 시스템 프롬프트를 바꿔서, 글 -> JSON 한 번만 하게 한다 (호출당 입력 약 2천 토큰).
    # 시스템 프롬프트는 파일로 넘긴다: Windows에서 claude가 .cmd 로 깔린 경우 줄바꿈·따옴표·< > 가 든 인자는 깨진다.
    # 같은 이유로 .cmd / .bat 이면 --json-schema(따옴표가 든 JSON 인자)를 빼고 응답 글에서 JSON을 읽는다.
    fd, system_file = tempfile.mkstemp(suffix='.txt', prefix='llm_pick_')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            f.write(SYSTEM)
        cmd = [exe, '-p', '--output-format', 'json', '--model', model, '--system-prompt-file', system_file,
               '--tools', '', '--no-session-persistence', '--strict-mcp-config', '--disable-slash-commands']
        if not exe.lower().endswith(('.cmd', '.bat')):
            cmd += ['--json-schema', json.dumps(SCHEMA)]
        try:
            done = subprocess.run(cmd, input=prompt, capture_output=True, text=True, encoding='utf-8',
                                  errors='replace', timeout=timeout)
        except subprocess.TimeoutExpired:
            raise LlmError('claude CLI가 %d초 안에 답하지 않음' % timeout)
        except OSError as e:
            raise LlmError('claude CLI 실행 실패: %s' % e)
    finally:
        try:
            os.remove(system_file)
        except OSError:
            pass
    try:
        out = json.loads(done.stdout)
    except ValueError:
        tail = (done.stderr or done.stdout or '').strip().splitlines()
        raise LlmError('claude CLI 오류: %s' % (tail[-1] if tail else '출력 없음 (exit %d)' % done.returncode))
    if isinstance(out, list):                            # 사건 목록으로 나오는 경우: 마지막 result 항목
        out = next((e for e in reversed(out) if isinstance(e, dict) and e.get('type') == 'result'), None)
    if not isinstance(out, dict):
        raise LlmError('claude CLI 출력 형식이 다름')
    if out.get('is_error'):
        raise LlmError('claude CLI 오류: %s' % str(out.get('result') or out.get('subtype'))[:200])
    structured = out.get('structured_output')
    return structured if isinstance(structured, dict) else (out.get('result') or '')


def _anthropic(prompt, model, timeout):
    try:
        import anthropic
    except ImportError:
        raise LlmError('anthropic 패키지가 없음 (pip install anthropic)')
    client = anthropic.Anthropic(timeout=timeout)    # ANTHROPIC_API_KEY 또는 `ant auth login` 프로필
    try:
        response = client.messages.create(
            model=model,
            max_tokens=4000,
            system=SYSTEM,
            messages=[{'role': 'user', 'content': prompt}],
            output_config={'effort': 'low', 'format': {'type': 'json_schema', 'schema': SCHEMA}},
        )
    except anthropic.AuthenticationError:
        raise LlmError('Claude API 인증 실패: ANTHROPIC_API_KEY를 확인하세요')
    except anthropic.NotFoundError:
        raise LlmError('Claude API: 모델 "%s"을 찾지 못함' % model)
    except anthropic.RateLimitError:
        raise LlmError('Claude API 요청 한도 초과: 잠시 뒤 다시')
    except anthropic.APIStatusError as e:
        raise LlmError('Claude API 오류 %s: %s' % (e.status_code, e.message))
    except anthropic.APIConnectionError:
        raise LlmError('Claude API 연결 실패 (인터넷·시간 초과 확인)')
    except anthropic.AnthropicError as e:            # 키가 아예 없을 때 등
        raise LlmError('Claude API: %s' % e)
    if response.stop_reason in ('refusal', 'max_tokens'):
        raise LlmError('Claude API가 답을 끝내지 못함 (stop_reason = %s)' % response.stop_reason)
    return next((b.text for b in response.content if b.type == 'text'), '')


def _openai_compatible(prompt, backend, model, timeout, base_url=None, api_key=None):
    url, key_env, default_model = OPENAI_COMPATIBLE[backend]
    generic = backend == 'openai'
    # 이름이 있는 백엔드(gemini, groq, ...)는 정해진 주소로만 보낸다: LLM_BASE_URL / LLM_API_KEY 는 'openai'(임의 서버) 전용.
    # (그러지 않으면 GEMINI_API_KEY 같은 키가 LLM_BASE_URL에 적힌 다른 서버로 나갈 수 있다)
    url = (base_url or (os.environ.get('LLM_BASE_URL') if generic else None) or url or '').rstrip('/')
    model = model or default_model
    if not url:
        raise LlmError('서버 주소가 없음: --llm-url 또는 LLM_BASE_URL (예: http://localhost:11434/v1)')
    if not model:
        raise LlmError('모델 이름이 없음: --llm-model')
    key = api_key or (os.environ.get(key_env) if key_env else None)
    if key_env and not key and not generic:
        raise LlmError('%s 환경변수에 API 키가 없음' % key_env)
    body = {'model': model, 'temperature': 0,
            'messages': [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': prompt}],
            'response_format': {'type': 'json_object'}}
    headers = {'Content-Type': 'application/json'}
    if key:
        headers['Authorization'] = 'Bearer ' + key
    data = None
    for attempt in (0, 1):
        req = urllib.request.Request(url + '/chat/completions', json.dumps(body).encode('utf-8'), headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode('utf-8'))
            break
        except urllib.error.HTTPError as e:
            detail = e.read().decode('utf-8', 'replace')[:200].replace('\n', ' ')
            if e.code == 400 and attempt == 0:           # JSON 모드나 temperature를 안 받는 서버: 빼고 한 번 더
                body.pop('response_format', None)
                body.pop('temperature', None)
                continue
            raise LlmError('%s 서버 오류 %d: %s' % (backend, e.code, detail))
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as e:
            hint = ' (ollama가 켜져 있나요? `ollama serve`)' if backend == 'ollama' else ''
            raise LlmError('%s 서버에 연결하지 못함: %s%s' % (backend, getattr(e, 'reason', e), hint))
        except ValueError:
            raise LlmError('%s 서버 응답이 JSON이 아님' % backend)
    try:
        content = data['choices'][0]['message']['content']
        if isinstance(content, list):                    # 조각 목록으로 주는 서버: 글 조각만 이어 붙임
            content = ''.join(p.get('text', '') for p in content if isinstance(p, dict))
        if not isinstance(content, str):
            raise TypeError
        return content
    except (KeyError, IndexError, TypeError, AttributeError):
        raise LlmError('%s 서버 응답 형식이 다름: %s' % (backend, json.dumps(data, ensure_ascii=False)[:200]))


def ask(prompt, backend, model=None, timeout=TIMEOUT_S, base_url=None, api_key=None):
    """프롬프트 -> LLM 응답 (텍스트 또는 dict). 실패하면 LlmError"""
    if backend == 'claude-cli':
        return _claude_cli(prompt, model or DEFAULT_MODEL[backend], timeout)
    if backend == 'anthropic':
        return _anthropic(prompt, model or DEFAULT_MODEL[backend], timeout)
    if backend in OPENAI_COMPATIBLE:
        return _openai_compatible(prompt, backend, model, timeout, base_url, api_key)
    raise LlmError('모르는 백엔드 "%s" (%s)' % (backend, ', '.join(BACKENDS)))


def pick(shots, instruction='', backend='claude-cli', model=None, timeout=TIMEOUT_S, base_url=None,
         api_key=None):
    """후보(shot_select.rank_shots 결과) 중 하나를 LLM이 고른다 -> Choice.
    LLM이 실패하면 계산 1순위 (source = 'fallback', error = 이유). 요청에 맞는 샷이 없다고 하면 shot = None."""
    usable = [sh for sh in shots if sh.ok]
    if not usable:
        return Choice(None, '칠 수 있는 후보가 없음', 'fallback')
    top = usable[0]
    try:
        choice, reason = parse_choice(ask(build_prompt(shots, instruction), backend, model, timeout,
                                          base_url, api_key))
    except LlmError as e:
        return Choice(top, '계산 1순위 (가장 쉬운 샷)', 'fallback', str(e))
    except Exception as e:                               # LLM 쪽에서 무슨 일이 나도 샷 계산은 멈추지 않는다
        return Choice(top, '계산 1순위 (가장 쉬운 샷)', 'fallback', 'LLM 호출 중 오류: %s: %s' % (type(e).__name__, e))
    if choice == 0:
        return Choice(None, reason or '요청에 맞는 샷이 없음', 'llm')
    by_id = {sh.id: sh for sh in usable}
    if choice not in by_id:
        return Choice(top, '계산 1순위 (가장 쉬운 샷)', 'fallback', 'LLM이 없는 후보 번호 %d를 골랐음' % choice)
    return Choice(by_id[choice], reason, 'llm')
