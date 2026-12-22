"""해설. 화면에 선택된 예측 결과의 수치만 사용한다."""
from __future__ import annotations

import re
from dataclasses import dataclass

import parameters as P
from ml.modes import INPUTS, LABELS
from models.engine import SimulationResult
from models.photosynthesis import LIMIT_LABELS, limiting_factor

T = P.TERMS
LLM_MODEL = "claude-opus-5-6"


@dataclass(frozen=True)
class Explanation:
    now: str
    why: str
    next: str
    concepts: str

    def sections(self) -> list[tuple[str, str]]:
        return [("지금 일어나는 일", self.now), ("그 이유", self.why),
                ("다음에 예상되는 변화", self.next), ("관련 교과 개념", self.concepts)]

    def text(self) -> str:
        return "\n".join(f"[{title}] {body}" for title, body in self.sections())


def _n(value: float) -> str:
    """화면 표시용 숫자."""
    return "0" if abs(value) < 0.005 else f"{value:.2f}"


def _outlook(result: SimulationResult, step: int, names: dict[str, tuple[str, list[str]]]) -> str:
    """다음 간격의 변화를 같은 예측 결과에서 읽는다."""
    if step + 1 >= len(result.extents):
        return "선택한 시간 범위의 마지막 구간입니다. 총 시간을 늘리면 그다음 변화를 볼 수 있습니다."
    a, t = result.amounts, result.times
    changes = []
    for name, parts in names.values():
        now, after = a[parts].iloc[step + 1].sum(), a[parts].iloc[step + 2].sum()
        if abs(after - now) >= 0.01:
            changes.append((abs(after - now) / (abs(now) + 0.5), name, now, after))
    if not changes:
        return "이 예측에서는 다음 간격에도 물질량이 거의 변하지 않습니다."
    top = sorted(changes, reverse=True)[:3]
    text = ", ".join(f"{name} {_n(x)} → {_n(y)} mmol({'증가' if y > x else '감소'})"
                     for _, name, x, y in top)
    note = ""
    if not result.env.iloc[step + 1].equals(result.env.iloc[step]) or (
            result.external.iloc[step + 1].abs().max() > 0
            or result.external.iloc[step + 2].abs().max() > 0):
        note = " 이 무렵에 사용자가 조건을 바꾼 영향이 포함됩니다."
    return f"{t[step + 1]:g}분에서 {t[step + 2]:g}분 사이의 예측: {text}.{note}"


def explain(mode: str, result: SimulationResult, step: int) -> Explanation:
    """step번째 시간 간격을 해설한다."""
    return (_respiration if mode == "respiration" else _photosynthesis)(result, step)


def _respiration(result: SimulationResult, step: int) -> Explanation:
    x, a, env = result.extents.iloc[step], result.amounts.iloc[step + 1], result.env.iloc[step]
    span = f"{result.times[step]:g}~{result.times[step + 1]:g}분"
    glycolysis_atp = 2 * x.glycolysis
    oxidative = x.atp_synthase
    made = glycolysis_atp + x.tca + oxidative
    now = (f"{span} 동안 {T['glycolysis']}에서 포도당 {_n(x.glycolysis)} mmol이 분해되고, "
           f"ATP는 모두 {_n(made)} mmol 생겼습니다({T['glycolysis']}의 순생성 {_n(glycolysis_atp)}, "
           f"{T['tca']} {_n(x.tca)}, {T['oxphos']} {_n(oxidative)}). "
           f"{T['lactate_fermentation']}로 생긴 젖산은 {_n(x.lactate_fermentation)} mmol입니다.")
    nadh, nad = a.nadh_m, a.nad_m
    if made < 0.01:
        why = ("ATP가 거의 만들어지지 않습니다. "
               + ("포도당이 바닥나 분해할 물질이 없기 때문입니다. 이 모델은 지방과 단백질의 분해를 "
                  "다루지 않습니다." if a.glucose < 0.05 else
                  "ATP가 이미 충분하거나, 반응에 필요한 NAD+나 ATP가 부족하기 때문입니다."))
        concept = f"{T['glycolysis']}의 투자 단계, 에너지원의 필요성"
    elif env.rotenone and nadh > nad:
        why = (f"로테논이 NADH에서 오는 전자의 전달을 막았습니다. 바탕질의 NADH는 {_n(nadh)} mmol로 "
               f"쌓이고 NAD+는 {_n(nad)} mmol로 줄어, NAD+가 필요한 {T['pyruvate_oxidation']}와 "
               f"{T['tca']}가 억제됩니다. 남는 피루브산은 {T['lactate_fermentation']}로 갑니다.")
        concept = "전자전달계의 저해, NAD+ 재생"
    elif a.o2 < 0.1:
        why = (f"O2가 {_n(a.o2)} mmol로 바닥나 전자를 마지막으로 받을 물질이 없습니다. 바탕질의 NADH는 "
               f"{_n(nadh)} mmol, NAD+는 {_n(nad)} mmol입니다. NAD+가 부족해 "
               f"{T['pyruvate_oxidation']}와 {T['tca']}가 억제되고, {T['lactate_fermentation']}가 "
               f"NAD+를 재생해 {T['glycolysis']}이 이어집니다.")
        concept = f"최종 전자 수용체 O2, {T['lactate_fermentation']}의 의의(NAD+ 재생)"
    elif x.lactate_fermentation > x.pyruvate_oxidation:
        why = (f"O2가 {_n(a.o2)} mmol 남아 있지만 ATP 소비가 빨라 {T['glycolysis']}이 "
               f"{T['pyruvate_oxidation']}보다 앞서 나갑니다. 처리하지 못한 피루브산이 "
               "젖산으로 바뀝니다.")
        concept = "세포호흡과 발효의 동시 진행"
    else:
        why = (f"O2가 {_n(a.o2)} mmol 있어 전자전달이 이어지고, NADH가 NAD+로 돌아갑니다. "
               f"전자전달로 막 사이 공간에 쌓인 H+가 ATP 합성효소를 지나며 ATP를 만듭니다.")
        concept = f"{T['oxphos']}, {T['chemiosmosis']}, {T['substrate_level']}"
    names = {"glucose": ("포도당", ["glucose"]), "lactate": ("젖산", ["lactate"]),
             "atp": ("ATP", ["atp"]), "nadh": ("NADH", ["nadh_c", "nadh_m"]),
             "o2": ("O2", ["o2"]), "pyr": ("피루브산", ["pyruvate_c", "pyruvate_m"])}
    return Explanation(now, why, _outlook(result, step, names), concept)


def _photosynthesis(result: SimulationResult, step: int) -> Explanation:
    x, a, env = result.extents.iloc[step], result.amounts.iloc[step + 1], result.env.iloc[step]
    span = f"{result.times[step]:g}~{result.times[step + 1]:g}분"
    now = (f"{span} 동안 {T['photolysis']}로 O2 {_n(x.photolysis)} mmol이 생기고, "
           f"{T['photophosphorylation']}로 ATP {_n(x.photophosphorylation)} mmol이 합성되었습니다. "
           f"{T['carbon_fixation']}으로 CO2 {_n(x.carbon_fixation)} mmol이 쓰이고 "
           f"포도당 {_n(x.glucose_synthesis)} mmol이 만들어졌습니다.")
    if env.light == 0:
        why = (f"빛이 없어 {T['light_reaction']}이 멈추고 ATP가 {_n(a.atp)} mmol로 부족합니다. "
               f"{T['reduction']}과 {T['regeneration']}은 ATP가 있어야 하므로 느려지지만, "
               f"{T['carbon_fixation']}은 RuBP가 남아 있는 동안 이어집니다. 그래서 3-PG는 늘고"
               f"(현재 {_n(a.pga)} mmol) RuBP는 줄어듭니다(현재 {_n(a.rubp)} mmol).")
        concept = f"{T['light_reaction']}의 산물(ATP, NADPH)과 {T['calvin_cycle']}의 관계"
    elif a.co2 < 0.1:
        why = (f"CO2가 {_n(a.co2)} mmol로 바닥나 {T['carbon_fixation']}이 멈췄습니다. 빛이 있어 3-PG를 "
               f"RuBP로 되돌리는 반응은 잠시 이어지므로 3-PG는 줄고(현재 {_n(a.pga)} mmol) "
               f"RuBP는 많아집니다(현재 {_n(a.rubp)} mmol).")
        concept = f"{T['calvin_cycle']}, RuBP의 역할"
    else:
        key = limiting_factor(env.light, a.co2, env.temperature)
        why = {
            "light": f"현재의 제한 요인은 빛의 세기입니다. {T['light_reaction']}에서 만드는 ATP와 "
                     f"NADPH의 양이 {T['calvin_cycle']}의 속도를 정합니다.",
            "co2": f"현재의 제한 요인은 CO2 농도입니다(남은 CO2 {_n(a.co2)} mmol). 빛을 더 세게 해도 "
                   "광합성 속도는 크게 늘지 않습니다.",
            "temperature": f"현재의 제한 요인은 온도입니다. {T['calvin_cycle']}은 효소가 촉매하므로 "
                           "온도의 영향을 크게 받습니다.",
            "none": "빛의 세기, CO2 농도, 온도가 모두 충분해 뚜렷한 제한 요인이 없습니다."}[key]
        concept = f"광합성의 제한 요인({LIMIT_LABELS[key]}), {T['photophosphorylation']}"
    names = {k: (n, [k]) for k, n in (("glucose", "포도당"), ("co2", "CO2"), ("o2", "O2"),
                                      ("rubp", "RuBP"), ("pga", "3-PG"), ("g3p", "G3P"),
                                      ("atp", "ATP"))}
    return Explanation(now, why, _outlook(result, step, names), concept)


# ---------------------------------------------------------------------------
# LLM 해설(선택). 규칙 기반 해설을 쉽게 풀어 쓰기만 하고, 새 수치는 쓰지 못한다.
# ---------------------------------------------------------------------------
class LLMError(RuntimeError):
    """LLM 해설을 만들지 못했을 때의 안내문."""


# 이름에 들어 있는 숫자는 수치가 아니므로 검사하기 전에 지운다.
_NAMES = re.compile(r"FADH[2₂]|NADP?H|C6H12O6|[COH]{1,2}[2₂]O?|3-PG|G3P|P680|P700")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_KOREAN_NUMBER = re.compile(
    r"(?:절반|두|세|네|다섯|여섯|일곱|여덟|아홉|열|수십|수백)\s*(?:배|퍼센트|분자|분의)|절반|퍼센트|%")


def numbers_in(text: str) -> set[float]:
    clean = _NAMES.sub(" ", text)
    return {float(m.replace(",", "")) for m in _NUMBER.findall(clean) if m.count(".") <= 1}


def invented_numbers(answer: str, facts: str) -> bool:
    """근거에 없는 수치나 비율 표현이 답에 있으면 True."""
    return (not numbers_in(answer) <= numbers_in(facts)
            or bool(_KOREAN_NUMBER.search(answer)))


def llm_explain(mode: str, explanation: Explanation, api_key: str, client=None) -> str:
    import anthropic

    facts = explanation.text()
    system = (
        "너는 한국 고등학교 생명과학 교사다. 아래 [근거]는 교육용 시뮬레이션의 예측 결과를 정리한 "
        "글이다. 이 내용을 고등학생이 이해하기 쉽게 네 문단 이내의 한국어로 풀어 써라. "
        "근거에 있는 수치만 그대로 옮겨 쓸 수 있다. 새로운 수치, 계산한 값, 비율, 배수, 어림값은 "
        "쓰지 마라. 문단이나 항목에 번호를 붙이지 마라. 근거에 없는 사실을 덧붙이지 마라. "
        "용어는 근거에 쓰인 것을 그대로 써라.")
    client = client or anthropic.Anthropic(api_key=api_key, timeout=60.0, max_retries=1)
    try:
        response = client.beta.messages.create(
            model=LLM_MODEL, max_tokens=4000, system=system,
            output_config={"effort": "low"},
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            messages=[{"role": "user", "content": f"주제: {LABELS[mode]}\n[근거]\n{facts}"}])
    except anthropic.AuthenticationError:
        raise LLMError("API 키가 올바르지 않습니다. 사이트 관리자에게 알려 주세요.") from None
    except anthropic.RateLimitError:
        raise LLMError("지금은 요청이 많습니다. 잠시 뒤에 다시 시도해 주세요.") from None
    except anthropic.APIStatusError:
        raise LLMError("LLM 해설을 만들지 못했습니다. 기본 해설을 이용해 주세요.") from None
    except anthropic.APIConnectionError:
        raise LLMError("LLM에 연결하지 못했습니다. 기본 해설을 이용해 주세요.") from None
    answer = "".join(b.text for b in response.content if b.type == "text").strip()
    if response.stop_reason != "end_turn" or not answer:
        raise LLMError("LLM 해설을 끝까지 받지 못했습니다. 기본 해설을 이용해 주세요.")
    if invented_numbers(answer, facts):
        raise LLMError("LLM이 예측 결과에 없는 수치를 써서 해설을 표시하지 않았습니다. "
                       "기본 해설을 이용해 주세요.")
    return answer
