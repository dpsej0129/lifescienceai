"""퀴즈 문제. 그래프 문제는 계산 엔진의 결과를 그려서 낸다."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Graph:
    mode: str
    preset: str
    t_end: float
    events: tuple[tuple[tuple[str, float], ...], ...]
    shown: tuple[str, ...]


@dataclass(frozen=True)
class Question:
    text: str
    choices: tuple[str, ...]
    answer: int
    reason: str
    graph: Graph | None = None


QUESTIONS = [
    Question("해당이 일어나는 장소는 어디일까요?",
             ("세포질", "마이토콘드리아 바탕질", "마이토콘드리아 내막", "스트로마"), 0,
             "해당은 세포질에서 일어나며 산소가 없어도 진행됩니다. 포도당 1분자가 피루브산 2분자로 "
             "분해되고 ATP 2분자가 순생성됩니다."),
    Question("산소가 부족할 때 젖산 발효가 일어나는 의의로 가장 알맞은 것은?",
             ("젖산 발효 단계에서 ATP를 많이 만든다", "NAD+를 재생해 해당이 계속되게 한다",
              "CO2를 만들어 내보낸다", "포도당을 다시 합성한다"), 1,
             "피루브산이 젖산으로 바뀔 때 NADH가 NAD+로 돌아갑니다. ATP는 이 단계가 아니라 "
             "해당에서만 포도당 1분자당 2분자 생깁니다."),
    Question("10분에 산소를 없앤 세포호흡의 그래프입니다. 10분 뒤 NADH가 늘어난 까닭은?",
             ("NADH의 전자를 전달할 수 없게 되어서", "해당이 완전히 멈추어서",
              "TCA 회로가 더 빨라져서", "ATP 합성효소가 NADH를 만들어서"), 0,
             "O2는 전자전달계의 최종 전자 수용체입니다. O2가 없으면 전자전달이 멈추어 NADH가 "
             "NAD+로 돌아가지 못하고 쌓입니다. NAD+가 부족해져 TCA 회로도 억제됩니다.",
             Graph("respiration", "휴식", 20.0, ((("time", 10.0), ("o2", 0.0)),),
                   ("o2", "lactate", "nad", "nadh"))),
    Question("로테논은 NADH에서 오는 전자의 전달을 막습니다. 처리한 세포에서 나타나는 변화는?",
             ("NAD+가 늘고 젖산이 준다", "NADH가 쌓이고 젖산이 는다",
              "O2 소비가 빨라진다", "TCA 회로가 활발해진다"), 1,
             "NADH가 산화되지 못해 쌓이고 NAD+가 부족해집니다. O2가 있어도 피루브산의 산화와 "
             "TCA 회로가 억제되어 피루브산이 젖산으로 바뀝니다."),
    Question("5분에 빛을 끈 광합성의 그래프입니다. 빛을 끈 직후 늘어나는 물질은?",
             ("RuBP", "3-PG", "NADPH", "O2"), 1,
             "빛이 없으면 ATP와 NADPH의 공급이 끊겨 3-PG의 환원과 RuBP의 재생이 느려집니다. "
             "그러나 탄소 고정은 RuBP가 남아 있는 동안 이어져 3-PG가 늘고 RuBP가 줄어듭니다.",
             Graph("photosynthesis", "맑은 낮", 10.0, ((("time", 5.0), ("light", 0.0)),),
                   ("rubp", "pga"))),
    Question("5분에 CO2를 없앤 그래프입니다. RuBP가 늘어난 까닭은?",
             ("탄소 고정에 RuBP가 쓰이지 않아서", "빛이 약해져서",
              "3-PG가 더 많이 만들어져서", "물의 광분해가 멈추어서"), 0,
             "CO2가 없으면 RuBP를 쓰는 탄소 고정이 멈춥니다. 빛이 있어 남은 3-PG가 RuBP로 "
             "재생되는 동안 RuBP는 늘고 3-PG는 줄어듭니다.",
             Graph("photosynthesis", "맑은 낮", 10.0, ((("time", 5.0), ("co2", 0.0)),),
                   ("rubp", "pga"))),
    Question("엽록체의 비순환 전자 흐름에서 전자 공여체와 최종 전자 수용체를 바르게 짝지은 것은?",
             ("NADH – O2", "H2O – NADP+", "O2 – H2O", "FADH2 – NADP+"), 1,
             "물이 분해되며 전자를 내놓고, 전자는 마지막에 NADP+로 전달되어 NADPH가 됩니다. "
             "마이토콘드리아에서는 NADH와 FADH2가 공여체이고 O2가 최종 수용체입니다."),
    Question("마이토콘드리아와 엽록체의 화학삼투에서 공통으로 나타나는 것은?",
             ("H+가 ATP 합성효소를 통해 촉진확산한다", "빛에너지가 직접 필요하다",
              "O2가 최종 전자 수용체이다", "NADPH가 만들어진다"), 0,
             "두 곳 모두 H+의 농도 차이를 이용해 ATP를 합성합니다. 빛과 NADPH는 엽록체에만, "
             "최종 전자 수용체인 O2는 마이토콘드리아에만 해당합니다."),
]
