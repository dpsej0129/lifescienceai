"""광합성 계산 엔진.

사용 예:
    from models.photosynthesis import simulate
    result = simulate(preset="맑은 낮", t_end=20, dt=0.5,
                      events=[{"time": 10, "light": 0}])

터미널에서 확인:
    python -m models.photosynthesis
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd

import parameters as P
from models.engine import (Network, Reaction, SimulationResult, Species,
                           prepare_events, prepare_inputs, prepare_kinetics, run,
                           saturation)

T = P.TERMS

SPECIES = [
    Species("co2", "CO2", "chloroplast", carbon=1),
    Species("h2o", "H2O", "chloroplast"),
    Species("o2", "O2", "chloroplast"),
    Species("electron", "전자(전자전달계)", "thylakoid_membrane"),
    Species("h_lumen", "H+(타이라코이드 내부)", "lumen"),
    Species("nadp", "NADP+", "stroma"),
    Species("nadph", "NADPH", "stroma"),
    Species("adp", "ADP", "stroma"),
    Species("atp", "ATP", "stroma"),
    Species("pi", "무기 인산(Pi)", "stroma"),
    Species("rubp", "RuBP", "stroma", carbon=5),
    Species("pga", "3-PG", "stroma", carbon=3),
    Species("g3p", "G3P", "stroma", carbon=3),
    Species("glucose", "포도당", "outside_chloroplast", carbon=6),
    Species("h_stroma", "H+(스트로마)", "stroma", tracked=False),
]


def build_network(h_per_atp: float = P.H_PER_ATP_CHLOROPLAST) -> Network:
    """설정한 H+ 수에 맞추어 반응 계수를 만든다."""
    pumped = P.H_PUMPED_BY_FLOW
    membrane = T["thylakoid_membrane"]
    return Network(SPECIES, [
        Reaction("photolysis", T["photolysis"], f"{membrane}의 광계 II(내부 쪽)",
                 {"h2o": 2}, {"o2": 1, "h_lumen": P.H_FROM_WATER, "electron": 4},
                 "빛에너지로 물이 분해되어 O2가 생기고, 전자는 광계 II(P680)에 공급된다."),
        Reaction("noncyclic_flow", T["noncyclic_flow"], membrane,
                 # NADPH 2분자를 만드는 데 스트로마의 H+ 2개가 더 쓰인다.
                 {"electron": 4, "nadp": 2, "h_stroma": pumped + 2},
                 {"nadph": 2, "h_lumen": pumped},
                 "광계 II → 전자전달계 → 광계 I(P700) → NADP+ 순서로 전자가 이동한다."),
        Reaction("cyclic_flow", T["cyclic_flow"], membrane,
                 {"h_stroma": pumped}, {"h_lumen": pumped},
                 "광계 I만 관여한다. H+를 쌓아 ATP 생성에만 기여하고 "
                 "NADPH와 O2는 만들지 않는다."),
        Reaction("photophosphorylation", T["photophosphorylation"],
                 f"{membrane}의 ATP 합성효소",
                 {"adp": 1, "pi": 1, "h_lumen": h_per_atp},
                 {"atp": 1, "h_stroma": h_per_atp},
                 "타이라코이드 내부의 H+가 스트로마로 확산하며 스트로마 쪽에서 ATP를 합성한다."),
        Reaction("carbon_fixation", T["carbon_fixation"], T["stroma"],
                 {"co2": 1, "rubp": 1}, {"pga": 2}),
        Reaction("reduction", T["reduction"], T["stroma"],
                 {"pga": 1, "atp": 1, "nadph": 1},
                 {"g3p": 1, "adp": 1, "pi": 1, "nadp": 1}),
        Reaction("regeneration", T["regeneration"], T["stroma"],
                 {"g3p": 5, "atp": 3}, {"rubp": 3, "adp": 3, "pi": 2},
                 "G3P 5개의 인산 5개에 ATP의 인산 1개를 더해 RuBP 3개의 인산 6개가 된다."),
        Reaction("glucose_synthesis", "포도당 합성", T["outside_chloroplast"],
                 {"g3p": 2}, {"glucose": 1, "pi": 2},
                 "캘빈회로를 빠져나온 G3P로 포도당이 만들어지는 과정을 하나로 요약했다."),
    ])


NETWORK = build_network()
DEFAULT_KINETICS = {name: p.value for name, p in P.PHOTO_KINETICS.items()}
VOLUME = {name: p.value for name, p in P.PHOTO_VOLUMES.items()}
_ROW = {s: i for i, s in enumerate(NETWORK.species)}
# 포도당은 엽록체 밖에 쌓이기만 하고 속도에 영향을 주지 않으므로 부피를 1로 둔다.
_VOLUMES = np.array([VOLUME.get(NETWORK.info[s].place, 1.0) for s in NETWORK.species])

ENV_KEYS = ("light", "temperature")
EVENT_AMOUNTS = ("co2",)  # 환경 조건과 함께 실행 도중에 바꿀 수 있는 물질
HIDDEN = ["electron", "h_lumen"]  # 계산에만 쓰는 물질(기본 그래프에서 뺀다)


def temperature_factor(celsius: float,
                       k: Mapping[str, float] = DEFAULT_KINETICS) -> float:
    """효소 반응의 상대 속도(0~1). 적정 온도에서 1이고, 더 높으면 빠르게 떨어진다."""
    best, top = k["temp_optimum"], k["temp_max"]
    if not 0 < celsius < top:
        return 0.0
    return (top - celsius) / (top - best) * (celsius / best) ** (best / (top - best))


def reaction_rates(amounts: np.ndarray, env: Mapping[str, float],
                   k: Mapping[str, float] = DEFAULT_KINETICS) -> np.ndarray:
    """현재 물질량(mmol)에서 반응별 속도(mmol/min)를 구한다. 순서는 NETWORK와 같다."""
    (co2, h2o, _o2, _e, _h, nadp, nadph, adp, atp, pi, rubp, pga, g3p,
     _glucose) = (amounts / _VOLUMES).tolist()  # 농도(mM)
    electron = float(amounts[_ROW["electron"]])  # 전자와 H+는 유효량(mmol)으로 쓴다
    h = float(amounts[_ROW["h_lumen"]])

    # 명반응: 빛의 세기에 좌우되고 온도의 영향은 작으므로 무시한다.
    light = saturation(env["light"], k["k_light"])
    room = max(0.0, 1 - h / k["h_max"])  # 내부에 H+가 가득 차면 전자 흐름이 느려진다
    photolysis = (k["vmax_photolysis"] * light * saturation(h2o, k["km_h2o"])
                  * max(0.0, 1 - electron / k["electron_max"]))
    noncyclic = (k["vmax_noncyclic"] * light * room
                 * saturation(electron, k["km_electron"])
                 * saturation(nadp, k["km_nadp"]))
    # NADPH가 남아돌면(=NADP+가 부족하면) 순환 전자 흐름의 비중이 커진다.
    cyclic = (k["vmax_cyclic"] * light * room
              * saturation(max(0.0, nadph), k["km_cyclic_nadph"]))
    synthase = (k["vmax_atp_synthase"] * h * abs(h) / (k["h_half"] ** 2 + h * h)
                * saturation(adp, k["km_syn_adp"]) * saturation(pi, k["km_syn_pi"]))

    # 탄소 고정반응: 효소 반응이므로 온도의 영향을 받는다.
    warm = temperature_factor(env["temperature"], k)
    fixation = (k["vmax_fixation"] * warm * saturation(co2, k["km_co2"])
                * saturation(rubp, k["km_rubp"]))
    reduction = (k["vmax_reduction"] * warm * saturation(pga, k["km_pga"])
                 * saturation(atp, k["km_red_atp"]) * saturation(nadph, k["km_red_nadph"]))
    regeneration = (k["vmax_regeneration"] * warm * saturation(g3p, k["km_reg_g3p"])
                    * saturation(atp, k["km_reg_atp"]))
    # G3P가 적을 때는 RuBP의 재생에 먼저 쓰이도록 농도의 제곱을 쓴다.
    glucose = (k["vmax_glucose"] * warm * g3p * abs(g3p)
               / (k["km_glucose_g3p"] ** 2 + g3p * g3p))

    return np.array([photolysis, noncyclic, cyclic, synthase,
                     fixation, reduction, regeneration, glucose])


def initial_amounts(values: Mapping[str, float]) -> dict[str, float]:
    """화면의 입력값을 물질량(mmol)으로 바꾼다."""
    # 입력 항목이 아닌 전자, 타이라코이드 내부의 H+, 포도당은 0에서 시작한다.
    return {s: values.get(s, 0.0) for s in NETWORK.species}


def simulate(inputs: Mapping[str, float] | None = None,
             preset: str | None = None,
             t_end: float = 20.0,
             dt: float = 0.5,
             events: Sequence[Mapping[str, float]] = (),
             kinetics: Mapping[str, float] | None = None) -> SimulationResult:
    """광합성을 계산한다.

    events 예: [{"time": 10, "light": 0}, {"time": 15, "co2": 0, "light": 500}]
    kinetics : 일부 속도 상수만 바꾸어 볼 때 쓴다. 예: {"vmax_cyclic": 0}
    """
    values = prepare_inputs(P.PHOTO_INPUTS, P.PHOTO_PRESETS, inputs, preset)
    constants = prepare_kinetics(DEFAULT_KINETICS, kinetics)
    return run(NETWORK, lambda n, env: reaction_rates(n, env, constants),
               initial_amounts(values), {key: values[key] for key in ENV_KEYS},
               t_end, dt, prepare_events(P.PHOTO_INPUTS, events, ENV_KEYS, EVENT_AMOUNTS))


def observed_amounts(result: SimulationResult) -> pd.DataFrame:
    """화면용 물질량 표(mmol)."""
    return result.amounts.drop(columns=HIDDEN)


LIMIT_LABELS = {"light": "빛의 세기", "co2": "CO2 농도", "temperature": "온도",
                "none": "뚜렷한 제한 요인 없음"}


def limiting_factor(light: float, co2: float, temperature: float,
                    k: Mapping[str, float] = DEFAULT_KINETICS) -> str:
    """현재의 제한 요인을 'light', 'co2', 'temperature', 'none' 중 하나로 돌려준다.

    명반응이 뒷받침할 수 있는 CO2 고정 속도와 탄소 고정 효소가 낼 수 있는 속도를 비교한다.
    앞의 것이 작으면 빛이, 뒤의 것이 작으면 CO2와 온도 중 더 부족한 쪽이 제한 요인이다.
    두 속도가 비슷할 때는 여러 요인이 함께 제한하므로 판정이 뚜렷하지 않을 수 있다.
    """
    level = {"light": saturation(light, k["k_light"]),
             "co2": saturation(co2 / VOLUME["chloroplast"], k["km_co2"]),
             "temperature": temperature_factor(temperature, k)}
    if min(level.values()) >= k["enough"]:
        return "none"
    by_light = k["light_support"] * level["light"]
    by_enzyme = k["vmax_fixation"] * level["co2"] * level["temperature"]
    if by_light < by_enzyme or level["light"] == 0:
        return "light"
    return "co2" if level["co2"] <= level["temperature"] else "temperature"


def limiting_factors(result: SimulationResult) -> pd.Series:
    """각 시각의 제한 요인(한국어 이름)."""
    return pd.Series(
        [LIMIT_LABELS[limiting_factor(light, co2, temperature)]
         for light, co2, temperature in zip(result.env["light"], result.amounts["co2"],
                                            result.env["temperature"])],
        index=result.amounts.index, name="제한 요인")


def requirements_per_glucose(network: Network = NETWORK) -> dict[str, float]:
    """포도당 1분자를 만들 때 필요한 양을 반응 계수로 계산한다.

    캘빈회로의 중간 물질이 늘지도 줄지도 않는 진행 횟수를 연립방정식으로 푼다.
    """
    col = {r: j for j, r in enumerate(network.reaction_ids)}
    steps = ["carbon_fixation", "reduction", "regeneration", "glucose_synthesis"]
    calvin = network.stoich[:, [col[r] for r in steps]]
    balance = calvin[[_ROW[s] for s in ("rubp", "pga", "g3p", "glucose")]]
    turns = np.linalg.solve(balance, [0, 0, 0, 1])
    change = calvin @ turns
    nadph = -change[_ROW["nadph"]]
    return {"co2": -change[_ROW["co2"]], "atp": -change[_ROW["atp"]], "nadph": nadph,
            # NADPH 2분자를 만들 때 H2O 2분자가 분해되고 O2 1분자가 생긴다.
            "h2o": nadph, "o2": nadph / 2}


def main() -> None:
    need = requirements_per_glucose()
    print("[포도당 1분자를 만들 때 필요한 양] "
          f"CO2 {need['co2']:.3g}, ATP {need['atp']:.3g}, NADPH {need['nadph']:.3g}\n")

    def line(result: SimulationResult, time: float) -> str:
        a = result.amounts.loc[time]
        names = ("co2", "o2", "atp", "nadph", "rubp", "pga", "g3p", "glucose")
        values = ", ".join(f"{NETWORK.info[s].label} {a[s]:.2f}" for s in names)
        return f"{values} | 제한 요인: {limiting_factors(result).loc[time]}"

    print("[프리셋별 10분 뒤 물질량(mmol)]")
    for preset in P.PHOTO_PRESETS:
        print(f"- {preset}: {line(simulate(preset=preset, t_end=10), 10)}")

    for title, event in (("5분에 빛을 끔", {"light": 0}),
                         ("빛이 있는 상태로 5분에 CO2를 없앰", {"co2": 0})):
        result = simulate(t_end=10, events=[{"time": 5, **event}])
        print(f"\n[{title}]")
        for time in (4.5, 5.5, 6.0, 7.0):
            a = result.amounts.loc[time]
            print(f"- {time:g}분: 3-PG {a.pga:.2f}, RuBP {a.rubp:.2f}")
    print(f"\n※ {P.MODEL_NOTICE}")


if __name__ == "__main__":
    main()
