"""세포호흡 계산 엔진.

사용 예:
    from models.respiration import simulate
    result = simulate(preset="산소 부족", t_end=30, dt=0.5)

터미널에서 확인:
    python -m models.respiration
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd

import parameters as P
from models.engine import (Event, InputError, Network, Reaction, SimulationResult,
                           Species, check_number, run)

T = P.TERMS

SPECIES = [
    Species("glucose", "포도당", "cytosol", carbon=6),
    Species("pyruvate_c", "피루브산(세포질)", "cytosol", carbon=3),
    Species("lactate", "젖산", "cytosol", carbon=3),
    Species("nad_c", "NAD+(세포질)", "cytosol"),
    Species("nadh_c", "NADH(세포질)", "cytosol"),
    Species("pyruvate_m", "피루브산(바탕질)", "matrix", carbon=3),
    Species("nad_m", "NAD+(바탕질)", "matrix"),
    Species("nadh_m", "NADH(바탕질)", "matrix"),
    Species("fad", "FAD", "matrix"),
    Species("fadh2", "FADH2", "matrix"),
    Species("coa", "CoA", "matrix"),
    # CoA의 탄소는 바뀌지 않으므로 아세틸기의 탄소 2개만 센다.
    Species("acetyl_coa", "아세틸 CoA", "matrix", carbon=2),
    Species("h_ims", "H+(막 사이 공간)", "intermembrane"),
    Species("atp", "ATP", "cell"),
    Species("adp", "ADP", "cell"),
    Species("pi", "무기 인산(Pi)", "cell"),
    Species("o2", "O2", "cell"),
    Species("co2", "CO2", "cell", carbon=1),
    Species("h2o", "H2O", "cell", tracked=False),
    Species("h_matrix", "H+(바탕질)", "matrix", tracked=False),
]


def build_network(atp_per_nadh: float = P.ATP_PER_NADH,
                  atp_per_fadh2: float = P.ATP_PER_FADH2) -> Network:
    """ATP 환산값에 맞추어 반응 계수를 만든다."""
    pump_nadh = atp_per_nadh * P.H_PER_ATP
    pump_fadh2 = atp_per_fadh2 * P.H_PER_ATP
    return Network(SPECIES, [
        Reaction("glycolysis", T["glycolysis"], T["cytosol"],
                 {"glucose": 1, "nad_c": 2, "atp": 2, "adp": 4, "pi": 2},
                 {"pyruvate_c": 2, "nadh_c": 2, "atp": 4, "adp": 2},
                 "ATP 2분자를 쓰고 4분자를 만들어 2분자를 순생성한다(기질수준 인산화)."),
        Reaction("lactate_fermentation", T["lactate_fermentation"], T["cytosol"],
                 {"pyruvate_c": 1, "nadh_c": 1}, {"lactate": 1, "nad_c": 1},
                 "ATP는 만들지 않고, 해당이 계속되도록 NAD+를 재생한다."),
        Reaction("pyruvate_transport", "피루브산의 이동", T["inner_membrane"],
                 {"pyruvate_c": 1}, {"pyruvate_m": 1},
                 "세포질의 피루브산이 마이토콘드리아 바탕질로 들어간다."),
        Reaction("nadh_shuttle", "NADH 셔틀", T["inner_membrane"],
                 {"nadh_c": 1, "nad_m": 1}, {"nad_c": 1, "nadh_m": 1},
                 "NADH가 직접 막을 지나지 않고 전자만 바탕질의 NAD+로 전달된다.",
                 advanced=True),
        Reaction("pyruvate_oxidation", T["pyruvate_oxidation"], T["matrix"],
                 {"pyruvate_m": 1, "nad_m": 1, "coa": 1},
                 {"acetyl_coa": 1, "co2": 1, "nadh_m": 1}),
        Reaction("tca", T["tca"], T["matrix"],
                 {"acetyl_coa": 1, "nad_m": 3, "fad": 1, "adp": 1, "pi": 1},
                 {"co2": 2, "nadh_m": 3, "fadh2": 1, "atp": 1, "coa": 1},
                 "ATP는 기질수준 인산화로 생긴다."),
        Reaction("etc_nadh", "전자전달(NADH)", T["inner_membrane"],
                 {"nadh_m": 1, "o2": 0.5, "h_matrix": pump_nadh},
                 {"nad_m": 1, "h2o": 1, "h_ims": pump_nadh},
                 "전자의 에너지로 H+를 막 사이 공간으로 능동수송한다."),
        Reaction("etc_fadh2", "전자전달(FADH2)", T["inner_membrane"],
                 {"fadh2": 1, "o2": 0.5, "h_matrix": pump_fadh2},
                 {"fad": 1, "h2o": 1, "h_ims": pump_fadh2},
                 "전자의 에너지로 H+를 막 사이 공간으로 능동수송한다."),
        Reaction("atp_synthase", "화학삼투에 의한 ATP 합성", T["inner_membrane"],
                 {"adp": 1, "pi": 1, "h_ims": P.H_PER_ATP},
                 {"atp": 1, "h_matrix": P.H_PER_ATP},
                 "H+가 ATP 합성효소를 통해 바탕질로 촉진확산하며 ATP를 합성한다."),
        Reaction("atp_use", "세포 활동(ATP 소비)", T["cell"],
                 {"atp": 1}, {"adp": 1, "pi": 1}),
    ])


NETWORK = build_network()
DEFAULT_KINETICS = {name: p.value for name, p in P.RESP_KINETICS.items()}
VOLUME = {name: p.value for name, p in P.RESP_VOLUMES.items()}
_VOLUMES = np.array([VOLUME[NETWORK.info[s].place] for s in NETWORK.species])

ENV_KEYS = ("atp_demand", "rotenone")
EVENT_KEYS = ("glucose", "o2", *ENV_KEYS)  # 실행 도중에 바꿀 수 있는 항목

# 화면에 보여 줄 물질. 두 구획에 나뉜 물질은 합친다.
_OBSERVED = {
    "glucose": ("glucose",), "pyruvate": ("pyruvate_c", "pyruvate_m"),
    "lactate": ("lactate",), "co2": ("co2",), "o2": ("o2",),
    "atp": ("atp",), "adp": ("adp",), "pi": ("pi",),
    "nad": ("nad_c", "nad_m"), "nadh": ("nadh_c", "nadh_m"),
    "fad": ("fad",), "fadh2": ("fadh2",), "acetyl_coa": ("acetyl_coa",),
}


def _sat(concentration: float, half: float) -> float:
    """미카엘리스-멘텐 식의 포화 비율: 물질이 없으면 0, 충분하면 1에 가깝다."""
    return concentration / (half + concentration)


def reaction_rates(amounts: np.ndarray, env: Mapping[str, float],
                   k: Mapping[str, float] = DEFAULT_KINETICS) -> np.ndarray:
    """현재 물질량(mmol)에서 반응별 속도(mmol/min)를 구한다. 순서는 NETWORK와 같다."""
    (glc, pyr_c, _lac, nad_c, nadh_c, pyr_m, nad_m, nadh_m, fad, fadh2, coa, accoa,
     _h, atp, adp, pi, o2, _co2) = (amounts / _VOLUMES).tolist()  # 농도(mM)
    h = float(amounts[NETWORK.species.index("h_ims")])  # H+만 유효량(mmol)으로 쓴다

    # 투자 단계에는 ATP 2분자가 필요하므로 ATP 농도의 제곱을 쓴다. ATP가 전혀 없을 때
    # 계산 오차만으로 해당이 저절로 시작되거나 거꾸로 진행되는 것도 막아 준다.
    priming = max(atp, 0.0) ** 2 / (k["km_glc_atp"] ** 2 + atp ** 2)
    glycolysis = (k["vmax_glycolysis"] * _sat(glc, k["km_glc_glucose"])
                  * _sat(nad_c, k["km_glc_nad"]) * _sat(adp, k["km_glc_adp"])
                  * _sat(pi, k["km_glc_pi"]) * priming
                  / (1 + (atp / k["ki_glc_atp"]) ** 2))
    lactate = (k["vmax_ldh"] * _sat(pyr_c, k["km_ldh_pyruvate"])
               * _sat(nadh_c, k["km_ldh_nadh"]))
    # 바탕질의 피루브산 농도가 세포질만큼 높아지면 더 들어가지 않는다.
    transport = (k["vmax_pyr_transport"] * max(0.0, pyr_c - pyr_m)
                 / (k["km_pyr_transport"] + pyr_c + pyr_m))
    shuttle = (k["vmax_shuttle"] * _sat(nadh_c, k["km_shuttle_nadh"])
               * _sat(nad_m, k["km_shuttle_nad"]))
    # NADH가 쌓이면 NAD+가 결합할 자리를 놓고 경쟁하므로 km이 커지는 효과가 난다.
    pdh = (k["vmax_pdh"] * _sat(pyr_m, k["km_pdh_pyruvate"]) * _sat(coa, k["km_pdh_coa"])
           * _sat(nad_m, k["km_pdh_nad"] * (1 + nadh_m / k["ki_pdh_nadh"])))
    tca = (k["vmax_tca"] * _sat(accoa, k["km_tca_accoa"])
           * _sat(nad_m, k["km_tca_nad"] * (1 + nadh_m / k["ki_tca_nadh"]))
           * _sat(fad, k["km_tca_fad"]) * _sat(adp, k["km_tca_adp"])
           * _sat(pi, k["km_tca_pi"]))
    # H+가 막 사이 공간에 가득 쌓이면 더 퍼내기 어려워 전자전달이 느려진다.
    room = max(0.0, 1 - h / k["h_max"]) * _sat(o2, k["km_etc_o2"])
    etc_nadh = (k["vmax_etc_nadh"] * _sat(nadh_m, k["km_etc_nadh"]) * room
                * (1 - env["rotenone"]))
    etc_fadh2 = k["vmax_etc_fadh2"] * _sat(fadh2, k["km_etc_fadh2"]) * room
    synthase = (k["vmax_atp_synthase"] * h * abs(h) / (k["h_half"] ** 2 + h * h)
                * _sat(adp, k["km_syn_adp"]) * _sat(pi, k["km_syn_pi"]))
    use = env["atp_demand"] * _sat(atp, k["km_use_atp"])

    return np.array([glycolysis, lactate, transport, shuttle, pdh, tca,
                     etc_nadh, etc_fadh2, synthase, use])


def _check(key: object, value: object) -> float:
    if key not in P.RESP_INPUTS:
        raise InputError(f"알 수 없는 입력 항목입니다: {key}")
    spec = P.RESP_INPUTS[key]
    number = check_number(spec.label, value)
    if not spec.low <= number <= spec.high:
        raise InputError(f"'{spec.label}'은(는) {spec.low:g}~{spec.high:g} 사이로 "
                         f"입력해 주세요. (입력값: {number:g}, 단위: {spec.unit})")
    if key == "rotenone" and number not in (0, 1):
        raise InputError("로테논 처리는 0(끔) 또는 1(켬)로 입력해 주세요.")
    return number


def prepare_inputs(inputs: Mapping[str, float] | None = None,
                   preset: str | None = None) -> dict[str, float]:
    """기본값 → 프리셋 → 사용자 입력 순서로 덮어쓰고 검사한다."""
    if preset is not None and preset not in P.RESP_PRESETS:
        raise InputError(f"없는 프리셋입니다: {preset} "
                         f"(가능: {', '.join(P.RESP_PRESETS)})")
    values = {key: spec.default for key, spec in P.RESP_INPUTS.items()}
    values.update(P.RESP_PRESETS[preset] if preset else {})
    values.update(inputs or {})
    return {key: _check(key, value) for key, value in values.items()}


def initial_amounts(values: Mapping[str, float]) -> dict[str, float]:
    """화면의 입력값을 구획별 물질량(mmol)으로 바꾼다."""
    cytosol = P.RESP_NAD_CYTOSOL_FRACTION.value
    return {
        "glucose": values["glucose"], "pyruvate_c": values["pyruvate"],
        "lactate": values["lactate"],
        "nad_c": values["nad"] * cytosol, "nadh_c": values["nadh"] * cytosol,
        "pyruvate_m": 0.0,
        "nad_m": values["nad"] * (1 - cytosol), "nadh_m": values["nadh"] * (1 - cytosol),
        "fad": values["fad"], "fadh2": values["fadh2"],
        "coa": P.RESP_COA_TOTAL.value, "acetyl_coa": 0.0, "h_ims": 0.0,
        "atp": values["atp"], "adp": values["adp"], "pi": values["pi"],
        "o2": values["o2"], "co2": values["co2"],
    }


def simulate(inputs: Mapping[str, float] | None = None,
             preset: str | None = None,
             t_end: float = 30.0,
             dt: float = 0.5,
             events: Sequence[Mapping[str, float]] = (),
             kinetics: Mapping[str, float] | None = None) -> SimulationResult:
    """세포호흡을 계산한다.

    events 예: [{"time": 10, "o2": 0}, {"time": 20, "rotenone": 1}]
    kinetics : 일부 속도 상수만 바꾸어 볼 때 쓴다. 예: {"vmax_ldh": 0}
    """
    values = prepare_inputs(inputs, preset)
    constants = {**DEFAULT_KINETICS, **(kinetics or {})}
    unknown = set(constants) - set(DEFAULT_KINETICS)
    if unknown:
        raise InputError(f"알 수 없는 속도 상수입니다: {', '.join(sorted(unknown))}")

    converted = []
    for event in events:
        change = dict(event)
        if "time" not in change:
            raise InputError("조건을 바꿀 시각(time)을 입력해 주세요.")
        time = change.pop("time")
        for key in change:
            if key not in EVENT_KEYS:
                raise InputError(f"실행 도중에 바꿀 수 없는 항목입니다: {key} "
                                 f"(가능: {', '.join(EVENT_KEYS)})")
        checked = {key: _check(key, value) for key, value in change.items()}
        converted.append(Event(
            time,
            env={key: v for key, v in checked.items() if key in ENV_KEYS},
            amounts={key: v for key, v in checked.items() if key not in ENV_KEYS}))

    return run(NETWORK, lambda n, env: reaction_rates(n, env, constants),
               initial_amounts(values), {key: values[key] for key in ENV_KEYS},
               t_end, dt, converted)


def observed_amounts(result: SimulationResult) -> pd.DataFrame:
    """두 구획에 나뉜 물질을 합쳐 화면용 물질량 표(mmol)를 만든다."""
    return pd.DataFrame({name: result.amounts[list(parts)].sum(axis=1)
                         for name, parts in _OBSERVED.items()})


def atp_yield_per_glucose(network: Network = NETWORK) -> dict[str, float]:
    """포도당 1분자가 CO2로 완전히 분해될 때의 ATP 수율을 반응 계수로 계산한다."""
    row = {s: i for i, s in enumerate(network.species)}
    col = {r: j for j, r in enumerate(network.reaction_ids)}
    s = network.stoich
    # 포도당 1 → 피루브산 2 → 아세틸 CoA 2이므로 진행 횟수는 1, 2, 2이다.
    times = {"glycolysis": 1, "pyruvate_oxidation": 2, "tca": 2}

    def made(sid: str) -> float:
        return sum(n * s[row[sid], col[r]] for r, n in times.items())

    nadh, fadh2 = made("nadh_c") + made("nadh_m"), made("fadh2")
    protons = (nadh * s[row["h_ims"], col["etc_nadh"]]
               + fadh2 * s[row["h_ims"], col["etc_fadh2"]])
    oxidative = protons / -s[row["h_ims"], col["atp_synthase"]]
    substrate = made("atp")
    return {"nadh": nadh, "fadh2": fadh2, "substrate_atp": substrate,
            "oxidative_atp": oxidative, "total_atp": substrate + oxidative}


def main() -> None:
    y = atp_yield_per_glucose()
    print("[포도당 1분자당 이론값] "
          f"NADH {y['nadh']:g}, FADH2 {y['fadh2']:g}, 기질수준 인산화 {y['substrate_atp']:g} ATP, "
          f"산화적 인산화 {y['oxidative_atp']:g} ATP, 총 {y['total_atp']:g} ATP\n")
    print("[프리셋별 10분 뒤 물질량(mmol)과 10분 동안 소비된 포도당]")
    for preset in P.RESP_PRESETS:
        result = simulate(preset=preset, t_end=10, dt=0.5)
        end = observed_amounts(result).iloc[-1]
        parts = [f"{P.RESP_INPUTS[key].label} {end[key]:.2f}"
                 for key in ("glucose", "o2", "atp", "nad", "nadh", "lactate", "co2")]
        used = result.total_extents()["glycolysis"]
        print(f"- {preset}: {', '.join(parts)} | 포도당 소비 {used:.2f}")
    print("\n[휴식 프리셋의 시점별 표: 처음 1분]")
    table = simulate(preset="휴식", t_end=1, dt=1).reaction_table()
    for r in table.to_dict("records"):
        print(f"- {r['시간(분)']}분 | {r['장소']} | {r['반응']} | "
              f"소비: {r['소비된 물질과 양(mmol)']} | 생성: {r['생성된 물질과 양(mmol)']} | "
              f"{r['반응 속도(mmol/min)']:.3g} mmol/min")
    print(f"\n※ {P.MODEL_NOTICE}")


if __name__ == "__main__":
    main()
