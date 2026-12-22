"""광합성 계산 엔진 테스트.  실행: python -m pytest"""
import random

import numpy as np
import pytest

import parameters as P
from models.engine import InputError
from models.photosynthesis import (NETWORK, limiting_factor, limiting_factors,
                                   reaction_rates, requirements_per_glucose, simulate,
                                   temperature_factor)

PRESETS = list(P.PHOTO_PRESETS)
# 각 물질이 가진 전자 수(CO2와 H2O를 0으로 본 값)와 인산 수
ELECTRONS = {"o2": -4, "electron": 1, "nadph": 2, "rubp": 20, "pga": 10, "g3p": 12,
             "glucose": 24}
PHOSPHATES = {"atp": 1, "pi": 1, "rubp": 2, "pga": 1, "g3p": 1}


def weights(table):
    return np.array([table.get(s, 0) for s in NETWORK.species], float)


@pytest.fixture(scope="module")
def results():
    return {name: simulate(preset=name, t_end=20, dt=0.5) for name in PRESETS}


def assert_conserved(result):
    a = result.amounts
    assert a.to_numpy().min() >= 0
    assert result.extents.to_numpy().min() >= 0
    n = a.to_numpy() - result.external.to_numpy().cumsum(axis=0)
    pools = {"ATP+ADP": {"atp": 1, "adp": 1}, "NADP+ + NADPH": {"nadp": 1, "nadph": 1},
             "인산": PHOSPHATES, "전자": ELECTRONS,
             "탄소": dict(zip(NETWORK.species, NETWORK.carbon))}
    for name, table in pools.items():
        total = n @ weights(table)
        np.testing.assert_allclose(total, total[0], atol=1e-4, err_msg=name)


# --- 반응식과 요구량 -------------------------------------------------------
@pytest.mark.parametrize("table", [ELECTRONS, PHOSPHATES])
def test_reactions_balance(table):
    np.testing.assert_allclose(NETWORK.carbon @ NETWORK.stoich, 0, atol=1e-12)
    np.testing.assert_allclose(weights(table) @ NETWORK.stoich, 0, atol=1e-12)


def test_theoretical_requirements_per_glucose():
    assert requirements_per_glucose() == pytest.approx(
        {"co2": 6, "atp": 18, "nadph": 12, "h2o": 12, "o2": 6})


def test_simulated_requirements_per_glucose():
    """중간 물질의 양이 거의 일정해진 구간에서 실제로 쓰인 양을 센다."""
    result = simulate({"light": 100, "co2": 150}, t_end=60, dt=1)
    total = result.extents.loc[40:].sum()
    glucose = total.glucose_synthesis
    assert total.carbon_fixation / glucose == pytest.approx(6, rel=0.03)
    assert (total.reduction + 3 * total.regeneration) / glucose == pytest.approx(18, rel=0.03)
    assert total.reduction / glucose == pytest.approx(12, rel=0.03)
    assert total.photolysis / glucose == pytest.approx(6, rel=0.03)


def test_cyclic_flow_makes_only_atp():
    j = NETWORK.reaction_ids.index("cyclic_flow")
    changed = {s for s, c in zip(NETWORK.species, NETWORK.stoich[:, j]) if c != 0}
    assert changed == {"h_lumen"}
    # 순환 전자 흐름을 없애면 ATP가 부족해져 포도당이 덜 만들어진다.
    normal, without = simulate(), simulate(kinetics={"vmax_cyclic": 0})
    assert without.amounts.glucose.iloc[-1] < 0.98 * normal.amounts.glucose.iloc[-1]


# --- 보존과 음수 방지 ------------------------------------------------------
@pytest.mark.parametrize("preset", PRESETS)
def test_conservation(results, preset):
    assert_conserved(results[preset])


@pytest.mark.parametrize("seed", range(60))
def test_conservation_with_random_inputs(seed):
    rng = random.Random(seed)
    inputs = {key: rng.choice([s.low, s.high, rng.uniform(s.low, s.high),
                               s.default, s.default])
              for key, s in P.PHOTO_INPUTS.items()}
    events = [{"time": rng.uniform(0, 20), "light": rng.choice([0, 1000])},
              {"time": rng.uniform(0, 20), "co2": rng.choice([0, 80]),
               "temperature": rng.uniform(0, 50)}]
    assert_conserved(simulate(inputs, t_end=20, dt=0.5, events=events))


def test_no_carbon_fixation_without_cycle_intermediates():
    """RuBP, 3-PG, G3P가 전혀 없으면 계산 오차만으로 회로가 시작되지 않아야 한다."""
    result = simulate({"rubp": 0, "pga": 0, "g3p": 0}, t_end=60)
    assert result.total_extents().carbon_fixation < 1e-6


def test_rates_use_concentration_in_stroma():
    """스트로마 RuBP의 농도(양÷부피)가 km과 같으면 탄소 고정 속도는 절반이다."""
    k = {name: p.value for name, p in P.PHOTO_KINETICS.items()}
    n = dict.fromkeys(NETWORK.species, 0.0)
    n["co2"] = 1e9
    n["rubp"] = k["km_rubp"] * P.PHOTO_VOLUMES["stroma"].value
    rates = reaction_rates(np.array(list(n.values())),
                           {"light": 0, "temperature": k["temp_optimum"]})
    speed = rates[NETWORK.reaction_ids.index("carbon_fixation")]
    assert speed == pytest.approx(k["vmax_fixation"] / 2)


# --- 조건별 변화 방향 ------------------------------------------------------
def test_light_off_raises_pga_and_lowers_rubp():
    a = simulate(events=[{"time": 5, "light": 0}, {"time": 10, "light": 1000}]).amounts
    assert a.pga.loc[6] > a.pga.loc[5] + 1
    assert a.rubp.loc[6] < a.rubp.loc[5] - 1
    assert a.atp.loc[6] < 0.2 * a.atp.loc[5]
    assert a.o2.loc[10] == pytest.approx(a.o2.loc[5], abs=1e-3)  # O2 발생이 멈춤
    # 빛을 다시 켜면 되돌아온다(일시적인 변화).
    assert a.pga.loc[15] < a.pga.loc[10] - 1
    assert a.rubp.loc[15] > a.rubp.loc[10] + 1


def test_co2_removed_raises_rubp_and_lowers_pga():
    a = simulate(events=[{"time": 5, "co2": 0}]).amounts
    assert a.rubp.loc[6] > a.rubp.loc[5] + 1
    assert a.pga.loc[6] < a.pga.loc[5] - 1
    assert a.nadph.loc[8] > a.nadph.loc[5]
    assert a.glucose.loc[20] - a.glucose.loc[8] < 0.05  # 포도당 합성이 멈춤


def test_presets(results):
    made = {name: r.amounts.glucose.iloc[-1] for name, r in results.items()}
    assert made["맑은 낮"] > 1.5 * made["흐린 날"]
    assert made["흐린 날"] > 10 * max(made["빛 차단"], made["CO2 차단"])
    assert results["빛 차단"].total_extents()[
        ["photolysis", "noncyclic_flow", "cyclic_flow"]].max() == 0


# --- 온도와 제한 요인 ------------------------------------------------------
def test_temperature_factor():
    best = P.PHOTO_KINETICS["temp_optimum"].value
    assert temperature_factor(best) == pytest.approx(1)
    assert temperature_factor(10) < temperature_factor(20) < 1
    assert temperature_factor(45) < temperature_factor(35) < 1
    assert temperature_factor(0) == temperature_factor(50) == 0


def steady_fixation(light, co2, temperature):
    """CO2를 일정하게 유지하며 중간 물질이 안정된 뒤의 CO2 고정량을 구한다."""
    hold = [{"time": t, "co2": co2} for t in range(2, 20, 2)]
    result = simulate({"light": light, "co2": co2, "temperature": temperature},
                      t_end=20, dt=1, events=hold)
    return result.extents.carbon_fixation.loc[16:].sum()


@pytest.mark.parametrize("light, co2, temperature, expected", [
    (50, 20, 25, "light"), (50, 130, 15, "light"), (150, 60, 25, "light"),
    (150, 5, 25, "co2"), (600, 5, 25, "co2"), (1500, 5, 25, "co2"),
    (150, 20, 8, "temperature"), (600, 60, 15, "temperature"),
    (1500, 130, 8, "temperature"), (1500, 60, 40, "temperature"),
])
def test_limiting_factor_matches_simulation(light, co2, temperature, expected):
    """제한 요인을 개선했을 때 광합성이 실제로 가장 많이 늘어나야 한다."""
    assert limiting_factor(light, co2, temperature) == expected
    toward_best = -1 if temperature > P.PHOTO_KINETICS["temp_optimum"].value else 1
    gain = {"light": steady_fixation(light * 1.1, co2, temperature),
            "co2": steady_fixation(light, co2 * 1.1, temperature),
            "temperature": steady_fixation(light, co2, temperature + toward_best)}
    assert max(gain, key=gain.get) == expected


def test_limiting_factor_special_cases():
    assert limiting_factor(0, 0, 25) == "light"
    assert limiting_factor(1000, 0, 25) == "co2"
    assert limiting_factor(1000, 100, 49) == "temperature"
    assert limiting_factor(2000, 150, 30) == "none"


def test_limiting_factor_changes_during_run():
    names = limiting_factors(simulate(events=[{"time": 5, "light": 0}]))
    assert names.loc[4.5] != "빛의 세기" and names.loc[5] == "빛의 세기"


# --- 표와 입력 검사 --------------------------------------------------------
def test_reaction_table_places():
    table = simulate(t_end=1, dt=1).reaction_table().set_index("반응")
    assert table.loc["탄소 고정", "장소"] == "스트로마"
    assert "광계 II" in table.loc["물의 광분해", "장소"]
    assert "O2" in table.loc["물의 광분해", "생성된 물질과 양(mmol)"]


@pytest.mark.parametrize("kwargs, message", [
    ({"inputs": {"light": -5}}, "빛의 세기"),
    ({"inputs": {"temperature": 80}}, "온도"),
    ({"inputs": {"rotenone": 1}}, "알 수 없는"),
    ({"preset": "휴식"}, "프리셋"),
    ({"events": [{"time": 1, "rubp": 0}]}, "바꿀 수 없는"),
    ({"kinetics": {"없음": 1}}, "속도 상수"),
])
def test_bad_input_gives_korean_message(kwargs, message):
    with pytest.raises(InputError, match=message):
        simulate(**kwargs)
