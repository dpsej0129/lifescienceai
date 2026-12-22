"""세포호흡 계산 엔진 테스트.  실행: python -m pytest"""
import random

import numpy as np
import pytest

import parameters as P
from models.engine import InputError
from models.respiration import (NETWORK, atp_yield_per_glucose, build_network,
                                observed_amounts, reaction_rates, simulate)

PRESETS = list(P.RESP_PRESETS)
# 각 물질이 가진 전자 수(CO2와 H2O를 0으로 본 값). 반응식이 맞으면 총합이 일정하다.
ELECTRONS = {"glucose": 24, "pyruvate_c": 10, "pyruvate_m": 10, "lactate": 12,
             "acetyl_coa": 8, "nadh_c": 2, "nadh_m": 2, "fadh2": 2, "o2": -4}


@pytest.fixture(scope="module")
def results():
    return {name: simulate(preset=name, t_end=30, dt=0.5) for name in PRESETS}


def assert_conserved(result):
    """물질량이 음수가 아니고, 모든 보존량이 시간에 따라 일정한지 확인한다."""
    a = result.amounts
    assert a.to_numpy().min() >= 0
    assert result.extents.to_numpy().min() >= 0
    pools = {
        "ATP+ADP": a.atp + a.adp,
        "ATP+Pi": a.atp + a.pi,
        "세포질 NAD": a.nad_c + a.nadh_c,
        "바탕질 NAD": a.nad_m + a.nadh_m,
        "FAD+FADH2": a.fad + a.fadh2,
        "CoA": a.coa + a.acetyl_coa,
    }
    for name, pool in pools.items():
        np.testing.assert_allclose(pool, pool.iloc[0], atol=1e-4, err_msg=name)
    added = result.external.to_numpy().cumsum(axis=0)
    carbon = result.carbon_total() - added @ NETWORK.carbon
    np.testing.assert_allclose(carbon, carbon[0], atol=1e-4, err_msg="탄소 총량")
    e = np.array([ELECTRONS.get(s, 0) for s in NETWORK.species])
    electrons = (a.to_numpy() - added) @ e
    np.testing.assert_allclose(electrons, electrons[0], atol=1e-4, err_msg="전자 총량")


# --- 반응식과 ATP 수율 -----------------------------------------------------
def test_reactions_balance_carbon_and_electrons():
    np.testing.assert_allclose(NETWORK.carbon @ NETWORK.stoich, 0, atol=1e-12)
    e = np.array([ELECTRONS.get(s, 0) for s in NETWORK.species])
    np.testing.assert_allclose(e @ NETWORK.stoich, 0, atol=1e-12)


def test_theoretical_yield():
    assert atp_yield_per_glucose(build_network(2.5, 1.5)) == pytest.approx({
        "nadh": 10, "fadh2": 2, "substrate_atp": 4, "oxidative_atp": 28,
        "total_atp": 32})


def test_yield_follows_settings():
    assert atp_yield_per_glucose(build_network(3, 2))["total_atp"] == pytest.approx(38)


def test_simulated_yield_when_glucose_is_fully_oxidized():
    """발효를 끄고 포도당을 모두 분해시켜, 계산으로 얻은 실제 ATP 수율을 구한다."""
    result = simulate({"glucose": 5, "pyruvate": 0, "nadh": 0, "fadh2": 0,
                       "atp_demand": 5}, t_end=100, dt=1, kinetics={"vmax_ldh": 0})
    total = result.total_extents()
    glucose = total.glycolysis
    assert glucose == pytest.approx(5, abs=0.01)
    assert (2 * glucose + total.tca) / glucose == pytest.approx(4, rel=0.01)
    assert total.atp_synthase / glucose == pytest.approx(28, rel=0.01)
    assert total.etc_nadh / glucose == pytest.approx(10, rel=0.01)
    assert total.etc_fadh2 / glucose == pytest.approx(2, rel=0.01)
    made = 2 * glucose + total.tca + total.atp_synthase
    assert made / glucose == pytest.approx(32, rel=0.01)
    o2_used = result.amounts.o2.iloc[0] - result.amounts.o2.iloc[-1]
    assert o2_used / glucose == pytest.approx(6, rel=0.01)


def test_fermentation_yields_two_atp_per_glucose():
    result = simulate({"o2": 0}, t_end=5, dt=0.5)
    total = result.total_extents()
    made = 2 * total.glycolysis + total.tca + total.atp_synthase
    assert made / total.glycolysis == pytest.approx(2, rel=0.05)
    assert total.lactate_fermentation / total.glycolysis == pytest.approx(2, rel=0.1)


# --- 보존과 음수 방지 ------------------------------------------------------
@pytest.mark.parametrize("preset", PRESETS)
def test_conservation(results, preset):
    assert_conserved(results[preset])


@pytest.mark.parametrize("seed", range(60))
def test_conservation_with_random_inputs(seed):
    """0과 최댓값을 섞은 무작위 입력, 실행 도중 조건 변화까지 확인한다."""
    rng = random.Random(seed)
    inputs = {key: rng.choice([s.low, s.high, rng.uniform(s.low, s.high),
                               s.default, s.default])
              for key, s in P.RESP_INPUTS.items() if key != "rotenone"}
    events = [{"time": rng.uniform(0, 20), "o2": rng.choice([0, 50])},
              {"time": rng.uniform(0, 20), "rotenone": rng.choice([0, 1])}]
    assert_conserved(simulate(inputs, t_end=20, dt=0.5, events=events))


def test_amounts_stay_accurate_when_pyruvate_runs_out():
    """세포질 피루브산이 바닥나는 순간에도 물질량 계산식의 오차가 커지지 않아야 한다."""
    r = simulate({"glucose": 27.357, "pi": 4.079, "nad": 1.584, "fad": 0.127,
                  "pyruvate": 3.176, "atp_demand": 32.863}, t_end=30, dt=0.5)
    n = r.amounts.to_numpy()
    expected = n[:-1] + r.extents.to_numpy() @ NETWORK.stoich.T
    np.testing.assert_allclose(n[1:], expected, atol=1e-6)


def test_glycolysis_cannot_start_without_atp():
    result = simulate({"atp": 0, "adp": 3.6, "o2": 0, "fad": 0, "atp_demand": 0})
    assert result.total_extents().glycolysis < 1e-6


def test_next_amounts_equal_current_plus_stoich_times_extent(results):
    """AI가 쓸 식: 다음 물질량 = 현재 물질량 + 반응 계수 행렬 × 진행량."""
    r = results["산소 부족"]
    n = r.amounts.to_numpy()
    np.testing.assert_allclose(
        n[1:], n[:-1] + r.extents.to_numpy() @ NETWORK.stoich.T, atol=1e-5)


def test_rates_use_concentration_in_each_compartment():
    """바탕질 NADH의 농도(양÷바탕질 부피)가 km과 같으면 속도는 최대의 절반이다."""
    k = {name: p.value for name, p in P.RESP_KINETICS.items()}
    n = dict.fromkeys(NETWORK.species, 0.0)
    n["o2"] = 1e9  # O2가 충분해 제한하지 않는 상황
    n["nadh_m"] = k["km_etc_nadh"] * P.RESP_VOLUMES["matrix"].value
    rates = reaction_rates(np.array(list(n.values())), {"atp_demand": 0, "rotenone": 0})
    speed = rates[NETWORK.reaction_ids.index("etc_nadh")]
    assert speed == pytest.approx(k["vmax_etc_nadh"] / 2)


# --- 조건별 변화 방향 ------------------------------------------------------
@pytest.mark.parametrize("preset", ["산소 부족", "로테논 처리"])
def test_blocked_electron_transport(results, preset):
    rest, blocked = results["휴식"], results[preset]
    a, b = observed_amounts(rest).loc[8], observed_amounts(blocked).loc[8]
    assert b.nadh > 5 * a.nadh          # NADH 축적
    assert b.nad < 0.6 * a.nad          # NAD+ 부족
    assert b.lactate > a.lactate + 5    # 젖산 증가
    assert b.glucose < a.glucose - 2    # 같은 ATP를 얻으려고 포도당을 더 소비
    x, y = rest.extents.loc[5:8].sum(), blocked.extents.loc[5:8].sum()
    for reaction in ("etc_nadh", "pyruvate_oxidation", "tca", "atp_synthase"):
        assert y[reaction] < 0.1 * x[reaction], reaction
    assert y.lactate_fermentation > 10 * x.lactate_fermentation


def test_rotenone_blocks_only_electrons_from_nadh():
    """로테논이 있어도 FADH2에서 오는 전자는 O2로 전달된다."""
    total = simulate({"rotenone": 1, "fad": 0, "fadh2": 0.2}, t_end=2).total_extents()
    assert total.etc_nadh == 0
    assert total.etc_fadh2 > 0.15


def test_fermentation_keeps_glycolysis_running_by_regenerating_nad():
    """발효를 없애면 NAD+가 바닥나 해당도 멈춘다."""
    normal = simulate({"o2": 0}, t_end=5).total_extents().glycolysis
    without = simulate({"o2": 0}, t_end=5,
                       kinetics={"vmax_ldh": 0}).total_extents().glycolysis
    assert without < 0.2 * normal


def test_exercise_uses_both_respiration_and_fermentation(results):
    a = observed_amounts(results["휴식"]).loc[5]
    b = observed_amounts(results["격렬한 운동"]).loc[5]
    assert b.lactate > a.lactate + 2
    assert b.o2 > 1
    assert (results["격렬한 운동"].extents.loc[:5].sum().etc_nadh
            > 3 * results["휴식"].extents.loc[:5].sum().etc_nadh)


def test_low_glucose_runs_out_of_atp(results):
    end = observed_amounts(results["포도당 부족"]).iloc[-1]
    assert end.glucose < 0.01 and end.atp < 0.1
    assert observed_amounts(results["휴식"]).iloc[-1].atp > 4


def test_oxygen_removed_and_restored_during_run():
    r = simulate(t_end=20, dt=0.5, events=[{"time": 5, "o2": 0}, {"time": 10, "o2": 60}])
    nadh = observed_amounts(r).nadh
    assert nadh.loc[9] > 5 * nadh.loc[4]
    assert nadh.loc[20] < 0.5 * nadh.loc[9]
    assert r.external.loc[5, "o2"] < 0 < r.external.loc[10, "o2"]


# --- 표와 입력 검사 --------------------------------------------------------
def test_reaction_table():
    table = simulate(t_end=1, dt=0.5).reaction_table()
    assert list(table.columns)[:3] == ["시간(분)", "장소", "반응"]
    row = table[table["반응"] == "해당"].iloc[0]
    assert row["장소"] == "세포질"
    assert "ATP" in row["소비된 물질과 양(mmol)"]
    assert "피루브산" in row["생성된 물질과 양(mmol)"]


@pytest.mark.parametrize("kwargs, message", [
    ({"inputs": {"glucose": -1}}, "포도당"),
    ({"inputs": {"glucose": "많이"}}, "숫자"),
    ({"inputs": {"o2": float("nan")}}, "유한한"),
    ({"inputs": {"rotenone": 0.5}}, "로테논"),
    ({"inputs": {"없는물질": 1}}, "알 수 없는"),
    ({"preset": "없음"}, "프리셋"),
    ({"t_end": 0}, "0보다"),
    ({"t_end": 1, "dt": 2}, "길 수 없습니다"),
    ({"t_end": 1, "dt": 0.3}, "나누어떨어지도록"),
    ({"t_end": 1000, "dt": 0.01}, "너무 많습니다"),
    ({"events": [{"time": 99, "o2": 0}]}, "사이여야"),
    ({"events": [{"time": 1, "atp": 0}]}, "바꿀 수 없는"),
    ({"events": [{"o2": 0}]}, "시각"),
])
def test_bad_input_gives_korean_message(kwargs, message):
    with pytest.raises(InputError, match=message):
        simulate(**kwargs)
