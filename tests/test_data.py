"""학습 데이터 생성, 분할, 정규화 테스트.  실행: python -m pytest"""
import numpy as np
import pytest

import parameters as P
from ml import dataset
from ml.dataset import Normalization, balance_error, load_dataset
from ml.generate_data import SCENARIOS, generate
from ml.modes import INPUTS, MODULES

MODES = list(MODULES)
COUNT = 100


@pytest.fixture(scope="module")
def data():
    return {mode: generate(mode, COUNT, seed=1) for mode in MODES}


@pytest.mark.parametrize("mode", MODES)
def test_shapes_and_values(data, mode):
    d, net = data[mode], MODULES[mode].NETWORK
    steps = round(P.ML_T_END[mode] / P.ML_DT)
    assert d.amounts.shape == d.external.shape == (COUNT, steps + 1, len(net.species))
    assert d.extents.shape == (COUNT, steps, len(net.reactions))
    assert d.env.shape == (COUNT, steps + 1, len(MODULES[mode].ENV_KEYS))
    for array in (d.amounts, d.extents, d.env, d.external):
        assert np.isfinite(array).all()
    assert d.amounts.min() >= 0 and d.extents.min() >= 0
    assert balance_error(d) < 1e-3


@pytest.mark.parametrize("mode", MODES)
def test_same_seed_gives_same_data_with_any_number_of_workers(data, mode):
    again = generate(mode, COUNT, seed=1, workers=2)
    np.testing.assert_array_equal(again.amounts, data[mode].amounts)
    np.testing.assert_array_equal(again.split, data[mode].split)
    other = generate(mode, 20, seed=2)
    assert not np.array_equal(other.amounts, data[mode].amounts[:20])


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("count", [100, 333, 2000])
def test_split_ratio_overall_and_in_each_scenario(mode, count):
    from ml.generate_data import assign_scenarios
    rng = np.random.default_rng(0)
    scenarios = np.array(assign_scenarios(mode, count, rng))
    split = dataset.split_by_scenario(scenarios, rng)
    assert len(scenarios) == len(split) == count
    for name, ratio in P.ML_SPLIT.items():
        assert (split == name).mean() == pytest.approx(ratio, abs=1 / count + 1e-9)
        for scenario, share in SCENARIOS[mode].items():
            group = split[scenarios == scenario]
            assert len(group) == pytest.approx(share * count, abs=1.01)
            assert abs((group == name).sum() - ratio * len(group)) <= 3


@pytest.mark.parametrize("mode", MODES)
def test_split_keeps_whole_simulations(data, mode):
    d = data[mode]
    parts = [d.subset(name) for name in P.ML_SPLIT]
    assert sum(map(len, parts)) == COUNT
    assert all(p.amounts.shape[1:] == d.amounts.shape[1:] for p in parts)


@pytest.mark.parametrize("mode", MODES)
def test_normalization_uses_only_training_data(data, mode):
    d = data[mode]
    base = Normalization.fit(d)
    changed = d.subset("train")
    changed = dataset.SimulationData(**{**d.__dict__, "amounts": d.amounts.copy(),
                                        "extents": d.extents.copy()})
    outside = d.split != "train"
    changed.amounts[outside] += 1000
    changed.extents[outside] += 1000
    again = Normalization.fit(changed)
    np.testing.assert_array_equal(base.amounts.mean, again.amounts.mean)
    np.testing.assert_array_equal(base.extent_scale, again.extent_scale)
    z = base.amounts.transform(d.subset("train").amounts[:, :-1])
    np.testing.assert_allclose(z.mean(axis=(0, 1)), 0, atol=1e-6)
    assert np.isfinite(z).all() and (base.extent_scale > 0).all()


def test_scenarios_contain_the_intended_conditions(data):
    r, p = data["respiration"], data["photosynthesis"]

    def rows(d, name):
        return d.scenario == name

    o2 = r.species.index("o2")
    rotenone = r.env_names.index("rotenone")
    assert r.amounts[rows(r, "산소 부족"), 0, o2].max() <= 4
    assert (r.env[rows(r, "로테논 처리"), :, rotenone] == 1).all()
    assert r.env[rows(r, "일반"), :, rotenone].max() == 0
    assert (r.env[rows(r, "도중에 로테논 변화"), :, rotenone].max(axis=1) == 1).all()
    back = r.external[rows(r, "도중에 산소 차단 후 재공급"), :, o2]
    assert (back.max(axis=1) > 5).all()

    light, co2 = p.env_names.index("light"), p.species.index("co2")
    assert p.env[rows(p, "빛 차단"), :, light].max() == 0
    assert (p.env[rows(p, "도중에 빛 차단"), -1, light] == 0).all()
    assert (p.env[rows(p, "도중에 빛 차단 후 재공급"), -1, light] > 0).all()
    assert p.amounts[rows(p, "CO2 차단"), :, co2].max() == 0
    assert p.amounts[rows(p, "도중에 CO2 차단"), -1, co2].max() < 1e-4


@pytest.mark.parametrize("mode", MODES)
def test_training_ranges_cover_inputs_and_presets(mode):
    ranges, specs = P.TRAIN_RANGES[mode], INPUTS[mode]
    assert set(ranges) == set(specs)
    presets = P.RESP_PRESETS if mode == "respiration" else P.PHOTO_PRESETS
    for key, (low, high) in ranges.items():
        assert specs[key].low <= low < high <= specs[key].high
        for preset in presets.values():
            assert low <= preset.get(key, specs[key].default) <= high
    assert sum(SCENARIOS[mode].values()) == pytest.approx(1)


def test_save_and_load(data, tmp_path, monkeypatch):
    d = data["respiration"]
    path = d.save(tmp_path / "a" / "r.npz")
    loaded = load_dataset(path)
    np.testing.assert_array_equal(loaded.amounts, d.amounts)
    assert loaded.species == d.species and loaded.dt == d.dt
    assert (loaded.scenario == d.scenario).all()
    # 엔진 설정이 바뀌면 예전 데이터를 쓰지 않는다.
    monkeypatch.setattr(dataset, "engine_signature", lambda mode: "changed")
    with pytest.raises(ValueError, match="다시 만들어"):
        load_dataset(path)
    with pytest.raises(FileNotFoundError, match="generate_data"):
        load_dataset(tmp_path / "none.npz")


def test_bad_arguments():
    with pytest.raises(ValueError, match="모드"):
        generate("없음")
    with pytest.raises(ValueError, match="20개 이상"):
        generate("respiration", 5)
