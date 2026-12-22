"""신경망, 학습, 예측, 평가 테스트.  실행: python -m pytest"""
import numpy as np
import pytest
import torch

import parameters as P
from ml.evaluate import evaluate, report
from ml.generate_data import generate
from ml.model import limit_extents, reaction_matrices
from ml.modes import MODULES
from ml.predict import ModelError, Predictor, load_predictor
from ml.train import (MODEL_DIR, Tensors, TrainConfig, build_model, make_checkpoint,
                      save_checkpoint, train)
from models.engine import InputError

MODES = list(MODULES)
QUICK = TrainConfig(hidden=(32, 32), epochs=8, batch=16, rollout=5, patience=8, seed=3,
                    learning_rate=3e-3)


@pytest.fixture(scope="module")
def data():
    return {mode: generate(mode, 60, seed=5) for mode in MODES}


@pytest.fixture(scope="module")
def trained(data):
    return {mode: train(data[mode], QUICK) for mode in MODES}


@pytest.fixture(scope="module")
def predictors(data, trained):
    return {mode: Predictor(make_checkpoint(trained[mode], data[mode])) for mode in MODES}


# --- 신경망 ----------------------------------------------------------------
@pytest.mark.parametrize("mode", MODES)
def test_limit_prevents_negative_amounts(mode):
    network = MODULES[mode].NETWORK
    consumed, produced = reaction_matrices(network)
    g = torch.Generator().manual_seed(0)
    amounts = torch.rand(2000, len(network.species), generator=g) * 3
    amounts[torch.rand_like(amounts) < 0.3] = 0  # 바닥난 물질을 많이 섞는다
    extents = torch.rand(2000, len(network.reactions), generator=g) * 20
    limited = limit_extents(amounts, extents, consumed, produced)
    # 허용 오차(0.00001 mmol)와 소수점 계산 오차를 넘는 음수가 없어야 한다.
    after = amounts + limited @ (produced - consumed).T
    assert after.min() > -1e-4
    assert (limited >= 0).all() and (limited <= extents + 1e-6).all()


@pytest.mark.parametrize("mode", MODES)
def test_limit_keeps_feasible_extents(data, mode):
    """계산 엔진이 만든 올바른 진행량은 거의 줄이지 않아야 한다."""
    consumed, produced = reaction_matrices(MODULES[mode].NETWORK)
    t = Tensors.of(data[mode], torch.device("cpu"))
    limited = limit_extents(t.current, t.extents, consumed, produced)
    assert (t.extents - limited).abs().max() < 1e-4


def test_rounding_error_of_empty_substance_does_not_stop_all_reactions():
    """양이 0인 물질의 소수점 오차 때문에 관계없는 반응까지 멈추면 안 된다."""
    consumed, produced = torch.eye(2), torch.zeros(2, 2)
    limited = limit_extents(torch.tensor([0.0, 5.0]), torch.tensor([1e-7, 1.0]),
                            consumed, produced)
    assert limited[1] == pytest.approx(1.0)


@pytest.mark.parametrize("mode", MODES)
def test_untrained_model_still_conserves_and_has_gradients(data, mode):
    model = build_model(data[mode], (16,))
    t = Tensors.of(data[mode], torch.device("cpu"))
    path, _ = model.rollout(t.current[:, 0], t.env, t.following, torch.zeros_like(t.is_set))
    assert torch.isfinite(path).all() and path.min() >= 0
    carbon = torch.tensor(MODULES[mode].NETWORK.carbon, dtype=torch.float32)
    total = path @ carbon
    np.testing.assert_allclose(total.detach(), (t.current[:, :1] @ carbon).expand_as(total),
                               rtol=1e-4, atol=1e-2)
    path.sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())


# --- 학습 ------------------------------------------------------------------
@pytest.mark.parametrize("mode", MODES)
def test_training_reduces_loss_and_keeps_best_model(data, trained, mode):
    r = trained[mode]
    assert r.history[-1]["train_one_step"] < 0.7 * r.history[0]["train_one_step"]
    errors = [h["validation_rollout_error"] for h in r.history]
    assert r.best_epoch == int(np.argmin(errors)) + 1
    from ml.train import rollout_error
    t = Tensors.of(data[mode].subset("validation"), torch.device("cpu"))
    assert rollout_error(r.model, t) == pytest.approx(min(errors), rel=1e-4)


def test_same_seed_gives_same_model(data):
    config = TrainConfig(hidden=(16,), epochs=2, batch=32, rollout=3)
    a, b = (train(data["photosynthesis"], config, device=torch.device("cpu"))
            for _ in range(2))
    for x, y in zip(a.model.parameters(), b.model.parameters()):
        assert torch.equal(x, y)


def test_stop_button_and_early_stopping(data):
    d = data["photosynthesis"]
    r = train(d, TrainConfig(hidden=(8,), epochs=50, rollout=2),
              on_epoch=lambda record: record["epoch"] < 2)
    assert len(r.history) == 2 and "사용자" in r.stopped
    r = train(d, TrainConfig(hidden=(8,), epochs=100, rollout=2, patience=1,
                             learning_rate=0.3))
    assert len(r.history) < 100 and "조기 종료" in r.stopped


@pytest.mark.parametrize("change", [{"hidden": ()}, {"hidden": (0,)}, {"epochs": 0},
                                    {"learning_rate": 0}])
def test_bad_config(change):
    with pytest.raises(ValueError):
        TrainConfig(**change)


# --- 저장, 불러오기, 예측 --------------------------------------------------
@pytest.mark.parametrize("mode", MODES)
def test_save_load_and_predict(data, trained, tmp_path, mode):
    checkpoint = make_checkpoint(trained[mode], data[mode], {"예시": 1.0})
    path = save_checkpoint(checkpoint, tmp_path / "m.pt")
    loaded = load_predictor(mode, path)
    a = Predictor(checkpoint).simulate(t_end=5, dt=0.5)
    b = loaded.simulate(t_end=5, dt=0.5)
    np.testing.assert_array_equal(a.amounts, b.amounts)
    assert loaded.info["metrics"] == {"예시": 1.0}
    other = next(m for m in MODES if m != mode)
    with pytest.raises(ModelError, match="다른 모드"):
        load_predictor(other, path)


@pytest.mark.parametrize("mode", MODES)
def test_prediction_has_same_form_as_engine(predictors, mode):
    event = {"respiration": {"time": 3, "o2": 0},
             "photosynthesis": {"time": 3, "co2": 0}}[mode]
    ai = predictors[mode].simulate(t_end=10, dt=1, events=[event])
    engine = MODULES[mode].simulate(t_end=10, dt=1, events=[event])
    for name in ("amounts", "extents", "env", "external"):
        x, y = getattr(ai, name), getattr(engine, name)
        assert x.shape == y.shape and list(x.columns) == list(y.columns), name
        assert (x.index == y.index).all()
    n = ai.amounts.to_numpy()
    np.testing.assert_allclose(
        n[1:], n[:-1] + ai.extents.to_numpy() @ ai.network.stoich.T
        + ai.external.to_numpy()[1:], atol=1e-3)
    key = "o2" if mode == "respiration" else "co2"
    assert ai.amounts[key].loc[3] == 0
    assert not ai.reaction_table().empty


@pytest.mark.parametrize("mode", MODES)
def test_event_at_start_replaces_initial_value(predictors, mode):
    key = "o2" if mode == "respiration" else "co2"
    r = predictors[mode].simulate(t_end=2, dt=0.5, events=[{"time": 0, key: 7}])
    assert r.amounts[key].iloc[0] == 7


def test_prediction_matches_training_rollout(data, predictors):
    """예측 화면에서 쓰는 계산이 평가에 쓰는 계산과 같은지 확인한다."""
    ai = predictors["photosynthesis"]
    result = ai.simulate(t_end=5, dt=0.5)
    values = {k: s.default for k, s in P.PHOTO_INPUTS.items()}
    start = torch.tensor([[MODULES["photosynthesis"].initial_amounts(values)[s]
                           for s in ai.network.species]], dtype=torch.float32)
    env = torch.tensor([[[values["light"], values["temperature"]]] * 10])
    empty = torch.zeros(1, 10, start.shape[1])
    path, _ = ai.model.rollout(start, env, empty, empty.bool())
    np.testing.assert_allclose(result.amounts.iloc[1:], path[0].detach(), atol=1e-6)


def test_range_warnings(predictors):
    ai = predictors["respiration"]
    for preset in P.RESP_PRESETS:
        assert ai.range_warnings(preset=preset, t_end=30) == []
    messages = ai.range_warnings({"atp": 9.5}, t_end=60,
                                 events=[{"time": 2, "atp_demand": 40}])
    assert len(messages) == 2
    assert "ATP" in messages[0] and "총 시간" in messages[1]


def test_prediction_errors_are_explained_in_korean(predictors, tmp_path):
    ai = predictors["respiration"]
    with pytest.raises(InputError, match="배수"):
        ai.simulate(t_end=3, dt=0.3)
    with pytest.raises(InputError, match="사이여야"):
        ai.simulate(t_end=3, dt=0.5, events=[{"time": 9, "o2": 0}])
    with pytest.raises(ModelError, match="없습니다"):
        load_predictor("respiration", tmp_path / "none.pt")
    broken = tmp_path / "broken.pt"
    broken.write_bytes(b"not a model")
    with pytest.raises(ModelError, match="읽을 수 없습니다"):
        load_predictor("respiration", broken)


def test_outdated_or_broken_checkpoint_is_rejected(data, trained):
    good = make_checkpoint(trained["respiration"], data["respiration"])
    with pytest.raises(ModelError, match="설정이 바뀌었습니다"):
        Predictor({**good, "signature": "old"})
    with pytest.raises(ModelError, match="구조가 맞지"):
        Predictor({**good, "hidden": [7]})
    with pytest.raises(ModelError, match="올바르지"):
        Predictor({"mode": "respiration"})


# --- 평가 ------------------------------------------------------------------
@pytest.mark.parametrize("mode", MODES)
def test_evaluation(data, predictors, mode):
    m = evaluate(predictors[mode], data[mode])
    assert m["simulations"] == int((data[mode].split == "test").sum())
    assert m["minimum_amount"] >= 0
    assert m["rollout_error"]["model"] < m["rollout_error"]["baseline"]
    assert "변화 없음 모델" in report(m)


@pytest.mark.parametrize("mode", MODES)
def test_direction_checks_pass_for_engine(mode):
    """점검 기준 자체가 맞는지 계산 엔진으로 확인한다."""
    from ml.evaluate import direction_checks
    checks = direction_checks(mode, MODULES[mode].simulate)
    assert all(checks.values()), checks


@pytest.mark.parametrize("mode", MODES)
def test_released_model(mode):
    """저장소에 올린 모델이 지금의 설정과 맞고, 교과 내용의 변화 방향을 따르는지 확인한다."""
    if not (MODEL_DIR / f"{mode}.pt").exists():
        pytest.skip("아직 학습된 모델이 없습니다.")
    from ml.evaluate import direction_checks
    checks = direction_checks(mode, load_predictor(mode).simulate)
    assert all(checks.values()), [name for name, ok in checks.items() if not ok]


def test_uploaded_model_is_checked(tmp_path):
    """사용자가 올린 파일: 정상 모델은 읽고, 이상한 파일은 한국어로 거절한다."""
    import io

    from ml.predict import read_predictor

    data = generate("respiration", 20)
    config = TrainConfig(hidden=(8,), epochs=1, batch=8, rollout=2)
    good = make_checkpoint(train(data, config), data)

    def upload(checkpoint):
        buffer = io.BytesIO()
        torch.save(checkpoint, buffer)
        buffer.seek(0)
        return buffer

    assert read_predictor("respiration", upload(good)).mode == "respiration"
    broken = {k: torch.full_like(v, float("nan")) for k, v in good["state_dict"].items()}
    bad = [io.BytesIO(b"hello"), upload([1, 2]), upload({}), upload({**good, "dt": 0.001}),
           upload({**good, "hidden": [10**9]}), upload({**good, "hidden": ["x"]}),
           upload({**good, "train_ranges": {}}), upload({**good, "state_dict": broken})]
    for source in bad:
        with pytest.raises(ModelError):
            read_predictor("respiration", source)
    with pytest.raises(ModelError):
        read_predictor("photosynthesis", upload(good))
