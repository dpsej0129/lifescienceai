"""시험 데이터로 AI를 평가한다.

터미널에서 실행:
    python -m ml.evaluate
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import torch

from ml.dataset import SimulationData, load_dataset
from ml.modes import LABELS, MODULES
from ml.predict import ModelError, Predictor, load_predictor
from ml.train import Tensors
from models.engine import SimulationResult


def _scores(predicted: np.ndarray, truth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """마지막 축의 항목마다 MAE와 R²를 구한다."""
    p, t = (a.reshape(-1, a.shape[-1]).astype(np.float64) for a in (predicted, truth))
    mae = np.abs(p - t).mean(axis=0)
    spread = ((t - t.mean(axis=0)) ** 2).sum(axis=0)
    r2 = 1 - ((p - t) ** 2).sum(axis=0) / np.where(spread > 0, spread, np.nan)
    return mae, r2


def direction_checks(mode: str, simulate: Callable[..., SimulationResult]) -> dict[str, bool]:
    """조건을 바꾸었을 때 변화의 방향이 교과 내용과 맞는지 확인한다."""
    if mode == "respiration":
        rest = simulate(preset="휴식", t_end=20, dt=0.5)
        checks = {}
        for preset in ("산소 부족", "로테논 처리"):
            other = simulate(preset=preset, t_end=20, dt=0.5)
            a, b = rest.amounts.loc[8], other.amounts.loc[8]
            x, y = rest.extents.loc[5:8].sum(), other.extents.loc[5:8].sum()
            checks |= {
                f"{preset}: NADH 축적": b.nadh_m > 2 * a.nadh_m,
                f"{preset}: 바탕질 NAD+ 부족": b.nad_m < 0.5 * a.nad_m,
                f"{preset}: 피루브산의 산화와 TCA 회로 억제":
                    y.pyruvate_oxidation < 0.5 * x.pyruvate_oxidation and y.tca < 0.5 * x.tca,
                f"{preset}: 젖산 발효 증가": b.lactate > a.lactate + 2,
                f"{preset}: 포도당 소비 증가": b.glucose < a.glucose - 1,
            }
        run = simulate(preset="격렬한 운동", t_end=20, dt=0.5).amounts
        checks["격렬한 운동: 젖산 증가"] = run.lactate.loc[5] > rest.amounts.lactate.loc[5] + 1
        low = simulate(preset="포도당 부족", t_end=20, dt=0.5).amounts
        checks["포도당 부족: ATP 감소"] = low.atp.iloc[-1] < 0.5 * rest.amounts.atp.iloc[-1]
    else:
        dark = simulate(t_end=15, dt=0.5, events=[{"time": 5, "light": 0},
                                                  {"time": 10, "light": 1000}]).amounts
        no_co2 = simulate(t_end=15, dt=0.5, events=[{"time": 5, "co2": 0}]).amounts
        sunny = simulate(preset="맑은 낮", t_end=20, dt=0.5).amounts
        cloudy = simulate(preset="흐린 날", t_end=20, dt=0.5).amounts
        checks = {
            "빛 차단: 3-PG 증가": dark.pga.loc[6] > dark.pga.loc[5] + 0.5,
            "빛 차단: RuBP 감소": dark.rubp.loc[6] < dark.rubp.loc[5] - 0.5,
            "빛 차단: O2 발생 멈춤": abs(dark.o2.loc[10] - dark.o2.loc[5]) < 0.5,
            "빛을 다시 켬: 3-PG 감소": dark.pga.loc[15] < dark.pga.loc[10] - 0.5,
            "빛을 다시 켬: RuBP 증가": dark.rubp.loc[15] > dark.rubp.loc[10] + 0.5,
            "CO2 차단: RuBP 증가": no_co2.rubp.loc[6] > no_co2.rubp.loc[5] + 0.5,
            "CO2 차단: 3-PG 감소": no_co2.pga.loc[6] < no_co2.pga.loc[5] - 0.5,
            "흐린 날: 맑은 낮보다 포도당 적음":
                cloudy.glucose.iloc[-1] < 0.8 * sunny.glucose.iloc[-1],
        }
    return {name: bool(ok) for name, ok in checks.items()}


@torch.no_grad()
def evaluate(predictor: Predictor, data: SimulationData, part: str = "test") -> dict:
    """시험 데이터에서 한 단계 예측과 처음부터 끝까지 이어서 예측한 결과를 평가한다."""
    subset = data.subset(part)
    t = Tensors.of(subset, torch.device("cpu"))
    model = predictor.model
    one, one_extents = model(t.current, t.env)
    one = torch.where(t.is_set, t.following, one)
    path, _ = model.rollout(t.current[:, 0], t.env, t.following, t.is_set)

    # 비교 대상: "변화가 없다"고 예측하는 단순 모델(사용자가 바꾼 값은 똑같이 적용)
    still_one = torch.where(t.is_set, t.following, t.current)
    still_path = [t.current[:, 0]]
    for k in range(t.current.shape[1]):
        still_path.append(torch.where(t.is_set[:, k], t.following[:, k], still_path[-1]))
    still_path = torch.stack(still_path[1:], dim=1)

    truth, std = t.following.numpy(), model.amount_std.numpy()

    def table(predicted: torch.Tensor, still: torch.Tensor) -> tuple[dict, dict]:
        mae, r2 = _scores(predicted.numpy(), truth)
        base_mae, base_r2 = _scores(still.numpy(), truth)
        rows = {s: {"mae": float(mae[i]), "r2": float(r2[i]),
                    "baseline_mae": float(base_mae[i]), "baseline_r2": float(base_r2[i])}
                for i, s in enumerate(subset.species)}
        # 전체 오차: 물질마다 표준편차로 나누어 평균한 값
        return rows, {"model": float((mae / std).mean()),
                      "baseline": float((base_mae / std).mean())}

    one_rows, one_all = table(one, still_one)
    path_rows, path_all = table(path, still_path)
    mae, r2 = _scores(one_extents.numpy(), t.extents.numpy())
    per_simulation = ((path - t.following).abs().numpy() / std).mean(axis=(1, 2))
    return {
        "mode": data.mode, "part": part, "simulations": len(subset),
        "one_step": one_rows, "one_step_error": one_all,
        "rollout": path_rows, "rollout_error": path_all,
        "extents": {r: {"mae": float(mae[i]), "r2": float(r2[i])}
                    for i, r in enumerate(subset.reactions)},
        "rollout_error_by_scenario": {
            str(s): float(per_simulation[subset.scenario == s].mean())
            for s in np.unique(subset.scenario)},
        "rollout_error_worst": float(per_simulation.max()),
        "minimum_amount": float(path.min()),
        "directions": direction_checks(data.mode, predictor.simulate),
    }


def report(metrics: dict) -> str:
    """평가 결과를 글로 정리한다."""
    info = MODULES[metrics["mode"]].NETWORK.info
    one, path = metrics["one_step_error"], metrics["rollout_error"]
    lines = [
        f"[{LABELS[metrics['mode']]} 평가] 시험 시뮬레이션 {metrics['simulations']}개",
        "  전체 오차(물질마다 표준편차로 나눈 평균 절대 오차, 작을수록 좋음)",
        f"    한 단계 예측: AI {one['model']:.4f} / 변화 없음 모델 {one['baseline']:.4f}",
        f"    끝까지 이어서 예측: AI {path['model']:.4f} / 변화 없음 모델 {path['baseline']:.4f}",
        "  물질별 결과(끝까지 이어서 예측): MAE(mmol), R², [변화 없음 모델의 MAE]"]
    lines += [f"    {info[s].label}: {r['mae']:.3f}, {r['r2']:.3f}, [{r['baseline_mae']:.3f}]"
              for s, r in metrics["rollout"].items()]
    lines.append("  상황별 오차(끝까지 이어서 예측)")
    lines += [f"    {s}: {e:.4f}" for s, e in metrics["rollout_error_by_scenario"].items()]
    lines.append(f"    가장 크게 틀린 시뮬레이션 1개: {metrics['rollout_error_worst']:.4f}")
    lines.append(f"  예측한 물질량의 최솟값: {metrics['minimum_amount']:g} mmol")
    lines.append("  교과 내용과 변화 방향 비교")
    lines += [f"    {'맞음' if ok else '틀림'} - {name}"
              for name, ok in metrics["directions"].items()]
    return "\n".join(lines)


def main() -> None:
    from ml.generate_data import DATA_DIR
    for mode in MODULES:
        try:
            print(report(evaluate(load_predictor(mode),
                                  load_dataset(DATA_DIR / f"{mode}.npz"))), "\n")
        except (ModelError, FileNotFoundError, ValueError) as error:
            print(f"[{LABELS[mode]}] {error}\n")


if __name__ == "__main__":
    main()
