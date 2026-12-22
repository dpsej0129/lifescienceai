"""신경망 학습.

터미널에서 실행(먼저 python -m ml.generate_data로 데이터를 만든다):
    python -m ml.train                                  # 두 모드 모두
    python -m ml.train --mode respiration --epochs 50
"""
from __future__ import annotations

import argparse
import copy
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch import Tensor, nn

import parameters as P
from ml.dataset import Normalization, Normalizer, SimulationData, load_dataset
from ml.model import SMALL_AMOUNT, ExtentNet, reaction_matrices
from ml.modes import LABELS, MODULES

MODEL_DIR = Path(__file__).resolve().parent.parent / "saved_models"
CHECKPOINT_VERSION = 1


@dataclass(frozen=True)
class TrainConfig:
    hidden: tuple[int, ...] = P.ML_HIDDEN
    epochs: int = P.ML_EPOCHS
    learning_rate: float = P.ML_LEARNING_RATE
    batch: int = P.ML_BATCH
    rollout: int = P.ML_ROLLOUT
    patience: int = P.ML_PATIENCE
    seed: int = P.ML_SEED

    def __post_init__(self) -> None:
        if not 1 <= len(self.hidden) <= 3:
            raise ValueError("은닉층은 1~3개로 정해 주세요.")
        if min(self.hidden) < 1:
            raise ValueError("은닉층의 크기는 1 이상이어야 합니다.")
        if min(self.epochs, self.batch, self.rollout, self.patience) < 1:
            raise ValueError("학습 횟수, 묶음 크기, 이어서 예측할 간격 수는 1 이상이어야 합니다.")
        if not 0 < self.learning_rate < 1:
            raise ValueError("학습률은 0보다 크고 1보다 작아야 합니다.")


@dataclass
class TrainResult:
    model: ExtentNet
    history: list[dict[str, float]]  # 학습 횟수별 손실
    best_epoch: int
    stopped: str                     # 학습이 끝난 이유
    config: TrainConfig


def choose_device() -> torch.device:
    """GPU가 있으면 GPU, 없으면 CPU를 쓴다."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def fix_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_model(data: SimulationData, hidden: tuple[int, ...]) -> ExtentNet:
    """신경망을 만들고 학습 데이터로 구한 정규화 기준을 넣는다."""
    model = ExtentNet(*reaction_matrices(MODULES[data.mode].NETWORK),
                      env_size=len(data.env_names), hidden=hidden)
    norm = Normalization.fit(data)
    train_part = data.subset("train")
    logs = Normalizer.fit(np.log(train_part.amounts[:, :-1] + SMALL_AMOUNT))
    env_logs = Normalizer.fit(np.log1p(train_part.env[:, :-1]))
    model.set_normalization(
        amount_mean=norm.amounts.mean, amount_std=norm.amounts.std,
        log_mean=logs.mean, log_std=logs.std,
        env_mean=norm.env.mean, env_std=norm.env.std,
        env_log_mean=env_logs.mean, env_log_std=env_logs.std, extent_scale=norm.extent_scale)
    return model


@dataclass
class Tensors:
    """한 묶음의 데이터를 신경망에 넣기 좋은 모양으로 바꾼 것. 모두 [N, T, ...]이다."""
    current: Tensor    # 간격이 시작할 때의 물질량
    following: Tensor  # 간격이 끝난 뒤의 물질량(사용자가 바꾼 값 적용)
    env: Tensor
    extents: Tensor
    is_set: Tensor     # 사용자가 물질량을 새로 정한 곳

    @classmethod
    def of(cls, data: SimulationData, device: torch.device) -> Tensors:
        def tensor(array: np.ndarray) -> Tensor:
            return torch.as_tensor(array, device=device)
        return cls(tensor(data.amounts[:, :-1]), tensor(data.amounts[:, 1:]),
                   tensor(data.env[:, :-1]), tensor(data.extents),
                   tensor(data.external[:, 1:] != 0))


def step_loss(model: ExtentNet, amounts: Tensor, extents: Tensor, true_amounts: Tensor,
              true_extents: Tensor, is_set: Tensor) -> Tensor:
    """진행량 오차와 물질량 오차의 합. 크기가 다른 항목을 비교할 수 있게 나누어 준다."""
    loss = nn.functional.smooth_l1_loss
    by_extent = loss(extents / model.extent_scale, true_extents / model.extent_scale,
                     beta=0.1)
    # 사용자가 새로 정한 값은 예측할 대상이 아니므로 뺀다.
    aim = torch.where(is_set, amounts, true_amounts)
    by_amount = loss(amounts / model.amount_std, aim / model.amount_std, beta=0.1)
    return by_extent + by_amount


@torch.no_grad()
def rollout_error(model: ExtentNet, t: Tensors) -> float:
    """처음부터 끝까지 이어서 예측한 물질량 오차(표준편차 기준 평균 절대 오차)."""
    model.eval()
    amounts, _ = model.rollout(t.current[:, 0], t.env, t.following, t.is_set)
    # 값이 거의 변하지 않는 항목의 영향이 커지지 않도록 물질마다 표준편차로 나눈다.
    return float(((amounts - t.following).abs() / model.amount_std).mean())


def train(data: SimulationData, config: TrainConfig = TrainConfig(),
          on_epoch: Callable[[dict[str, float]], bool | None] | None = None,
          device: torch.device | None = None) -> TrainResult:
    """신경망을 학습시키고 검증 성능이 가장 좋았던 모델을 돌려준다.

    on_epoch(기록)은 학습 1회가 끝날 때마다 불린다. False를 돌려주면 학습을 멈춘다.
    """
    fix_seed(config.seed)
    device = device or choose_device()
    model = build_model(data, config.hidden).to(device)
    train_set = Tensors.of(data.subset("train"), device)
    valid_set = Tensors.of(data.subset("validation"), device)

    count, steps = train_set.current.shape[:2]
    window = min(config.rollout, steps)
    batches = max(1, round(count * steps / (config.batch * window)))
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    # 검증 성능이 제자리이면 학습률을 절반으로 줄여 더 세밀하게 맞춘다.
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.5, patience=max(1, config.patience // 4), min_lr=1e-5)
    generator = torch.Generator().manual_seed(config.seed)
    offsets = torch.arange(window)

    history: list[dict[str, float]] = []
    best_error, best_epoch, best_state = float("inf"), 0, None
    stopped = "정해진 학습 횟수를 모두 마침"
    for epoch in range(1, config.epochs + 1):
        model.train()
        started, totals = time.perf_counter(), torch.zeros(2)
        for _ in range(batches):
            # 시뮬레이션과 시작 시각을 무작위로 골라 연속된 구간을 잘라 낸다.
            who = torch.randint(count, (config.batch, 1), generator=generator)
            when = (torch.randint(steps - window + 1, (config.batch, 1),
                                  generator=generator) + offsets)
            who, when = who.to(device), when.to(device)
            current, following, env, extents, is_set = (
                part[who, when] for part in (train_set.current, train_set.following,
                                             train_set.env, train_set.extents,
                                             train_set.is_set))
            # 한 단계 예측: 매번 정답 상태에서 출발한다.
            next_amounts, next_extents = model(current, env)
            one = step_loss(model, next_amounts, next_extents, following, extents, is_set)
            # 여러 단계 예측: 자신의 예측에서 다시 출발한다.
            path, path_extents = model.rollout(current[:, 0], env, following, is_set)
            many = step_loss(model, path, path_extents, following, extents, is_set)

            optimizer.zero_grad()
            (one + many).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            totals += torch.stack([one, many]).detach().cpu()

        error = rollout_error(model, valid_set)
        with torch.no_grad():
            valid_next, valid_extents = model(valid_set.current, valid_set.env)
            valid_one = step_loss(model, valid_next, valid_extents, valid_set.following,
                                  valid_set.extents, valid_set.is_set)
        record = {"epoch": epoch,
                  "train_one_step": float(totals[0]) / batches,
                  "train_multi_step": float(totals[1]) / batches,
                  "validation_one_step": float(valid_one),
                  "validation_rollout_error": error,
                  "learning_rate": optimizer.param_groups[0]["lr"],
                  "seconds": time.perf_counter() - started}
        history.append(record)
        scheduler.step(error)
        if error < best_error:
            best_error, best_epoch = error, epoch
            best_state = copy.deepcopy(model.state_dict())
        if on_epoch and on_epoch(record) is False:
            stopped = "사용자가 중지함"
            break
        if not np.isfinite(error):
            stopped = "손실이 계산할 수 없는 값이 됨(학습률을 낮춰 보세요)"
            break
        if epoch - best_epoch >= config.patience:
            stopped = f"검증 성능이 {config.patience}회 동안 나아지지 않아 조기 종료함"
            break

    if best_state is None:
        raise RuntimeError("학습에 실패했습니다. 학습률을 낮추어 다시 시도해 주세요.")
    model.load_state_dict(best_state)
    model.eval()
    return TrainResult(model.cpu(), history, best_epoch, stopped, config)


def make_checkpoint(result: TrainResult, data: SimulationData,
                    metrics: dict | None = None) -> dict:
    """모델과 함께 예측에 필요한 정보를 모은다. 정규화 값은 state_dict 안에 있다."""
    return {
        "version": CHECKPOINT_VERSION,
        "mode": data.mode,
        "state_dict": result.model.state_dict(),
        "hidden": list(result.model.hidden),
        "species": list(data.species),
        "reactions": list(data.reactions),
        "env_names": list(data.env_names),
        "dt": float(data.dt),
        "t_end": float(data.dt * data.extents.shape[1]),
        "train_ranges": {k: list(v) for k, v in P.TRAIN_RANGES[data.mode].items()},
        "signature": data.signature,
        "simulations": len(data),
        "config": {**asdict(result.config), "hidden": list(result.config.hidden)},
        "best_epoch": result.best_epoch,
        "stopped": result.stopped,
        "history": result.history,
        "metrics": metrics or {},
    }


def save_checkpoint(checkpoint: dict, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, path)
    return path


def main() -> None:
    from ml.evaluate import evaluate, report
    from ml.generate_data import DATA_DIR
    from ml.predict import Predictor

    parser = argparse.ArgumentParser(description="신경망을 학습시킵니다.")
    parser.add_argument("--mode", choices=[*MODULES, "all"], default="all")
    parser.add_argument("--epochs", type=int, default=P.ML_EPOCHS, help="최대 학습 횟수")
    parser.add_argument("--lr", type=float, default=P.ML_LEARNING_RATE, help="학습률")
    parser.add_argument("--hidden", type=int, nargs="+", default=list(P.ML_HIDDEN),
                        help="은닉층의 크기. 예: --hidden 128 128")
    parser.add_argument("--rollout", type=int, default=P.ML_ROLLOUT,
                        help="이어서 예측하며 학습할 간격의 수")
    parser.add_argument("--patience", type=int, default=P.ML_PATIENCE,
                        help="조기 종료까지 기다릴 횟수")
    parser.add_argument("--seed", type=int, default=P.ML_SEED)
    parser.add_argument("--data", type=Path, default=DATA_DIR, help="데이터 폴더")
    parser.add_argument("--output", type=Path, default=MODEL_DIR, help="모델 저장 폴더")
    args = parser.parse_args()
    try:
        config = TrainConfig(hidden=tuple(args.hidden), epochs=args.epochs,
                             learning_rate=args.lr, rollout=args.rollout,
                             patience=args.patience, seed=args.seed)
        datasets = [load_dataset(args.data / f"{mode}.npz")
                    for mode in (MODULES if args.mode == "all" else [args.mode])]
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))

    for data in datasets:
        print(f"[{LABELS[data.mode]}] 학습을 시작합니다. 장치: {choose_device()}", flush=True)

        def show(r: dict[str, float]) -> None:
            if r["epoch"] == 1 or r["epoch"] % 10 == 0:
                print(f"  {r['epoch']:4d}회 | 학습 손실 {r['train_one_step']:.4f}"
                      f"(이어서 {r['train_multi_step']:.4f}) | 검증 손실 "
                      f"{r['validation_one_step']:.4f} | 검증 이어서 예측 오차 "
                      f"{r['validation_rollout_error']:.4f} | {r['seconds']:.1f}초", flush=True)

        result = train(data, config, show)
        print(f"  끝: {result.stopped}. 가장 좋은 모델은 {result.best_epoch}회째")
        metrics = evaluate(Predictor(make_checkpoint(result, data)), data)
        path = save_checkpoint(make_checkpoint(result, data, metrics),
                               args.output / f"{data.mode}.pt")
        print(f"  저장: {path}\n\n{report(metrics)}\n", flush=True)


if __name__ == "__main__":
    main()
