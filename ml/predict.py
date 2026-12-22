"""학습된 모델로 예측한다. 결과의 모양은 계산 엔진과 같다.

사용 예:
    from ml.predict import load_predictor
    ai = load_predictor("respiration")
    result = ai.simulate(preset="산소 부족", t_end=30, dt=0.5)
"""
from __future__ import annotations

from pathlib import Path
from typing import BinaryIO, Mapping, Sequence

import numpy as np
import pandas as pd
import torch

import parameters as P
from ml.model import ExtentNet, reaction_matrices
from ml.modes import INPUTS, MODULES, PRESETS, engine_signature
from ml.train import CHECKPOINT_VERSION, MODEL_DIR
from models.engine import (InputError, SimulationResult, make_times, prepare_events,
                           prepare_inputs)


class ModelError(RuntimeError):
    """모델 파일이 없거나 지금의 설정과 맞지 않을 때 쓰는 오류."""


class Predictor:
    """저장된 모델 정보(checkpoint)를 검사하고 예측에 쓴다."""

    def __init__(self, checkpoint: Mapping):
        try:
            self.mode = checkpoint["mode"]
            if checkpoint["version"] != CHECKPOINT_VERSION or self.mode not in MODULES:
                raise ModelError("이 프로그램에서 쓸 수 없는 모델 파일입니다.")
            self.module = MODULES[self.mode]
            self.network = self.module.NETWORK
            if (checkpoint["signature"] != engine_signature(self.mode)
                    or checkpoint["species"] != self.network.species
                    or checkpoint["reactions"] != self.network.reaction_ids
                    or checkpoint["env_names"] != list(self.module.ENV_KEYS)):
                raise ModelError("모델을 학습시킨 뒤에 계산 엔진의 설정이 바뀌었습니다. "
                                 "데이터를 다시 만들고 모델을 다시 학습시켜 주세요.")
            self.dt = float(checkpoint["dt"])
            self.t_end = float(checkpoint["t_end"])
            self.train_ranges = {k: tuple(v) for k, v in checkpoint["train_ranges"].items()}
            hidden = [int(size) for size in checkpoint["hidden"]]
            if (self.dt != P.ML_DT or not self.t_end > 0
                    or set(self.train_ranges) != set(INPUTS[self.mode])
                    or not 1 <= len(hidden) <= 3 or not all(1 <= h <= 1024 for h in hidden)):
                raise ModelError("모델 파일의 설정이 올바르지 않습니다.")
            self.info = {k: checkpoint[k] for k in
                         ("simulations", "config", "best_epoch", "stopped", "history",
                          "metrics")}
            self.model = ExtentNet(*reaction_matrices(self.network),
                                   env_size=len(self.module.ENV_KEYS),
                                   hidden=hidden)
            self.model.load_state_dict(checkpoint["state_dict"])
            if not all(torch.isfinite(v).all() for v in self.model.state_dict().values()):
                raise ModelError("모델 파일에 계산할 수 없는 값이 들어 있습니다.")
        except (KeyError, TypeError, AttributeError, ValueError) as error:
            raise ModelError("모델 파일의 내용이 올바르지 않습니다.") from error
        except RuntimeError as error:
            if isinstance(error, ModelError):
                raise
            raise ModelError("모델 파일의 신경망 구조가 맞지 않습니다.") from error
        self.model.eval()

    def simulate(self, inputs: Mapping[str, float] | None = None,
                 preset: str | None = None, t_end: float | None = None,
                 dt: float | None = None,
                 events: Sequence[Mapping[str, float]] = ()) -> SimulationResult:
        """계산 엔진의 simulate와 같은 방법으로 쓴다. dt는 모델 간격의 배수여야 한다."""
        times = make_times(self.t_end if t_end is None else t_end,
                           self.dt if dt is None else dt)
        shown = times[1] - times[0]
        inner = round(shown / self.dt)
        if inner < 1 or abs(shown / self.dt - inner) > 1e-6:
            raise InputError(f"AI 예측의 표시 간격은 {self.dt:g}분의 배수로 입력해 주세요. "
                             "더 촘촘히 보려면 계산 엔진을 선택해 주세요.")
        steps = (len(times) - 1) * inner
        species, env_names = self.network.species, list(self.module.ENV_KEYS)
        values = prepare_inputs(INPUTS[self.mode], PRESETS[self.mode], inputs, preset)
        initial = self.module.initial_amounts(values)
        now = np.array([initial[s] for s in species], np.float32)

        # 도중에 바뀌는 조건을 계산 엔진과 똑같이 가장 가까운 표시 시점에 맞춘다.
        env = np.tile(np.array([values[k] for k in env_names], np.float32), (steps + 1, 1))
        setpoint = np.zeros((steps + 1, len(species)), np.float32)
        is_set = np.zeros((steps + 1, len(species)), bool)
        changes = prepare_events(INPUTS[self.mode], events, env_names,
                                 self.module.EVENT_AMOUNTS)
        for event in sorted(changes, key=lambda e: e.time):
            if not 0 <= event.time <= times[-1]:
                raise InputError(f"조건을 바꿀 시각은 0분에서 {times[-1]:g}분 사이여야 합니다.")
            at = round(event.time / shown) * inner
            for key, value in event.env.items():
                env[at:, env_names.index(key)] = value
            for key, value in event.amounts.items():
                setpoint[at, species.index(key)] = value
                is_set[at, species.index(key)] = True

        external = np.zeros((steps + 1, len(species)))
        start = np.where(is_set[0], setpoint[0], now)
        external[0] = start - now
        with torch.no_grad():
            path, extents = self.model.rollout(
                torch.as_tensor(start)[None], torch.as_tensor(env[None, :-1]),
                torch.as_tensor(setpoint[None, 1:]), torch.as_tensor(is_set[None, 1:]))
        amounts = np.vstack([start, path[0].numpy()]).astype(float)
        extents = extents[0].numpy().astype(float)
        before = amounts[:-1] + extents @ self.network.stoich.T
        external[1:] = np.where(is_set[1:], amounts[1:] - before, 0.0)

        index = pd.Index(times, name="시간(분)")
        return SimulationResult(
            network=self.network, times=times,
            amounts=pd.DataFrame(amounts[::inner], index=index, columns=species),
            extents=pd.DataFrame(extents.reshape(-1, inner, extents.shape[1]).sum(axis=1),
                                 index=index[:-1], columns=self.network.reaction_ids),
            env=pd.DataFrame(env[::inner].astype(float), index=index, columns=env_names),
            external=pd.DataFrame(external[::inner], index=index, columns=species))

    def range_warnings(self, inputs: Mapping[str, float] | None = None,
                       preset: str | None = None, t_end: float | None = None,
                       events: Sequence[Mapping[str, float]] = ()) -> list[str]:
        """학습 범위를 벗어난 입력을 한국어 문장으로 알려 준다."""
        specs = INPUTS[self.mode]
        messages = []

        def check(key: str, value: float, when: str = "") -> None:
            low, high = self.train_ranges[key]
            if not low <= value <= high:
                spec = specs[key]
                messages.append(f"{when}'{spec.label}' 값 {value:g}은(는) 학습 범위"
                                f"({low:g}~{high:g} {spec.unit})를 벗어나 "
                                "AI 예측이 부정확할 수 있습니다.")

        for key, value in prepare_inputs(specs, PRESETS[self.mode], inputs, preset).items():
            check(key, value)
        for event in prepare_events(specs, events, self.module.ENV_KEYS,
                                    self.module.EVENT_AMOUNTS):
            for key, value in {**event.env, **event.amounts}.items():
                check(key, value, f"{event.time:g}분에 바꾼 ")
        if t_end is not None and t_end > self.t_end:
            messages.append(f"총 시간 {t_end:g}분이 학습한 길이({self.t_end:g}분)보다 길어 "
                            "뒤로 갈수록 AI 예측이 부정확할 수 있습니다.")
        return messages


def load_predictor(mode: str, path: str | Path | None = None) -> Predictor:
    """저장된 모델을 불러온다. 쓸 수 없으면 ModelError를 낸다."""
    path = Path(path) if path else MODEL_DIR / f"{mode}.pt"
    if not path.exists():
        raise ModelError(f"학습된 모델이 없습니다: {path.name}")
    return read_predictor(mode, path)


def read_predictor(mode: str, source: str | Path | BinaryIO) -> Predictor:
    """파일 경로나 업로드한 파일에서 모델을 읽는다."""
    try:
        # weights_only=True: 파일에 숨은 코드가 실행되지 않도록 값만 읽는다.
        checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    except Exception as error:
        raise ModelError("모델 파일을 읽을 수 없습니다.") from error
    if not isinstance(checkpoint, dict):
        raise ModelError("모델 파일의 내용이 올바르지 않습니다.")
    predictor = Predictor(checkpoint)
    if predictor.mode != mode:
        raise ModelError("다른 모드의 모델 파일입니다.")
    return predictor
