"""학습 데이터의 저장, 불러오기, 분할, 정규화.

저장된 데이터 확인:
    python -m ml.dataset
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

import parameters as P
from ml.modes import LABELS, MODULES, engine_signature

SPLIT_NAMES = {"train": "학습", "validation": "검증", "test": "시험"}
_ARRAYS = ("amounts", "extents", "env", "external", "scenario", "split")
_LISTS = ("species", "reactions", "env_names")


@dataclass
class SimulationData:
    """시뮬레이션 N개를 모은 데이터. T는 시간 간격의 수이다.

    amounts : [N, T+1, 물질]  각 시각의 물질량(mmol)
    extents : [N, T, 반응]    각 간격의 반응별 진행량(mmol). AI가 맞혀야 할 정답
    env     : [N, T+1, 조건]  각 시각부터 적용되는 환경 조건
    external: [N, T+1, 물질]  실행 도중 바깥에서 더하거나 뺀 양(mmol)

    amounts[t+1] = amounts[t] + 반응 계수 행렬 × extents[t] + external[t+1]
    """
    mode: str
    amounts: np.ndarray
    extents: np.ndarray
    env: np.ndarray
    external: np.ndarray
    scenario: np.ndarray
    split: np.ndarray
    species: list[str]
    reactions: list[str]
    env_names: list[str]
    dt: float
    seed: int
    signature: str

    def __len__(self) -> int:
        return len(self.amounts)

    def subset(self, name: str) -> SimulationData:
        """'train', 'validation', 'test' 중 한 묶음만 고른다."""
        if name not in SPLIT_NAMES:
            raise ValueError(f"묶음 이름은 {', '.join(SPLIT_NAMES)} 중 하나여야 합니다: {name}")
        chosen = self.split == name
        parts = {key: getattr(self, key)[chosen] for key in _ARRAYS}
        return SimulationData(**{**self.__dict__, **parts})

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **{key: np.asarray(value)
                                     for key, value in self.__dict__.items()})
        return path


def load_dataset(path: str | Path) -> SimulationData:
    """저장된 데이터를 불러온다. 계산 엔진의 설정이 달라졌으면 알려 준다."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"데이터 파일이 없습니다: {path}\n"
            "먼저 'python -m ml.generate_data'를 실행해 주세요.")
    with np.load(path, allow_pickle=False) as file:
        content = {key: file[key] for key in file.files}
    for key in _LISTS:
        content[key] = content[key].tolist()
    for key in ("mode", "dt", "seed", "signature"):
        content[key] = content[key].item()
    data = SimulationData(**content)
    if data.signature != engine_signature(data.mode):
        raise ValueError(
            "데이터를 만든 뒤에 계산 엔진의 설정(parameters.py 등)이 바뀌었습니다.\n"
            "'python -m ml.generate_data'로 데이터를 다시 만들어 주세요.")
    return data


def split_by_scenario(scenarios: Sequence[str], rng: np.random.Generator) -> np.ndarray:
    """시뮬레이션 단위로 학습·검증·시험을 나눈다.

    한 시뮬레이션의 시점들이 여러 묶음에 섞이면 시험 문제를 미리 본 것과 같아진다.
    상황마다 따로 섞어 나누므로 세 묶음의 상황별 비율도 비슷하다.
    """
    scenarios = np.asarray(scenarios)
    names = list(P.ML_SPLIT)
    order = np.concatenate([rng.permutation(np.flatnonzero(scenarios == s))
                            for s in np.unique(scenarios)])
    # 상황 순서로 늘어놓고 일정한 간격으로 나누면 전체 비율과 상황별 비율이 함께 맞는다.
    borders = np.cumsum(list(P.ML_SPLIT.values()))
    position = ((np.arange(len(order)) * 0.6180339887) % 1.0)
    rank = (np.argsort(np.argsort(position)) + 0.5) / len(order)
    split = np.empty(len(order), dtype=f"<U{max(map(len, names))}")
    split[order] = np.array(names)[np.searchsorted(borders[:-1], rank, side="right")]
    return split


@dataclass(frozen=True)
class Normalizer:
    """값의 크기를 비슷하게 맞춘다: (값 - 평균) ÷ 표준편차."""
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, values: np.ndarray) -> Normalizer:
        """마지막 축(물질, 조건)마다 평균과 표준편차를 구한다."""
        flat = values.reshape(-1, values.shape[-1]).astype(np.float64)
        std = flat.std(axis=0)
        # 값이 전혀 변하지 않는 항목은 0으로 나누지 않도록 1을 쓴다.
        return cls(flat.mean(axis=0), np.where(std < 1e-8, 1.0, std))

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (values - self.mean) / self.std


@dataclass(frozen=True)
class Normalization:
    """AI가 쓰는 정규화 기준. 반드시 학습 데이터로만 계산한다."""
    amounts: Normalizer
    env: Normalizer
    extent_scale: np.ndarray  # 반응별 진행량의 대표 크기(제곱평균의 제곱근)

    @classmethod
    def fit(cls, data: SimulationData) -> Normalization:
        train = data.subset("train")
        extents = train.extents.reshape(-1, train.extents.shape[-1]).astype(np.float64)
        scale = np.sqrt((extents ** 2).mean(axis=0))
        # 마지막 시각은 AI의 입력으로 쓰지 않으므로 뺀다.
        return cls(Normalizer.fit(train.amounts[:, :-1]), Normalizer.fit(train.env[:, :-1]),
                   np.where(scale < 1e-8, 1.0, scale))


def balance_error(data: SimulationData) -> float:
    """물질량 계산식이 맞는지 확인한다. 0에 가까워야 한다(mmol)."""
    stoich = MODULES[data.mode].NETWORK.stoich
    expected = data.amounts[:, :-1] + data.extents @ stoich.T + data.external[:, 1:]
    return float(np.abs(data.amounts[:, 1:] - expected).max())


def describe(data: SimulationData) -> str:
    """데이터의 개수, 상황별 분포, 점검 결과를 글로 정리한다."""
    steps = data.extents.shape[1]
    lines = [f"[{LABELS[data.mode]} 데이터] 시뮬레이션 {len(data)}개 × {steps}간격"
             f"(간격 {data.dt:g}분) = 학습 예제 {len(data) * steps:,}개",
             f"  물질 {len(data.species)}종, 반응 {len(data.reactions)}종, "
             f"환경 조건 {len(data.env_names)}종",
             "  상황별 개수(" + " / ".join(SPLIT_NAMES.values()) + ")"]
    counts = {s: [int(((data.scenario == s) & (data.split == n)).sum())
                  for n in SPLIT_NAMES] for s in dict.fromkeys(sorted(data.scenario))}
    counts["합계"] = [int((data.split == n).sum()) for n in SPLIT_NAMES]
    lines += [f"    {s}: {' / '.join(map(str, c))}" for s, c in counts.items()]
    lines += [f"  가장 작은 물질량: {data.amounts.min():g} mmol (0 이상이어야 함)",
              f"  물질량 계산식의 최대 오차: {balance_error(data):.1e} mmol"]
    return "\n".join(lines)


def main() -> None:
    from ml.generate_data import DATA_DIR
    for mode in MODULES:
        try:
            print(describe(load_dataset(DATA_DIR / f"{mode}.npz")), "\n")
        except (FileNotFoundError, ValueError) as error:
            print(f"[{LABELS[mode]}] {error}\n")


if __name__ == "__main__":
    main()
