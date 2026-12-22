"""세포호흡과 광합성이 함께 쓰는 계산 틀.

핵심 식:  물질량 = 처음 물질량 + 반응 계수 행렬 × 반응별 진행량

각 반응이 진행된 양(진행량)을 미분방정식으로 풀고, 물질량은 위 식으로 구한다.
따라서 반응식의 계수만 맞으면 탄소와 조효소의 총량이 저절로 보존된다.
PyTorch AI도 같은 식을 쓰므로 여기서 나온 진행량이 그대로 학습 정답이 된다.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

from parameters import InputSpec

MAX_STEPS = 5000          # 표시 간격의 최대 개수
NEGATIVE_TOLERANCE = 1e-5  # 결과에서 수치 오차로 허용하는 음수의 크기(mmol)
SOLVER_FLOOR = -1e-3       # 계산 도중 속도식에 넘기는 물질량의 최솟값(mmol)


class InputError(ValueError):
    """사용자 입력이 잘못되었을 때 쓰는 오류. 메시지를 그대로 화면에 보여 준다."""


@dataclass(frozen=True)
class Species:
    id: str
    label: str
    place: str
    carbon: int = 0       # 분자 1개에서 추적하는 탄소 수
    tracked: bool = True  # False: 양이 매우 많아 변화를 계산하지 않고 표에만 표시


@dataclass(frozen=True)
class Reaction:
    id: str
    name: str
    place: str
    consumed: Mapping[str, float]
    produced: Mapping[str, float]
    note: str = ""
    advanced: bool = False  # True: 화면에서 "심화"로 표시하고 접어 둔다


class Network:
    """물질 목록, 반응 목록, 반응 계수 행렬."""

    def __init__(self, species: Sequence[Species], reactions: Sequence[Reaction]):
        self.info = {s.id: s for s in species}
        self.species = [s.id for s in species if s.tracked]
        self.reactions = list(reactions)
        self.reaction_ids = [r.id for r in reactions]
        self.stoich = np.zeros((len(self.species), len(self.reactions)))
        row = {s: i for i, s in enumerate(self.species)}
        for j, r in enumerate(self.reactions):
            for sign, side in ((-1, r.consumed), (1, r.produced)):
                for sid, count in side.items():
                    if self.info[sid].tracked:
                        self.stoich[row[sid], j] += sign * count
        self.carbon = np.array([self.info[s].carbon for s in self.species], float)


@dataclass(frozen=True)
class Event:
    """실행 도중의 변화. env는 환경 조건, amounts는 물질량을 새 값으로 바꾼다."""
    time: float
    env: Mapping[str, float]
    amounts: Mapping[str, float]


@dataclass
class SimulationResult:
    """시뮬레이션 결과.

    times   : 시각(분), 길이 T+1
    amounts : 각 시각의 물질량(mmol), T+1행
    extents : 각 시간 간격의 반응별 진행량(mmol), T행
    env     : 각 시각부터 적용되는 환경 조건, T+1행
    external: 각 시각에 사용자가 바깥에서 더하거나(+) 뺀(-) 양(mmol), T+1행
    """
    network: Network
    times: np.ndarray
    amounts: pd.DataFrame
    extents: pd.DataFrame
    env: pd.DataFrame
    external: pd.DataFrame

    @property
    def dt(self) -> float:
        return float(self.times[1] - self.times[0])

    def total_extents(self) -> pd.Series:
        return self.extents.sum()

    def carbon_total(self) -> np.ndarray:
        """각 시각의 탄소 총량(mmol C)."""
        return self.amounts.to_numpy() @ self.network.carbon

    def reaction_table(self, minimum: float = 1e-4) -> pd.DataFrame:
        """시점별 표. 진행량이 minimum(mmol)보다 작은 반응은 뺀다."""
        info = self.network.info

        def describe(side: Mapping[str, float], extent: float) -> str:
            return ", ".join(f"{info[s].label} {c * extent:.3g}" for s, c in side.items())

        rows = []
        for k, values in enumerate(self.extents.to_numpy()):
            for r, extent in zip(self.network.reactions, values):
                if extent < minimum:
                    continue
                rows.append({
                    "시간(분)": f"{self.times[k]:g}~{self.times[k + 1]:g}",
                    "장소": r.place,
                    "반응": r.name + (" (심화)" if r.advanced else ""),
                    "소비된 물질과 양(mmol)": describe(r.consumed, extent),
                    "생성된 물질과 양(mmol)": describe(r.produced, extent),
                    "반응 속도(mmol/min)": extent / self.dt,
                })
        return pd.DataFrame(rows, columns=[
            "시간(분)", "장소", "반응", "소비된 물질과 양(mmol)",
            "생성된 물질과 양(mmol)", "반응 속도(mmol/min)"])


def check_number(label: str, value: object) -> float:
    """숫자인지 확인한다. 아니면 한국어로 안내한다."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise InputError(f"'{label}'에는 숫자를 입력해 주세요. (입력값: {value})") from None
    if not math.isfinite(number):
        raise InputError(f"'{label}'에는 유한한 숫자를 입력해 주세요.")
    return number


def check_input(specs: Mapping[str, InputSpec], key: object, value: object) -> float:
    """입력 항목의 이름과 범위를 확인한다."""
    if key not in specs:
        raise InputError(f"알 수 없는 입력 항목입니다: {key}")
    spec = specs[key]
    number = check_number(spec.label, value)
    if not spec.low <= number <= spec.high:
        raise InputError(f"'{spec.label}'은(는) {spec.low:g}~{spec.high:g} 사이로 "
                         f"입력해 주세요. (입력값: {number:g}, 단위: {spec.unit})")
    if spec.choices and number not in spec.choices:
        allowed = ", ".join(f"{c:g}" for c in spec.choices)
        raise InputError(f"'{spec.label}'은(는) 다음 중 하나로 입력해 주세요: {allowed}")
    return number


def prepare_inputs(specs: Mapping[str, InputSpec],
                   presets: Mapping[str, Mapping[str, float]],
                   inputs: Mapping[str, float] | None,
                   preset: str | None) -> dict[str, float]:
    """기본값 → 프리셋 → 사용자 입력 순서로 덮어쓰고 검사한다."""
    if preset is not None and preset not in presets:
        raise InputError(f"없는 프리셋입니다: {preset} (가능: {', '.join(presets)})")
    values = {key: spec.default for key, spec in specs.items()}
    values.update(presets[preset] if preset else {})
    values.update(inputs or {})
    return {key: check_input(specs, key, value) for key, value in values.items()}


def prepare_kinetics(defaults: Mapping[str, float],
                     changes: Mapping[str, float] | None) -> dict[str, float]:
    """기본 속도 상수에서 일부만 바꾼다."""
    unknown = set(changes or {}) - set(defaults)
    if unknown:
        raise InputError(f"알 수 없는 속도 상수입니다: {', '.join(sorted(unknown))}")
    return {**defaults, **(changes or {})}


def prepare_events(specs: Mapping[str, InputSpec],
                   events: Sequence[Mapping[str, float]],
                   env_keys: Sequence[str],
                   amount_keys: Sequence[str]) -> list[Event]:
    """{"time": 10, "o2": 0} 꼴의 입력을 Event로 바꾼다."""
    converted = []
    for event in events:
        change = dict(event)
        if "time" not in change:
            raise InputError("조건을 바꿀 시각(time)을 입력해 주세요.")
        time = change.pop("time")
        allowed = (*amount_keys, *env_keys)
        for key in change:
            if key not in allowed:
                raise InputError(f"실행 도중에 바꿀 수 없는 항목입니다: {key} "
                                 f"(가능: {', '.join(allowed)})")
        checked = {key: check_input(specs, key, value) for key, value in change.items()}
        converted.append(Event(
            check_number("조건을 바꿀 시각", time),
            env={key: v for key, v in checked.items() if key in env_keys},
            amounts={key: v for key, v in checked.items() if key in amount_keys}))
    return converted


def make_times(t_end: object, dt: object) -> np.ndarray:
    t_end, dt = check_number("총 시간", t_end), check_number("표시 간격", dt)
    if t_end <= 0 or dt <= 0:
        raise InputError("총 시간과 표시 간격은 0보다 커야 합니다.")
    if dt > t_end:
        raise InputError("표시 간격은 총 시간보다 길 수 없습니다.")
    ratio = t_end / dt
    if ratio > MAX_STEPS:
        raise InputError(f"표시할 시점이 너무 많습니다. {MAX_STEPS}개 이하가 되도록 "
                         "표시 간격을 늘리거나 총 시간을 줄여 주세요.")
    steps = round(ratio)
    if abs(ratio - steps) > 1e-6:
        raise InputError("총 시간이 표시 간격으로 나누어떨어지도록 입력해 주세요. "
                         "(예: 총 시간 30분, 표시 간격 0.5분)")
    return np.linspace(0.0, t_end, steps + 1)


def saturation(concentration: float, half: float) -> float:
    """미카엘리스-멘텐 식의 포화 비율: 물질이 없으면 0, 충분하면 1에 가깝다."""
    return concentration / (half + concentration)


def run(network: Network,
        rates: Callable[[np.ndarray, Mapping[str, float]], np.ndarray],
        initial: Mapping[str, float],
        env: Mapping[str, float],
        t_end: float,
        dt: float,
        events: Sequence[Event] = ()) -> SimulationResult:
    """미분방정식을 풀어 물질량과 반응별 진행량을 구한다.

    rates(물질량, 환경 조건)은 반응별 속도(mmol/min)를 돌려주어야 한다.
    물질량이 0 이상이면 속도도 0 이상이다. 수치 오차로 반응물이 아주 작은 음수가 되면
    속도도 음수가 되어야 한다. 그래야 물질량이 스스로 0으로 되돌아온다.
    (음수를 곧바로 0으로 잘라 넘기면 오차가 되돌아오지 않고 쌓인다.)

    event 시각은 가장 가까운 표시 시점으로 맞춘다. 그래야 한 시간 간격 안에서는
    환경 조건이 일정하고, 같은 자료를 AI 학습에도 쓸 수 있다.
    """
    times = make_times(t_end, dt)
    steps = len(times) - 1
    stoich = network.stoich
    row = {s: i for i, s in enumerate(network.species)}

    changes: dict[int, list[Event]] = {}
    for event in sorted(events, key=lambda e: e.time):
        time = event.time
        if not 0 <= time <= times[-1]:
            raise InputError(f"조건을 바꿀 시각은 0분에서 {times[-1]:g}분 사이여야 합니다.")
        changes.setdefault(round(time / (times[1] - times[0])), []).append(event)

    amounts = np.zeros((steps + 1, len(row)))
    extents = np.zeros((steps, len(network.reactions)))
    external = np.zeros_like(amounts)
    env_rows: list[dict[str, float]] = []
    now = np.array([initial[s] for s in network.species], float)
    current = dict(env)

    borders = sorted({0, steps, *changes})
    for border_index, start in enumerate(borders):
        for event in changes.get(start, ()):
            current.update(event.env)
            for sid, value in event.amounts.items():
                external[start, row[sid]] += value - now[row[sid]]
                now[row[sid]] = value
        amounts[start] = now
        if start == steps:
            env_rows.append(dict(current))
            break

        stop = borders[border_index + 1]
        base, segment_env = now.copy(), dict(current)

        def slope(_t: float, progress: np.ndarray) -> np.ndarray:
            return rates(np.maximum(base + stoich @ progress, SOLVER_FLOOR), segment_env)

        solution = solve_ivp(slope, (times[start], times[stop]),
                             np.zeros(len(network.reactions)), method="LSODA",
                             t_eval=times[start:stop + 1], rtol=1e-9, atol=1e-9)
        if not solution.success:
            raise RuntimeError(f"미분방정식 계산에 실패했습니다: {solution.message}")

        # 반응은 한 방향으로만 진행하므로, 수치 오차로 생긴 미세한 감소를 없앤다.
        progress = np.maximum.accumulate(np.maximum(solution.y.T, 0.0), axis=0)
        values = base + progress @ stoich.T
        if values.min() < -NEGATIVE_TOLERANCE:
            raise RuntimeError("계산 중 물질량이 음수가 되었습니다. 속도 상수를 확인해 주세요.")
        amounts[start:stop + 1] = np.maximum(values, 0.0)
        extents[start:stop] = np.diff(progress, axis=0)
        env_rows.extend(dict(segment_env) for _ in range(start, stop))
        now = amounts[stop].copy()

    index = pd.Index(times, name="시간(분)")
    return SimulationResult(
        network=network,
        times=times,
        amounts=pd.DataFrame(amounts, index=index, columns=network.species),
        extents=pd.DataFrame(extents, index=index[:-1], columns=network.reaction_ids),
        env=pd.DataFrame(env_rows, index=index),
        external=pd.DataFrame(external, index=index, columns=network.species),
    )
