"""계산 엔진으로 AI 학습 데이터를 만든다.

터미널에서 실행:
    python -m ml.generate_data                          # 두 모드 모두 2,000개씩
    python -m ml.generate_data --mode respiration --count 200
"""
from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Callable

import numpy as np

import parameters as P
from ml.dataset import SimulationData, describe, split_by_scenario
from ml.modes import INPUTS, LABELS, MODULES, engine_signature

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# 상황별 비율. 산소 부족, 로테논, 빛 차단, CO2 차단, 실행 도중 변화를 충분히 넣는다.
SCENARIOS = {
    "respiration": {
        "일반": 0.25, "산소 부족": 0.13, "로테논 처리": 0.12, "포도당 부족": 0.08,
        "격렬한 운동": 0.10, "도중에 산소 차단": 0.12, "도중에 산소 차단 후 재공급": 0.08,
        "도중에 로테논 변화": 0.06, "도중에 ATP 소비 변화": 0.06,
    },
    "photosynthesis": {
        "일반": 0.25, "약한 빛": 0.12, "빛 차단": 0.08, "CO2 차단": 0.08,
        "도중에 빛 차단": 0.12, "도중에 빛 차단 후 재공급": 0.10,
        "도중에 CO2 차단": 0.10, "도중에 CO2 차단 후 재공급": 0.07,
        "도중에 온도 변화": 0.08,
    },
}


def sample_conditions(mode: str, scenario: str,
                      rng: np.random.Generator) -> tuple[dict, list[dict]]:
    """한 시뮬레이션의 입력값과 도중 변화를 무작위로 정한다."""
    ranges = P.TRAIN_RANGES[mode]

    def pick(key: str, low: float | None = None, high: float | None = None) -> float:
        a, b = ranges[key]
        return float(rng.uniform(a if low is None else low, b if high is None else high))

    specs = INPUTS[mode]
    # 사용자는 몇 항목만 바꾸는 일이 많으므로, 항목마다 30%는 기본값을 그대로 쓴다.
    values = {key: specs[key].default if rng.random() < 0.3 else pick(key)
              for key in ranges}

    # 변화 시각: 앞뒤에 관찰할 시간이 남도록 정하고 시간 간격에 맞춘다.
    def moment(start: float, stop: float) -> float:
        end = P.ML_T_END[mode]
        return float(rng.integers(round(start * end / P.ML_DT),
                                  round(stop * end / P.ML_DT) + 1) * P.ML_DT)

    events: list[dict] = []
    if mode == "respiration":
        values["rotenone"] = 0.0
        if scenario == "산소 부족":
            values["o2"] = 0.0 if rng.random() < 0.3 else pick("o2", 0, 4)
        elif scenario == "로테논 처리":
            values["rotenone"] = 1.0
        elif scenario == "포도당 부족":
            values["glucose"] = 0.0 if rng.random() < 0.2 else pick("glucose", 0, 1)
        elif scenario == "격렬한 운동":
            values["atp_demand"] = pick("atp_demand", 15)
        elif scenario.startswith("도중에 산소 차단"):
            events.append({"time": moment(0.1, 0.4), "o2": 0.0})
            if scenario.endswith("재공급"):
                events.append({"time": moment(0.5, 0.8), "o2": pick("o2", 10)})
        elif scenario == "도중에 로테논 변화":
            events.append({"time": moment(0.1, 0.4), "rotenone": 1.0})
            if rng.random() < 0.5:
                events.append({"time": moment(0.5, 0.8), "rotenone": 0.0})
        elif scenario == "도중에 ATP 소비 변화":
            events.append({"time": moment(0.1, 0.4), "atp_demand": pick("atp_demand")})
            events.append({"time": moment(0.5, 0.8), "atp_demand": pick("atp_demand")})
    else:
        if scenario == "약한 빛":
            values["light"] = pick("light", 10, 300)
        elif scenario == "빛 차단":
            values["light"] = 0.0
        elif scenario == "CO2 차단":
            values["co2"] = 0.0
        elif scenario.startswith("도중에 빛 차단"):
            events.append({"time": moment(0.1, 0.4), "light": 0.0})
            if scenario.endswith("재공급"):
                events.append({"time": moment(0.5, 0.8), "light": pick("light", 50)})
        elif scenario.startswith("도중에 CO2 차단"):
            events.append({"time": moment(0.1, 0.4), "co2": 0.0})
            if scenario.endswith("재공급"):
                events.append({"time": moment(0.5, 0.8), "co2": pick("co2", 10)})
        elif scenario == "도중에 온도 변화":
            events.append({"time": moment(0.1, 0.6), "temperature": pick("temperature")})
    return values, events


def _simulate_one(job: tuple[int, str], mode: str, seed: int) -> tuple[np.ndarray, ...]:
    """시뮬레이션 1개. 번호마다 고유한 시드를 써서 실행 순서와 상관없이 결과가 같다."""
    index, scenario = job
    rng = np.random.default_rng([seed, sorted(MODULES).index(mode), index])
    values, events = sample_conditions(mode, scenario, rng)
    result = MODULES[mode].simulate(values, t_end=P.ML_T_END[mode], dt=P.ML_DT,
                                    events=events)
    return tuple(frame.to_numpy(np.float32) for frame in
                 (result.amounts, result.extents, result.env, result.external))


def assign_scenarios(mode: str, count: int, rng: np.random.Generator) -> list[str]:
    """비율에 맞게 상황을 나누고 순서를 섞는다."""
    names = list(SCENARIOS[mode])
    borders = np.round(np.cumsum(list(SCENARIOS[mode].values())) * count).astype(int)
    numbers = np.diff(borders, prepend=0)
    return list(rng.permutation(np.repeat(names, numbers)))


def generate(mode: str, count: int = P.ML_SIMULATIONS, seed: int = P.ML_SEED,
             workers: int = 1,
             progress: Callable[[int, int], None] | None = None) -> SimulationData:
    """count개의 시뮬레이션을 만들고 학습·검증·시험으로 나눈다.

    progress(끝난 개수, 전체 개수)를 주면 진행 상황을 알려 준다.
    """
    if mode not in MODULES:
        raise ValueError(f"모드는 {', '.join(MODULES)} 중 하나여야 합니다: {mode}")
    if count < 20:
        raise ValueError("데이터를 세 묶음으로 나누려면 시뮬레이션이 20개 이상 필요합니다.")
    rng = np.random.default_rng([seed, sorted(MODULES).index(mode)])
    scenarios = assign_scenarios(mode, count, rng)
    split = split_by_scenario(scenarios, rng)

    work = partial(_simulate_one, mode=mode, seed=seed)
    jobs = list(enumerate(scenarios))
    rows: list[tuple[np.ndarray, ...]] = []

    def collect(results) -> None:
        for row in results:
            rows.append(row)
            if progress:
                progress(len(rows), count)

    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            collect(pool.map(work, jobs, chunksize=16))
    else:
        collect(map(work, jobs))

    amounts, extents, env, external = (np.stack(part) for part in zip(*rows))
    module = MODULES[mode]
    return SimulationData(
        mode=mode, amounts=amounts, extents=extents, env=env, external=external,
        scenario=np.array(scenarios), split=split,
        species=list(module.NETWORK.species), reactions=list(module.NETWORK.reaction_ids),
        env_names=list(module.ENV_KEYS), dt=P.ML_DT, seed=seed,
        signature=engine_signature(mode))


def _print_progress(done: int, total: int) -> None:
    if done % max(1, total // 10) == 0 or done == total:
        print(f"  {done}/{total}개 완료", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="AI 학습 데이터를 만듭니다.")
    parser.add_argument("--mode", choices=[*MODULES, "all"], default="all",
                        help="만들 모드(기본: 둘 다)")
    parser.add_argument("--count", type=int, default=P.ML_SIMULATIONS,
                        help="모드별 시뮬레이션 수")
    parser.add_argument("--seed", type=int, default=P.ML_SEED, help="난수 시드")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1,
                        help="동시에 쓸 CPU 수")
    args = parser.parse_args()
    if args.count < 20:
        parser.error("--count는 20 이상이어야 합니다.")

    for mode in (MODULES if args.mode == "all" else [args.mode]):
        print(f"[{LABELS[mode]}] 시뮬레이션 {args.count}개를 만듭니다.")
        start = time.perf_counter()
        data = generate(mode, args.count, args.seed, args.workers, _print_progress)
        path = data.save(DATA_DIR / f"{mode}.npz")
        print(f"  저장: {path} ({path.stat().st_size / 1e6:.1f} MB, "
              f"{time.perf_counter() - start:.0f}초)\n")
        print(describe(data), "\n")


if __name__ == "__main__":
    main()
