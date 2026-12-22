"""GitHub Pages용 사이트(docs/)가 쓰는 자료를 만든다.

반응식, 속도 상수, 용어, 퀴즈, 학습된 신경망을 파이썬 코드에서 그대로 내보낸다.
parameters.py나 모델을 바꾼 뒤에는 다시 실행한다:
    python -m tools.export_web
"""
from __future__ import annotations

import base64
import json
from dataclasses import asdict
from pathlib import Path

import parameters as P
import visualization as V
from ml.model import SMALL_AMOUNT, TOLERANCE
from ml.modes import INPUTS, LABELS, MODULES, PRESETS
from ml.predict import ModelError, Predictor, load_predictor
from models import engine
from models.photosynthesis import LIMIT_LABELS
from models.respiration import _OBSERVED
from quiz_data import QUESTIONS

OUTPUT = Path(__file__).resolve().parent.parent / "docs" / "data.js"


def network(mode: str) -> dict:
    module = MODULES[mode]
    net = module.NETWORK
    observed = (_OBSERVED if mode == "respiration" else
                {s: (s,) for s in net.species if s not in module.HIDDEN})
    kinetics = P.RESP_KINETICS if mode == "respiration" else P.PHOTO_KINETICS
    return {
        "label": LABELS[mode], "species": net.species,
        "speciesLabel": {s: i.label for s, i in net.info.items()},
        "volumes": module._VOLUMES.tolist(), "stoich": net.stoich.tolist(),
        "reactions": [{"id": r.id, "name": r.name, "place": r.place,
                       "consumed": dict(r.consumed), "produced": dict(r.produced),
                       "advanced": r.advanced} for r in net.reactions],
        "kinetics": module.DEFAULT_KINETICS,
        "kineticsTable": [[p.meaning, p.value, p.unit] for p in kinetics.values()],
        "inputs": {k: {"label": s.label, "unit": s.unit, "default": s.default, "low": s.low,
                       "high": s.high, "choices": list(s.choices or ())}
                   for k, s in INPUTS[mode].items()},
        "presets": PRESETS[mode], "envKeys": list(module.ENV_KEYS),
        "eventAmounts": list(module.EVENT_AMOUNTS), "observed": observed,
        "trainRanges": P.TRAIN_RANGES[mode], "tEnd": P.ML_T_END[mode],
        "groups": V.GROUPS[mode], "shown": V.DEFAULT_SHOWN[mode],
        "names": {k: V.label(mode, k) for k in observed},
    }


def model_data(predictor: Predictor) -> dict:
    """신경망의 값. 숫자는 32비트 소수를 base64로 줄여 담는다."""
    def pack(tensor) -> str:
        return base64.b64encode(tensor.detach().numpy().astype("<f4").tobytes()).decode()

    state = predictor.model.state_dict()
    layers = [k[:-len(".weight")] for k in state if k.endswith(".weight")]
    metrics = predictor.info["metrics"]
    return {"hidden": list(predictor.model.hidden),
            "weights": [pack(state[f"{k}.weight"]) for k in layers],
            "biases": [pack(state[f"{k}.bias"]) for k in layers],
            "norm": {k: pack(v) for k, v in state.items()
                     if k.endswith(("_mean", "_std", "_scale"))},
            "tEnd": predictor.t_end, "simulations": predictor.info["simulations"],
            "error": metrics["rollout_error"]}


def build() -> dict:
    models = {}
    for mode in MODULES:
        try:
            models[mode] = model_data(load_predictor(mode))
        except ModelError as error:
            print(f"{LABELS[mode]}: AI 모델 없이 내보냅니다. ({error})")
    return {
        "notice": P.MODEL_NOTICE, "estimate": P.ESTIMATE, "terms": P.TERMS,
        "dt": P.ML_DT, "maxSteps": engine.MAX_STEPS, "siteMaxTime": P.SITE_MAX_TIME,
        "siteMaxPoints": P.SITE_MAX_POINTS, "solverFloor": engine.SOLVER_FLOOR,
        "smallAmount": SMALL_AMOUNT, "tolerance": TOLERANCE,
        "nadCytosol": P.RESP_NAD_CYTOSOL_FRACTION.value, "coaTotal": P.RESP_COA_TOTAL.value,
        "atp": {"nadh": P.ATP_PER_NADH, "fadh2": P.ATP_PER_FADH2},
        "limitLabels": LIMIT_LABELS, "style": V.STYLE, "activeRate": V.ACTIVE_RATE,
        "lab": {"simulations": P.LAB_SIMULATIONS, "epochs": P.LAB_EPOCHS,
                "hidden": P.LAB_HIDDEN, "rates": P.LAB_LEARNING_RATES},
        "membranes": {m: V.electron_transport_diagram(m) for m in MODULES},
        "quiz": [asdict(q) for q in QUESTIONS],
        "modes": {m: network(m) for m in MODULES}, "models": models,
    }


def render() -> str:
    text = json.dumps(build(), ensure_ascii=False, separators=(",", ":"))
    return ("// python -m tools.export_web 로 만든 파일입니다. 직접 고치지 마세요.\n"
            f"const DATA = {text};\n"
            "if (typeof module !== 'undefined') module.exports = DATA;\n")


if __name__ == "__main__":
    OUTPUT.write_text(render(), encoding="utf-8")
    print(f"저장: {OUTPUT} ({OUTPUT.stat().st_size / 1024:.0f} KB)")
