"""두 모드(세포호흡, 광합성)의 차이를 한곳에 모은다."""
from __future__ import annotations

import hashlib
import json
from types import ModuleType

import parameters as P
from models import photosynthesis, respiration

MODULES: dict[str, ModuleType] = {"respiration": respiration,
                                  "photosynthesis": photosynthesis}
LABELS = {"respiration": "세포호흡", "photosynthesis": "광합성"}
INPUTS = {"respiration": P.RESP_INPUTS, "photosynthesis": P.PHOTO_INPUTS}
PRESETS = {"respiration": P.RESP_PRESETS, "photosynthesis": P.PHOTO_PRESETS}


def engine_signature(mode: str) -> str:
    """계산 엔진의 설정(반응 계수, 속도 상수, 부피)을 짧은 문자열로 요약한다.

    설정을 바꾸면 값이 달라지므로, 예전 설정으로 만든 데이터나 모델을 찾아낼 수 있다.
    """
    module = MODULES[mode]
    content = [module.NETWORK.species, module.NETWORK.reaction_ids,
               module.NETWORK.stoich.tolist(), module.DEFAULT_KINETICS, module.VOLUME]
    if mode == "respiration":
        content += [P.RESP_NAD_CYTOSOL_FRACTION.value, P.RESP_COA_TOTAL.value]
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()[:12]
