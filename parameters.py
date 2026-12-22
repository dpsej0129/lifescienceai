"""모든 설정을 모아 둔 파일: 용어, ATP 환산값, 구획 부피, 속도 상수, 초기량, 프리셋.

[단위 약속]
- 기준 크기: 세포호흡은 세포 1 L, 광합성은 엽록체 1 L
             (세포 하나가 아니라 세포를 1 L만큼 모은 양이라고 생각한다)
- 물질의 양: mmol = 0.001 mol
- 농도     : mM = mmol/L  (농도 = 물질의 양 ÷ 그 물질이 들어 있는 구획의 부피)
- 시간     : 분(min)
- 반응 속도: mmol/min  (기준 크기 1 L당)

[수치의 출처]
아래 속도 상수, 부피, 기본량은 문헌에서 옮긴 값이 아니다. 교과서에 나오는 변화의
방향과 순서가 잘 보이도록 고른 값이므로 모두 "교육용 추정값"으로 표시한다.
"""
from dataclasses import dataclass

ESTIMATE = "교육용 추정값"
MODEL_NOTICE = "교육용 단순화 모델이며 실제 세포의 수치와 다를 수 있음"

# ---------------------------------------------------------------------------
# 1. 용어: 화면에 나오는 이름은 모두 여기에서 가져다 쓴다.
# ---------------------------------------------------------------------------
TERMS = {
    # 장소
    "cytosol": "세포질",
    "mitochondria": "마이토콘드리아",
    "matrix": "마이토콘드리아 바탕질",
    "inner_membrane": "마이토콘드리아 내막",
    "intermembrane": "막 사이 공간",
    "cell": "세포 전체",
    # 세포호흡 단계
    "glycolysis": "해당",
    "pyruvate_oxidation": "피루브산의 산화",
    "tca": "TCA 회로",
    "oxphos": "산화적 인산화",
    "chemiosmosis": "화학삼투",
    "substrate_level": "기질수준 인산화",
    "lactate_fermentation": "젖산 발효",
    # 엽록체의 장소
    "chloroplast": "엽록체",
    "thylakoid_membrane": "타이라코이드 막",
    "lumen": "타이라코이드 내부",
    "stroma": "스트로마",
    "outside_chloroplast": "엽록체 밖(세포질)",
    # 광합성 단계
    "light_reaction": "명반응",
    "photolysis": "물의 광분해",
    "noncyclic_flow": "비순환 전자 흐름",
    "cyclic_flow": "순환 전자 흐름",
    "photophosphorylation": "광인산화",
    "calvin_cycle": "탄소 고정반응(캘빈회로)",
    "carbon_fixation": "탄소 고정",
    "reduction": "3-PG의 환원",
    "regeneration": "RuBP의 재생",
}

# ---------------------------------------------------------------------------
# 2. ATP 환산값: 바꾸면 반응 계수와 ATP 수율 계산에 자동으로 반영된다.
# ---------------------------------------------------------------------------
ATP_PER_NADH = 2.5   # NADH 1분자당 ATP
ATP_PER_FADH2 = 1.5  # FADH2 1분자당 ATP
H_PER_ATP = 4.0      # ATP 1분자를 합성할 때 되돌아오는 H+ 수(인산 등의 운반 몫 포함)


# ---------------------------------------------------------------------------
# 3. 세포호흡: 구획의 부피 (L, 세포 1 L 기준)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Param:
    """값 하나와 그 단위, 뜻, 출처."""
    value: float
    unit: str
    meaning: str
    source: str = ESTIMATE


RESP_VOLUMES = {
    "cytosol": Param(0.70, "L", "세포질"),
    "matrix": Param(0.15, "L", "마이토콘드리아 바탕질"),
    "intermembrane": Param(0.05, "L", "막 사이 공간"),
    # O2와 CO2는 막을 쉽게 지나고, ATP·ADP·Pi는 운반이 충분히 빠르다고 가정한다.
    "cell": Param(1.00, "L", "세포 전체"),
}

# NAD+와 NADH는 내막을 직접 지나지 못한다. 입력한 전체 양을 두 구획에 이 비율로 나눈다.
RESP_NAD_CYTOSOL_FRACTION = Param(0.40, "비율", "전체 NAD+/NADH 중 세포질에 있는 비율")
RESP_COA_TOTAL = Param(0.30, "mmol", "CoA와 아세틸 CoA의 합(바탕질)")

# ---------------------------------------------------------------------------
# 4. 세포호흡: 속도 상수
#    vmax_ : 최대 속도,  km_ : 속도가 최대의 절반이 되는 농도,  ki_ : 억제 상수
# ---------------------------------------------------------------------------
RESP_KINETICS = {
    # 해당
    "vmax_glycolysis": Param(6.0, "mmol/min", "해당의 최대 속도"),
    "km_glc_glucose": Param(0.20, "mM", "해당: 포도당"),
    "km_glc_nad": Param(0.05, "mM", "해당: 세포질 NAD+"),
    "km_glc_adp": Param(0.10, "mM", "해당: ADP"),
    "km_glc_pi": Param(0.50, "mM", "해당: 무기 인산"),
    "km_glc_atp": Param(0.02, "mM", "해당: 투자 단계에 쓰는 ATP"),
    "ki_glc_atp": Param(2.00, "mM", "해당: 많은 ATP에 의한 억제(피드백)"),
    # 젖산 발효
    "vmax_ldh": Param(20.0, "mmol/min", "젖산 발효의 최대 속도"),
    "km_ldh_pyruvate": Param(1.00, "mM", "젖산 발효: 피루브산"),
    "km_ldh_nadh": Param(0.20, "mM", "젖산 발효: 세포질 NADH"),
    # 내막을 지나는 운반
    "vmax_pyr_transport": Param(10.0, "mmol/min", "피루브산 운반의 최대 속도"),
    "km_pyr_transport": Param(0.10, "mM", "피루브산 운반: 피루브산"),
    "vmax_shuttle": Param(4.0, "mmol/min", "NADH 셔틀의 최대 속도(심화)"),
    "km_shuttle_nadh": Param(0.05, "mM", "셔틀: 세포질 NADH(심화)"),
    "km_shuttle_nad": Param(0.50, "mM", "셔틀: 바탕질 NAD+(심화)"),
    # 피루브산의 산화
    "vmax_pdh": Param(3.0, "mmol/min", "피루브산의 산화 최대 속도"),
    "km_pdh_pyruvate": Param(0.10, "mM", "피루브산의 산화: 바탕질 피루브산"),
    "km_pdh_nad": Param(0.40, "mM", "피루브산의 산화: 바탕질 NAD+"),
    "ki_pdh_nadh": Param(0.50, "mM", "피루브산의 산화: 쌓인 NADH의 경쟁적 억제"),
    "km_pdh_coa": Param(0.10, "mM", "피루브산의 산화: CoA"),
    # TCA 회로
    "vmax_tca": Param(3.0, "mmol/min", "TCA 회로의 최대 속도(아세틸 CoA 기준)"),
    "km_tca_accoa": Param(0.10, "mM", "TCA 회로: 아세틸 CoA"),
    "km_tca_nad": Param(0.40, "mM", "TCA 회로: 바탕질 NAD+"),
    "ki_tca_nadh": Param(0.50, "mM", "TCA 회로: 쌓인 NADH의 경쟁적 억제"),
    "km_tca_fad": Param(0.05, "mM", "TCA 회로: FAD"),
    "km_tca_adp": Param(0.02, "mM", "TCA 회로: ADP"),
    "km_tca_pi": Param(0.10, "mM", "TCA 회로: 무기 인산"),
    # 산화적 인산화
    "vmax_etc_nadh": Param(16.0, "mmol/min", "NADH에서 시작하는 전자전달 최대 속도"),
    "km_etc_nadh": Param(3.00, "mM", "전자전달: 바탕질 NADH"),
    "vmax_etc_fadh2": Param(6.0, "mmol/min", "FADH2에서 시작하는 전자전달 최대 속도"),
    "km_etc_fadh2": Param(0.20, "mM", "전자전달: FADH2"),
    "km_etc_o2": Param(0.05, "mM", "전자전달: O2"),
    "h_max": Param(4.0, "mmol", "막 사이 공간에 더 쌓일 수 있는 H+의 최대 유효량"),
    "vmax_atp_synthase": Param(40.0, "mmol/min", "ATP 합성효소의 최대 속도(ATP 기준)"),
    "h_half": Param(2.0, "mmol", "ATP 합성효소 속도가 절반이 되는 H+의 유효량"),
    "km_syn_adp": Param(0.10, "mM", "ATP 합성효소: ADP"),
    "km_syn_pi": Param(0.10, "mM", "ATP 합성효소: 무기 인산"),
    # ATP 소비
    "km_use_atp": Param(0.30, "mM", "세포 활동: ATP"),
}


# ---------------------------------------------------------------------------
# 5. 세포호흡: 입력 항목(기본값과 허용 범위)
#    low~high는 입력을 받는 범위이다. 4단계의 학습 범위도 이 안에서 정한다.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class InputSpec:
    label: str
    unit: str
    default: float
    low: float
    high: float
    choices: tuple[float, ...] = ()  # 비어 있지 않으면 이 값만 입력할 수 있다.


RESP_INPUTS = {
    "glucose": InputSpec("포도당", "mmol", 10.0, 0.0, 30.0),
    "o2": InputSpec("O2", "mmol", 60.0, 0.0, 150.0),
    "adp": InputSpec("ADP", "mmol", 0.5, 0.0, 10.0),
    "atp": InputSpec("ATP", "mmol", 5.0, 0.0, 10.0),
    "pi": InputSpec("무기 인산(Pi)", "mmol", 5.0, 0.0, 30.0),
    "nad": InputSpec("NAD+", "mmol", 1.2, 0.0, 5.0),
    "nadh": InputSpec("NADH", "mmol", 0.2, 0.0, 5.0),
    "fad": InputSpec("FAD", "mmol", 0.15, 0.0, 2.0),
    "fadh2": InputSpec("FADH2", "mmol", 0.05, 0.0, 2.0),
    "pyruvate": InputSpec("피루브산", "mmol", 0.1, 0.0, 20.0),
    "lactate": InputSpec("젖산", "mmol", 1.0, 0.0, 60.0),
    "co2": InputSpec("CO2", "mmol", 1.0, 0.0, 150.0),
    "atp_demand": InputSpec("ATP 소비 속도", "mmol/min", 2.0, 0.0, 40.0),
    "rotenone": InputSpec("로테논 처리(0=끔, 1=켬)", "없음", 0.0, 0.0, 1.0, (0, 1)),
}

# 기본값과 다른 항목만 적는다.
RESP_PRESETS = {
    "휴식": {},
    "격렬한 운동": {"glucose": 20.0, "o2": 100.0, "atp_demand": 20.0},
    "산소 부족": {"o2": 1.0},
    "포도당 부족": {"glucose": 0.3},
    "로테논 처리": {"rotenone": 1.0},
}


# ===========================================================================
# 6. 광합성: ATP 환산값과 구획의 부피 (L, 엽록체 1 L 기준)
# ===========================================================================
# 물 2분자가 분해될 때(전자 4개) 타이라코이드 내부에 쌓이는 H+
H_FROM_WATER = 4.0       # 물의 광분해에서 직접 나오는 H+
H_PUMPED_BY_FLOW = 8.0   # 전자 4개가 전자전달계를 지나며 스트로마에서 옮겨 오는 H+
H_PER_ATP_CHLOROPLAST = 14 / 3  # 엽록체에서 ATP 1분자를 합성할 때 나가는 H+ 수

PHOTO_VOLUMES = {
    "stroma": Param(0.80, "L", "스트로마"),
    "lumen": Param(0.10, "L", "타이라코이드 내부"),
    "thylakoid_membrane": Param(0.10, "L", "타이라코이드 막"),
    # O2, CO2, H2O는 막을 쉽게 지난다고 가정한다.
    "chloroplast": Param(1.00, "L", "엽록체 전체"),
}

# ---------------------------------------------------------------------------
# 7. 광합성: 속도 상수
#    명반응의 속도는 "물 2분자(전자 4개)를 처리하는 것"을 1회로 센다.
# ---------------------------------------------------------------------------
PHOTO_KINETICS = {
    # 명반응
    "vmax_photolysis": Param(8.0, "mmol/min", "광계 II의 물 분해 최대 속도(O2 기준)"),
    "k_light": Param(300.0, "µmol/m²/s", "빛의 이용이 최대의 절반이 되는 빛의 세기"),
    "km_h2o": Param(5.0, "mM", "물의 광분해: H2O"),
    "electron_max": Param(1.0, "mmol", "전자전달계가 담을 수 있는 전자의 최대량"),
    "vmax_noncyclic": Param(8.0, "mmol/min", "비순환 전자 흐름의 최대 속도(O2 기준)"),
    "km_electron": Param(0.20, "mmol", "비순환 전자 흐름: 전자전달계의 전자"),
    "km_nadp": Param(0.10, "mM", "비순환 전자 흐름: NADP+"),
    "vmax_cyclic": Param(3.0, "mmol/min", "순환 전자 흐름의 최대 속도(전자 4개 기준)"),
    "km_cyclic_nadph": Param(1.00, "mM", "순환 전자 흐름: NADPH가 많을수록 활발해짐"),
    "h_max": Param(6.0, "mmol", "타이라코이드 내부에 더 쌓일 수 있는 H+의 최대 유효량"),
    "vmax_atp_synthase": Param(25.0, "mmol/min", "ATP 합성효소의 최대 속도(ATP 기준)"),
    "h_half": Param(2.0, "mmol", "ATP 합성효소 속도가 절반이 되는 H+의 유효량"),
    "km_syn_adp": Param(0.10, "mM", "ATP 합성효소: ADP"),
    "km_syn_pi": Param(0.30, "mM", "ATP 합성효소: 무기 인산"),
    # 탄소 고정반응(적정 온도일 때의 값)
    "vmax_fixation": Param(4.0, "mmol/min", "탄소 고정의 최대 속도(CO2 기준)"),
    "km_co2": Param(10.0, "mM", "탄소 고정: CO2"),
    "km_rubp": Param(0.50, "mM", "탄소 고정: RuBP"),
    "vmax_reduction": Param(20.0, "mmol/min", "3-PG 환원의 최대 속도"),
    "km_pga": Param(2.00, "mM", "3-PG의 환원: 3-PG"),
    "km_red_atp": Param(0.30, "mM", "3-PG의 환원: ATP"),
    "km_red_nadph": Param(0.10, "mM", "3-PG의 환원: NADPH"),
    "vmax_regeneration": Param(3.0, "mmol/min", "RuBP 재생의 최대 속도(G3P 5분자당 1회)"),
    "km_reg_g3p": Param(0.50, "mM", "RuBP의 재생: G3P"),
    "km_reg_atp": Param(0.30, "mM", "RuBP의 재생: ATP"),
    "vmax_glucose": Param(2.0, "mmol/min", "포도당 합성의 최대 속도"),
    "km_glucose_g3p": Param(1.00, "mM", "포도당 합성: G3P"),
    # 온도
    "temp_optimum": Param(30.0, "°C", "탄소 고정반응 효소의 적정 온도"),
    "temp_max": Param(50.0, "°C", "효소가 작용하지 못하게 되는 온도"),
    # 제한 요인 판정(반응 속도 계산에는 쓰지 않는다)
    "light_support": Param(4.5, "mmol/min", "빛이 충분할 때 명반응이 뒷받침할 수 있는 CO2 고정 속도",
                           "교육용 추정값(이 모델에서 조건을 바꾸어 계산한 결과에 맞춤)"),
    "enough": Param(0.85, "비율", "세 요인이 모두 이 비율 이상이면 뚜렷한 제한 요인이 없다고 본다"),
}

# ---------------------------------------------------------------------------
# 8. 광합성: 입력 항목과 프리셋
# ---------------------------------------------------------------------------
PHOTO_INPUTS = {
    "co2": InputSpec("CO2", "mmol", 100.0, 0.0, 150.0),
    "h2o": InputSpec("H2O", "mmol", 500.0, 0.0, 1000.0),
    "light": InputSpec("빛의 세기", "µmol/m²/s", 1000.0, 0.0, 2000.0),
    "temperature": InputSpec("온도", "°C", 25.0, 0.0, 50.0),
    "adp": InputSpec("ADP", "mmol", 1.0, 0.0, 10.0),
    "atp": InputSpec("ATP", "mmol", 1.0, 0.0, 10.0),
    "pi": InputSpec("무기 인산(Pi)", "mmol", 15.0, 0.0, 30.0),
    "nadp": InputSpec("NADP+", "mmol", 0.5, 0.0, 5.0),
    "nadph": InputSpec("NADPH", "mmol", 0.5, 0.0, 5.0),
    "rubp": InputSpec("RuBP", "mmol", 2.0, 0.0, 10.0),
    "pga": InputSpec("3-PG", "mmol", 3.0, 0.0, 20.0),
    "g3p": InputSpec("G3P", "mmol", 0.5, 0.0, 10.0),
    "o2": InputSpec("O2", "mmol", 1.0, 0.0, 150.0),
}

PHOTO_PRESETS = {
    "맑은 낮": {},
    "흐린 날": {"light": 100.0},
    "빛 차단": {"light": 0.0},
    "CO2 차단": {"co2": 0.0},
}

# ===========================================================================
# 9. AI 학습 데이터
#    TRAIN_RANGES: 이 범위 안에서 무작위로 조건을 뽑는다. 사이트에서 이 범위를
#    벗어난 값을 입력하면 예측이 부정확할 수 있다고 경고한다.
# ===========================================================================
ML_DT = 0.5  # AI가 한 번에 예측하는 시간 간격(분)
ML_T_END = {"respiration": 30.0, "photosynthesis": 20.0}  # 시뮬레이션 1개의 길이(분)
ML_SIMULATIONS = 2000  # 모드별 시뮬레이션 수
ML_SEED = 2022
ML_SPLIT = {"train": 0.70, "validation": 0.15, "test": 0.15}

TRAIN_RANGES = {
    "respiration": {
        "glucose": (0.0, 30.0), "o2": (0.0, 150.0), "adp": (0.1, 4.0),
        "atp": (0.5, 8.0), "pi": (1.0, 20.0), "nad": (0.4, 3.0), "nadh": (0.0, 1.0),
        "fad": (0.05, 0.5), "fadh2": (0.0, 0.3), "pyruvate": (0.0, 5.0),
        "lactate": (0.0, 20.0), "co2": (0.0, 30.0), "atp_demand": (0.0, 40.0),
        "rotenone": (0.0, 1.0),
    },
    "photosynthesis": {
        "co2": (0.0, 150.0), "h2o": (100.0, 1000.0), "light": (0.0, 2000.0),
        "temperature": (5.0, 45.0), "adp": (0.1, 4.0), "atp": (0.1, 4.0),
        "pi": (3.0, 25.0), "nadp": (0.1, 2.0), "nadph": (0.0, 2.0),
        "rubp": (0.0, 6.0), "pga": (0.0, 10.0), "g3p": (0.0, 3.0), "o2": (0.0, 50.0),
    },
}

# ---------------------------------------------------------------------------
# 10. AI 학습 설정의 기본값(본 학습용)
# ---------------------------------------------------------------------------
ML_HIDDEN = (128, 128)      # 은닉층의 크기
ML_EPOCHS = 300             # 최대 학습 횟수
ML_LEARNING_RATE = 3e-3
ML_BATCH = 128              # 한 번에 학습하는 구간의 수
ML_ROLLOUT = 12             # 이어서 예측하며 학습하는 간격의 수
ML_PATIENCE = 40            # 검증 성능이 이 횟수 동안 나아지지 않으면 멈춘다

# ---------------------------------------------------------------------------
# 11. 사이트 설정
# ---------------------------------------------------------------------------
# AI 학습실은 누구나 쓰는 공개 사이트에 있으므로 체험용 크기로만 학습한다.
LAB_SIMULATIONS = (20, 200)   # 데이터 수의 최소와 최대
LAB_EPOCHS = (5, 40)          # 학습 횟수의 최소와 최대
LAB_HIDDEN = (16, 32, 64)     # 은닉층 크기
LAB_LEARNING_RATES = (0.001, 0.003, 0.01, 0.03)
LAB_ROLLOUT = 6
LAB_TRAININGS_AT_ONCE = 2     # 사이트 전체에서 동시에 할 수 있는 학습 수
SITE_MAX_TIME = 60.0          # 화면에서 입력할 수 있는 최대 총 시간(분)
SITE_MAX_POINTS = 300         # 화면에 표시할 수 있는 최대 시점 수
LLM_PER_SESSION = 10          # 사용자 한 명이 만들 수 있는 LLM 해설 수
LLM_PER_DAY = 200             # 사이트 전체에서 하루에 만들 수 있는 LLM 해설 수
