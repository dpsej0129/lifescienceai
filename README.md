# 세포와 물질대사 AI 시뮬레이션

고등학교 「세포와 물질대사」의 세포호흡과 광합성을 다루는 교육용 시뮬레이션입니다.

> 교육용 단순화 모델이며 실제 세포의 수치와 다를 수 있음

## 진행 상황

- [x] 1단계: 반응식과 가정 정리 → [docs/step1_reactions.md](docs/step1_reactions.md)
- [x] 2단계: 세포호흡 계산 엔진과 테스트
- [x] 3단계: 광합성 계산 엔진과 테스트
- [ ] 4단계: 학습 데이터 생성
- [ ] 5단계: PyTorch 신경망 학습과 평가
- [ ] 6단계: 사이트 화면
- [ ] 7단계: 배포

## 설치

Python 3.11 이상과 Git이 필요합니다. 터미널(Windows는 PowerShell)에서 차례로 실행합니다.

```bash
git clone -b claude/loving-hypatia-pt44o6 https://github.com/dpsej0129/lifescienceai.git
```

```bash
cd lifescienceai
```

```bash
python -m venv .venv
```

가상 환경 켜기 — Windows:

```powershell
.venv\Scripts\Activate.ps1
```

가상 환경 켜기 — macOS / Linux:

```bash
source .venv/bin/activate
```

```bash
python -m pip install -r requirements.txt
```

macOS에서 `python`을 찾을 수 없으면 가상 환경을 만들 때만 `python3`을 씁니다.
Windows에서 "스크립트를 실행할 수 없습니다"라는 오류가 나면 아래를 실행한 뒤 다시 켭니다. 지금 열린 창에만 적용됩니다.

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

## 실행

프리셋별 결과 요약:

```bash
python -m models.respiration
```

```bash
python -m models.photosynthesis
```

테스트:

```bash
python -m pytest
```

## 파이썬에서 직접 써 보기

```python
from models.respiration import observed_amounts, simulate

# 10분에 산소를 없애고 20분에 다시 공급한다.
result = simulate({"glucose": 10}, t_end=30, dt=0.5,
                  events=[{"time": 10, "o2": 0}, {"time": 20, "o2": 60}])
print(observed_amounts(result)[["o2", "nadh", "lactate"]].loc[[9, 19, 30]])
print(result.reaction_table().head(10).to_string())
```

광합성도 같은 방법으로 씁니다.

```python
from models.photosynthesis import limiting_factors, simulate

# 5분에 빛을 끄고 10분에 다시 켠다.
result = simulate(preset="맑은 낮", t_end=15, dt=0.5,
                  events=[{"time": 5, "light": 0}, {"time": 10, "light": 1000}])
print(result.amounts[["pga", "rubp", "glucose"]].loc[[5, 6, 10, 15]])
print(limiting_factors(result).loc[[4, 6, 15]])
```

## 파일 안내

| 파일 | 내용 |
|---|---|
| `parameters.py` | 용어, ATP 환산값, 속도 상수, 기본값, 프리셋(단위와 출처 표시) |
| `models/engine.py` | 두 모드가 함께 쓰는 미분방정식 계산 틀 |
| `models/respiration.py` | 세포호흡 반응식과 속도식 |
| `models/photosynthesis.py` | 광합성 반응식과 속도식, 제한 요인 판정 |
| `tests/` | 보존 법칙, ATP 수율과 요구량, 조건별 변화 테스트 |
