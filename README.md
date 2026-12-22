# 세포와 물질대사 AI 시뮬레이션

고등학교 「세포와 물질대사」의 세포호흡과 광합성을 다루는 교육용 시뮬레이션입니다.

> 교육용 단순화 모델이며 실제 세포의 수치와 다를 수 있음

## 진행 상황

- [x] 1단계: 반응식과 가정 정리 → [docs/step1_reactions.md](docs/step1_reactions.md)
- [x] 2단계: 세포호흡 계산 엔진과 테스트
- [x] 3단계: 광합성 계산 엔진과 테스트
- [x] 4단계: 학습 데이터 생성
- [x] 5단계: PyTorch 신경망 학습과 평가
- [x] 6단계: 사이트 화면
- [ ] 7단계: 배포 (GitHub Pages용 사이트 완성, 저장소 설정에서 켜기만 하면 됨 → [배포하기](#배포하기))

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

사이트 열기:

```bash
python -m streamlit run app.py
```

브라우저에 `http://localhost:8501`이 열립니다. 끝낼 때는 터미널에서 `Ctrl+C`를 누릅니다.
아래가 되면 정상입니다.

- 홈에서 "세포호흡 시작"을 누르면 그림, 해설, 그래프가 나온다.
- 프리셋 "산소 부족"을 고르고 "실행"을 누르면 젖산이 늘어나는 그래프가 나온다.
- "▶ 재생"을 누르면 시간이 흐르며 그림의 활발한 장소가 바뀐다.

프리셋별 결과 요약(터미널):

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

## 배포하기

### GitHub Pages(추천)

`docs/` 폴더에 서버 없이 브라우저 안에서 도는 사이트가 들어 있습니다. 저장소 주인이 한 번만 켜면 됩니다.

1. 저장소의 [Settings → Pages](https://github.com/dpsej0129/lifescienceai/settings/pages)를 엽니다.
2. **Source**에서 **Deploy from a branch**를 고릅니다.
3. **Branch**에서 `claude/loving-hypatia-pt44o6`, 폴더는 `/docs`를 고르고 **Save**를 누릅니다.
4. 몇 분 뒤 <https://dpsej0129.github.io/lifescienceai/>를 엽니다.

내 컴퓨터에서 미리 보려면 아래를 실행하고 <http://localhost:8000>을 엽니다.

```bash
python -m http.server 8000 --directory docs
```

`parameters.py`, 반응식, 퀴즈, AI 모델을 바꾸었다면 사이트 자료를 다시 만든 뒤 커밋하고 올립니다.

```bash
python -m tools.export_web
```

속도식이나 해설 문장을 바꾸었다면 `docs/engine.js`도 함께 고쳐야 합니다. 두 버전이 어긋나면 아래 테스트가 실패합니다(Node.js 필요).

```bash
python -m pytest tests/test_web.py
```

Streamlit판과 다른 점: LLM 해설이 없습니다(공개된 파일에는 API 키를 숨길 수 없음). AI 학습실은 한 단계 예측만 연습하는 간단한 학습이고, 모델은 `.json` 파일로 저장합니다.

### Streamlit Community Cloud

GitHub 저장소를 [Streamlit Community Cloud](https://share.streamlit.io)에 연결하면 누구나 열 수 있는 주소가 생깁니다.

1. <https://share.streamlit.io>에서 **GitHub 계정으로 로그인**하고 저장소 접근을 허용합니다.
2. 오른쪽 위 **Create app**을 누르고, GitHub에 있는 앱을 배포하는 항목을 고릅니다.
3. 아래처럼 입력합니다.

   | 항목 | 값 |
   |---|---|
   | Repository | `dpsej0129/lifescienceai` |
   | Branch | `claude/loving-hypatia-pt44o6` |
   | Main file path | `app.py` |
   | App URL | 원하는 주소 |

4. **Advanced settings**에서 Python 버전을 **3.11**로 고릅니다(테스트한 버전).
5. **Deploy**를 누릅니다. 처음에는 PyTorch를 설치하느라 몇 분 걸릴 수 있습니다.
6. 홈 화면이 열리고 세포호흡 페이지의 예측 방식에 "AI 예측"이 보이면 성공입니다.

화면 이름은 Streamlit 쪽 변경에 따라 조금 다를 수 있습니다.

### LLM 해설 켜기(선택)

키가 없어도 규칙 기반 해설로 모두 작동합니다. 켜려면 앱의 **Settings → Secrets**에 아래 한 줄을 넣습니다. **키를 코드나 GitHub에 올리지 마세요.**

```toml
ANTHROPIC_API_KEY = "발급받은 키"
```

- 키는 <https://platform.claude.com>에서 만들며, 사용한 만큼 요금이 나옵니다.
- 비용이 커지지 않도록 접속 1회당 10번, 사이트 전체 하루 200번으로 제한합니다(`parameters.py`의 `LLM_PER_SESSION`, `LLM_PER_DAY`). 하루 횟수는 앱이 다시 시작되면 0부터 셉니다. 키를 만든 곳에서도 사용 한도를 걸어 두세요.
- 답에 예측 결과에 없는 수치가 있으면 표시하지 않습니다.
- 내 컴퓨터에서는 `.streamlit/secrets.toml.example`을 `.streamlit/secrets.toml`로 복사해 키를 적습니다. 이 파일은 GitHub에 올라가지 않습니다.

### 고친 뒤 다시 배포하기

GitHub의 같은 브랜치에 올리면 사이트에 자동으로 반영됩니다.

```bash
python -m pytest
```

```bash
git add -A
```

```bash
git commit -m "고친 내용"
```

```bash
git push
```

반영되지 않으면 앱 오른쪽 아래 **Manage app** 메뉴에서 **Reboot app**을 누릅니다. 오류 내용도 여기서 볼 수 있습니다.

### AI 모델 바꾸기

Colab이나 내 컴퓨터에서 본 학습을 마치면 `saved_models/`의 `respiration.pt`, `photosynthesis.pt`를 새 파일로 바꾸어 위와 같이 올립니다. `parameters.py`의 속도 상수를 바꾸면 이전 모델은 자동으로 쓰지 않고 계산 엔진으로 작동하므로, 데이터를 다시 만들고 학습시켜야 합니다.

### 공개 사이트의 제한

AI 학습실은 데이터 200개, 40회까지만 학습하는 체험용입니다. 결과는 그 사용자의 접속에만 적용되고 기본 모델은 바뀌지 않습니다. 동시에 2명까지 학습할 수 있습니다.

## AI 학습 데이터 만들기

세포호흡과 광합성 시뮬레이션을 2,000개씩 만들어 `data/` 폴더에 저장합니다.

```bash
python -m ml.generate_data
```

먼저 적은 수로 시험해 볼 수도 있습니다. 같은 이름의 파일을 덮어쓰므로, 본 학습 전에는 위 명령을 다시 실행하세요.

```bash
python -m ml.generate_data --mode respiration --count 100
```

저장된 데이터의 요약을 다시 봅니다.

```bash
python -m ml.dataset
```

| 묶음 | 비율 | 쓰임(비유) |
|---|---|---|
| 학습 데이터 | 70% | AI가 규칙을 배우는 자료(교과서와 연습 문제) |
| 검증 데이터 | 15% | 학습 도중 실력을 점검하고 가장 좋은 모델을 고르는 자료(모의고사) |
| 시험 데이터 | 15% | 학습이 끝난 뒤 한 번 평가하는 자료(처음 보는 시험 문제) |

- 시뮬레이션 단위로 나누므로 같은 시뮬레이션의 시점들이 여러 묶음에 섞이지 않습니다.
- 정규화 기준은 학습 데이터로만 계산합니다.
- 같은 시드(`--seed`)를 쓰면 같은 데이터가 만들어집니다.
- `parameters.py`의 속도 상수나 ATP 환산값을 바꾸면 데이터를 다시 만들어야 합니다. 예전 데이터를 불러오면 안내가 나옵니다.
- `data/` 폴더는 언제든 다시 만들 수 있어 GitHub에 올리지 않습니다.

## AI 학습과 평가

학습된 모델은 `saved_models/` 폴더에 저장됩니다. 세포호흡과 광합성 모델이 들어 있습니다. 모델이 없는 모드는 계산 엔진으로 작동합니다.

시험 데이터 300개로 평가한 결과입니다. 전체 오차는 물질마다 표준편차로 나눈 평균 절대 오차이며 작을수록 좋습니다.

| 모드 | 끝까지 이어서 예측한 오차 | 변화가 없다고 답할 때의 오차 | 가장 크게 틀린 1개 |
|---|---|---|---|
| 세포호흡 | 0.022 | 0.918 | 0.229 |
| 광합성 | 0.020 | 0.991 | 0.120 |

짧게 시험해 보기(다른 폴더에 저장하므로 기본 모델은 그대로입니다):

```bash
python -m ml.train --mode photosynthesis --epochs 10 --output my_models
```

본 학습(두 모드 모두):

```bash
python -m ml.train
```

저장된 모델을 시험 데이터로 평가하기:

```bash
python -m ml.evaluate
```

Google Colab에서 학습하려면 [notebooks/train_colab.ipynb](https://colab.research.google.com/github/dpsej0129/lifescienceai/blob/claude/loving-hypatia-pt44o6/notebooks/train_colab.ipynb)를 엽니다.

### AI의 구조

1. 신경망이 현재 물질량과 환경 조건을 보고 다음 0.5분 동안의 **반응별 진행량**을 예측합니다.
2. **다음 물질량 = 현재 물질량 + 반응 계수 행렬 × 진행량**으로 계산합니다. 신경망이 틀려도 탄소 총량은 보존됩니다.
3. 남은 반응물보다 많이 쓰지 않도록 진행량을 제한해 음수를 막습니다.
4. 예측한 상태를 다시 입력으로 넣어 끝까지 이어서 예측합니다.

학습할 때는 한 단계 예측 오차와 여러 단계를 이어서 예측한 오차를 함께 줄입니다.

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
| `app.py`, `pages/` | 사이트의 시작점과 7개 페이지 |
| `ui.py` | 여러 페이지가 함께 쓰는 입력 양식, 캐시, 결과 화면 |
| `visualization.py` | 그래프와 세포 소기관 그림 |
| `explainer.py` | 규칙 기반 해설과 선택형 LLM 해설 |
| `quiz_data.py` | 퀴즈 문제와 정답 해설 |
| `parameters.py` | 용어, ATP 환산값, 속도 상수, 기본값, 프리셋(단위와 출처 표시) |
| `models/engine.py` | 두 모드가 함께 쓰는 미분방정식 계산 틀 |
| `models/respiration.py` | 세포호흡 반응식과 속도식 |
| `models/photosynthesis.py` | 광합성 반응식과 속도식, 제한 요인 판정 |
| `ml/modes.py` | 두 모드의 엔진, 입력 항목 연결 |
| `ml/generate_data.py` | 상황별 무작위 조건으로 학습 데이터 생성 |
| `ml/dataset.py` | 데이터 저장, 불러오기, 분할, 정규화 |
| `ml/model.py` | 신경망과 음수 방지 장치 |
| `ml/train.py` | 학습, 조기 종료, 모델 저장 |
| `ml/evaluate.py` | 시험 데이터 평가, 단순 모델과 비교, 변화 방향 확인 |
| `ml/predict.py` | 저장된 모델로 예측, 학습 범위 경고 |
| `notebooks/train_colab.ipynb` | Google Colab 학습용 노트북 |
| `saved_models/` | 학습된 모델 |
| `docs/` | GitHub Pages용 사이트(`engine.js` 계산·예측·해설, `diagram.js` 그림, `lab.js` 학습, `app.js` 화면) |
| `tools/export_web.py` | 파이썬의 설정과 모델을 `docs/data.js`로 내보내기 |
| `tests/` | 보존 법칙, ATP 수율과 요구량, 조건별 변화 테스트 |
