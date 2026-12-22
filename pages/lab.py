from __future__ import annotations

import io
import threading
import time

import pandas as pd
import streamlit as st
import torch

import parameters as P
import ui
import visualization as V
from ml.dataset import SPLIT_NAMES
from ml.evaluate import evaluate
from ml.generate_data import generate
from ml.modes import LABELS, MODULES, PRESETS, engine_signature
from ml.predict import ModelError, Predictor, read_predictor
from ml.train import TrainConfig, make_checkpoint, train


class Job:
    """뒤에서 진행하는 학습. 화면은 이 객체를 1초마다 읽는다."""

    def __init__(self, data, config: TrainConfig, slots: threading.Semaphore):
        self.data, self.config, self.slots = data, config, slots
        self.history: list[dict] = []
        self.stop, self.error, self.checkpoint, self.metrics = False, "", None, None
        self.seen = time.monotonic()  # 화면이 마지막으로 확인한 시각
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _on_epoch(self, record: dict) -> bool:
        self.history.append(record)
        # 사용자가 페이지를 떠나면 학습을 멈춰 다른 사용자에게 자리를 내준다.
        return not self.stop and time.monotonic() - self.seen < 60

    def _run(self) -> None:
        try:
            result = train(self.data, self.config, self._on_epoch, torch.device("cpu"))
            checkpoint = make_checkpoint(result, self.data)
            self.metrics = evaluate(Predictor(checkpoint), self.data)
            checkpoint["metrics"] = self.metrics
            self.checkpoint = checkpoint
        except Exception:
            self.error = "학습에 실패했습니다. 학습률을 낮추어 다시 시도해 주세요."
        finally:
            self.slots.release()

    @property
    def running(self) -> bool:
        return self.thread.is_alive()


@st.cache_resource
def training_slots() -> threading.Semaphore:
    return threading.Semaphore(P.LAB_TRAININGS_AT_ONCE)


state = st.session_state
st.title("AI 학습실")
ui.notice()
st.write("신경망이 계산 엔진의 결과를 보고 배우는 과정을 직접 체험합니다. 여기서 만든 모델은 "
         "**지금 접속한 나에게만** 적용되며, 사이트의 기본 모델은 바뀌지 않습니다.")
with st.expander("먼저 읽기: AI는 어떻게 배울까?", expanded="lab_data" not in state):
    st.markdown(
        "- **학습 데이터**: AI가 규칙을 배우는 자료입니다. 교과서와 연습 문제에 해당합니다.\n"
        "- **검증 데이터**: 배우는 도중 실력을 점검하는 자료입니다. 모의고사에 해당합니다.\n"
        "- **시험 데이터**: 다 배운 뒤 한 번 평가하는 자료입니다. 처음 보는 시험 문제에 해당합니다.\n"
        "- **손실**: 예측이 정답과 얼마나 다른지 나타내는 값입니다. 작을수록 잘 맞힌 것입니다.\n"
        "- **학습 횟수(epoch)**: 학습 데이터를 한 번 훑는 양만큼 배우는 것을 1회로 셉니다.\n"
        "- **학습률**: 한 번에 얼마나 크게 고칠지 정합니다. 너무 크면 답을 지나치고, 너무 작으면 "
        "오래 걸립니다.\n"
        "- **은닉층 크기**: 신경망이 규칙을 기억하는 공간의 크기입니다.\n"
        "- **과적합**: 연습 문제만 외워 새 문제를 못 푸는 상태입니다. 학습 손실은 계속 줄어드는데 "
        "검증 손실이 다시 커지면 과적합을 의심합니다.")

job: Job | None = state.get("lab_job")
busy = job is not None and job.running

st.subheader("1. 데이터 생성")
mode = st.radio("모드", list(LABELS), format_func=LABELS.get, horizontal=True,
                key="lab_mode", disabled=busy)
count = st.slider("데이터 수(시뮬레이션 개수)", *P.LAB_SIMULATIONS, 100, 10, key="lab_count",
                  disabled=busy)
if st.button("데이터 생성", disabled=busy):
    bar = st.progress(0.0, "데이터를 만드는 중입니다…")
    state["lab_data"] = generate(
        mode, count, progress=lambda done, total: bar.progress(
            done / total, f"데이터를 만드는 중입니다… {done}/{total}"))
    state.pop("lab_job", None)
    bar.empty()
    st.rerun()
data = state.get("lab_data")
if data is not None and (data.mode != mode or data.signature != engine_signature(mode)):
    data = None
if data is None:
    st.info("먼저 데이터를 만들어 주세요.")
else:
    parts = ", ".join(f"{name} {len(data.subset(key))}개" for key, name in SPLIT_NAMES.items())
    st.success(f"{LABELS[mode]} 데이터 {len(data)}개를 준비했습니다. ({parts})")

st.subheader("2. 학습")
a, b, c = st.columns(3)
epochs = a.slider("학습 횟수(epoch)", *P.LAB_EPOCHS, 20, 5, key="lab_epochs", disabled=busy)
rate = b.select_slider("학습률", P.LAB_LEARNING_RATES, 0.003, key="lab_rate", disabled=busy)
hidden = c.select_slider("은닉층 크기", P.LAB_HIDDEN, 32, key="lab_hidden", disabled=busy)
a, b = st.columns(2)
if a.button("학습 시작", type="primary", disabled=busy or data is None, width="stretch"):
    slots = training_slots()
    if slots.acquire(blocking=False):
        config = TrainConfig(hidden=(hidden, hidden), epochs=epochs, learning_rate=rate,
                             batch=64, rollout=P.LAB_ROLLOUT, patience=epochs)
        state["lab_job"] = Job(data, config, slots)
        state["lab_job"].thread.start()
        st.rerun()
    st.warning("지금은 다른 사용자들이 학습하고 있습니다. 잠시 뒤에 다시 눌러 주세요.")
if b.button("중지", disabled=not busy, width="stretch"):
    job.stop = True
    st.toast("이번 회의 학습을 마치면 멈춥니다.")


@st.fragment(run_every=1.0 if busy else None)
def progress(job: Job) -> None:
    job.seen = time.monotonic()
    history = list(job.history)
    done = len(history)
    if job.running:
        st.progress(done / job.config.epochs, f"학습 중입니다… {done}/{job.config.epochs}회")
    if history:
        st.plotly_chart(V.loss_figure(history), config=V.CONFIG, theme=None, key="lab_loss")
    if busy and not job.running:
        st.rerun()


if job is not None:
    progress(job)
    if job.error:
        st.error(job.error)


def show_model(checkpoint: dict, metrics: dict | None, key: str) -> None:
    """물질별 오차, 비교 그래프, 적용 버튼."""
    model = Predictor(checkpoint)
    mode = model.mode
    info = MODULES[mode].NETWORK.info
    if metrics:
        path = metrics["rollout_error"]
        st.write(f"시험 데이터 {metrics['simulations']}개로 평가한 전체 오차는 "
                 f"**{path['model']:.3f}**입니다. 아무 변화가 없다고 답하는 단순한 방법의 오차는 "
                 f"{path['baseline']:.3f}입니다.")
        if path["model"] >= path["baseline"]:
            st.warning("아직 단순한 방법보다 나은 점이 없습니다. 데이터 수나 학습 횟수를 늘려 보세요.")
        rows = [(info[s].label, r["mae"], r["baseline_mae"], r["r2"])
                for s, r in metrics["rollout"].items()]
        st.dataframe(pd.DataFrame(rows, columns=["물질", "AI의 평균 오차(mmol)",
                                                 "변화 없다고 답할 때(mmol)", "R²"]).round(3),
                     hide_index=True)
        st.caption("전체 오차는 물질마다 값의 흩어진 정도로 나누어 평균한 값입니다. "
                   "R²는 1에 가까울수록 잘 맞은 것이고, 0보다 작으면 평균값으로 답하는 것보다 못한 것입니다.")
    preset = st.selectbox("비교할 조건", list(PRESETS[mode]), key=f"{key}_preset_{mode}")
    condition = ui.Condition(mode, preset, t_end=P.ML_T_END[mode])
    members = V.DEFAULT_SHOWN[mode][:4]
    st.plotly_chart(V.comparison_figure(
        mode, ui.amounts_table(mode, model.simulate(**condition.arguments())),
        ui.amounts_table(mode, ui.run_engine(condition, engine_signature(mode))), members),
        config=V.CONFIG, theme=None, key=f"{key}_comparison")
    if st.button("이 모델을 시뮬레이션에 적용", key=f"{key}_apply", type="primary"):
        state["own_models"] = state.get("own_models", {}) | {mode: model}
        state.pop(f"{mode}_run", None)
        st.success(f"{LABELS[mode]} 시뮬레이션에 적용했습니다. 나에게만 적용됩니다.")


if job is not None and not job.running and job.checkpoint:
    st.subheader("3. 결과")
    st.caption(f"학습이 끝난 이유: {job.checkpoint['stopped']} · 가장 좋았던 회: "
               f"{job.checkpoint['best_epoch']}회")
    show_model(job.checkpoint, job.metrics, "trained")
    buffer = io.BytesIO()
    torch.save(job.checkpoint, buffer)
    st.download_button("모델 저장(내 기기로 내려받기)", buffer.getvalue(),
                       f"my_{job.data.mode}.pt", "application/octet-stream", on_click="ignore")

st.subheader("모델 불러오기")
upload = st.file_uploader("저장해 둔 모델 파일(.pt)", type=["pt"], key="lab_upload")
if upload is not None:
    try:
        checkpoint_model = read_predictor(mode, upload)
    except ModelError as error:
        st.error(f"{error} 위에서 고른 모드({LABELS[mode]})의 모델인지도 확인해 주세요.")
    else:
        st.success("모델을 불러왔습니다.")
        upload.seek(0)
        show_model(torch.load(upload, map_location="cpu", weights_only=True), None, "loaded")

own = state.get("own_models", {})
for name in list(own):
    if st.button(f"{LABELS[name]}: 기본 모델로 되돌리기", key=f"lab_reset_{name}"):
        state["own_models"] = {k: v for k, v in own.items() if k != name}
        state.pop(f"{name}_run", None)
        st.rerun()
