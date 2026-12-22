"""여러 페이지가 함께 쓰는 화면 부품."""
from __future__ import annotations

import datetime
import threading
from dataclasses import dataclass

import pandas as pd
import streamlit as st

import explainer
import parameters as P
import visualization as V
from ml.modes import INPUTS, LABELS, MODULES, PRESETS, engine_signature
from ml.predict import ModelError, Predictor, load_predictor
from ml.train import MODEL_DIR
from models.engine import InputError, SimulationResult

AI, ENGINE, BOTH = "AI 예측", "계산 엔진", "둘 다 비교"


@dataclass(frozen=True)
class Condition:
    """시뮬레이션 1회의 조건. 값이 같으면 같은 계산이므로 캐시의 열쇠로 쓴다."""
    mode: str
    preset: str
    inputs: tuple[tuple[str, float], ...] = ()
    t_end: float = 30.0
    dt: float = 0.5
    events: tuple[tuple[tuple[str, float], ...], ...] = ()

    def arguments(self) -> dict:
        return {"inputs": dict(self.inputs), "preset": self.preset, "t_end": self.t_end,
                "dt": self.dt, "events": [dict(e) for e in self.events]}


def notice() -> None:
    st.caption(f"⚠️ {P.MODEL_NOTICE}")


# ---------------------------------------------------------------------------
# 모델과 계산
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False, max_entries=4)
def _base_predictor(mode: str, signature: str, modified: float) -> Predictor | str:
    try:
        return load_predictor(mode)
    except ModelError as error:
        return str(error)


def predictor_for(mode: str) -> tuple[Predictor | None, str]:
    """(지금 쓸 모델, 안내문). 학습실에서 적용한 모델은 이 사용자에게만 쓴다."""
    own = st.session_state.get("own_models", {}).get(mode)
    if own is not None:
        return own, "AI 학습실에서 적용한 내 모델을 쓰고 있습니다."
    path = MODEL_DIR / f"{mode}.pt"
    modified = path.stat().st_mtime if path.exists() else 0.0
    base = _base_predictor(mode, engine_signature(mode), modified)
    return (base, "") if isinstance(base, Predictor) else (None, base)


# 결과는 읽기만 하므로 복사하지 않고 공유한다.
@st.cache_resource(show_spinner="계산하는 중입니다…", max_entries=100, ttl=3600)
def run_engine(condition: Condition, signature: str) -> SimulationResult:
    return MODULES[condition.mode].simulate(**condition.arguments())


@st.cache_resource(show_spinner="AI가 예측하는 중입니다…", max_entries=100, ttl=3600)
def _run_base_ai(condition: Condition, signature: str, modified: float,
                 _predictor: Predictor) -> SimulationResult:
    return _predictor.simulate(**condition.arguments())


def run_ai(condition: Condition, predictor: Predictor) -> SimulationResult:
    if predictor is st.session_state.get("own_models", {}).get(condition.mode):
        return predictor.simulate(**condition.arguments())  # 다른 사용자와 섞이지 않게 한다.
    modified = (MODEL_DIR / f"{condition.mode}.pt").stat().st_mtime
    return _run_base_ai(condition, engine_signature(condition.mode), modified, predictor)


def check_size(t_end: float | None, dt: float | None) -> None:
    if t_end is None or dt is None:
        raise InputError("총 시간과 표시 간격을 입력해 주세요.")
    if t_end > P.SITE_MAX_TIME:
        raise InputError(f"총 시간은 {P.SITE_MAX_TIME:g}분 이하로 입력해 주세요.")
    if dt > 0 and t_end / dt > P.SITE_MAX_POINTS:
        raise InputError(f"표시할 시점이 너무 많습니다. {P.SITE_MAX_POINTS}개 이하가 되도록 "
                         "표시 간격을 늘려 주세요.")
    if dt > 0 and 0 < t_end / dt < 2:
        raise InputError("표시 간격은 총 시간의 절반 이하로 입력해 주세요.")


def input_label(mode: str, key: str) -> str:
    spec = INPUTS[mode][key]
    return f"{spec.label} ({spec.unit}, {spec.low:g}~{spec.high:g})"


def number(mode: str, key: str, value: float, widget_key: str) -> float | None:
    if key == "rotenone":
        return float(st.toggle("로테논 처리", bool(value), key=widget_key,
                               help="NADH에서 오는 전자의 전달을 막는 독성 물질"))
    # 범위 검사는 계산 엔진이 한국어로 안내한다.
    return st.number_input(input_label(mode, key), value=float(value), key=widget_key,
                           format="%g", step=None if value == 0 else float(f"{value / 10:.1g}"))


def fill_blank(mode: str, values: dict[str, float | None]) -> dict[str, float]:
    for key, value in values.items():
        if value is None:
            raise InputError(f"'{INPUTS[mode][key].label}' 값을 입력해 주세요.")
    return values


# ---------------------------------------------------------------------------
# 입력 양식
# ---------------------------------------------------------------------------
def condition_form(mode: str) -> tuple[Condition, str]:
    """조건 입력란. 실행 버튼을 누른 조건과 예측 방식을 돌려준다."""
    saved = f"{mode}_run"
    predictor, message = predictor_for(mode)
    presets = list(PRESETS[mode])
    if saved not in st.session_state:
        st.session_state[saved] = (Condition(mode, presets[0], t_end=P.ML_T_END[mode]),
                                   AI if predictor else ENGINE)
    preset = st.pills("프리셋", presets, default=presets[0], required=True,
                      key=f"{mode}_preset")
    module = MODULES[mode]
    values = {k: s.default for k, s in INPUTS[mode].items()} | PRESETS[mode][preset]
    env = list(module.ENV_KEYS)
    changeable = [*module.EVENT_AMOUNTS, *env]

    with st.form(f"{mode}_form"):
        method = st.radio("예측 방식", [AI, ENGINE, BOTH] if predictor else [ENGINE],
                          horizontal=True, key=f"{mode}_method")
        if predictor is None:
            st.info(f"학습된 AI 모델을 쓸 수 없어 계산 엔진으로 작동합니다. ({message})")
        elif message:
            st.info(message)
        new: dict[str, float | None] = {}
        columns = st.columns(2)
        for i, key in enumerate(env):
            with columns[i % 2]:
                new[key] = number(mode, key, values[key], f"{mode}_{preset}_{key}")
        with st.expander("물질별 초기량"):
            columns = st.columns(2)
            for i, key in enumerate(k for k in values if k not in env):
                with columns[i % 2]:
                    new[key] = number(mode, key, values[key], f"{mode}_{preset}_{key}")
        with st.expander("실행 도중에 조건 바꾸기"):
            st.caption("바꿀 항목과 시각, 새 값을 정합니다. 물질은 그 시각에 입력한 양이 됩니다."
                       + (" 로테논은 0(끔) 또는 1(켬)로 입력합니다."
                          if mode == "respiration" else ""))
            rows = []
            for i in range(2):
                a, b, c = st.columns([2, 1, 1])
                key = a.selectbox(f"변화 {i + 1}", [None, *changeable], key=f"{mode}_what{i}",
                                  format_func=lambda k: "바꾸지 않음" if k is None else
                                  input_label(mode, k))
                time = b.number_input("시각(분)", value=5.0 * (i + 1), format="%g",
                                      key=f"{mode}_when{i}")
                value = c.number_input("새 값", value=0.0, format="%g", key=f"{mode}_value{i}")
                rows.append((key, time, value))
        a, b = st.columns(2)
        t_end = a.number_input(f"총 시간(분, 최대 {P.SITE_MAX_TIME:g})",
                               value=P.ML_T_END[mode], format="%g", key=f"{mode}_t_end")
        dt = b.number_input("표시 간격(분)", value=0.5, format="%g", key=f"{mode}_dt",
                            help="AI 예측은 0.5분의 배수로만 표시합니다.")
        pressed = st.form_submit_button("실행", type="primary", width="stretch")

    if pressed:
        try:
            check_size(t_end, dt)
            fill_blank(mode, new)
            events = []
            for key, time, value in rows:
                if key is None:
                    continue
                if time is None or value is None:
                    raise InputError("도중에 바꿀 시각과 새 값을 모두 입력해 주세요.")
                events.append((("time", float(time)), (key, float(value))))
            condition = Condition(mode, preset, tuple(sorted(new.items())), float(t_end),
                                  float(dt), tuple(events))
            run_engine(condition, engine_signature(mode))  # 입력 검사를 겸한다.
            if method != ENGINE:
                run_ai(condition, predictor)
            st.session_state[saved] = (condition, method)
            st.session_state[f"{mode}_step"] = 1
            st.session_state[f"{mode}_playing"] = False
        except InputError as error:
            st.error(str(error))
            st.caption("아래에는 이전에 실행한 결과가 표시됩니다.")
    condition, method = st.session_state[saved]
    return condition, method if predictor else ENGINE


def describe(condition: Condition) -> str:
    text = f"{condition.preset} · {condition.t_end:g}분"
    values = {k: s.default for k, s in INPUTS[condition.mode].items()}
    values |= PRESETS[condition.mode][condition.preset]
    changed = [f"{INPUTS[condition.mode][k].label} {v:g}" for k, v in condition.inputs
               if v != values[k]]
    if changed:
        text += " · 바꾼 값: " + ", ".join(changed)
    for event in condition.events:
        (_, time), (key, value) = event
        text += f" · {time:g}분에 {INPUTS[condition.mode][key].label} → {value:g}"
    return text


# ---------------------------------------------------------------------------
# 결과
# ---------------------------------------------------------------------------
def csv(table: pd.DataFrame, index: bool) -> bytes:
    """엑셀에서 한글이 깨지지 않는 형식."""
    return table.to_csv(index=index).encode("utf-8-sig")


def amounts_table(mode: str, result: SimulationResult) -> pd.DataFrame:
    return MODULES[mode].observed_amounts(result)


def named(mode: str, table: pd.DataFrame) -> pd.DataFrame:
    return table.rename(columns={k: f"{V.label(mode, k)} (mmol)" for k in table})


def simulation_page(mode: str) -> None:
    st.title(f"{LABELS[mode]} 시뮬레이션")
    notice()
    condition, method = condition_form(mode)
    predictor, _ = predictor_for(mode)
    try:
        ai = run_ai(condition, predictor) if method != ENGINE else None
        engine = run_engine(condition, engine_signature(mode)) if method != AI else None
    except InputError as error:
        st.error(str(error))
        return
    if ai is not None:
        for text in predictor.range_warnings(dict(condition.inputs), condition.preset,
                                             condition.t_end,
                                             [dict(e) for e in condition.events]):
            st.warning(text)
    main = ai if ai is not None else engine
    source = AI if ai is not None else ENGINE

    st.subheader("결과")
    st.write(f"**표시 중:** {describe(condition)} · {source}")
    members = [k for _, group in V.GROUPS[mode] for k in group]
    timeline(mode, main, members, source)

    if engine is not None and ai is not None:
        st.subheader("AI 예측과 계산 엔진 비교")
        chosen = st.multiselect("비교할 물질", members, V.DEFAULT_SHOWN[mode][:4],
                                format_func=lambda k: V.label(mode, k), max_selections=6,
                                key=f"{mode}_compare")
        a, b = amounts_table(mode, ai), amounts_table(mode, engine)
        if chosen:
            st.plotly_chart(V.comparison_figure(mode, a, b, chosen), config=V.CONFIG,
                            theme=None, key=f"{mode}_comparison")
            error = (a[chosen] - b[chosen]).abs()
            st.dataframe(pd.DataFrame({
                "물질": [V.label(mode, k) for k in chosen],
                "평균 차이(mmol)": error.mean().to_numpy(),
                "가장 큰 차이(mmol)": error.max().to_numpy()}).round(3), hide_index=True)

    st.subheader("내려받기")
    a, b = st.columns(2)
    a.download_button("물질량 CSV", csv(named(mode, amounts_table(mode, main)), True),
                      f"{mode}_amounts.csv", "text/csv", width="stretch", on_click="ignore")
    b.download_button("시점별 반응 CSV", csv(main.reaction_table(), False),
                      f"{mode}_reactions.csv", "text/csv", width="stretch", on_click="ignore")


def timeline(mode: str, result: SimulationResult, members: list[str], source: str) -> None:
    """시간 슬라이더, 재생, 그림, 해설, 그래프, 표."""
    last = len(result.times) - 1
    step_key, play_key = f"{mode}_step", f"{mode}_playing"
    st.session_state.setdefault(step_key, 1)
    st.session_state[step_key] = min(st.session_state[step_key], last)
    playing = st.session_state.get(play_key, False)

    @st.fragment(run_every=0.8 if playing else None)
    def show() -> None:
        moving = st.session_state.get(play_key, False)
        if moving:
            # 어떤 길이든 약 30장면 안에 끝나도록 건너뛰며 재생한다.
            step = st.session_state[step_key] + max(1, round(last / 30))
            st.session_state[step_key] = min(step, last)
            if step >= last:
                st.session_state[play_key] = False
                st.rerun()
        at = st.select_slider("시간", range(1, last + 1), key=step_key,
                              format_func=lambda i: f"{result.times[i]:g}분")
        a, b = st.columns([1, 2], vertical_alignment="center")
        if a.button("⏸ 멈춤" if moving else "▶ 재생", key=f"{mode}_play", width="stretch"):
            st.session_state[play_key] = not moving
            if not moving and at >= last:
                st.session_state[f"{mode}_restart"] = True
            st.rerun()
        k = at - 1
        now = result.times[at]
        b.markdown(f"**{result.times[k]:g}~{now:g}분** 구간")

        left, right = st.columns(2)
        with left:
            st.image(V.cell_diagram(mode, result, k), width="stretch")
            st.caption("노란 상자와 굵은 화살표가 지금 활발한 곳입니다. "
                       "활발·느림의 기준은 화면 표시용으로 정한 값입니다.")
        with right:
            if mode == "photosynthesis":
                from models.photosynthesis import limiting_factors
                st.metric("이 구간의 제한 요인", limiting_factors(result).iloc[k])
            explanation = explainer.explain(mode, result, k)
            st.markdown("#### 해설")
            st.caption(f"{source} 결과의 수치로 만든 규칙 기반 해설")
            for title, body in explanation.sections():
                st.markdown(f"**{title}**  \n{body}")
            if not moving:
                llm_section(mode, explanation)

        st.markdown("#### 물질량 그래프")
        shown = st.multiselect("표시할 물질", members, V.DEFAULT_SHOWN[mode],
                               format_func=lambda s: V.label(mode, s), key=f"{mode}_shown")
        figures = V.amount_figures(mode, amounts_table(mode, result), shown, now)
        if not figures:
            st.info("그래프에 표시할 물질을 골라 주세요.")
        for column, (i, figure) in zip(st.columns(max(len(figures), 1)), enumerate(figures)):
            column.plotly_chart(figure, config=V.CONFIG, theme=None, key=f"{mode}_graph{i}")

        st.markdown("#### 시점별 표")
        st.caption("표가 잘려 보이면 옆으로 밀어 보세요.")
        table = result.reaction_table()
        first = f"{result.times[k]:g}~{now:g}"
        table = table[table["시간(분)"] == first]
        advanced = table["반응"].str.endswith("(심화)")
        number_format = {"반응 속도(mmol/min)": st.column_config.NumberColumn(format="%.3f")}
        st.dataframe(table[~advanced], hide_index=True, column_config=number_format,
                     placeholder="이 구간에는 진행된 반응이 거의 없습니다.")
        if advanced.any():
            with st.expander("심화: NADH 셔틀"):
                st.write("세포질의 NADH는 마이토콘드리아 내막을 직접 지나지 못합니다. "
                         "셔틀은 전자만 바탕질의 NAD+로 전달합니다.")
                st.dataframe(table[advanced], hide_index=True, column_config=number_format)

    if st.session_state.pop(f"{mode}_restart", False):
        st.session_state[step_key] = 1
    show()


# ---------------------------------------------------------------------------
# LLM 해설(선택)
# ---------------------------------------------------------------------------
def api_key() -> str | None:
    try:
        return st.secrets.get("ANTHROPIC_API_KEY") or None
    except FileNotFoundError:  # secrets 파일이 없는 경우
        return None


class DailyCounter:
    """사이트 전체의 하루 사용량. 비용이 끝없이 늘지 않게 한다."""

    def __init__(self) -> None:
        self.lock, self.day, self.count = threading.Lock(), None, 0

    def take(self) -> bool:
        with self.lock:
            today = datetime.date.today()
            if self.day != today:
                self.day, self.count = today, 0
            if self.count >= P.LLM_PER_DAY:
                return False
            self.count += 1
            return True


@st.cache_resource
def llm_counter() -> DailyCounter:
    return DailyCounter()


def llm_section(mode: str, explanation: explainer.Explanation) -> None:
    key = api_key()
    if key is None:
        return
    answers = st.session_state.setdefault("llm_answers", {})
    text = explanation.text()
    if text not in answers and st.button("LLM으로 쉽게 풀어 쓰기", key=f"{mode}_llm"):
        used = st.session_state.get("llm_used", 0)
        if used >= P.LLM_PER_SESSION:
            st.info(f"LLM 해설은 한 번 접속할 때 {P.LLM_PER_SESSION}번까지 만들 수 있습니다.")
        elif not llm_counter().take():
            st.info("오늘 사이트에서 쓸 수 있는 LLM 해설을 모두 썼습니다.")
        else:
            st.session_state["llm_used"] = used + 1
            try:
                with st.spinner("해설을 쓰는 중입니다…"):
                    answers[text] = explainer.llm_explain(mode, explanation, key)
            except explainer.LLMError as error:
                st.warning(str(error))
    if text in answers:
        with st.container(border=True):
            st.caption("LLM이 위 해설만 근거로 풀어 쓴 글입니다. 틀린 설명이 있을 수 있습니다.")
            st.text(answers[text])
