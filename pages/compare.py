import pandas as pd
import streamlit as st

import parameters as P
import ui
import visualization as V
from ml.modes import INPUTS, LABELS, PRESETS, engine_signature
from models.engine import InputError

MAIN_INPUTS = {"respiration": ["glucose", "o2", "atp_demand", "rotenone"],
               "photosynthesis": ["light", "co2", "temperature"]}

st.title("조건 비교")
ui.notice()
mode = st.radio("모드", list(LABELS), format_func=LABELS.get, horizontal=True, key="compare_mode")
predictor, message = ui.predictor_for(mode)
method = st.radio("예측 방식", [ui.AI, ui.ENGINE] if predictor else [ui.ENGINE],
                  horizontal=True, key=f"compare_method_{mode}")
if predictor is None:
    st.info(f"학습된 AI 모델을 쓸 수 없어 계산 엔진으로 작동합니다. ({message})")

presets = list(PRESETS[mode])
conditions = []
for column, name, first in zip(st.columns(2), "AB", (0, 2)):
    with column.container(border=True):
        preset = st.selectbox(f"조건 {name}", presets, first, key=f"compare_{mode}_{name}")
        with st.expander("값 바꾸기"):
            values = {k: s.default for k, s in INPUTS[mode].items()} | PRESETS[mode][preset]
            new = {k: ui.number(mode, k, values[k], f"compare_{mode}_{name}_{preset}_{k}")
                   for k in MAIN_INPUTS[mode]}
        conditions.append((preset, new))
t_end = st.slider("총 시간(분)", 5, int(P.SITE_MAX_TIME), int(P.ML_T_END[mode]), 5,
                  key=f"compare_time_{mode}")

try:
    runs = [ui.Condition(mode, preset, tuple(sorted(ui.fill_blank(mode, new).items())),
                         float(t_end), 0.5) for preset, new in conditions]
    results = [ui.run_ai(c, predictor) if method == ui.AI
               else ui.run_engine(c, engine_signature(mode)) for c in runs]
except InputError as error:
    st.error(str(error))
    st.stop()
if method == ui.AI:
    for name, c in zip("AB", runs):
        for text in predictor.range_warnings(dict(c.inputs), c.preset, c.t_end):
            st.warning(f"조건 {name}: {text}")

members = [k for _, group in V.GROUPS[mode] for k in group]
shown = st.multiselect("표시할 물질", members, V.DEFAULT_SHOWN[mode],
                       format_func=lambda k: V.label(mode, k), key=f"compare_shown_{mode}")
tables = [ui.amounts_table(mode, r) for r in results]
ranges = V.group_maximum(mode, tables, shown)
st.caption("두 조건의 세로축 범위를 같게 맞추었습니다.")
pairs = zip(*(V.amount_figures(mode, t, shown, ranges=ranges) for t in tables))
for row, figures in enumerate(pairs):
    for column, name, c, figure in zip(st.columns(2), "AB", runs, figures):
        figure.update_layout(title_text=f"{name}. {c.preset}: {figure.layout.title.text}")
        column.plotly_chart(figure, config=V.CONFIG, theme=None, key=f"compare_{row}_{name}")

if shown:
    st.subheader(f"{t_end}분 뒤의 물질량")
    last = [t[shown].iloc[-1].to_numpy() for t in tables]
    st.dataframe(pd.DataFrame({
        "물질": [V.label(mode, k) for k in shown],
        f"A. {runs[0].preset} (mmol)": last[0], f"B. {runs[1].preset} (mmol)": last[1],
        "B − A (mmol)": last[1] - last[0]}).round(3), hide_index=True)
