import pandas as pd
import streamlit as st

import parameters as P
import ui
import visualization as V
from ml.modes import engine_signature
from quiz_data import QUESTIONS

T = P.TERMS
st.title("개념 정리와 퀴즈")
ui.notice()
summary, quiz = st.tabs(["개념 정리", "퀴즈"])

with summary:
    st.subheader("세포호흡")
    st.dataframe(pd.DataFrame([
        (T["glycolysis"], T["cytosol"], "포도당 → 피루브산 2", "ATP 2(순생성), NADH 2"),
        (T["pyruvate_oxidation"], T["matrix"], "피루브산 2 → 아세틸 CoA 2", "CO2 2, NADH 2"),
        (T["tca"], T["matrix"], "아세틸 CoA 2 → CO2 4", "ATP 2, NADH 6, FADH2 2"),
        (T["oxphos"], T["inner_membrane"], "NADH·FADH2의 전자 → O2",
         f"ATP 약 {10 * P.ATP_PER_NADH + 2 * P.ATP_PER_FADH2:g}, H2O"),
    ], columns=["단계", "장소", "변화(포도당 1분자)", "생기는 것"]), hide_index=True)
    st.markdown(f"- **{T['substrate_level']}**: 기질의 인산기가 ADP로 직접 옮겨져 ATP가 생깁니다"
                f"({T['glycolysis']}, {T['tca']}).\n"
                f"- **{T['chemiosmosis']}**: H+의 농도 차이를 이용해 ATP 합성효소가 ATP를 만듭니다.\n"
                f"- **{T['lactate_fermentation']}**: 산소가 부족할 때 NAD+를 재생해 "
                f"{T['glycolysis']}이 이어지게 합니다. ATP는 {T['glycolysis']}에서만 2분자 생깁니다.")
    st.subheader("광합성")
    st.dataframe(pd.DataFrame([
        (T["photolysis"], T["thylakoid_membrane"], "H2O가 분해됨", "O2, H+, 전자"),
        (T["photophosphorylation"], T["thylakoid_membrane"], "H+가 스트로마로 확산함", "ATP"),
        (T["carbon_fixation"], T["stroma"], "CO2 + RuBP", "3-PG 2분자"),
        (T["reduction"], T["stroma"], "3-PG + ATP + NADPH", "G3P"),
        (T["regeneration"], T["stroma"], "G3P + ATP", "RuBP"),
    ], columns=["단계", "장소", "변화", "생기는 것"]), hide_index=True)
    st.markdown(f"- **{T['noncyclic_flow']}**: O2, NADPH, ATP가 모두 생깁니다.\n"
                f"- **{T['cyclic_flow']}**: ATP만 생깁니다.\n"
                "- **빛을 끄면** 3-PG가 늘고 RuBP가 줄어듭니다.\n"
                "- **CO2를 없애면** RuBP가 늘고 3-PG가 줄어듭니다.")

with quiz:
    right = 0
    for i, q in enumerate(QUESTIONS, start=1):
        with st.container(border=True):
            st.markdown(f"**문제 {i}.** {q.text}")
            if q.graph:
                g = q.graph
                condition = ui.Condition(g.mode, g.preset, t_end=g.t_end, events=g.events)
                table = ui.amounts_table(g.mode, ui.run_engine(condition,
                                                               engine_signature(g.mode)))
                figures = V.amount_figures(g.mode, table, list(g.shown), g.events[0][0][1])
                for column, (n, figure) in zip(st.columns(len(figures)), enumerate(figures)):
                    column.plotly_chart(figure, config=V.CONFIG, theme=None, key=f"quiz_{i}_{n}")
                st.caption("검은 세로선은 조건을 바꾼 시각입니다. 계산 엔진의 결과입니다.")
            picked = st.radio("답", range(len(q.choices)), index=None, key=f"quiz_answer_{i}",
                              format_func=q.choices.__getitem__, label_visibility="collapsed")
            checked = f"quiz_checked_{i}"
            if st.button("정답 확인", key=f"quiz_check_{i}", disabled=picked is None):
                st.session_state[checked] = picked
            if picked is not None and st.session_state.get(checked) == picked:
                if picked == q.answer:
                    right += 1
                    st.success(f"정답입니다. {q.reason}")
                else:
                    st.error(f"정답은 '{q.choices[q.answer]}'입니다. {q.reason}")
    st.metric("맞힌 문제", f"{right} / {len(QUESTIONS)}")
