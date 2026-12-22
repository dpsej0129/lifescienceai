import pandas as pd
import streamlit as st

import parameters as P
import ui
from models.photosynthesis import requirements_per_glucose

ui.simulation_page("photosynthesis")

st.subheader("더 알아보기")
with st.expander("포도당 1분자를 만드는 데 필요한 물질"):
    need = requirements_per_glucose()
    st.write(f"탄소 고정반응에 CO2 {need['co2']:g}분자, ATP {need['atp']:g}분자, NADPH "
             f"{need['nadph']:g}분자가 필요합니다. NADPH {need['nadph']:g}분자를 만들 때 "
             f"H2O {need['h2o']:g}분자가 분해되고 O2 {need['o2']:g}분자가 생깁니다.")
with st.expander("제한 요인이란?"):
    st.write("광합성에 필요한 요인 중 가장 부족해서 전체 속도를 정하는 요인입니다. 빛이 약하면 "
             "CO2를 늘려도 속도가 거의 빨라지지 않습니다. 여러 요인이 비슷하게 부족할 때는 "
             "하나로 나누기 어려우므로, 화면의 판정은 참고용입니다.")
with st.expander("심화: 광호흡"):
    st.write("CO2가 적고 O2가 많으면 탄소를 고정하는 효소가 CO2 대신 O2와 반응하기도 합니다. "
             "이를 광호흡이라 하며, 이 시뮬레이션에서는 계산하지 않습니다.")
with st.expander("심화: 효소 반응 속도식"):
    st.write("반응 속도는 기질 농도가 높아질수록 빨라지다가 최대 속도에 가까워집니다. "
             "캘빈회로의 반응에는 온도에 따른 효소 활성도 곱합니다.")
    st.latex(r"v = V_{max}\,\frac{[S]}{K_m + [S]}")
    st.write(f"속도 상수는 모두 {P.ESTIMATE}이며 실제 측정값이 아닙니다.")
    st.dataframe(pd.DataFrame([(p.meaning, p.value, p.unit) for p in P.PHOTO_KINETICS.values()],
                              columns=["뜻", "값", "단위"]), hide_index=True)
