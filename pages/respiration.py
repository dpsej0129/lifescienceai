import pandas as pd
import streamlit as st

import parameters as P
import ui
from models.respiration import atp_yield_per_glucose

ui.simulation_page("respiration")

st.subheader("더 알아보기")
with st.expander("포도당 1분자가 만드는 ATP"):
    y = atp_yield_per_glucose()
    st.write(f"해당과 TCA 회로의 기질수준 인산화로 {y['substrate_atp']:g}, 산화적 인산화로 "
             f"{y['nadh'] * P.ATP_PER_NADH + y['fadh2'] * P.ATP_PER_FADH2:g}, "
             f"모두 약 {y['substrate_atp'] + y['nadh'] * P.ATP_PER_NADH + y['fadh2'] * P.ATP_PER_FADH2:g}"
             f" ATP입니다. NADH 1분자를 {P.ATP_PER_NADH:g} ATP, FADH2 1분자를 "
             f"{P.ATP_PER_FADH2:g} ATP로 환산한 값입니다.")
with st.expander("발효의 의의와 효모의 알코올 발효(비교 자료)"):
    st.write("발효에서 ATP는 해당에서만 포도당 1분자당 2분자 생깁니다. 발효의 의의는 ATP 생성이 "
             "아니라 **NAD+의 재생**입니다. NAD+가 있어야 해당이 계속될 수 있습니다.")
    st.table(pd.DataFrame({
        "사람의 근육 세포: 젖산 발효": ["피루브산 → 젖산", "피루브산", "없음", "2"],
        "효모: 알코올 발효": ["피루브산 → 아세트알데하이드 + CO2, 아세트알데하이드 → 에탄올",
                       "아세트알데하이드", "피루브산 1분자당 1분자", "2"]},
        index=["반응", "NADH의 전자를 받는 물질", "CO2 발생", "포도당 1분자당 ATP"]))
    st.caption("알코올 발효는 비교를 위한 자료이며 사람의 세포에서는 일어나지 않습니다. "
               "위 시뮬레이션은 젖산 발효만 계산합니다.")
with st.expander("심화: 효소 반응 속도식"):
    st.write("반응 속도는 기질 농도가 높아질수록 빨라지다가 최대 속도에 가까워집니다.")
    st.latex(r"v = V_{max}\,\frac{[S]}{K_m + [S]}")
    st.write("기질이 여러 가지이면 같은 꼴의 비율을 곱합니다. 속도 상수는 모두 "
             f"{P.ESTIMATE}이며 실제 측정값이 아닙니다.")
    st.dataframe(pd.DataFrame([(p.meaning, p.value, p.unit) for p in P.RESP_KINETICS.values()],
                              columns=["뜻", "값", "단위"]), hide_index=True)
