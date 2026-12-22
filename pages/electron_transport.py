import pandas as pd
import streamlit as st

import parameters as P
import ui
import visualization as V

T = P.TERMS
st.title("전자전달계 비교")
ui.notice()
st.write("마이토콘드리아와 엽록체는 모두 전자의 에너지로 막 한쪽에 H+를 쌓고, H+가 ATP 합성효소를 "
         "지나 되돌아올 때 ATP를 만듭니다. 이를 화학삼투라고 합니다. 다른 점을 비교해 봅시다.")


a, b = st.columns(2)
with a:
    st.subheader("🔥 마이토콘드리아")
    st.image(V.electron_transport_diagram("respiration"), width="stretch")
with b:
    st.subheader("🌿 엽록체")
    st.image(V.electron_transport_diagram("photosynthesis"), width="stretch")

st.subheader("한눈에 비교")
st.table(pd.DataFrame({
    "마이토콘드리아": ["유기물의 화학에너지", "NADH, FADH2", "O2 (H2O가 됨)",
                f"바탕질 → {T['intermembrane']}", f"{T['intermembrane']} → 바탕질",
                f"{T['inner_membrane']}의 바탕질 쪽", T["oxphos"]],
    "엽록체(비순환 전자 흐름)": ["빛에너지", "H2O (O2가 됨)", "NADP+ (NADPH가 됨)",
                       f"{T['stroma']} → {T['lumen']}", f"{T['lumen']} → {T['stroma']}",
                       f"{T['thylakoid_membrane']}의 스트로마 쪽", T["photophosphorylation"]]},
    index=["에너지의 근원", "전자 공여체", "최종 전자 수용체", "H+ 능동수송 방향",
           "ATP 합성효소를 지나는 방향", "ATP 합성 장소", "ATP 합성 방식"]))

st.subheader("공통점")
st.markdown("- 전자가 전자전달계를 지나며 내놓는 에너지로 H+를 능동수송합니다.\n"
            "- 막을 사이에 둔 H+의 농도 차이가 ATP 합성의 직접적인 에너지원입니다.\n"
            "- H+는 ATP 합성효소를 통해 촉진확산합니다.")
st.info("순환 전자 흐름에서는 광계 I에서 나온 전자가 다시 광계 I로 돌아옵니다. 그래서 외부의 전자 "
        "공여체와 최종 전자 수용체가 없고, O2와 NADPH는 생기지 않으며 ATP만 만들어집니다.")
