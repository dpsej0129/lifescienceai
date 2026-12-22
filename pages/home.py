import streamlit as st

import ui
from ml.modes import LABELS

st.title("세포와 물질대사 AI 시뮬레이션")
ui.notice()
st.write("세포호흡과 광합성에서 물질의 양이 어떻게 달라지는지 직접 조건을 바꾸며 살펴봅니다. "
         "고등학교 「세포와 물질대사」를 배우는 학생을 위한 사이트입니다.")

a, b = st.columns(2)
with a.container(border=True):
    st.subheader("🔥 세포호흡")
    st.write("포도당을 분해해 ATP를 얻는 과정입니다. 산소가 부족하거나 전자전달계가 막히면 "
             "무슨 일이 일어날까요?")
    if st.button("세포호흡 시작", type="primary", width="stretch"):
        st.switch_page("pages/respiration.py")
with b.container(border=True):
    st.subheader("🌿 광합성")
    st.write("빛에너지로 포도당을 합성하는 과정입니다. 도중에 빛이나 CO2를 없애면 "
             "캘빈회로의 물질은 어떻게 변할까요?")
    if st.button("광합성 시작", type="primary", width="stretch"):
        st.switch_page("pages/photosynthesis.py")

st.subheader("이 사이트의 두 가지 예측 방법")
a, b = st.columns(2)
a.markdown("**계산 엔진**  \n반응식과 효소 반응 속도식을 미분방정식으로 풉니다. "
           "이 사이트에서 정답으로 삼는 값입니다.")
b.markdown("**AI 예측**  \n계산 엔진이 만든 자료를 배운 신경망이 다음 0.5분의 반응량을 예측하고, "
           "그 예측을 이어 갑니다. 엔진과 조금 다를 수 있습니다.")
for mode in LABELS:
    model, message = ui.predictor_for(mode)
    if model is None:
        st.info(f"{LABELS[mode]}: 학습된 AI 모델이 없어 계산 엔진으로 작동합니다. ({message})")

st.subheader("더 살펴보기")
st.page_link("pages/compare.py", label="조건 비교: 두 조건의 그래프를 나란히 보기", icon="⚖️")
st.page_link("pages/electron_transport.py", label="전자전달계 비교: 마이토콘드리아와 엽록체",
             icon="⚡")
st.page_link("pages/lab.py", label="AI 학습실: 신경망을 직접 학습시켜 보기", icon="🧠")
st.page_link("pages/quiz.py", label="개념 정리와 퀴즈", icon="📝")
