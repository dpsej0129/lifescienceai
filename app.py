"""사이트의 시작점. 실행: streamlit run app.py"""
import streamlit as st

st.set_page_config(page_title="세포와 물질대사 AI 시뮬레이션", page_icon="🌱", layout="wide")

st.navigation([
    st.Page("pages/home.py", title="홈", icon="🏠", default=True),
    st.Page("pages/respiration.py", title="세포호흡", icon="🔥"),
    st.Page("pages/photosynthesis.py", title="광합성", icon="🌿"),
    st.Page("pages/compare.py", title="조건 비교", icon="⚖️"),
    st.Page("pages/electron_transport.py", title="전자전달계 비교", icon="⚡"),
    st.Page("pages/lab.py", title="AI 학습실", icon="🧠"),
    st.Page("pages/quiz.py", title="개념 정리와 퀴즈", icon="📝"),
]).run()
