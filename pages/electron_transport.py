import pandas as pd
import streamlit as st

import parameters as P
import ui

T = P.TERMS
st.title("전자전달계 비교")
ui.notice()
st.write("마이토콘드리아와 엽록체는 모두 전자의 에너지로 막 한쪽에 H+를 쌓고, H+가 ATP 합성효소를 "
         "지나 되돌아올 때 ATP를 만듭니다. 이를 화학삼투라고 합니다. 다른 점을 비교해 봅시다.")


def diagram(name: str, top: str, membrane: str, bottom: str, donor: str, acceptor: str,
            pump_up: bool, energy: str) -> str:
    """막을 가운데 두고 H+의 능동수송과 촉진확산을 그린다."""
    def arrow(x: int, up: bool, color: str) -> str:
        a, b = (212, 92) if up else (92, 212)
        d = 12 if up else -12
        return (f'<line x1="{x}" y1="{a}" x2="{x}" y2="{b + d}" stroke="{color}" '
                f'stroke-width="5"/><polygon points="{x},{b} {x - 9},{b + d} {x + 9},{b + d}" '
                f'fill="{color}"/>')

    def text(x: int, y: int, s: str, size: int = 12, weight: int = 400) -> str:
        return (f'<text x="{x}" y="{y}" text-anchor="middle" font-size="{size}" '
                f'font-weight="{weight}" fill="#191919">{s}</text>')

    high, low = "#ffe3a6", "#eef6ff"
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 360 300" role="img" '
        f'aria-label="{name}: H+는 {bottom if pump_up else top}에서 '
        f'{top if pump_up else bottom}(으)로 능동수송된다" '
        f'font-family="sans-serif">'
        f'<rect width="360" height="122" rx="10" fill="{high if pump_up else low}"/>'
        f'<rect y="180" width="360" height="120" rx="10" fill="{low if pump_up else high}"/>'
        f'<rect y="122" width="360" height="58" fill="#e8d3c4"/>'
        + text(180, 22, top + (" · H+ 많음" if pump_up else " · H+ 적음"), 13, 700)
        + text(180, 290, bottom + (" · H+ 적음" if pump_up else " · H+ 많음"), 13, 700)
        + arrow(110, pump_up, "#1668c7") + arrow(268, not pump_up, "#a86400")
        + '<rect x="30" y="132" width="160" height="38" rx="8" fill="#fff" stroke="#1668c7"/>'
        + '<rect x="208" y="132" width="120" height="38" rx="8" fill="#fff" stroke="#a86400"/>'
        + text(110, 148, "전자전달계", 13, 700) + text(110, 163, f"{donor} → {acceptor}", 11)
        + text(268, 155, "ATP 합성효소", 13, 700)
        + text(110, 80 if pump_up else 232, "H+ 능동수송", 12, 700)
        + text(268, 232 if pump_up else 80, "H+ 촉진확산", 12, 700)
        + text(268, 250 if pump_up else 62, "ATP 생성", 12)
        + text(110, 250 if pump_up else 62, energy, 11)
        + text(180, 194 if pump_up else 118, membrane, 11)
        + "</svg>")


a, b = st.columns(2)
with a:
    st.subheader("🔥 마이토콘드리아")
    st.image(diagram("마이토콘드리아", T["intermembrane"], "내막", "바탕질",
                    "NADH·FADH2", "O2", True, "화학에너지(NADH·FADH2)"),
             width="stretch")
with b:
    st.subheader("🌿 엽록체")
    st.image(diagram("엽록체", T["stroma"], T["thylakoid_membrane"], T["lumen"],
                    "H2O", "NADP+", False, "빛에너지"), width="stretch")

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
