"""그래프와 세포 소기관 그림."""
from __future__ import annotations

from html import escape

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import parameters as P
from ml.modes import INPUTS, MODULES
from models.engine import SimulationResult

INK, MUTED, GRID = "#191919", "#5f5f5f", "#e6e6e6"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")

# 물질마다 색과 선 모양을 고정한다. 어떤 물질을 골라도 같은 모습으로 보인다.
STYLE = {
    "glucose": (BLUE, "solid"), "pyruvate": (VIOLET, "solid"), "lactate": (ORANGE, "solid"),
    "o2": (AQUA, "solid"), "co2": (GREEN, "solid"), "h2o": (BLUE, "dot"),
    "atp": (RED, "solid"), "adp": (RED, "dash"), "pi": (VIOLET, "dot"),
    "nadh": (MAGENTA, "solid"), "nad": (MAGENTA, "dash"),
    "fadh2": (YELLOW, "solid"), "fad": (YELLOW, "dash"), "acetyl_coa": (GREEN, "dash"),
    "nadph": (MAGENTA, "solid"), "nadp": (MAGENTA, "dash"),
    "rubp": (BLUE, "solid"), "pga": (ORANGE, "solid"), "g3p": (YELLOW, "solid"),
}
# 양의 크기가 크게 다르므로 그래프를 나누어 그린다. (제목, 물질)
GROUPS = {
    "respiration": [
        ("영양소와 기체", ["glucose", "pyruvate", "lactate", "o2", "co2"]),
        ("ATP", ["atp", "adp", "pi"]),
        ("전자 운반체", ["nad", "nadh", "fad", "fadh2", "acetyl_coa"])],
    "photosynthesis": [
        ("기체와 포도당", ["co2", "o2", "glucose", "h2o"]),
        ("캘빈회로의 물질", ["rubp", "pga", "g3p"]),
        ("ATP와 NADPH", ["atp", "adp", "pi", "nadp", "nadph"])],
}
DEFAULT_SHOWN = {
    "respiration": ["glucose", "lactate", "o2", "co2", "atp", "adp", "nad", "nadh"],
    "photosynthesis": ["co2", "o2", "glucose", "rubp", "pga", "g3p", "atp", "nadph"],
}
CONFIG = {"displayModeBar": False}


def label(mode: str, key: str) -> str:
    if key in INPUTS[mode]:
        return INPUTS[mode][key].label
    return {"acetyl_coa": "아세틸 CoA", "glucose": "포도당"}[key]


def layout(figure: go.Figure, title: str, height: int = 330) -> go.Figure:
    figure.update_layout(
        title={"text": title, "font": {"size": 16, "color": INK}, "x": 0, "xanchor": "left"},
        height=height, margin={"l": 8, "r": 12, "t": 48, "b": 8},
        paper_bgcolor="white", plot_bgcolor="white", font={"color": MUTED, "size": 13},
        hovermode="x unified", dragmode=False,
        legend={"orientation": "h", "y": -0.13, "x": 0, "yanchor": "top"})
    figure.update_xaxes(showgrid=False, linecolor=GRID, fixedrange=True, automargin=True)
    figure.update_yaxes(gridcolor=GRID, zeroline=False, rangemode="tozero",
                        fixedrange=True, automargin=True)
    return figure


def amount_figures(mode: str, table: pd.DataFrame, shown: list[str],
                   now: float | None = None,
                   ranges: dict[str, float] | None = None) -> list[go.Figure]:
    """고른 물질의 시간에 따른 변화. now는 세로선, ranges는 그래프별 세로축 최댓값."""
    figures = []
    for title, members in GROUPS[mode]:
        chosen = [k for k in members if k in shown]
        if not chosen:
            continue
        figure = go.Figure()
        for key in chosen:
            color, dash = STYLE[key]
            figure.add_scatter(
                x=table.index, y=table[key], name=label(mode, key), mode="lines",
                line={"color": color, "dash": dash, "width": 2.5}, showlegend=True,
                hovertemplate="%{y:.3g} mmol")
        layout(figure, title)
        figure.update_xaxes(ticksuffix="분")
        figure.update_yaxes(title="물질량(mmol)")
        if ranges:
            figure.update_yaxes(range=[0, ranges[title] * 1.05 or 1])
        if now is not None:
            figure.add_vline(x=now, line={"color": INK, "width": 1.5})
        figures.append(figure)
    return figures


def group_maximum(mode: str, tables: list[pd.DataFrame], shown: list[str]) -> dict[str, float]:
    return {title: max((float(t[k].max()) for t in tables for k in members if k in shown),
                       default=0.0) for title, members in GROUPS[mode]}


def comparison_figure(mode: str, ai: pd.DataFrame, engine: pd.DataFrame,
                      shown: list[str]) -> go.Figure:
    """물질마다 작은 그래프를 하나씩 그려 AI와 계산 엔진을 비교한다."""
    figure = make_subplots(rows=len(shown), cols=1, shared_xaxes=True,
                           vertical_spacing=min(0.05, 0.3 / max(len(shown), 1)),
                           subplot_titles=[f"{label(mode, k)} (mmol)" for k in shown])
    for row, key in enumerate(shown, start=1):
        for table, name, color, dash in ((engine, "계산 엔진", ORANGE, "solid"),
                                         (ai, "AI 예측", BLUE, "dash")):
            figure.add_scatter(x=table.index, y=table[key], name=name, mode="lines",
                               line={"color": color, "dash": dash, "width": 2.5},
                               legendgroup=name, showlegend=row == 1, row=row, col=1,
                               hovertemplate="%{y:.3g} mmol")
    layout(figure, "AI 예측과 계산 엔진 비교", 110 + 135 * len(shown))
    figure.update_layout(title={"y": 1, "yanchor": "top", "pad": {"t": 12}},
                         margin={"t": 100}, legend={
        "y": 1 + 28 / (10 + 135 * len(shown)), "yanchor": "bottom"})
    figure.update_xaxes(ticksuffix="분", row=len(shown), col=1)
    return figure


def loss_figure(history: list[dict]) -> go.Figure:
    figure = go.Figure()
    epochs = [h["epoch"] for h in history]
    for key, name, color, dash in (("train_one_step", "학습 손실", BLUE, "solid"),
                                   ("validation_one_step", "검증 손실", ORANGE, "dash")):
        figure.add_scatter(x=epochs, y=[h[key] for h in history], name=name,
                           mode="lines+markers", line={"color": color, "dash": dash, "width": 2.5},
                           hovertemplate="%{y:.4f}")
    layout(figure, "학습 횟수에 따른 손실", 320)
    figure.update_xaxes(ticksuffix="회")
    figure.update_yaxes(title="손실")
    return figure


# ---------------------------------------------------------------------------
# 세포 소기관 그림(SVG). 휴대폰에서도 글자가 보이도록 세로로 긴 모양을 쓴다.
# ---------------------------------------------------------------------------
# 이 속도(mmol/min) 이상이면 "활발"로 칠한다. 화면 표시용 기준이다.
ACTIVE_RATE = {
    "glycolysis": 0.05, "lactate_fermentation": 0.3, "pyruvate_transport": 0.1,
    "pyruvate_oxidation": 0.1, "tca": 0.1, "etc_nadh": 0.5, "etc_fadh2": 0.1,
    "atp_synthase": 1.0, "photolysis": 0.3, "noncyclic_flow": 0.3, "cyclic_flow": 0.3,
    "photophosphorylation": 1.5, "carbon_fixation": 0.4, "reduction": 0.8,
    "regeneration": 0.15, "glucose_synthesis": 0.05,
}
_LEVELS = {"high": ("#ffdc8a", "#a86400", "활발"), "low": ("#fff6de", "#b99a5b", "느림"),
           "off": ("#f1f1f1", "#a0a0a0", "거의 멈춤")}


def activity(reaction: str, rate: float) -> str:
    reference = ACTIVE_RATE[reaction]
    return "high" if rate >= reference else "low" if rate >= reference * 0.05 else "off"


def _box(x: int, y: int, w: int, h: int, title: str, detail: str, level: str) -> str:
    fill, stroke, state = _LEVELS[level]
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="{2.5 if level == "high" else 1}"/>'
            f'<text x="{x + w / 2}" y="{y + 18}" text-anchor="middle" font-size="13" '
            f'font-weight="700" fill="{INK}">{escape(title)}</text>'
            f'<text x="{x + w / 2}" y="{y + 34}" text-anchor="middle" font-size="11" '
            f'fill="{INK}">{escape(detail)} · {state}</text>')


def _arrow(x1: float, y1: float, x2: float, y2: float, level: str, text: str = "",
           tx: float | None = None, ty: float | None = None, anchor: str = "start") -> str:
    """가로 또는 세로 화살표."""
    color = {"high": "#1668c7", "low": "#7fa9d8", "off": "#cfcfcf"}[level]
    width = {"high": 4, "low": 2, "off": 1.5}[level]
    dx, dy = (x2 > x1) - (x2 < x1), (y2 > y1) - (y2 < y1)
    bx, by = x2 - 9 * dx, y2 - 9 * dy
    head = (f"{x2},{y2} {bx - 6 * dy},{by - 6 * dx} {bx + 6 * dy},{by + 6 * dx}")
    svg = (f'<line x1="{x1}" y1="{y1}" x2="{bx}" y2="{by}" stroke="{color}" '
           f'stroke-width="{width}"/><polygon points="{head}" fill="{color}"/>')
    if text:
        svg += (f'<text x="{tx}" y="{ty}" font-size="11" fill="{INK}" '
                f'text-anchor="{anchor}">{escape(text)}</text>')
    return svg


def _text(x: float, y: float, text: str, size: int = 12, anchor: str = "start",
          weight: int = 400) -> str:
    return (f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" '
            f'font-weight="{weight}" fill="{INK}">{escape(text)}</text>')


def cell_diagram(mode: str, result: SimulationResult, step: int) -> str:
    """step번째 시간 간격의 활발한 장소와 물질 이동을 그린다."""
    rates = result.extents.iloc[step] / result.dt
    lv = {r: activity(r, rates[r]) for r in ACTIVE_RATE if r in rates}
    T = P.TERMS
    if mode == "respiration":
        body, height = _mitochondrion(lv, T), 470
        name = "세포질과 마이토콘드리아"
    else:
        body, height = _chloroplast(lv, T, result.env["light"].iloc[step] > 0), 470
        name = "엽록체"
    active = [r.name for r in result.network.reactions if lv.get(r.id) == "high"]
    alt = f"{name} 그림. 활발한 반응: {', '.join(active) or '없음'}"
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 360 {height}" role="img" '
            f'aria-label="{escape(alt)}" '
            f'font-family="sans-serif">{body}</svg>')


def _mitochondrion(lv: dict[str, str], T: dict[str, str]) -> str:
    etc = max((lv["etc_nadh"], lv["etc_fadh2"]), key=["off", "low", "high"].index)
    return "".join([
        '<rect x="1" y="1" width="358" height="468" rx="14" fill="#eef6ff" stroke="#b7cbe0"/>',
        _text(12, 20, T["cytosol"], 13, weight=700),
        _text(12, 53, "포도당", 12, weight=700),
        _arrow(52, 49, 82, 49, lv["glycolysis"]),
        _box(84, 28, 134, 42, T["glycolysis"], "ATP·NADH", lv["glycolysis"]),
        _arrow(150, 70, 150, 104, lv["glycolysis"]),
        _text(107, 120, "피루브산", 12, weight=700),
        _arrow(170, 115, 226, 115, lv["lactate_fermentation"]),
        _box(228, 94, 124, 42, T["lactate_fermentation"], "NAD+ 재생",
             lv["lactate_fermentation"]),
        # 마이토콘드리아: 외막, 막 사이 공간, 내막, 바탕질
        '<rect x="8" y="150" width="344" height="312" rx="38" fill="#fde5d6" '
        'stroke="#c0713f" stroke-width="2"/>',
        _text(200, 167, T["mitochondria"], 12, weight=700),
        '<rect x="22" y="174" width="316" height="196" rx="26" fill="#fff" '
        'stroke="#c0713f" stroke-width="4"/>',
        _text(36, 194, "바탕질", 12, weight=700),
        _arrow(130, 126, 130, 204, lv["pyruvate_transport"]),
        _box(40, 206, 134, 42, T["pyruvate_oxidation"], "CO2·NADH",
             lv["pyruvate_oxidation"]),
        _arrow(174, 227, 198, 227, lv["tca"]),
        _box(200, 206, 128, 42, T["tca"], "CO2·NADH", lv["tca"]),
        _text(186, 264, "아세틸 CoA", 11, "middle"),
        _arrow(90, 250, 90, 346, lv["etc_nadh"], "NADH·FADH2의 전자", 98, 300),
        _text(261, 340, "ATP 생성", 11, "middle"),
        # 내막에 걸친 전자전달계와 ATP 합성효소
        _box(34, 349, 150, 42, "전자전달계", "O2 → H2O", etc),
        _box(196, 349, 130, 42, "ATP 합성효소", T["chemiosmosis"], lv["atp_synthase"]),
        _arrow(110, 393, 110, 424, etc, "H+ 능동수송", 102, 412, "end"),
        _arrow(262, 424, 262, 393, lv["atp_synthase"], "H+ 촉진확산", 270, 412),
        _text(186, 408, "내막", 11, "middle"),
        _text(180, 440, f"{T['intermembrane']} (H+ 농도 높음)", 12, "middle", 700),
        _text(180, 456, "외막", 11, "middle"),
    ])


def _chloroplast(lv: dict[str, str], T: dict[str, str], light: bool) -> str:
    sun = "#f2a600" if light else "#bdbdbd"
    return "".join([
        '<rect x="1" y="1" width="358" height="468" rx="40" fill="#e9f7e6" '
        'stroke="#4b8b3b" stroke-width="2.5"/>',
        _text(180, 22, T["chloroplast"], 13, "middle", 700),
        f'<circle cx="42" cy="48" r="13" fill="{sun}"/>',
        _text(62, 53, "빛 있음" if light else "빛 없음", 12, weight=700),
        # 타이라코이드
        '<rect x="14" y="88" width="332" height="132" rx="24" fill="#cfe9c5" '
        'stroke="#3b7a2c" stroke-width="4"/>',
        _text(180, 80, f"{T['thylakoid_membrane']} ({T['light_reaction']})", 12, "middle", 700),
        _text(180, 112, f"{T['lumen']} (H+ 농도 높음)", 12, "middle", 700),
        _text(72, 190, "H2O → O2 + H+", 11, "middle"),
        _text(184, 176, "순환 전자 흐름", 11, "middle"),
        _text(184, 190, _LEVELS[lv["cyclic_flow"]][2], 11, "middle"),
        # 타이라코이드 막에 걸친 광계와 ATP 합성효소
        _box(22, 199, 100, 42, "광계 II", "광분해", lv["photolysis"]),
        _arrow(122, 220, 134, 220, lv["noncyclic_flow"]),
        _box(136, 199, 96, 42, "광계 I", "NADPH", lv["noncyclic_flow"]),
        _box(242, 199, 98, 42, "ATP 합성효소", "ATP", lv["photophosphorylation"]),
        _arrow(292, 140, 292, 197, lv["photophosphorylation"], "H+ 촉진확산", 284, 156, "end"),
        _arrow(184, 243, 184, 263, lv["noncyclic_flow"], "NADPH", 176, 257, "end"),
        _arrow(292, 243, 292, 263, lv["photophosphorylation"], "ATP", 300, 257),
        # 캘빈회로
        _text(20, 258, T["stroma"], 13, weight=700),
        '<rect x="14" y="264" width="332" height="150" rx="18" fill="#fff" stroke="#9cc48f"/>',
        _text(180, 282, T["calvin_cycle"], 12, "middle", 700),
        _box(24, 292, 118, 42, T["carbon_fixation"], "CO2 사용", lv["carbon_fixation"]),
        _arrow(142, 313, 206, 313, lv["reduction"], "3-PG", 172, 304, "middle"),
        _box(208, 292, 130, 42, T["reduction"], "ATP·NADPH", lv["reduction"]),
        _arrow(272, 334, 272, 362, lv["reduction"], "G3P", 280, 353),
        _box(200, 364, 138, 42, T["regeneration"], "ATP 사용", lv["regeneration"]),
        _arrow(200, 385, 84, 385, lv["regeneration"], "RuBP", 142, 402, "middle"),
        _arrow(84, 385, 84, 336, lv["regeneration"]),
        _arrow(330, 407, 330, 444, lv["glucose_synthesis"]),
        _text(318, 440, "G3P → 엽록체 밖에서 포도당 합성", 12, "end", 700),
    ])


def membrane_diagram(name: str, top: str, membrane: str, bottom: str, donor: str,
                     acceptor: str,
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


def electron_transport_diagram(mode: str) -> str:
    T = P.TERMS
    if mode == "respiration":
        return membrane_diagram("마이토콘드리아", T["intermembrane"], "내막", "바탕질",
                                "NADH·FADH2", "O2", True, "화학에너지(NADH·FADH2)")
    return membrane_diagram("엽록체", T["stroma"], T["thylakoid_membrane"], T["lumen"],
                            "H2O", "NADP+", False, "빛에너지")
