"""사이트 화면, 해설, 그림, 퀴즈 테스트."""
from pathlib import Path
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

import explainer
import parameters as P
import ui
import visualization as V
from ml.modes import MODULES, PRESETS
from models.engine import InputError
from quiz_data import QUESTIONS

ROOT = Path(__file__).resolve().parent.parent
CASES = [(m, p) for m in MODULES for p in PRESETS[m]]


def open_page(name: str) -> AppTest:
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    if name != "home":
        app.switch_page(f"pages/{name}.py").run()
    assert not app.exception
    return app


@pytest.mark.parametrize("name", ["home", "respiration", "photosynthesis", "compare",
                                  "electron_transport", "lab", "quiz"])
def test_page_opens_with_notice(name):
    app = open_page(name)
    assert any(P.MODEL_NOTICE in c.value for c in app.caption)
    assert not app.error


@pytest.mark.parametrize("mode,preset", CASES)
def test_run_every_preset(mode, preset):
    app = open_page(mode)
    app.pills(key=f"{mode}_preset").set_value(preset).run()
    app.radio(key=f"{mode}_method").set_value("계산 엔진")
    submit(app).run()
    assert not app.exception and not app.error
    assert any(f"표시 중:** {preset}" in m.value and "계산 엔진" in m.value
               for m in app.markdown)


def submit(app):
    return next(b for b in app.button if b.label == "실행").click()


def test_bad_input_is_explained_in_korean():
    app = open_page("respiration")
    app.number_input(key="respiration_휴식_glucose").set_value(-5.0)
    submit(app).run()
    assert not app.exception
    assert "포도당" in app.error[0].value and "사이로" in app.error[0].value


@pytest.mark.parametrize("t_end,dt", [(0.0, 0.5), (30.0, 0.0), (30.0, -1.0), (1000.0, 0.5),
                                      (30.0, 0.7), (30.0, 0.01), (1.0, 1.0)])
def test_bad_time_is_explained(t_end, dt):
    app = open_page("photosynthesis")
    app.number_input(key="photosynthesis_t_end").set_value(t_end)
    app.number_input(key="photosynthesis_dt").set_value(dt)
    submit(app).run()
    assert not app.exception and len(app.error) == 1


def test_blank_input_is_explained():
    with pytest.raises(InputError, match="입력해 주세요"):
        ui.check_size(None, 0.5)
    with pytest.raises(InputError, match="포도당"):
        ui.fill_blank("respiration", {"glucose": None})


def test_change_light_midway():
    app = open_page("photosynthesis")
    app.selectbox(key="photosynthesis_what0").set_value("light")
    submit(app).run()
    assert not app.exception and not app.error
    assert any("5분에 빛의 세기 → 0" in m.value for m in app.markdown)
    app.select_slider(key="photosynthesis_step").set_value(12).run()
    assert any("빛이 없어" in m.value for m in app.markdown)
    assert app.metric[0].value == "빛의 세기"


def test_play_moves_slider():
    app = open_page("respiration")
    app.button(key="respiration_play").click().run()
    assert not app.exception
    assert app.session_state["respiration_step"] > 1


def test_short_run_after_long_one():
    app = open_page("respiration")
    app.select_slider(key="respiration_step").set_value(60).run()
    app.number_input(key="respiration_t_end").set_value(5.0)
    submit(app).run()
    assert not app.exception and not app.error


def test_compare_both_modes():
    app = open_page("compare")
    app.radio(key="compare_mode").set_value("photosynthesis").run()
    assert not app.exception and not app.error
    app.number_input(key="compare_photosynthesis_A_맑은 낮_light").set_value(9999.0).run()
    assert "빛의 세기" in app.error[0].value


def test_lab_trains_and_applies_only_to_session():
    before = {p.name: p.read_bytes() for p in (ROOT / "saved_models").glob("*.pt")}
    app = open_page("lab")
    app.slider(key="lab_count").set_value(20)
    app.slider(key="lab_epochs").set_value(5)
    next(b for b in app.button if b.label == "데이터 생성").click().run()
    next(b for b in app.button if b.label == "학습 시작").click().run()
    app.session_state["lab_job"].thread.join(60)
    app.run()
    assert not app.exception and not app.error
    assert len(app.session_state["lab_job"].history) == 5
    app.button(key="trained_apply").click().run()
    assert not app.exception
    assert "respiration" in app.session_state["own_models"]
    app.switch_page("pages/respiration.py").run()
    assert not app.exception
    assert any("내 모델" in i.value for i in app.info)
    app.radio(key="respiration_method").set_value("둘 다 비교")
    submit(app).run()
    assert not app.exception and not app.error
    assert before == {p.name: p.read_bytes() for p in (ROOT / "saved_models").glob("*.pt")}


def test_quiz_feedback():
    app = open_page("quiz")
    for i, q in enumerate(QUESTIONS, start=1):
        app.radio(key=f"quiz_answer_{i}").set_value(q.answer).run()
        app.button(key=f"quiz_check_{i}").click().run()
    assert not app.exception
    assert app.metric[-1].value == f"{len(QUESTIONS)} / {len(QUESTIONS)}"
    app.radio(key="quiz_answer_1").set_value(3).run()
    app.button(key="quiz_check_1").click().run()
    assert "정답은" in app.error[0].value


def test_quiz_graphs_support_answers():
    """그래프 문제의 정답이 계산 결과와 맞는지 확인한다."""
    tables = []
    for q in QUESTIONS:
        if q.graph:
            g = q.graph
            module = MODULES[g.mode]
            result = module.simulate(preset=g.preset, t_end=g.t_end, dt=0.5,
                                     events=[dict(e) for e in g.events])
            tables.append(module.observed_amounts(result))
    no_o2, dark, no_co2 = tables
    assert no_o2.nadh.loc[15] > no_o2.nadh.loc[9.5] and no_o2.lactate.loc[15] > no_o2.lactate.loc[9.5]
    assert dark.pga.loc[6] > dark.pga.loc[5] and dark.rubp.loc[6] < dark.rubp.loc[5]
    assert no_co2.rubp.loc[6] > no_co2.rubp.loc[5] and no_co2.pga.loc[6] < no_co2.pga.loc[5]


@pytest.mark.parametrize("mode,preset", CASES)
def test_explanation_and_diagram_at_every_step(mode, preset):
    result = MODULES[mode].simulate(preset=preset, t_end=20, dt=0.5)
    for step in range(len(result.extents)):
        for title, body in explainer.explain(mode, result, step).sections():
            assert body and "nan" not in body
        assert V.cell_diagram(mode, result, step).startswith("<svg")


def test_explanation_uses_displayed_numbers():
    result = MODULES["respiration"].simulate(preset="산소 부족", t_end=20, dt=0.5)
    text = explainer.explain("respiration", result, 20).text()
    assert f"{result.extents.lactate_fermentation.iloc[20]:.2f}" in text
    assert "NAD+를 재생" in text


def test_every_site_substance_has_style():
    for mode, module in MODULES.items():
        shown = {k for _, group in V.GROUPS[mode] for k in group}
        assert shown == set(module.observed_amounts(module.simulate(t_end=1, dt=0.5)))
        assert shown <= set(V.STYLE)


def fake_client(text, stop="end_turn"):
    reply = SimpleNamespace(content=[SimpleNamespace(type="text", text=text)], stop_reason=stop)
    create = lambda **_: reply  # noqa: E731
    return SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=create)))


FACTS = explainer.Explanation("O2가 1.25 mmol 있습니다.", "NADH가 쌓입니다.", "감소", "개념")


def test_llm_accepts_given_numbers():
    text = "O2가 1.25 mmol 남아 FADH2와 3-PG는 그대로입니다."
    assert explainer.llm_explain("respiration", FACTS, "k", fake_client(text)) == text


@pytest.mark.parametrize("text,stop", [
    ("O2가 1.5 mmol 남았습니다.", "end_turn"), ("절반으로 줄었습니다.", "end_turn"),
    ("두 배가 됩니다.", "end_turn"), ("", "end_turn"), ("O2가 줄어", "max_tokens"),
    ("거절", "refusal")])
def test_llm_rejects_new_numbers_and_broken_answers(text, stop):
    with pytest.raises(explainer.LLMError):
        explainer.llm_explain("respiration", FACTS, "k", fake_client(text, stop))
