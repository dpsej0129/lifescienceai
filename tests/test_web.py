"""GitHub Pages용 자바스크립트(docs/)가 파이썬과 같은 결과를 내는지 확인한다. Node.js가 필요하다."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

import explainer
import visualization as V
from ml.modes import MODULES, PRESETS
from ml.predict import load_predictor
from tools.export_web import OUTPUT, render

pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="Node.js가 없음")
CASES = [(m, p) for m in MODULES for p in PRESETS[m]]
CHANGES = {"respiration": [(5, "o2", 0), (10, "o2", 60), (10, "rotenone", 1)],
           "photosynthesis": [(5, "light", 0), (10, "light", 800), (12, "co2", 0)]}


def node(jobs):
    done = subprocess.run(["node", str(Path(__file__).with_name("web_check.js"))],
                          input=json.dumps(jobs), capture_output=True, text=True,
                          encoding="utf-8", timeout=60)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def pair(mode, preset, changed):
    """(자바스크립트용 조건, 파이썬용 조건)"""
    changes = CHANGES[mode] if changed else []
    return ({"preset": preset, "tEnd": 20, "dt": 0.5,
             "events": [{"time": t, "key": k, "value": v} for t, k, v in changes]},
            {"preset": preset, "t_end": 20, "dt": 0.5,
             "events": [{"time": t, k: v} for t, k, v in changes]})


def test_exported_data_is_up_to_date():
    assert OUTPUT.read_text(encoding="utf-8") == render(), \
        "python -m tools.export_web 을 다시 실행하세요."


@pytest.mark.parametrize("kind", ["simulate", "predict"])
def test_same_numbers_as_python(kind):
    jobs, expected = [], []
    for mode, preset in CASES:
        run = MODULES[mode].simulate if kind == "simulate" else load_predictor(mode).simulate
        for changed in (False, True):
            js, py = pair(mode, preset, changed)
            jobs.append({"do": kind, "mode": mode, "condition": js})
            expected.append(run(**py))
    for job, got, want in zip(jobs, node(jobs), expected):
        for name in ("amounts", "extents", "env", "external"):
            gap = np.abs(np.array(got[name]) - getattr(want, name).to_numpy()).max()
            assert gap < 2e-3, (job, name, gap)


def test_same_explanation_diagram_and_table():
    jobs, results = [], []
    for mode, preset in CASES:
        r = MODULES[mode].simulate(**pair(mode, preset, True)[1])
        results.append((mode, r))
        jobs.append({"do": "explain", "result": {
            "mode": mode, "times": r.times.tolist(), "dt": r.dt,
            **{k: getattr(r, k).to_numpy().tolist() for k in ("amounts", "extents", "env", "external")}}})
    for (mode, r), steps in zip(results, node(jobs)):
        table = r.reaction_table()
        for k, (sections, svg, rows) in enumerate(steps):
            assert [tuple(s) for s in sections] == explainer.explain(mode, r, k).sections()
            clean = lambda s: re.sub(r"\.0(?=[\" ,])", "", s)  # noqa: E731
            assert clean(svg) == clean(V.cell_diagram(mode, r, k))
            part = table[table["시간(분)"] == f"{r.times[k]:g}~{r.times[k + 1]:g}"]
            assert [row[1:3] for row in rows] == part[["장소", "반응"]].to_numpy().tolist()


@pytest.mark.parametrize("change,word", [
    ({"inputs": {"glucose": -1}}, "포도당"), ({"inputs": {"glucose": ""}}, "숫자"),
    ({"inputs": {"rotenone": 0.5}}, "로테논"), ({"tEnd": 0}, "0보다"), ({"tEnd": 999}, "이하로"),
    ({"dt": 0.7}, "나누어떨어지도록"), ({"dt": 0.01}, "너무 많습니다"), ({"dt": 20}, "절반"),
    ({"events": [{"time": 99, "key": "o2", "value": 0}]}, "사이여야"),
    ({"events": [{"time": "", "key": "o2", "value": 0}]}, "사이여야")])
def test_bad_input_is_explained_in_korean(change, word):
    condition = {"preset": "휴식", "tEnd": 20, "dt": 0.5, **change}
    assert word in node([{"do": "simulate", "mode": "respiration", "condition": condition}])[0]["error"]


def test_same_range_warnings():
    ai = load_predictor("respiration")
    inputs = {"atp": 9.5, "co2": 100}
    want = ai.range_warnings(inputs, "휴식", 60, [{"time": 5, "o2": 0}])
    got = node([{"do": "warnings", "mode": "respiration", "tEnd": ai.t_end, "condition": {
        "preset": "휴식", "inputs": inputs, "tEnd": 60,
        "events": [{"time": 5, "key": "o2", "value": 0}]}}])[0]
    assert len(want) == 3 and got == want
