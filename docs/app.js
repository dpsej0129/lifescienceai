// 화면. 주소의 # 뒤 이름에 따라 페이지를 그린다.
"use strict";
const T = D.terms, AI = "AI 예측", ENGINE = "계산 엔진", BOTH = "둘 다 비교";
const page = document.getElementById("page");
const nets = {}, ownNets = {}, lab = {}, forms = {};
for (const mode of Object.keys(D.modes)) nets[mode] = loadNet(mode);
const netFor = (mode) => ownNets[mode] || nets[mode];
let player = null;

/** 요소 만들기: h("p", {class: "muted"}, "글", 다른요소) */
function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "svg") el.innerHTML = v;  // 이 사이트가 만든 그림만 넣는다.
    else if (["value", "checked", "disabled"].includes(k)) el[k] = v;
    else if (v !== undefined && v !== null) el.setAttribute(k, v);
  }
  el.append(...children.flat(3).filter((c) => c !== null && c !== undefined && c !== false));
  return el;
}
const p = (...c) => h("p", {}, ...c), muted = (...c) => h("p", { class: "muted" }, ...c);
const note = (kind, ...c) => h("div", { class: `box ${kind}`, role: kind === "bad" ? "alert" : null }, ...c);
const heading = (title) => [h("h1", {}, title), muted(`⚠️ ${D.notice}`)];
const fold = (title, ...c) => h("details", {}, h("summary", {}, title), ...c);
const bullets = (...items) => h("ul", {}, items.map((i) => h("li", {}, i)));
const table = (head, rows, wide) => h("div", { class: "scroll" }, h("table", { class: wide ? "wide" : "" },
  h("thead", {}, h("tr", {}, head.map((c) => h("th", {}, c)))),
  h("tbody", {}, rows.map((r) => h("tr", {}, r.map((c) => h("td", { class: typeof c === "number" ? "num" : "" },
    typeof c === "number" ? c.toFixed(3) : c)))))));
const select = (label, options, value, onchange) => h("label", { class: "field" }, label,
  h("select", { onchange: (e) => onchange(e.target.value) }, options.map(([v, t]) => {
    const o = h("option", { value: v }, t); o.selected = v === value; return o; })));
const radios = (legend, name, options, value, onchange) => h("fieldset", { class: "choices" }, h("legend", {}, legend),
  options.map(([v, t]) => h("label", {}, h("input", { type: "radio", name, checked: v === value, onchange: () => onchange(v) }), t)));
function numberField(label, value, onchange) {
  return h("label", { class: "field" }, label, h("input", { type: "number", step: "any", inputmode: "decimal", value, oninput: (e) => onchange(e.target.value) }));
}
const inputName = (mode, key) => { const s = D.modes[mode].inputs[key]; return `${s.label} (${s.unit}, ${g(s.low)}~${g(s.high)})`; };
function inputField(mode, key, values) {
  if (key === "rotenone") return h("label", { class: "field" }, h("input", { type: "checkbox", checked: Number(values[key]) === 1,
    onchange: (e) => (values[key] = e.target.checked ? 1 : 0) }), "로테논 처리(전자전달 억제)");
  return numberField(inputName(mode, key), values[key], (v) => (values[key] = v));
}
function download(name, text, type = "text/csv") {
  const url = URL.createObjectURL(new Blob([type === "text/csv" ? "\ufeff" + text : text], { type }));
  h("a", { href: url, download: name }).click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
const csv = (rows) => rows.map((r) => r.map((c) => (/[",\n]/.test(c) ? `"${String(c).replaceAll('"', '""')}"` : c)).join(",")).join("\r\n");

// ---------------------------------------------------------------- 그래프
const DASH = { solid: "", dash: "7 5", dot: "2 4" };
function ticks(max, count) {
  const raw = max / count, power = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((v) => v * power).find((v) => v >= raw * 0.999);
  return Array.from({ length: Math.floor(max / step + 1e-9) + 1 }, (_, i) => Number((i * step).toPrecision(10)));
}

/** 선 그래프. lines: [{name, color, dash, values}], x: 가로축 값 */
function chart({ title, x, lines, unit = "mmol", xUnit = "분", max, height = 250, legend = true, digits = 3 }) {
  const svg = h("div"), tip = h("div", { class: "tip", hidden: "" });
  const top = max ?? Math.max(...lines.flatMap((l) => l.values));
  const yMax = (top > 0 ? top : 1) * 1.05, x0 = x[0], x1 = x.length > 1 ? x[x.length - 1] : x0 + 1;
  const box = h("div", { class: "chart" }, h("h3", {}, title),
    legend && h("div", { class: "legend" }, lines.map((l) => h("span", {}, h("span", { svg: `<svg viewBox="0 0 26 10" aria-hidden="true"><line x1="0" y1="5" x2="26" y2="5" stroke="${l.color}" stroke-width="3" stroke-dasharray="${DASH[l.dash]}"/></svg>` }), l.name))),
    svg, tip);
  let W = 0, cursor = null;
  const L = 46, R = 20, B = 26, Y0 = 10, px = (v) => L + (W - L - R) * (v - x0) / (x1 - x0), py = (v) => Y0 + (height - Y0 - B) * (1 - v / yMax);
  const draw = () => {
    const width = Math.round(box.clientWidth);
    if (!width || width === W) return;
    W = width;
    const grid = ticks(yMax, 4).map((v) => `<line x1="${L}" x2="${W - R}" y1="${py(v)}" y2="${py(v)}" stroke="#e6e6e6"/><text x="${L - 6}" y="${py(v) + 4}" text-anchor="end">${g(v)}</text>`).join("");
    const below = ticks(x1 - x0, Math.min(6, W / 70)).map((v) => v + x0).filter((v) => xUnit !== "회" || Number.isInteger(v))
      .map((v) => `<text x="${px(v)}" y="${height - 6}" text-anchor="middle">${g(v)}${xUnit}</text>`).join("");
    const paths = lines.map((l) => `<polyline fill="none" stroke="${l.color}" stroke-width="2.5" stroke-linejoin="round" stroke-dasharray="${DASH[l.dash]}" points="${l.values.map((v, i) => `${px(x[i]).toFixed(1)},${py(v).toFixed(1)}`).join(" ")}"/>` +
      (x.length === 1 ? `<circle cx="${px(x[0])}" cy="${py(l.values[0])}" r="4" fill="${l.color}"/>` : "")).join("");
    svg.innerHTML = `<svg viewBox="0 0 ${W} ${height}" height="${height}" role="img" aria-label="${title} 그래프: ${lines.map((l) => l.name).join(", ")}" font-size="12" fill="#5f5f5f">${grid}${below}${paths}` +
      `<line class="now" y1="${Y0}" y2="${height - B}" stroke="#191919" stroke-width="1.5" visibility="hidden"/><line class="hover" y1="${Y0}" y2="${height - B}" stroke="#8a8a8a" visibility="hidden"/></svg>`;
    if (cursor !== null) box.moveTo(cursor);
  };
  const place = (name, v) => { const el = svg.querySelector(name); if (el) { el.setAttribute("x1", px(v)); el.setAttribute("x2", px(v)); el.setAttribute("visibility", "visible"); } };
  box.moveTo = (v) => { cursor = v; place(".now", v); };
  svg.addEventListener("pointermove", (e) => {
    const rect = svg.getBoundingClientRect(), at = x0 + (e.clientX - rect.left - L) / (W - L - R) * (x1 - x0);
    let i = 0; x.forEach((v, k) => { if (Math.abs(v - at) < Math.abs(x[i] - at)) i = k; });
    place(".hover", x[i]);
    tip.replaceChildren(h("b", {}, `${g(x[i])}${xUnit}`), ...lines.map((l) => h("div", {}, `${l.name}: ${g(l.values[i], digits)} ${unit}`)));
    tip.hidden = false; tip.style.top = `${svg.offsetTop + 8}px`;
    const left = px(x[i]) + 12; tip.style.left = `${left + tip.offsetWidth > W ? Math.max(0, left - tip.offsetWidth - 24) : left}px`;
  });
  svg.addEventListener("pointerleave", () => { tip.hidden = true; svg.querySelector(".hover")?.setAttribute("visibility", "hidden"); });
  new ResizeObserver(draw).observe(box);
  return box;
}

function amountCharts(mode, result, shown, options = {}) {
  const m = D.modes[mode], values = observed(result);
  return m.groups.map(([title, members]) => {
    const keys = members.filter((k) => shown.includes(k));
    return keys.length ? chart({ title: `${options.prefix || ""}${title} (mmol)`, x: result.times, max: options.max?.[title],
      lines: keys.map((k) => ({ name: m.names[k], color: D.style[k][0], dash: D.style[k][1], values: values[k] })) }) : null;
  }).filter(Boolean);
}
function compareCharts(mode, ai, engine, keys) {
  const a = observed(ai), b = observed(engine);
  return keys.map((k) => chart({ title: `${D.modes[mode].names[k]} (mmol)`, x: ai.times, height: 190, lines: [
    { name: ENGINE, color: "#f47230", dash: "solid", values: b[k] }, { name: AI, color: "#257de0", dash: "dash", values: a[k] }] }));
}
/** 물질 고르기 */
function chips(mode, shown, onchange) {
  return h("div", { class: "row chips", role: "group", "aria-label": "표시할 물질" }, D.modes[mode].groups.flatMap(([, keys]) => keys).map((k) =>
    h("label", {}, h("input", { type: "checkbox", checked: shown.has(k), onchange: (e) => { e.target.checked ? shown.add(k) : shown.delete(k); onchange(); } }), D.modes[mode].names[k])));
}
const friendly = (error) => { if (!(error instanceof InputError)) console.error(error);
  return note("bad", error instanceof InputError ? error.message : "계산하지 못했습니다. 입력값을 바꾸어 다시 시도해 주세요."); };

// ---------------------------------------------------------------- 홈
function home() {
  const start = (mode, icon, text) => h("div", { class: "card" }, h("h2", { style: "margin-top:0" }, `${icon} ${D.modes[mode].label}`), p(text),
    h("button", { class: "primary", onclick: () => (location.hash = mode) }, `${D.modes[mode].label} 시작`));
  return [heading("세포와 물질대사 AI 시뮬레이션"),
    p("세포호흡과 광합성에서 물질의 양이 어떻게 달라지는지 직접 조건을 바꾸며 살펴봅니다. 고등학교 「세포와 물질대사」를 배우는 학생을 위한 사이트입니다."),
    h("div", { class: "two" },
      start("respiration", "🔥", "포도당을 분해해 ATP를 얻는 과정입니다. 산소가 부족하거나 전자전달계가 막히면 무슨 일이 일어날까요?"),
      start("photosynthesis", "🌿", "빛에너지로 포도당을 합성하는 과정입니다. 도중에 빛이나 CO2를 없애면 캘빈회로의 물질은 어떻게 변할까요?")),
    h("h2", {}, "이 사이트의 두 가지 예측 방법"),
    bullets([h("b", {}, "계산 엔진: "), "반응식과 효소 반응 속도식을 미분방정식으로 풉니다. 이 사이트에서 정답으로 삼는 값입니다."],
      [h("b", {}, "AI 예측: "), "계산 엔진이 만든 자료를 배운 신경망이 다음 0.5분의 반응량을 예측하고, 그 예측을 이어 갑니다. 엔진과 조금 다를 수 있습니다."]),
    Object.keys(D.modes).filter((m) => !nets[m]).map((m) => note("info", `${D.modes[m].label}: 학습된 AI 모델이 없어 계산 엔진으로 작동합니다.`)),
    muted("모든 계산은 지금 쓰는 기기의 브라우저 안에서 이루어지며, 입력한 값은 어디에도 전송되지 않습니다.")];
}

// ---------------------------------------------------------------- 시뮬레이션
function formState(mode) {
  const m = D.modes[mode], preset = Object.keys(m.presets)[0];
  return forms[mode] ??= { preset, values: presetValues(mode, preset), tEnd: m.tEnd, dt: 0.5, method: netFor(mode) ? AI : ENGINE,
    events: [{ key: "", time: 5, value: 0 }, { key: "", time: 10, value: 0 }], shown: new Set(m.shown), step: 0, run: null };
}
function describe(mode, c) {
  const m = D.modes[mode], base = presetValues(mode, c.preset);
  const changed = Object.entries(c.inputs).filter(([k, v]) => Number(v) !== base[k]).map(([k, v]) => `${m.inputs[k].label} ${g(v)}`);
  return [c.preset, `${g(c.tEnd)}분`, ...(changed.length ? [`바꾼 값: ${changed.join(", ")}`] : []),
    ...c.events.map((e) => `${g(e.time)}분에 ${m.inputs[e.key].label} → ${g(e.value)}`)].join(" · ");
}
function execute(mode, f) {
  const condition = { preset: f.preset, inputs: { ...f.values }, tEnd: f.tEnd, dt: f.dt, events: f.events.filter((e) => e.key).map((e) => ({ ...e })) };
  const method = netFor(mode) ? f.method : ENGINE, net = netFor(mode);
  const engine = method !== AI ? simulate(mode, condition) : null, ai = method !== ENGINE ? predict(net, condition) : null;
  condition.tEnd = Number(f.tEnd);
  f.run = { condition, engine, ai, net };
  f.step = 0;
}

function simulation(mode) {
  const m = D.modes[mode], f = formState(mode), formBox = h("div"), errorBox = h("div"), resultBox = h("div");
  if (!f.run || (f.run.ai && f.run.net !== netFor(mode))) { if (!netFor(mode)) f.method = ENGINE; try { execute(mode, f); } catch { Object.assign(f, { events: [], values: presetValues(mode, f.preset), tEnd: m.tEnd, dt: 0.5 }); execute(mode, f); } }
  const show = () => { stop(); resultBox.replaceChildren(...results(mode, f)); };
  const drawForm = () => {
    const env = m.envKeys, rest = Object.keys(m.inputs).filter((k) => !env.includes(k)), changeable = [...m.eventAmounts, ...env];
    formBox.replaceChildren(
      h("div", { class: "row", role: "group", "aria-label": "프리셋" }, Object.keys(m.presets).map((name) => h("button", { "aria-pressed": String(name === f.preset),
        onclick: () => { f.preset = name; f.values = presetValues(mode, name); drawForm(); } }, name))),
      h("form", { class: "card", onsubmit: (e) => { e.preventDefault(); errorBox.replaceChildren();
        try { execute(mode, f); show(); resultBox.scrollIntoView({ behavior: "smooth" }); } catch (error) { errorBox.replaceChildren(friendly(error)); } } },
        radios("예측 방식", `${mode}-method`, (netFor(mode) ? [AI, ENGINE, BOTH] : [ENGINE]).map((v) => [v, v]), f.method, (v) => (f.method = v)),
        !netFor(mode) && note("info", "학습된 AI 모델이 없어 계산 엔진으로 작동합니다."),
        ownNets[mode] && note("info", "AI 학습실에서 적용한 내 모델을 쓰고 있습니다."),
        h("div", { class: "fields" }, env.map((k) => inputField(mode, k, f.values))),
        fold("물질별 초기량", h("div", { class: "fields" }, rest.map((k) => inputField(mode, k, f.values)))),
        fold("실행 도중에 조건 바꾸기", muted("바꿀 항목과 시각, 새 값을 정합니다. 물질은 그 시각에 입력한 양이 됩니다.", mode === "respiration" ? " 로테논은 0(끔) 또는 1(켬)로 입력합니다." : ""),
          f.events.map((e, i) => h("div", { class: "fields" }, select(`변화 ${i + 1}`, [["", "바꾸지 않음"], ...changeable.map((k) => [k, inputName(mode, k)])], e.key, (v) => (e.key = v)),
            numberField("시각(분)", e.time, (v) => (e.time = v)), numberField("새 값", e.value, (v) => (e.value = v))))),
        h("div", { class: "fields" }, numberField(`총 시간(분, 최대 ${g(D.siteMaxTime)})`, f.tEnd, (v) => (f.tEnd = v)), numberField("표시 간격(분)", f.dt, (v) => (f.dt = v))),
        errorBox, h("button", { class: "primary", style: "width:100%" }, "실행")));
  };
  drawForm(); show();
  return [heading(`${m.label} 시뮬레이션`), formBox, resultBox, mode === "respiration" ? moreRespiration() : morePhotosynthesis()];
}

function stop() { clearInterval(player); player = null; }

function results(mode, f) {
  const m = D.modes[mode], { condition, engine, ai, net } = f.run, main = ai || engine, source = ai ? AI : ENGINE, last = main.extents.length - 1;
  const slider = h("input", { type: "range", min: 0, max: last, value: f.step, "aria-label": "시간", oninput: () => { stop(); move(Number(slider.value)); } });
  const play = h("button", { onclick: () => { if (player) { stop(); move(f.step); return; }
    if (f.step >= last) move(0);
    // 길이와 상관없이 약 40장면 안에 끝나도록 건너뛰며 재생한다.
    player = setInterval(() => { if (f.step >= last) stop(); move(Math.min(last, f.step + (player ? Math.max(1, Math.round(last / 40)) : 0))); }, 500); move(f.step); } });
  const when = h("b"), diagram = h("div", { class: "figure" }), text = h("div"), rows = h("div"), graphs = h("div", { class: "three" }), limit = h("div");
  let charts = [];
  const drawCharts = () => { charts = amountCharts(mode, main, [...f.shown]); graphs.replaceChildren(...(charts.length ? charts : [p("그래프에 표시할 물질을 골라 주세요.")])); charts.forEach((c) => c.moveTo(main.times[f.step + 1])); };
  const HEAD = ["시간(분)", "장소", "반응", "소비된 물질과 양(mmol)", "생성된 물질과 양(mmol)", "반응 속도(mmol/min)"];
  const move = (k) => {
    f.step = k; slider.value = k;
    slider.setAttribute("aria-valuetext", `${g(main.times[k + 1])}분`);
    play.textContent = player ? "⏸ 멈춤" : "▶ 재생";
    when.textContent = `${g(main.times[k])}~${g(main.times[k + 1])}분 구간`;
    diagram.innerHTML = cellDiagram(main, k);
    if (mode === "photosynthesis") limit.replaceChildren(muted("이 구간의 제한 요인"), h("div", { class: "metric" },
      D.limitLabels[limitingFactor(main.env[k][0], main.amounts[k][0], main.env[k][1])]));
    text.replaceChildren(...explain(main, k).map(([t, body]) => p(h("b", {}, t), h("br"), body)));
    const all = reactionRows(main, k), deep = all.filter((r) => r.advanced);
    rows.replaceChildren(all.length ? table(HEAD, all.filter((r) => !r.advanced).map((r) => r.cells), true) : p("이 구간에는 진행된 반응이 거의 없습니다."),
      ...(deep.length ? [fold("심화: NADH 셔틀", p("세포질의 NADH는 마이토콘드리아 내막을 직접 지나지 못합니다. 셔틀은 전자만 바탕질의 NAD+로 전달합니다."), table(HEAD, deep.map((r) => r.cells), true))] : []));
    charts.forEach((c) => c.moveTo(main.times[k + 1]));
  };
  drawCharts(); move(f.step);
  const values = observed(main), keys = Object.keys(values);
  return [h("h2", {}, "결과"), p(h("b", {}, "표시 중: "), `${describe(mode, condition)} · ${source}`),
    ai && rangeWarnings(mode, condition, net.tEnd).map((t) => note("warn", t)),
    slider, h("div", { class: "row" }, play, when),
    h("div", { class: "two" }, h("div", {}, diagram, muted("노란 상자와 굵은 화살표가 지금 활발한 곳입니다. 활발·느림의 기준은 화면 표시용으로 정한 값입니다.")),
      h("div", {}, limit, h("h3", {}, "해설"), muted(`${source} 결과의 수치로 만든 해설`), text)),
    h("h2", {}, "물질량 그래프"), chips(mode, f.shown, drawCharts), graphs,
    h("h2", {}, "시점별 표"), muted("표가 잘려 보이면 옆으로 밀어 보세요."), rows,
    ai && engine && comparison(mode, ai, engine),
    h("h2", {}, "내려받기"), h("div", { class: "row" },
      h("button", { onclick: () => download(`${mode}_amounts.csv`, csv([["시간(분)", ...keys.map((k) => `${m.names[k]} (mmol)`)], ...main.times.map((t, i) => [t, ...keys.map((k) => values[k][i])])])) }, "물질량 CSV"),
      h("button", { onclick: () => download(`${mode}_reactions.csv`, csv([HEAD, ...main.extents.flatMap((_, k) => reactionRows(main, k).map((r) => r.cells))])) }, "시점별 반응 CSV"))
  ].flat().filter(Boolean);
}

function comparison(mode, ai, engine) {
  const keys = D.modes[mode].shown.slice(0, 6), a = observed(ai), b = observed(engine);
  return [h("h2", {}, "AI 예측과 계산 엔진 비교"), h("div", { class: "two" }, compareCharts(mode, ai, engine, keys)),
    table(["물질", "평균 차이(mmol)", "가장 큰 차이(mmol)"], Object.keys(a).map((k) => { const d = a[k].map((v, i) => Math.abs(v - b[k][i]));
      return [D.modes[mode].names[k], d.reduce((s, v) => s + v, 0) / d.length, Math.max(...d)]; }))];
}

const rateLaw = (mode, extra) => fold("심화: 효소 반응 속도식", p("반응 속도는 기질 농도가 높아질수록 빨라지다가 최대 속도에 가까워집니다."), p(h("b", {}, "v = Vmax × [S] ÷ (Km + [S])")),
  p(`${extra} 속도 상수는 모두 ${D.estimate}이며 실제 측정값이 아닙니다.`), table(["뜻", "값", "단위"], D.modes[mode].kineticsTable.map(([a, b, c]) => [a, g(b), c])));
function moreRespiration() {
  const ox = 10 * D.atp.nadh + 2 * D.atp.fadh2;
  return [h("h2", {}, "더 알아보기"),
    fold("포도당 1분자가 만드는 ATP", p(`해당과 TCA 회로의 기질수준 인산화로 4, 산화적 인산화로 ${g(ox)}, 모두 약 ${g(ox + 4)} ATP입니다. NADH 1분자를 ${D.atp.nadh} ATP, FADH2 1분자를 ${D.atp.fadh2} ATP로 환산한 값입니다.`)),
    fold("발효의 의의와 효모의 알코올 발효(비교 자료)", p("발효에서 ATP는 해당에서만 포도당 1분자당 2분자 생깁니다. 발효의 의의는 ATP 생성이 아니라 ", h("b", {}, "NAD+의 재생"), "입니다. NAD+가 있어야 해당이 계속될 수 있습니다."),
      table(["", "사람의 근육 세포: 젖산 발효", "효모: 알코올 발효"], [["반응", "피루브산 → 젖산", "피루브산 → 아세트알데하이드 + CO2, 아세트알데하이드 → 에탄올"],
        ["NADH의 전자를 받는 물질", "피루브산", "아세트알데하이드"], ["CO2 발생", "없음", "피루브산 1분자당 1분자"], ["포도당 1분자당 ATP", "2", "2"]]),
      muted("알코올 발효는 비교를 위한 자료이며 사람의 세포에서는 일어나지 않습니다. 위 시뮬레이션은 젖산 발효만 계산합니다.")),
    rateLaw("respiration", "기질이 여러 가지이면 같은 꼴의 비율을 곱합니다.")];
}
function morePhotosynthesis() {
  return [h("h2", {}, "더 알아보기"),
    fold("포도당 1분자를 만드는 데 필요한 물질", p("탄소 고정반응에 CO2 6분자, ATP 18분자, NADPH 12분자가 필요합니다. NADPH 12분자를 만들 때 H2O 12분자가 분해되고 O2 6분자가 생깁니다.")),
    fold("제한 요인이란?", p("광합성에 필요한 요인 중 가장 부족해서 전체 속도를 정하는 요인입니다. 빛이 약하면 CO2를 늘려도 속도가 거의 빨라지지 않습니다. 여러 요인이 비슷하게 부족할 때는 하나로 나누기 어려우므로, 화면의 판정은 참고용입니다.")),
    fold("심화: 광호흡", p("CO2가 적고 O2가 많으면 탄소를 고정하는 효소가 CO2 대신 O2와 반응하기도 합니다. 이를 광호흡이라 하며, 이 시뮬레이션에서는 계산하지 않습니다.")),
    rateLaw("photosynthesis", "캘빈회로의 반응에는 온도에 따른 효소 활성도 곱합니다.")];
}

// ---------------------------------------------------------------- 조건 비교
const MAIN = { respiration: ["glucose", "o2", "atp_demand", "rotenone"], photosynthesis: ["light", "co2", "temperature"] };
const cmp = { mode: "respiration" };
function compare() {
  const mode = cmp.mode, m = D.modes[mode], names = Object.keys(m.presets);
  const s = (cmp[mode] ??= { method: AI, tEnd: m.tEnd, shown: new Set(m.shown), sides: [0, 2].map((i) => ({ preset: names[i], values: presetValues(mode, names[i]) })) });
  if (!netFor(mode)) s.method = ENGINE;
  const out = h("div"), cards = h("div", { class: "two" });
  const draw = () => {
    try {
      const conditions = s.sides.map((x) => ({ preset: x.preset, inputs: x.values, tEnd: s.tEnd, dt: 0.5, events: [] }));
      const runs = conditions.map((c) => (s.method === AI ? predict(netFor(mode), c) : simulate(mode, c)));
      const tables = runs.map(observed), shown = [...s.shown], max = {};
      for (const [title, keys] of m.groups) max[title] = Math.max(0, ...tables.flatMap((t) => keys.filter((k) => s.shown.has(k)).flatMap((k) => t[k])));
      const [a, b] = runs.map((r, i) => amountCharts(mode, r, shown, { max, prefix: `${"AB"[i]}. ${s.sides[i].preset}: ` }));
      out.replaceChildren(...(s.method === AI ? conditions.flatMap((c, i) => rangeWarnings(mode, c, netFor(mode).tEnd).map((t) => note("warn", `조건 ${"AB"[i]}: ${t}`))) : []),
        muted("두 조건의 세로축 범위를 같게 맞추었습니다."), h("div", { class: "two" }, a.flatMap((c, i) => [c, b[i]])),
        ...(shown.length ? [h("h2", {}, `${g(s.tEnd)}분 뒤의 물질량(mmol)`), table(["물질", `A. ${s.sides[0].preset}`, `B. ${s.sides[1].preset}`, "B − A"],
          shown.map((k) => { const [x, y] = tables.map((t) => t[k].at(-1)); return [m.names[k], x, y, y - x]; }))] : []));
    } catch (error) { out.replaceChildren(friendly(error)); }
  };
  const drawCards = () => cards.replaceChildren(...s.sides.map((x, i) => h("div", { class: "card", oninput: () => draw(), onchange: () => draw() },
    select(`조건 ${"AB"[i]}`, names.map((n) => [n, n]), x.preset, (v) => { x.preset = v; x.values = presetValues(mode, v); drawCards(); draw(); }),
    h("div", { class: "fields" }, MAIN[mode].map((k) => inputField(mode, k, x.values))))));
  const time = h("b", {}, `${g(s.tEnd)}분`);
  drawCards(); draw();
  return [heading("조건 비교"), radios("모드", "cmp-mode", Object.keys(D.modes).map((k) => [k, D.modes[k].label]), mode, (v) => { cmp.mode = v; render(); }),
    radios("예측 방식", "cmp-method", (netFor(mode) ? [AI, ENGINE] : [ENGINE]).map((v) => [v, v]), s.method, (v) => { s.method = v; draw(); }), cards,
    h("label", { class: "field" }, "총 시간: ", time, h("input", { type: "range", min: 5, max: D.siteMaxTime, step: 5, value: s.tEnd, oninput: (e) => { s.tEnd = Number(e.target.value); time.textContent = `${s.tEnd}분`; draw(); } })),
    chips(mode, s.shown, draw), out];
}

// ---------------------------------------------------------------- 전자전달계 비교
function electron() {
  return [heading("전자전달계 비교"),
    p("마이토콘드리아와 엽록체는 모두 전자의 에너지로 막 한쪽에 H+를 쌓고, H+가 ATP 합성효소를 지나 되돌아올 때 ATP를 만듭니다. 이를 화학삼투라고 합니다. 다른 점을 비교해 봅시다."),
    h("div", { class: "two" }, h("div", {}, h("h2", {}, "🔥 마이토콘드리아"), h("div", { class: "figure", svg: D.membranes.respiration })),
      h("div", {}, h("h2", {}, "🌿 엽록체"), h("div", { class: "figure", svg: D.membranes.photosynthesis }))),
    h("h2", {}, "한눈에 비교"), table(["", "마이토콘드리아", "엽록체(비순환 전자 흐름)"], [
      ["에너지의 근원", "유기물의 화학에너지", "빛에너지"], ["전자 공여체", "NADH, FADH2", "H2O (O2가 됨)"], ["최종 전자 수용체", "O2 (H2O가 됨)", "NADP+ (NADPH가 됨)"],
      ["H+ 능동수송 방향", `바탕질 → ${T.intermembrane}`, `${T.stroma} → ${T.lumen}`], ["ATP 합성효소를 지나는 방향", `${T.intermembrane} → 바탕질`, `${T.lumen} → ${T.stroma}`],
      ["ATP 합성 장소", `${T.inner_membrane}의 바탕질 쪽`, `${T.thylakoid_membrane}의 스트로마 쪽`], ["ATP 합성 방식", T.oxphos, T.photophosphorylation]]),
    h("h2", {}, "공통점"), bullets("전자가 전자전달계를 지나며 내놓는 에너지로 H+를 능동수송합니다.", "막을 사이에 둔 H+의 농도 차이가 ATP 합성의 직접적인 에너지원입니다.", "H+는 ATP 합성효소를 통해 촉진확산합니다."),
    note("info", "순환 전자 흐름에서는 광계 I에서 나온 전자가 다시 광계 I로 돌아옵니다. 그래서 외부의 전자 공여체와 최종 전자 수용체가 없고, O2와 NADPH는 생기지 않으며 ATP만 만들어집니다.")];
}

// ---------------------------------------------------------------- AI 학습실
Object.assign(lab, { mode: "respiration", count: 100, epochs: 20, rate: 0.003, hidden: 32, data: null, job: null, history: [], result: null, message: null });
function labPage() {
  const L = D.lab, working = Boolean(lab.job), redraw = () => { if (location.hash === "#lab") render(); };
  const range = (label, key, [min, max], step) => { const out = h("b", {}, String(lab[key]));
    return h("label", { class: "field" }, `${label}: `, out, h("input", { type: "range", min, max, step, value: lab[key], disabled: working, oninput: (e) => { lab[key] = Number(e.target.value); out.textContent = lab[key]; } })); };
  const status = h("div", { "aria-live": "polite" }, lab.job?.kind === "data" ? "데이터를 만드는 중입니다…" : ""), bar = h("progress", { max: 1, value: 0 }), loss = h("div");
  lab.view = { status, bar, loss };
  const drawLoss = () => lab.history.length && lab.view.loss.replaceChildren(chart({ title: "학습 횟수에 따른 손실", x: lab.history.map((r) => r.epoch), unit: "", xUnit: "회",
    lines: [{ name: "학습 손실", color: "#257de0", dash: "solid", values: lab.history.map((r) => r.train) }, { name: "검증 손실", color: "#f47230", dash: "dash", values: lab.history.map((r) => r.validation) }] }));
  const create = async () => {
    lab.job = { kind: "data" }; Object.assign(lab, { data: null, result: null, history: [], message: null }); redraw();
    try { lab.data = await makeData(lab.mode, lab.count, (v) => { lab.view.bar.value = v; }); }
    catch (e) { console.error(e); lab.message = "데이터를 만들지 못했습니다. 다시 시도해 주세요."; }
    lab.job = null; redraw();
  };
  const begin = async () => {
    const job = (lab.job = { kind: "train", stop: false }); Object.assign(lab, { result: null, history: [], message: null }); redraw();
    try {
      const done = await trainNet(lab.data, lab, job, (r) => { lab.history.push(r); lab.view.bar.value = r.epoch / lab.epochs; lab.view.status.textContent = `학습 중입니다… ${r.epoch}/${lab.epochs}회`; drawLoss(); });
      if (done) lab.result = { ...done, errors: evaluateNet(done.net, lab.data.test), tests: lab.data.test.length, stopped: job.stop };
      else lab.message = "1회를 마치기 전에 중지했습니다.";
    } catch (e) { console.error(e); lab.message = "학습에 실패했습니다. 학습률을 낮추어 다시 시도해 주세요."; }
    lab.job = null; redraw();
  };
  const load = async (e) => { try { lab.result = { net: checkNet(JSON.parse(await e.target.files[0].text())), loaded: true }; lab.message = null; lab.history = []; } catch { lab.message = "이 사이트에서 저장한 모델 파일이 아닙니다."; } redraw(); };
  drawLoss();
  const ready = lab.data && lab.data.mode === lab.mode;
  return [heading("AI 학습실"), p("신경망이 계산 엔진의 결과를 보고 배우는 과정을 직접 체험합니다. 학습은 이 기기의 브라우저 안에서 이루어집니다. 여기서 만든 모델은 ", h("b", {}, "지금 열린 화면에서만"), " 쓰이며, 새로고침하면 기본 모델로 돌아갑니다."),
    fold("먼저 읽기: AI는 어떻게 배울까?", bullets(
      "학습 데이터: AI가 규칙을 배우는 자료입니다. 교과서와 연습 문제에 해당합니다.", "검증 데이터: 배우는 도중 실력을 점검하는 자료입니다. 모의고사에 해당합니다.",
      "시험 데이터: 다 배운 뒤 한 번 평가하는 자료입니다. 처음 보는 시험 문제에 해당합니다.", "손실: 예측이 정답과 얼마나 다른지 나타내는 값입니다. 작을수록 잘 맞힌 것입니다.",
      "학습 횟수(epoch): 학습 데이터를 처음부터 끝까지 한 번 보는 것을 1회로 셉니다.", "학습률: 한 번에 얼마나 크게 고칠지 정합니다. 너무 크면 답을 지나치고, 너무 작으면 오래 걸립니다.",
      "은닉층 크기: 신경망이 규칙을 기억하는 공간의 크기입니다.",
      "과적합: 연습 문제만 외워 새 문제를 못 푸는 상태입니다. 학습 손실은 계속 줄어드는데 검증 손실이 다시 커지면 과적합을 의심합니다."),
      p("사이트의 기본 모델은 데이터 2,000개로 여러 단계를 이어서 예측하는 연습까지 했습니다. 체험용 학습은 데이터가 적고 한 단계 예측만 연습하므로 오차가 더 큽니다.")),
    h("h2", {}, "1. 데이터 생성"),
    working ? null : radios("모드", "lab-mode", Object.keys(D.modes).map((k) => [k, D.modes[k].label]), lab.mode, (v) => { Object.assign(lab, { mode: v, result: null, history: [] }); redraw(); }),
    range("데이터 수(시뮬레이션 개수)", "count", L.simulations, 10), h("button", { disabled: working, onclick: create }, "데이터 생성"),
    ready ? note("good", `${D.modes[lab.mode].label} 데이터 ${lab.data.train.length + lab.data.validation.length + lab.data.test.length}개를 준비했습니다. (학습 ${lab.data.train.length}개, 검증 ${lab.data.validation.length}개, 시험 ${lab.data.test.length}개)`) : !working && note("info", "먼저 데이터를 만들어 주세요."),
    h("h2", {}, "2. 학습"), h("div", { class: "fields" }, range("학습 횟수(epoch)", "epochs", L.epochs, 5),
      select("학습률", L.rates.map((v) => [String(v), String(v)]), String(lab.rate), (v) => (lab.rate = Number(v))), select("은닉층 크기", L.hidden.map((v) => [String(v), String(v)]), String(lab.hidden), (v) => (lab.hidden = Number(v)))),
    h("div", { class: "row" }, h("button", { class: "primary", disabled: working || !ready, onclick: begin }, "학습 시작"),
      h("button", { disabled: lab.job?.kind !== "train", onclick: () => { lab.job.stop = true; } }, "중지")),
    working && [status, bar], lab.message && note("bad", lab.message), loss, lab.result && labResult(),
    h("h2", {}, "모델 불러오기"), h("label", { class: "field" }, "저장해 둔 모델 파일(.json) ", h("input", { type: "file", accept: ".json", disabled: working, onchange: load })),
    Object.keys(ownNets).map((k) => h("p", {}, h("button", { onclick: () => { delete ownNets[k]; if (forms[k]) forms[k].run = null; redraw(); } }, `${D.modes[k].label}: 기본 모델로 되돌리기`)))];
}
function labResult() {
  const { net, epoch, errors, tests, stopped, loaded } = lab.result, mode = net.mode, m = D.modes[mode], names = Object.keys(m.presets), out = h("div", { class: "two" }), applied = h("div");
  const draw = (preset) => { const c = { preset, tEnd: m.tEnd }; out.replaceChildren(...compareCharts(mode, predict(net, c), simulate(mode, c), m.shown.slice(0, 4))); };
  draw(names[0]);
  return [h("h2", {}, "3. 결과"), loaded ? p(`저장해 둔 ${m.label} 모델을 불러왔습니다.`) : [
    muted(`${stopped ? "사용자가 중지함" : "정해진 학습 횟수를 모두 마침"} · 검증 손실이 가장 작았던 회: ${epoch}회`),
    p(`시험 데이터 ${tests}개를 처음부터 끝까지 이어서 예측한 평균 오차입니다.`), table(["물질", "AI의 평균 오차(mmol)", "변화 없다고 답할 때(mmol)"], errors),
    errors.filter((r) => r[1] > r[2]).length > 2 && note("warn", "변화가 없다고 답하는 것보다 많이 틀린 물질이 있습니다. 데이터 수나 학습 횟수를 늘려 보세요.")],
    select("비교할 조건", names.map((n) => [n, n]), names[0], draw), out,
    h("div", { class: "row" }, h("button", { class: "primary", onclick: () => { ownNets[mode] = net; if (forms[mode]) { forms[mode].run = null; forms[mode].method = AI; } applied.replaceChildren(note("good", `${m.label} 시뮬레이션에 적용했습니다. 이 화면에서만 쓰입니다.`)); } }, "이 모델을 시뮬레이션에 적용"),
      h("button", { onclick: () => download(`my_${mode}.json`, JSON.stringify(net), "application/json") }, "모델 저장(내 기기로)")), applied];
}

// ---------------------------------------------------------------- 개념 정리와 퀴즈
const answers = {};
function quiz() {
  const score = h("div", { class: "metric" }), count = () => (score.textContent = `${D.quiz.filter((q, i) => answers[i]?.checked === q.answer).length} / ${D.quiz.length}`);
  const ox = 10 * D.atp.nadh + 2 * D.atp.fadh2;
  const question = (q, i) => {
    const a = (answers[i] ??= { picked: null, checked: null }), feedback = h("div", { "aria-live": "polite" });
    const show = () => { feedback.replaceChildren(...(a.checked === null ? [] : [a.checked === q.answer ? note("good", `✅ 정답입니다. ${q.reason}`) : note("bad", `❌ 정답은 '${q.choices[q.answer]}'입니다. ${q.reason}`)])); count(); };
    const button = h("button", { disabled: a.picked === null, onclick: () => { a.checked = a.picked; show(); } }, "정답 확인");
    let graph = null;
    if (q.graph) {
      const events = q.graph.events.map(([[, time], [key, value]]) => ({ time, key, value }));
      const charts = amountCharts(q.graph.mode, simulate(q.graph.mode, { preset: q.graph.preset, tEnd: q.graph.t_end, events }), q.graph.shown);
      charts.forEach((c) => c.moveTo(events[0].time));
      graph = [h("div", { class: "two" }, charts), muted("검은 세로선은 조건을 바꾼 시각입니다. 계산 엔진의 결과입니다.")];
    }
    const card = h("div", { class: "card quiz" }, h("fieldset", { class: "choices" }, h("legend", {}, `문제 ${i + 1}. ${q.text}`), graph,
      q.choices.map((c, k) => h("label", {}, h("input", { type: "radio", name: `quiz-${i}`, checked: a.picked === k, onchange: () => { a.picked = k; a.checked = null; button.disabled = false; show(); } }), c))), button, feedback);
    show();
    return card;
  };
  const cards = D.quiz.map(question);
  count();
  return [heading("개념 정리와 퀴즈"), h("h2", {}, "세포호흡"), table(["단계", "장소", "변화(포도당 1분자)", "생기는 것"], [
      [T.glycolysis, T.cytosol, "포도당 → 피루브산 2", "ATP 2(순생성), NADH 2"], [T.pyruvate_oxidation, T.matrix, "피루브산 2 → 아세틸 CoA 2", "CO2 2, NADH 2"],
      [T.tca, T.matrix, "아세틸 CoA 2 → CO2 4", "ATP 2, NADH 6, FADH2 2"], [T.oxphos, T.inner_membrane, "NADH·FADH2의 전자 → O2", `ATP 약 ${g(ox)}, H2O`]]),
    bullets([h("b", {}, `${T.substrate_level}: `), `기질의 인산기가 ADP로 직접 옮겨져 ATP가 생깁니다(${T.glycolysis}, ${T.tca}).`], [h("b", {}, `${T.chemiosmosis}: `), "H+의 농도 차이를 이용해 ATP 합성효소가 ATP를 만듭니다."],
      [h("b", {}, `${T.lactate_fermentation}: `), `산소가 부족할 때 NAD+를 재생해 ${T.glycolysis}이 이어지게 합니다. ATP는 ${T.glycolysis}에서만 2분자 생깁니다.`]),
    h("h2", {}, "광합성"), table(["단계", "장소", "변화", "생기는 것"], [[T.photolysis, T.thylakoid_membrane, "H2O가 분해됨", "O2, H+, 전자"], [T.photophosphorylation, T.thylakoid_membrane, "H+가 스트로마로 확산함", "ATP"],
      [T.carbon_fixation, T.stroma, "CO2 + RuBP", "3-PG 2분자"], [T.reduction, T.stroma, "3-PG + ATP + NADPH", "G3P"], [T.regeneration, T.stroma, "G3P + ATP", "RuBP"]]),
    bullets([h("b", {}, `${T.noncyclic_flow}: `), "O2, NADPH, ATP가 모두 생깁니다."], [h("b", {}, `${T.cyclic_flow}: `), "ATP만 생깁니다."], [h("b", {}, "빛을 끄면 "), "3-PG가 늘고 RuBP가 줄어듭니다."], [h("b", {}, "CO2를 없애면 "), "RuBP가 늘고 3-PG가 줄어듭니다."]),
    h("h2", {}, "퀴즈"), cards, muted("맞힌 문제"), score];
}

// ---------------------------------------------------------------- 페이지 이동
const PAGES = { home, respiration: () => simulation("respiration"), photosynthesis: () => simulation("photosynthesis"), compare, electron, lab: labPage, quiz };
function render() {
  stop();
  const name = location.hash.slice(1) in PAGES ? location.hash.slice(1) : "home";
  for (const a of document.querySelectorAll("nav a")) a.hash === `#${name}` ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current");
  const bar = document.querySelector("nav"), here = bar.querySelector("[aria-current]");
  bar.scrollLeft = here.offsetLeft - (bar.clientWidth - here.offsetWidth) / 2;
  page.replaceChildren(...PAGES[name]().flat(3).filter(Boolean));
}
addEventListener("hashchange", () => { render(); scrollTo(0, 0); });
render();
