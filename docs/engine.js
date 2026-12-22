// 계산 엔진, AI 예측, 해설. models/, ml/, explainer.py를 자바스크립트로 옮긴 것이다.
// 두 버전의 결과가 같은지는 tests/test_web.py에서 확인한다.
"use strict";
const D = typeof DATA !== "undefined" ? DATA : require("./data.js");

class InputError extends Error {}

/** 파이썬의 :g 형식처럼 유효숫자 6자리로 적는다. */
const g = (x, digits = 6) => String(Number(Number(x).toPrecision(digits)));

// ---------------------------------------------------------------- 입력 검사
function checkInput(mode, key, value) {
  const spec = D.modes[mode].inputs[key];
  if (value === "" || value === null || !Number.isFinite(Number(value)))
    throw new InputError(`'${spec.label}'에는 숫자를 입력해 주세요.`);
  value = Number(value);
  if (value < spec.low || value > spec.high)
    throw new InputError(`'${spec.label}'은(는) ${g(spec.low)}~${g(spec.high)} 사이로 입력해 주세요. ` +
      `(입력값: ${g(value)}, 단위: ${spec.unit})`);
  if (spec.choices.length && !spec.choices.includes(value))
    throw new InputError(`'${spec.label}'은(는) 다음 중 하나로 입력해 주세요: ${spec.choices.join(", ")}`);
  return value;
}

function presetValues(mode, preset) {
  const m = D.modes[mode], values = {};
  for (const [k, s] of Object.entries(m.inputs)) values[k] = s.default;
  return Object.assign(values, m.presets[preset]);
}

/** 조건을 검사하고 계산에 필요한 모양으로 바꾼다. events: [{time, key, value}] */
function prepare(mode, { preset, inputs = {}, tEnd, dt = 0.5, events = [] }) {
  const m = D.modes[mode], values = { ...presetValues(mode, preset), ...inputs };
  for (const key of Object.keys(m.inputs)) values[key] = checkInput(mode, key, values[key]);
  tEnd = Number(tEnd); dt = Number(dt);
  if (!Number.isFinite(tEnd) || !Number.isFinite(dt) || tEnd <= 0 || dt <= 0)
    throw new InputError("총 시간과 표시 간격은 0보다 커야 합니다.");
  if (tEnd > D.siteMaxTime) throw new InputError(`총 시간은 ${g(D.siteMaxTime)}분 이하로 입력해 주세요.`);
  if (tEnd / dt > D.siteMaxPoints)
    throw new InputError(`표시할 시점이 너무 많습니다. ${D.siteMaxPoints}개 이하가 되도록 표시 간격을 늘려 주세요.`);
  if (tEnd / dt < 2) throw new InputError("표시 간격은 총 시간의 절반 이하로 입력해 주세요.");
  const steps = Math.round(tEnd / dt);
  if (Math.abs(tEnd / dt - steps) > 1e-6)
    throw new InputError("총 시간이 표시 간격으로 나누어떨어지도록 입력해 주세요. (예: 총 시간 30분, 표시 간격 0.5분)");
  const allowed = [...m.eventAmounts, ...m.envKeys];
  const changes = events.map(({ time, key, value }) => {
    if (!allowed.includes(key)) throw new InputError(`실행 도중에 바꿀 수 없는 항목입니다: ${key}`);
    if (time === "" || time === null || !Number.isFinite(Number(time)) || time < 0 || time > tEnd)
      throw new InputError(`조건을 바꿀 시각은 0분에서 ${g(tEnd)}분 사이여야 합니다.`);
    return { step: Math.round(time / dt), time: Number(time), key, value: checkInput(mode, key, value) };
  }).sort((a, b) => a.time - b.time);
  const times = Array.from({ length: steps + 1 }, (_, i) => (tEnd * i) / steps);
  return { m, values, times, steps, dt, changes, env: m.envKeys.map((k) => values[k]),
           initial: initialAmounts(mode, values) };
}

function initialAmounts(mode, v) {
  if (mode === "photosynthesis") return D.modes[mode].species.map((s) => v[s] ?? 0);
  const c = D.nadCytosol;
  const start = { ...v, pyruvate_c: v.pyruvate, nad_c: v.nad * c, nadh_c: v.nadh * c,
                  nad_m: v.nad * (1 - c), nadh_m: v.nadh * (1 - c), coa: D.coaTotal };
  return D.modes[mode].species.map((s) => start[s] ?? 0);
}

// ---------------------------------------------------------------- 반응 속도
const sat = (x, half) => x / (half + x);

function respirationRates(n, [demand, rotenone], k, vol) {
  const [glc, pyrC, , nadC, nadhC, pyrM, nadM, nadhM, fad, fadh2, coa, accoa, , atp, adp, pi, o2] =
    n.map((x, i) => x / vol[i]);
  const h = n[12];
  const priming = Math.max(atp, 0) ** 2 / (k.km_glc_atp ** 2 + atp ** 2);
  const room = Math.max(0, 1 - h / k.h_max) * sat(o2, k.km_etc_o2);
  return [
    k.vmax_glycolysis * sat(glc, k.km_glc_glucose) * sat(nadC, k.km_glc_nad) * sat(adp, k.km_glc_adp)
      * sat(pi, k.km_glc_pi) * priming / (1 + (atp / k.ki_glc_atp) ** 2),
    k.vmax_ldh * sat(pyrC, k.km_ldh_pyruvate) * sat(nadhC, k.km_ldh_nadh),
    k.vmax_pyr_transport * Math.max(pyrC - Math.max(pyrM, 0), Math.min(pyrC, 0)) / (k.km_pyr_transport + pyrC + pyrM),
    k.vmax_shuttle * sat(nadhC, k.km_shuttle_nadh) * sat(nadM, k.km_shuttle_nad),
    k.vmax_pdh * sat(pyrM, k.km_pdh_pyruvate) * sat(coa, k.km_pdh_coa)
      * sat(nadM, k.km_pdh_nad * (1 + nadhM / k.ki_pdh_nadh)),
    k.vmax_tca * sat(accoa, k.km_tca_accoa) * sat(nadM, k.km_tca_nad * (1 + nadhM / k.ki_tca_nadh))
      * sat(fad, k.km_tca_fad) * sat(adp, k.km_tca_adp) * sat(pi, k.km_tca_pi),
    k.vmax_etc_nadh * sat(nadhM, k.km_etc_nadh) * room * (1 - rotenone),
    k.vmax_etc_fadh2 * sat(fadh2, k.km_etc_fadh2) * room,
    k.vmax_atp_synthase * h * Math.abs(h) / (k.h_half ** 2 + h * h) * sat(adp, k.km_syn_adp) * sat(pi, k.km_syn_pi),
    demand * sat(atp, k.km_use_atp)];
}

function temperatureFactor(c, k) {
  const best = k.temp_optimum, top = k.temp_max;
  if (!(c > 0 && c < top)) return 0;
  return (top - c) / (top - best) * (c / best) ** (best / (top - best));
}

function photosynthesisRates(n, [lightLevel, celsius], k, vol) {
  const [co2, h2o, , , , nadp, nadph, adp, atp, pi, rubp, pga, g3p] = n.map((x, i) => x / vol[i]);
  const electron = n[3], h = n[4];
  const light = sat(lightLevel, k.k_light), room = Math.max(0, 1 - h / k.h_max);
  const warm = temperatureFactor(celsius, k);
  return [
    k.vmax_photolysis * light * sat(h2o, k.km_h2o) * Math.max(0, 1 - electron / k.electron_max),
    k.vmax_noncyclic * light * room * sat(electron, k.km_electron) * sat(nadp, k.km_nadp),
    k.vmax_cyclic * light * room * sat(Math.max(0, nadph), k.km_cyclic_nadph),
    k.vmax_atp_synthase * h * Math.abs(h) / (k.h_half ** 2 + h * h) * sat(adp, k.km_syn_adp) * sat(pi, k.km_syn_pi),
    k.vmax_fixation * warm * sat(co2, k.km_co2) * sat(rubp, k.km_rubp),
    k.vmax_reduction * warm * sat(pga, k.km_pga) * sat(atp, k.km_red_atp) * sat(nadph, k.km_red_nadph),
    k.vmax_regeneration * warm * sat(g3p, k.km_reg_g3p) * sat(atp, k.km_reg_atp),
    k.vmax_glucose * warm * g3p * Math.abs(g3p) / (k.km_glucose_g3p ** 2 + g3p * g3p)];
}
const RATES = { respiration: respirationRates, photosynthesis: photosynthesisRates };

// ---------------------------------------------------------------- 미분방정식 풀이
/** LU 분해(부분 피벗). 푸는 함수를 돌려준다. */
function factor(A) {
  const n = A.length, p = A.map((_, i) => i);
  for (let c = 0; c < n; c++) {
    let best = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(A[r][c]) > Math.abs(A[best][c])) best = r;
    [A[c], A[best]] = [A[best], A[c]]; [p[c], p[best]] = [p[best], p[c]];
    for (let r = c + 1; r < n; r++) {
      const f = (A[r][c] /= A[c][c]);
      if (f) for (let j = c + 1; j < n; j++) A[r][j] -= f * A[c][j];
    }
  }
  return (b) => {
    const x = p.map((i) => b[i]);
    for (let r = 1; r < n; r++) for (let j = 0; j < r; j++) x[r] -= A[r][j] * x[j];
    for (let r = n - 1; r >= 0; r--) {
      for (let j = r + 1; j < n; j++) x[r] -= A[r][j] * x[j];
      x[r] /= A[r][r];
    }
    return x;
  };
}

const TOL = 1e-7;
/** 로젠브록 2차 방법(ode23s)으로 y' = f(y)를 span만큼 푼다. 빠른 반응과 느린 반응이 섞여 있어도 안정하다. */
function integrate(f, y, span, h) {
  const n = y.length, d = 1 / (2 + Math.SQRT2), e32 = 6 + Math.SQRT2;
  let t = 0, f0 = f(y), J = null, tries = 0;
  while (span - t > 1e-12) {
    if (++tries > 200000) throw new Error("계산이 끝나지 않습니다.");
    const step = Math.min(h, span - t);
    if (!J) {
      J = Array.from({ length: n }, () => new Array(n));
      for (let j = 0; j < n; j++) {
        const z = y.slice(), eps = 1e-7 * Math.max(1, Math.abs(y[j]));
        z[j] += eps;
        const fj = f(z);
        for (let i = 0; i < n; i++) J[i][j] = (fj[i] - f0[i]) / eps;
      }
    }
    const solve = factor(J.map((row, i) => row.map((v, j) => (i === j ? 1 : 0) - step * d * v)));
    const k1 = solve(f0);
    const f1 = f(y.map((v, i) => v + 0.5 * step * k1[i]));
    const k2 = solve(f1.map((v, i) => v - k1[i])).map((v, i) => v + k1[i]);
    const next = y.map((v, i) => v + step * k2[i]);
    const f2 = f(next);
    const k3 = solve(f2.map((v, i) => v - e32 * (k2[i] - f1[i]) - 2 * (k1[i] - f0[i])));
    let error = 0;
    for (let i = 0; i < n; i++) error = Math.max(error, Math.abs(step / 6 * (k1[i] - 2 * k2[i] + k3[i])));
    if (error <= TOL || step < 1e-9) { t += step; y = next; f0 = f2; J = null; }
    const grow = Math.min(4, Math.max(0.2, 0.8 * Math.cbrt(TOL / Math.max(error, 1e-14))));
    if (step === h || error > TOL) h = step * grow;
  }
  return [y, h];
}

function simulate(mode, condition) {
  const c = prepare(mode, condition), { m, steps, times } = c;
  const nS = m.species.length, nR = m.reactions.length, S = m.stoich;
  const add = (base, xi) => base.map((v, i) => { let s = v; for (let j = 0; j < nR; j++) s += S[i][j] * xi[j]; return s; });
  let now = c.initial.slice(), env = c.env.slice();
  const amounts = [], extents = [], envRows = [], external = [];
  let base, xi, before, h = 1e-3;
  for (let k = 0; k <= steps; k++) {
    const added = new Array(nS).fill(0), changes = c.changes.filter((e) => e.step === k);
    for (const e of changes) {
      const i = m.envKeys.indexOf(e.key);
      if (i >= 0) env[i] = e.value;
      else { const s = m.species.indexOf(e.key); added[s] += e.value - now[s]; now[s] = e.value; }
    }
    amounts.push(now.slice()); envRows.push(env.slice()); external.push(added);
    if (k === steps) break;
    if (k === 0 || changes.length) { base = now.slice(); xi = new Array(nR).fill(0); before = xi; h = 1e-3; }
    const slope = (y) => RATES[mode](add(base, y).map((v) => Math.max(v, D.solverFloor)), env, m.kinetics, m.volumes);
    [xi, h] = integrate(slope, xi, times[k + 1] - times[k], h);
    // 반응은 한 방향으로만 진행하므로, 수치 오차로 생긴 미세한 감소를 없앤다.
    const progress = xi.map((v, j) => Math.max(v, before[j]));
    extents.push(progress.map((v, j) => v - before[j]));
    before = progress;
    now = add(base, progress).map((v) => Math.max(v, 0));
  }
  return { mode, times, amounts, extents, env: envRows, external, dt: c.dt };
}

// ---------------------------------------------------------------- 신경망
function unpack(text) {
  const raw = atob(text), bytes = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
  return Array.from(new Float32Array(bytes.buffer));
}

function loadNet(mode) {
  const saved = D.models[mode];
  if (!saved) return null;
  const norm = {};
  for (const [k, v] of Object.entries(saved.norm)) norm[k] = unpack(v);
  return { mode, weights: saved.weights.map(unpack), biases: saved.biases.map(unpack), norm, tEnd: saved.tEnd };
}

const softplus = (x) => (x > 30 ? x : Math.log1p(Math.exp(x)));

function features(norm, amounts, env) {
  const x = [];
  amounts.forEach((v, i) => x.push((v - norm.amount_mean[i]) / norm.amount_std[i]));
  amounts.forEach((v, i) => x.push((Math.log(v + D.smallAmount) - norm.log_mean[i]) / norm.log_std[i]));
  env.forEach((v, i) => x.push((v - norm.env_mean[i]) / norm.env_std[i]));
  env.forEach((v, i) => x.push((Math.log1p(v) - norm.env_log_mean[i]) / norm.env_log_std[i]));
  return x;
}

/** 신경망의 각 층을 지난 값. 마지막 값은 활성화 함수를 거치기 전의 출력이다. */
function forward(net, x) {
  const inputs = [x], sums = [];
  net.weights.forEach((W, l) => {
    const a = inputs[l], b = net.biases[l], out = new Array(b.length);
    for (let i = 0; i < b.length; i++) {
      let s = b[i];
      for (let j = 0, o = i * a.length; j < a.length; j++) s += W[o + j] * a[j];
      out[i] = s;
    }
    sums.push(out);
    if (l < net.weights.length - 1) inputs.push(out.map((z) => z / (1 + Math.exp(-z))));
  });
  return { inputs, sums, output: sums[sums.length - 1] };
}

/** 남은 반응물에 맞추어 진행량을 줄여 물질량이 음수가 되지 않게 한다. */
function limitExtents(S, amounts, e) {
  const nR = e.length, T = D.tolerance;
  for (let round = 0; round < 10; round++) {
    const ratio = S.map((row, i) => {
      let need = 0, have = amounts[i];
      for (let j = 0; j < nR; j++) row[j] < 0 ? (need -= row[j] * e[j]) : (have += row[j] * e[j]);
      return Math.min(1, (have + T) / (need + T));
    });
    e = e.map((v, j) => { let least = 1; S.forEach((row, i) => { if (row[j] < 0) least = Math.min(least, ratio[i]); }); return v * least; });
  }
  let share = 1;
  S.forEach((row, i) => {
    let change = 0;
    for (let j = 0; j < nR; j++) change += row[j] * e[j];
    if (change < 0) share = Math.min(share, (amounts[i] + T) / Math.max(-change, T));
  });
  return e.map((v) => v * share);
}

function predict(net, condition) {
  const mode = net.mode, c = prepare(mode, condition), { m, steps, times } = c;
  const inner = Math.round(c.dt / D.dt);
  if (inner < 1 || Math.abs(c.dt / D.dt - inner) > 1e-6)
    throw new InputError(`AI 예측의 표시 간격은 ${g(D.dt)}분의 배수로 입력해 주세요. 더 촘촘히 보려면 계산 엔진을 선택해 주세요.`);
  let now = c.initial.slice(), env = c.env.slice();
  const amounts = [], extents = [], envRows = [], external = [];
  for (let k = 0; k <= steps; k++) {
    const added = new Array(now.length).fill(0);
    for (const e of c.changes.filter((x) => x.step === k)) {
      const i = m.envKeys.indexOf(e.key);
      if (i >= 0) env[i] = e.value;
      else { const s = m.species.indexOf(e.key); added[s] += e.value - now[s]; now[s] = e.value; }
    }
    amounts.push(now.slice()); envRows.push(env.slice()); external.push(added);
    if (k === steps) break;
    const total = new Array(m.reactions.length).fill(0);
    for (let r = 0; r < inner; r++) {
      const raw = forward(net, features(net.norm, now, env)).output.map((z, j) => softplus(z) * net.norm.extent_scale[j]);
      const e = limitExtents(m.stoich, now, raw);
      now = now.map((v, i) => Math.max(0, m.stoich[i].reduce((s, a, j) => s + a * e[j], v)));
      e.forEach((v, j) => (total[j] += v));
    }
    extents.push(total);
  }
  return { mode, times, amounts, extents, env: envRows, external, dt: c.dt };
}

function rangeWarnings(mode, condition, tEnd) {
  const m = D.modes[mode], out = [];
  const check = (key, value, when = "") => {
    const [low, high] = m.trainRanges[key], s = m.inputs[key];
    if (value < low || value > high)
      out.push(`${when}'${s.label}' 값 ${g(value)}은(는) 학습 범위(${g(low)}~${g(high)} ${s.unit})를 벗어나 AI 예측이 부정확할 수 있습니다.`);
  };
  for (const [k, v] of Object.entries({ ...presetValues(mode, condition.preset), ...condition.inputs })) check(k, Number(v));
  for (const e of condition.events || []) check(e.key, Number(e.value), `${g(e.time)}분에 바꾼 `);
  if (condition.tEnd > tEnd)
    out.push(`총 시간 ${g(condition.tEnd)}분이 학습한 길이(${g(tEnd)}분)보다 길어 뒤로 갈수록 AI 예측이 부정확할 수 있습니다.`);
  return out;
}

// ---------------------------------------------------------------- 결과 정리
/** 화면용 물질량: 두 구획에 나뉜 물질은 합친다. {물질: [시각별 양]} */
function observed(result) {
  const m = D.modes[result.mode], out = {};
  for (const [name, parts] of Object.entries(m.observed)) {
    const index = parts.map((p) => m.species.indexOf(p));
    out[name] = result.amounts.map((row) => index.reduce((s, i) => s + row[i], 0));
  }
  return out;
}

function reactionRows(result, step) {
  const m = D.modes[result.mode];
  const side = (group, x) => Object.entries(group).map(([s, c]) => `${m.speciesLabel[s]} ${g(c * x, 3)}`).join(", ");
  return m.reactions.map((r, j) => [r, result.extents[step][j]]).filter(([, x]) => x >= 1e-4).map(([r, x]) => ({
    advanced: r.advanced,
    cells: [`${g(result.times[step])}~${g(result.times[step + 1])}`, r.place, r.name + (r.advanced ? " (심화)" : ""),
            side(r.consumed, x), side(r.produced, x), (x / result.dt).toFixed(3)] }));
}

function limitingFactor(light, co2, celsius) {
  const m = D.modes.photosynthesis, k = m.kinetics;
  const l = sat(light, k.k_light), c = sat(co2 / m.volumes[0], k.km_co2), t = temperatureFactor(celsius, k);
  if (Math.min(l, c, t) >= k.enough) return "none";
  if (k.light_support * l < k.vmax_fixation * c * t || l === 0) return "light";
  return c <= t ? "co2" : "temperature";
}

// ---------------------------------------------------------------- 해설
const n2 = (x) => (Math.abs(x) < 0.005 ? "0" : x.toFixed(2));

function outlook(res, step, names) {
  if (step + 1 >= res.extents.length)
    return "선택한 시간 범위의 마지막 구간입니다. 총 시간을 늘리면 그다음 변화를 볼 수 있습니다.";
  const species = D.modes[res.mode].species, t = res.times;
  const sum = (row, parts) => parts.reduce((s, p) => s + row[species.indexOf(p)], 0);
  const changes = names.map(([name, parts]) => {
    const now = sum(res.amounts[step + 1], parts), after = sum(res.amounts[step + 2], parts);
    return { name, now, after, size: Math.abs(after - now) / (Math.abs(now) + 0.5) };
  }).filter((c) => Math.abs(c.after - c.now) >= 0.01).sort((a, b) => b.size - a.size).slice(0, 3);
  if (!changes.length) return "이 예측에서는 다음 간격에도 물질량이 거의 변하지 않습니다.";
  const text = changes.map((c) => `${c.name} ${n2(c.now)} → ${n2(c.after)} mmol(${c.after > c.now ? "증가" : "감소"})`).join(", ");
  const changed = res.env[step + 1].some((v, i) => v !== res.env[step][i])
    || res.external[step + 1].some((v) => Math.abs(v) > 0) || res.external[step + 2].some((v) => Math.abs(v) > 0);
  return `${g(t[step + 1])}분에서 ${g(t[step + 2])}분 사이의 예측: ${text}.` +
    (changed ? " 이 무렵에 사용자가 조건을 바꾼 영향이 포함됩니다." : "");
}

/** step번째 시간 간격의 해설. [제목, 본문] 4개를 돌려준다. */
function explain(res, step) {
  const m = D.modes[res.mode], T = D.terms, x = {}, a = {}, env = {};
  m.reactions.forEach((r, j) => (x[r.id] = res.extents[step][j]));
  m.species.forEach((s, i) => (a[s] = res.amounts[step + 1][i]));
  m.envKeys.forEach((k, i) => (env[k] = res.env[step][i]));
  const span = `${g(res.times[step])}~${g(res.times[step + 1])}분`;
  const parts = res.mode === "respiration" ? explainRespiration(x, a, env, span, T) : explainPhotosynthesis(x, a, env, span, T);
  const names = res.mode === "respiration"
    ? [["포도당", ["glucose"]], ["젖산", ["lactate"]], ["ATP", ["atp"]], ["NADH", ["nadh_c", "nadh_m"]],
       ["O2", ["o2"]], ["피루브산", ["pyruvate_c", "pyruvate_m"]]]
    : [["포도당", ["glucose"]], ["CO2", ["co2"]], ["O2", ["o2"]], ["RuBP", ["rubp"]], ["3-PG", ["pga"]],
       ["G3P", ["g3p"]], ["ATP", ["atp"]]];
  return [["지금 일어나는 일", parts.now], ["그 이유", parts.why],
          ["다음에 예상되는 변화", outlook(res, step, names)], ["관련 교과 개념", parts.concept]];
}

function explainRespiration(x, a, env, span, T) {
  const glyc = 2 * x.glycolysis, made = glyc + x.tca + x.atp_synthase;
  const now = `${span} 동안 ${T.glycolysis}에서 포도당 ${n2(x.glycolysis)} mmol이 분해되고, ATP는 모두 ${n2(made)} mmol 생겼습니다` +
    `(${T.glycolysis}의 순생성 ${n2(glyc)}, ${T.tca} ${n2(x.tca)}, ${T.oxphos} ${n2(x.atp_synthase)}). ` +
    `${T.lactate_fermentation}로 생긴 젖산은 ${n2(x.lactate_fermentation)} mmol입니다.`;
  let why, concept;
  if (made < 0.01) {
    why = "ATP가 거의 만들어지지 않습니다. " + (a.glucose < 0.05
      ? "포도당이 바닥나 분해할 물질이 없기 때문입니다. 이 모델은 지방과 단백질의 분해를 다루지 않습니다."
      : "ATP가 이미 충분하거나, 반응에 필요한 NAD+나 ATP가 부족하기 때문입니다.");
    concept = `${T.glycolysis}의 투자 단계, 에너지원의 필요성`;
  } else if (env.rotenone && a.nadh_m > a.nad_m) {
    why = `로테논이 NADH에서 오는 전자의 전달을 막았습니다. 바탕질의 NADH는 ${n2(a.nadh_m)} mmol로 쌓이고 ` +
      `NAD+는 ${n2(a.nad_m)} mmol로 줄어, NAD+가 필요한 ${T.pyruvate_oxidation}와 ${T.tca}가 억제됩니다. ` +
      `남는 피루브산은 ${T.lactate_fermentation}로 갑니다.`;
    concept = "전자전달계의 저해, NAD+ 재생";
  } else if (a.o2 < 0.1) {
    why = `O2가 ${n2(a.o2)} mmol로 바닥나 전자를 마지막으로 받을 물질이 없습니다. 바탕질의 NADH는 ${n2(a.nadh_m)} mmol, ` +
      `NAD+는 ${n2(a.nad_m)} mmol입니다. NAD+가 부족해 ${T.pyruvate_oxidation}와 ${T.tca}가 억제되고, ` +
      `${T.lactate_fermentation}가 NAD+를 재생해 ${T.glycolysis}이 이어집니다.`;
    concept = `최종 전자 수용체 O2, ${T.lactate_fermentation}의 의의(NAD+ 재생)`;
  } else if (x.lactate_fermentation > x.pyruvate_oxidation) {
    why = `O2가 ${n2(a.o2)} mmol 남아 있지만 ATP 소비가 빨라 ${T.glycolysis}이 ${T.pyruvate_oxidation}보다 앞서 나갑니다. ` +
      "처리하지 못한 피루브산이 젖산으로 바뀝니다.";
    concept = "세포호흡과 발효의 동시 진행";
  } else {
    why = `O2가 ${n2(a.o2)} mmol 있어 전자전달이 이어지고, NADH가 NAD+로 돌아갑니다. ` +
      "전자전달로 막 사이 공간에 쌓인 H+가 ATP 합성효소를 지나며 ATP를 만듭니다.";
    concept = `${T.oxphos}, ${T.chemiosmosis}, ${T.substrate_level}`;
  }
  return { now, why, concept };
}

function explainPhotosynthesis(x, a, env, span, T) {
  const now = `${span} 동안 ${T.photolysis}로 O2 ${n2(x.photolysis)} mmol이 생기고, ${T.photophosphorylation}로 ATP ` +
    `${n2(x.photophosphorylation)} mmol이 합성되었습니다. ${T.carbon_fixation}으로 CO2 ${n2(x.carbon_fixation)} mmol이 쓰이고 ` +
    `포도당 ${n2(x.glucose_synthesis)} mmol이 만들어졌습니다.`;
  let why, concept;
  if (env.light === 0) {
    why = `빛이 없어 ${T.light_reaction}이 멈추고 ATP가 ${n2(a.atp)} mmol로 부족합니다. ${T.reduction}과 ${T.regeneration}은 ` +
      `ATP가 있어야 하므로 느려지지만, ${T.carbon_fixation}은 RuBP가 남아 있는 동안 이어집니다. 그래서 3-PG는 늘고` +
      `(현재 ${n2(a.pga)} mmol) RuBP는 줄어듭니다(현재 ${n2(a.rubp)} mmol).`;
    concept = `${T.light_reaction}의 산물(ATP, NADPH)과 ${T.calvin_cycle}의 관계`;
  } else if (a.co2 < 0.1) {
    why = `CO2가 ${n2(a.co2)} mmol로 바닥나 ${T.carbon_fixation}이 멈췄습니다. 빛이 있어 3-PG를 RuBP로 되돌리는 반응은 ` +
      `잠시 이어지므로 3-PG는 줄고(현재 ${n2(a.pga)} mmol) RuBP는 많아집니다(현재 ${n2(a.rubp)} mmol).`;
    concept = `${T.calvin_cycle}, RuBP의 역할`;
  } else {
    const key = limitingFactor(env.light, a.co2, env.temperature);
    why = {
      light: `현재의 제한 요인은 빛의 세기입니다. ${T.light_reaction}에서 만드는 ATP와 NADPH의 양이 ${T.calvin_cycle}의 속도를 정합니다.`,
      co2: `현재의 제한 요인은 CO2 농도입니다(남은 CO2 ${n2(a.co2)} mmol). 빛을 더 세게 해도 광합성 속도는 크게 늘지 않습니다.`,
      temperature: `현재의 제한 요인은 온도입니다. ${T.calvin_cycle}은 효소가 촉매하므로 온도의 영향을 크게 받습니다.`,
      none: "빛의 세기, CO2 농도, 온도가 모두 충분해 뚜렷한 제한 요인이 없습니다." }[key];
    concept = `광합성의 제한 요인(${D.limitLabels[key]}), ${T.photophosphorylation}`;
  }
  return { now, why, concept };
}

if (typeof module !== "undefined")
  module.exports = { InputError, simulate, predict, loadNet, observed, explain, limitingFactor, rangeWarnings, reactionRows, features, forward, softplus, g };
