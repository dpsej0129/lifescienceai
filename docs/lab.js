// AI 학습실: 브라우저 안에서 작은 신경망을 학습시킨다(체험용).
// 본 학습(ml/train.py)과 달리 한 단계 예측 오차만 줄이는 간단한 방법을 쓴다.
"use strict";

function randomSource(seed) {  // mulberry32: 같은 시드는 같은 순서를 만든다.
  return () => { seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
const pause = () => new Promise((r) => setTimeout(r));

function randomCondition(mode, random) {
  const m = D.modes[mode], inputs = {}, names = Object.keys(m.presets);
  for (const [k, [low, high]] of Object.entries(m.trainRanges)) inputs[k] = low + (high - low) * random();
  if (mode === "respiration") inputs.rotenone = random() < 0.2 ? 1 : 0;
  // 산소 부족이나 빛 차단 같은 상황도 고르게 배우도록 절반에는 프리셋의 값을 넣는다.
  const preset = names[Math.floor(random() * names.length)];
  if (random() < 0.5) Object.assign(inputs, m.presets[preset]);
  return { preset: names[0], inputs, tEnd: m.tEnd };
}

async function makeData(mode, count, progress) {
  const random = randomSource(2022), runs = [];
  for (let i = 0; i < count; i++) {
    runs.push(simulate(mode, randomCondition(mode, random)));
    if (i % 5 === 0) { progress(i / count); await pause(); }
  }
  const a = Math.round(count * 0.7), b = Math.round(count * 0.85);
  return { mode, train: runs.slice(0, a), validation: runs.slice(a, b), test: runs.slice(b) };
}

const steps = (runs) => runs.flatMap((r) => r.extents.map((e, k) => ({ amounts: r.amounts[k], env: r.env[k], extents: e })));

function normalization(rows) {
  const stats = (get) => {
    const v = rows.map(get), size = v[0].length, mean = [], std = [];
    for (let i = 0; i < size; i++) {
      const avg = v.reduce((s, x) => s + x[i], 0) / v.length;
      const sd = Math.sqrt(v.reduce((s, x) => s + (x[i] - avg) ** 2, 0) / v.length);
      mean.push(avg); std.push(sd < 1e-8 ? 1 : sd);
    }
    return [mean, std];
  };
  const n = {};
  [n.amount_mean, n.amount_std] = stats((r) => r.amounts);
  [n.log_mean, n.log_std] = stats((r) => r.amounts.map((x) => Math.log(x + D.smallAmount)));
  [n.env_mean, n.env_std] = stats((r) => r.env);
  [n.env_log_mean, n.env_log_std] = stats((r) => r.env.map(Math.log1p));
  n.extent_scale = stats((r) => r.extents)[1];
  return n;
}

function newNet(mode, norm, hidden, random) {
  const sizes = [2 * (norm.amount_mean.length + norm.env_mean.length), hidden, hidden, norm.extent_scale.length];
  const weights = [], biases = [];
  for (let l = 0; l < 3; l++) {
    const limit = 1 / Math.sqrt(sizes[l]);
    weights.push(Array.from({ length: sizes[l] * sizes[l + 1] }, () => (2 * random() - 1) * limit));
    biases.push(Array.from({ length: sizes[l + 1] }, () => (2 * random() - 1) * limit));
  }
  return { mode, weights, biases, norm, tEnd: D.modes[mode].tEnd };
}

const BETA = 0.1;  // 작은 오차는 제곱으로, 큰 오차는 절댓값으로 세는 경계
const smooth = (d) => (Math.abs(d) < BETA ? 0.5 * d * d / BETA : Math.abs(d) - 0.5 * BETA);

/** 한 자료의 손실. grads가 있으면 역전파로 기울기를 더한다. */
function lossOf(net, row, grads) {
  const { inputs, sums, output } = forward(net, row.x), n = output.length;
  let loss = 0, delta = output.map((z, j) => {
    const d = softplus(z) - row.y[j];
    loss += smooth(d) / n;
    return Math.max(-1, Math.min(1, d / BETA)) / n / (1 + Math.exp(-z));
  });
  if (!grads) return loss;
  for (let l = net.weights.length - 1; l >= 0; l--) {
    const a = inputs[l], W = net.weights[l], gW = grads.weights[l], gb = grads.biases[l], back = new Array(a.length).fill(0);
    for (let i = 0; i < delta.length; i++) {
      const di = delta[i], o = i * a.length;
      gb[i] += di;
      for (let j = 0; j < a.length; j++) { gW[o + j] += di * a[j]; back[j] += di * W[o + j]; }
    }
    if (l) delta = back.map((v, j) => { const z = sums[l - 1][j], s = 1 / (1 + Math.exp(-z)); return v * (s + z * s * (1 - s)); });
  }
  return loss;
}

/** 학습. job.stop을 true로 바꾸면 멈춘다. 검증 손실이 가장 작았던 때의 신경망을 돌려준다. */
async function trainNet(data, { epochs, rate, hidden }, job, onEpoch) {
  const random = randomSource(7), rows = steps(data.train), norm = normalization(rows);
  const ready = (rs) => rs.map((r) => ({ x: features(norm, r.amounts, r.env), y: r.extents.map((v, j) => v / norm.extent_scale[j]) }));
  const train = ready(rows), valid = ready(steps(data.validation)), net = newNet(data.mode, norm, hidden, random);
  const params = [...net.weights, ...net.biases], m1 = params.map((p) => p.map(() => 0)), m2 = params.map((p) => p.map(() => 0));
  let t = 0, best = null, clock = performance.now();
  const breathe = async () => { if (performance.now() - clock > 40) { await pause(); clock = performance.now(); } };
  for (let epoch = 1; epoch <= epochs && !job.stop; epoch++) {
    for (let i = train.length - 1; i > 0; i--) { const j = Math.floor(random() * (i + 1)); [train[i], train[j]] = [train[j], train[i]]; }
    let total = 0, seen = 0;
    for (let i = 0; i < train.length && !job.stop; i += 32) {
      const batch = train.slice(i, i + 32), grads = { weights: net.weights.map((p) => p.map(() => 0)), biases: net.biases.map((p) => p.map(() => 0)) };
      for (const row of batch) total += lossOf(net, row, grads);
      seen += batch.length; t++;
      [...grads.weights, ...grads.biases].forEach((grad, p) => {  // Adam
        for (let q = 0; q < grad.length; q++) {
          const gq = grad[q] / batch.length;
          m1[p][q] = 0.9 * m1[p][q] + 0.1 * gq; m2[p][q] = 0.999 * m2[p][q] + 0.001 * gq * gq;
          params[p][q] -= rate * (m1[p][q] / (1 - 0.9 ** t)) / (Math.sqrt(m2[p][q] / (1 - 0.999 ** t)) + 1e-8);
        }
      });
      await breathe();
    }
    if (!seen) break;
    let check = 0;
    for (const row of valid) { check += lossOf(net, row); await breathe(); }
    check /= valid.length;
    if (!Number.isFinite(check)) throw new Error("손실을 계산할 수 없습니다.");
    if (!best || check < best.loss) best = { loss: check, epoch, weights: net.weights.map((p) => p.slice()), biases: net.biases.map((p) => p.slice()) };
    onEpoch({ epoch, train: total / seen, validation: check });
  }
  if (!best) return null;
  return { net: { ...net, weights: best.weights, biases: best.biases }, epoch: best.epoch };
}

/** 시험 데이터에서 처음부터 끝까지 이어서 예측해 물질별 오차를 구한다. */
function evaluateNet(net, runs) {
  const m = D.modes[net.mode], names = Object.keys(m.observed), sums = names.map(() => [0, 0]);
  let count = 0;
  for (const run of runs) {
    const truth = observed(run), guess = observed(continueFrom(net, run));
    names.forEach((n, i) => truth[n].forEach((v, k) => { sums[i][0] += Math.abs(guess[n][k] - v); sums[i][1] += Math.abs(truth[n][0] - v); }));
    count += run.times.length;
  }
  return names.map((n, i) => [m.names[n], sums[i][0] / count, sums[i][1] / count]);
}

function continueFrom(net, run) {
  const m = D.modes[net.mode], inputs = {}, start = Object.fromEntries(m.species.map((s, i) => [s, run.amounts[0][i]]));
  for (const k of Object.keys(m.inputs)) inputs[k] = k in start ? start[k] : run.env[0][m.envKeys.indexOf(k)];
  if (net.mode === "respiration")
    Object.assign(inputs, { pyruvate: start.pyruvate_c, nad: start.nad_c + start.nad_m, nadh: start.nadh_c + start.nadh_m });
  return predict(net, { preset: Object.keys(m.presets)[0], inputs, tEnd: m.tEnd });
}

/** 저장해 둔 신경망 파일을 검사한다. */
function checkNet(net) {
  const m = D.modes[net?.mode];
  if (!m) throw new Error();
  const nS = m.species.length, nE = m.envKeys.length, nR = m.reactions.length, h = net.biases[0].length;
  const list = (v, n) => { if (!Array.isArray(v) || v.length !== n || !v.every(Number.isFinite)) throw new Error(); };
  if (net.weights.length !== 3 || net.biases.length !== 3 || !(h >= 1 && h <= 256)) throw new Error();
  const sizes = [2 * (nS + nE), h, h, nR];
  for (let l = 0; l < 3; l++) { list(net.weights[l], sizes[l] * sizes[l + 1]); list(net.biases[l], sizes[l + 1]); }
  for (const k of ["amount", "log"]) { list(net.norm[`${k}_mean`], nS); list(net.norm[`${k}_std`], nS); }
  for (const k of ["env", "env_log"]) { list(net.norm[`${k}_mean`], nE); list(net.norm[`${k}_std`], nE); }
  list(net.norm.extent_scale, nR);
  return { mode: net.mode, weights: net.weights, biases: net.biases, norm: net.norm, tEnd: m.tEnd };
}
