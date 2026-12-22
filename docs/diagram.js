// 세포 소기관 그림(SVG). visualization.py의 그림을 옮긴 것이다.
"use strict";
const DD = typeof DATA !== "undefined" ? DATA : require("./data.js");
const INK = "#191919";
const LEVELS = { high: ["#ffdc8a", "#a86400", "활발"], low: ["#fff6de", "#b99a5b", "느림"], off: ["#f1f1f1", "#a0a0a0", "거의 멈춤"] };

const box = (x, y, w, h, title, detail, level) => {
  const [fill, stroke, state] = LEVELS[level];
  return `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="8" fill="${fill}" stroke="${stroke}" stroke-width="${level === "high" ? 2.5 : 1}"/>` +
    `<text x="${x + w / 2}" y="${y + 18}" text-anchor="middle" font-size="13" font-weight="700" fill="${INK}">${title}</text>` +
    `<text x="${x + w / 2}" y="${y + 34}" text-anchor="middle" font-size="11" fill="${INK}">${detail} · ${state}</text>`;
};
const arrow = (x1, y1, x2, y2, level, text = "", tx, ty, anchor = "start") => {
  const color = { high: "#1668c7", low: "#7fa9d8", off: "#cfcfcf" }[level], width = { high: 4, low: 2, off: 1.5 }[level];
  const dx = Math.sign(x2 - x1), dy = Math.sign(y2 - y1), bx = x2 - 9 * dx, by = y2 - 9 * dy;
  return `<line x1="${x1}" y1="${y1}" x2="${bx}" y2="${by}" stroke="${color}" stroke-width="${width}"/>` +
    `<polygon points="${x2},${y2} ${bx - 6 * dy},${by - 6 * dx} ${bx + 6 * dy},${by + 6 * dx}" fill="${color}"/>` +
    (text ? `<text x="${tx}" y="${ty}" font-size="11" fill="${INK}" text-anchor="${anchor}">${text}</text>` : "");
};
const label = (x, y, text, size = 12, anchor = "start", weight = 400) =>
  `<text x="${x}" y="${y}" font-size="${size}" text-anchor="${anchor}" font-weight="${weight}" fill="${INK}">${text}</text>`;

function mitochondrion(lv, T) {
  const order = ["off", "low", "high"];
  const etc = order.indexOf(lv.etc_nadh) >= order.indexOf(lv.etc_fadh2) ? lv.etc_nadh : lv.etc_fadh2;
  return [
    '<rect x="1" y="1" width="358" height="468" rx="14" fill="#eef6ff" stroke="#b7cbe0"/>',
    label(12, 20, T.cytosol, 13, "start", 700),
    label(12, 53, "포도당", 12, "start", 700),
    arrow(52, 49, 82, 49, lv.glycolysis),
    box(84, 28, 134, 42, T.glycolysis, "ATP·NADH", lv.glycolysis),
    arrow(150, 70, 150, 104, lv.glycolysis),
    label(107, 120, "피루브산", 12, "start", 700),
    arrow(170, 115, 226, 115, lv.lactate_fermentation),
    box(228, 94, 124, 42, T.lactate_fermentation, "NAD+ 재생",
             lv.lactate_fermentation),
    // 마이토콘드리아: 외막, 막 사이 공간, 내막, 바탕질
    '<rect x="8" y="150" width="344" height="312" rx="38" fill="#fde5d6" stroke="#c0713f" stroke-width="2"/>',
    label(200, 167, T.mitochondria, 12, "start", 700),
    '<rect x="22" y="174" width="316" height="196" rx="26" fill="#fff" stroke="#c0713f" stroke-width="4"/>',
    label(36, 194, "바탕질", 12, "start", 700),
    arrow(130, 126, 130, 204, lv.pyruvate_transport),
    box(40, 206, 134, 42, T.pyruvate_oxidation, "CO2·NADH",
             lv.pyruvate_oxidation),
    arrow(174, 227, 198, 227, lv.tca),
    box(200, 206, 128, 42, T.tca, "CO2·NADH", lv.tca),
    label(186, 264, "아세틸 CoA", 11, "middle"),
    arrow(90, 250, 90, 346, lv.etc_nadh, "NADH·FADH2의 전자", 98, 300),
    label(261, 340, "ATP 생성", 11, "middle"),
    // 내막에 걸친 전자전달계와 ATP 합성효소
    box(34, 349, 150, 42, "전자전달계", "O2 → H2O", etc),
    box(196, 349, 130, 42, "ATP 합성효소", T.chemiosmosis, lv.atp_synthase),
    arrow(110, 393, 110, 424, etc, "H+ 능동수송", 102, 412, "end"),
    arrow(262, 424, 262, 393, lv.atp_synthase, "H+ 촉진확산", 270, 412),
    label(186, 408, "내막", 11, "middle"),
    label(180, 440, `${T.intermembrane} (H+ 농도 높음)`, 12, "middle", 700),
    label(180, 456, "외막", 11, "middle"),
  ].join("");
}

function chloroplast(lv, T, light) {
  const sun = light ? "#f2a600" : "#bdbdbd";
  return [
    '<rect x="1" y="1" width="358" height="468" rx="40" fill="#e9f7e6" stroke="#4b8b3b" stroke-width="2.5"/>',
    label(180, 22, T.chloroplast, 13, "middle", 700),
    `<circle cx="42" cy="48" r="13" fill="${sun}"/>`,
    label(62, 53, light ? "빛 있음" : "빛 없음", 12, "start", 700),
    // 타이라코이드
    '<rect x="14" y="88" width="332" height="132" rx="24" fill="#cfe9c5" stroke="#3b7a2c" stroke-width="4"/>',
    label(180, 80, `${T.thylakoid_membrane} (${T.light_reaction})`, 12, "middle", 700),
    label(180, 112, `${T.lumen} (H+ 농도 높음)`, 12, "middle", 700),
    label(72, 190, "H2O → O2 + H+", 11, "middle"),
    label(184, 176, "순환 전자 흐름", 11, "middle"),
    label(184, 190, LEVELS[lv.cyclic_flow][2], 11, "middle"),
    // 타이라코이드 막에 걸친 광계와 ATP 합성효소
    box(22, 199, 100, 42, "광계 II", "광분해", lv.photolysis),
    arrow(122, 220, 134, 220, lv.noncyclic_flow),
    box(136, 199, 96, 42, "광계 I", "NADPH", lv.noncyclic_flow),
    box(242, 199, 98, 42, "ATP 합성효소", "ATP", lv.photophosphorylation),
    arrow(292, 140, 292, 197, lv.photophosphorylation, "H+ 촉진확산", 284, 156, "end"),
    arrow(184, 243, 184, 263, lv.noncyclic_flow, "NADPH", 176, 257, "end"),
    arrow(292, 243, 292, 263, lv.photophosphorylation, "ATP", 300, 257),
    // 캘빈회로
    label(20, 258, T.stroma, 13, "start", 700),
    '<rect x="14" y="264" width="332" height="150" rx="18" fill="#fff" stroke="#9cc48f"/>',
    label(180, 282, T.calvin_cycle, 12, "middle", 700),
    box(24, 292, 118, 42, T.carbon_fixation, "CO2 사용", lv.carbon_fixation),
    arrow(142, 313, 206, 313, lv.reduction, "3-PG", 172, 304, "middle"),
    box(208, 292, 130, 42, T.reduction, "ATP·NADPH", lv.reduction),
    arrow(272, 334, 272, 362, lv.reduction, "G3P", 280, 353),
    box(200, 364, 138, 42, T.regeneration, "ATP 사용", lv.regeneration),
    arrow(200, 385, 84, 385, lv.regeneration, "RuBP", 142, 402, "middle"),
    arrow(84, 385, 84, 336, lv.regeneration),
    arrow(330, 407, 330, 444, lv.glucose_synthesis),
    label(318, 440, "G3P → 엽록체 밖에서 포도당 합성", 12, "end", 700),
  ].join("");
}

/** step번째 시간 간격의 활발한 장소와 물질 이동을 그린다. */
function cellDiagram(result, step) {
  const m = DD.modes[result.mode], T = DD.terms, lv = {}, active = [];
  m.reactions.forEach((r, j) => {
    const reference = DD.activeRate[r.id];
    if (!reference) return;
    const rate = result.extents[step][j] / result.dt;
    lv[r.id] = rate >= reference ? "high" : rate >= reference * 0.05 ? "low" : "off";
    if (lv[r.id] === "high") active.push(r.name);
  });
  const cell = result.mode === "respiration";
  const alt = `${cell ? "세포질과 마이토콘드리아" : "엽록체"} 그림. 활발한 반응: ${active.join(", ") || "없음"}`;
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 360 470" role="img" aria-label="${alt}" font-family="sans-serif">` +
    (cell ? mitochondrion(lv, T) : chloroplast(lv, T, result.env[step][0] > 0)) + "</svg>";
}
if (typeof module !== "undefined") module.exports = { cellDiagram };
