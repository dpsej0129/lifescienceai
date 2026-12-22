// tests/test_web.py가 부르는 비교용 프로그램. 표준 입력으로 받은 일을 하고 결과를 적는다.
const E = require("../docs/engine.js");
const { cellDiagram } = require("../docs/diagram.js");
const jobs = JSON.parse(require("fs").readFileSync(0, "utf8"));
process.stdout.write(JSON.stringify(jobs.map((job) => {
  if (job.do === "explain") return job.result.extents.map((_, k) => [E.explain(job.result, k), cellDiagram(job.result, k), E.reactionRows(job.result, k).map((r) => r.cells)]);
  try {
    if (job.do === "simulate") return E.simulate(job.mode, job.condition);
    if (job.do === "predict") return E.predict(E.loadNet(job.mode), job.condition);
    if (job.do === "warnings") return E.rangeWarnings(job.mode, job.condition, job.tEnd);
  } catch (e) { if (e instanceof E.InputError) return { error: e.message }; throw e; }
})));
