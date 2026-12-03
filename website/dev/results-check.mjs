#!/usr/bin/env node
// Checks website/data/pilot-results.json, then the full robot and human run
// data through full-results-check.mjs.
//
// 1. Internal consistency: confusion matrices against per-action support,
//    precision, recall, F1, accuracy and split counts; best_epoch against the
//    history; no local paths or machine-specific fields.
// 2. If the source report is available (a file path argument, or the pinned
//    commit through `git show` after `git fetch origin andrew`), rebuilds the
//    data and checks that it is identical to the committed file.
//
//   node website/dev/results-check.mjs [report.json]
import { readFileSync } from 'node:fs';
import { OUTPUT, SOURCE, buildResults, readReport, serialize } from './build-results-data.mjs';
import { runFullChecks, runStaticChecks } from './full-results-check.mjs';

let failed = 0;
function check(name, ok, detail = '') {
  if (ok) console.log(`PASS  ${name}`);
  else { failed += 1; console.log(`FAIL  ${name}${detail ? `: ${detail}` : ''}`); }
}
const close = (a, b) => Math.abs(a - b) <= 1e-12;

const text = readFileSync(OUTPUT, 'utf8');
const data = JSON.parse(text);
const ORDER = ['f', 'cc', 'cbr'];

check('source block points at the pinned report',
  data.source.file === SOURCE.file && data.source.branch === SOURCE.branch && data.source.commit === SOURCE.commit);

for (const name of ['validation', 'test']) {
  const e = data[name];
  const m = e.confusion_matrix;
  check(`${name}: action order is f, cc, cbr`, JSON.stringify(e.action_order) === JSON.stringify(ORDER));
  check(`${name}: confusion matrix is 3x3 integers`,
    m.length === 3 && m.every((r) => r.length === 3 && r.every(Number.isInteger)));
  const total = m.flat().reduce((a, b) => a + b, 0);
  const trace = m[0][0] + m[1][1] + m[2][2];
  check(`${name}: matrix total equals decision_count (${e.decision_count})`, total === e.decision_count);
  check(`${name}: decision_count equals dataset.splits.${name}`, e.decision_count === data.dataset.splits[name].decision_count);
  check(`${name}: accuracy equals trace / total`, close(e.accuracy, trace / total));
  ORDER.forEach((a, i) => {
    const p = e.per_action[a];
    const row = m[i].reduce((x, y) => x + y, 0);
    const col = m.reduce((x, r) => x + r[i], 0);
    const precision = m[i][i] / col;
    const recall = m[i][i] / row;
    check(`${name}/${a}: row sum equals support (${p.support})`, row === p.support);
    check(`${name}/${a}: support equals dataset action_counts`, p.support === data.dataset.splits[name].action_counts[a]);
    check(`${name}/${a}: precision, recall and F1 match the matrix (rows actual, columns predicted)`,
      close(p.precision, precision) && close(p.recall, recall)
        && close(p.f1, (2 * precision * recall) / (precision + recall)));
  });
}

const h = data.history;
const minLoss = Math.min(...h.map((x) => x.validation.loss));
const argmin = h.find((x) => x.validation.loss === minLoss).epoch;
check('epochs_trained equals history length', data.epochs_trained === h.length);
check('history epochs are 1..n', h.every((x, i) => x.epoch === i + 1));
check(`best_epoch (${data.best_epoch}) has the lowest validation loss in the history`, data.best_epoch === argmin);
const best = h[data.best_epoch - 1].validation;
check('validation block matches the best epoch in the history',
  data.validation.loss === best.loss && data.validation.accuracy === best.accuracy);
check('epochs run do not exceed the configured limit', data.epochs_trained <= data.training.epochs);

const splitSum = (k) => ['train', 'validation', 'test'].reduce((a, s) => a + data.dataset.splits[s][k], 0);
check('split hand counts add up to the deduplicated hands', splitSum('hand_count') === data.dataset.deduplication.unique_hands);

const banned = ['device', 'num_workers', 'num_threads', 'torch_version', 'checkpoint', 'source_path'];
const strings = [];
const keys = [];
(function walk(o) {
  if (Array.isArray(o)) o.forEach(walk);
  else if (o && typeof o === 'object') for (const [k, v] of Object.entries(o)) { keys.push(k); walk(v); }
  else if (typeof o === 'string') strings.push(o);
})(data);
check('no absolute paths', !strings.some((s) => s.startsWith('/') || /^[A-Za-z]:\\/.test(s) || s.includes('/home/')));
check('no machine-specific fields', !keys.some((k) => banned.includes(k)) && !('source' in data.dataset));

let report = null;
try { report = readReport(process.argv[2]); } catch (err) {
  console.log(`SKIP  rebuild from report.json (not available: ${String(err.message).split('\n')[0]})`);
}
if (report) {
  check('committed JSON is identical to a fresh build from report.json', serialize(buildResults(report)) === text);
  // Independent of the builder: every value on the site sits at the same path in report.json.
  const mismatches = [];
  let leaves = 0;
  (function walk(o, path) {
    if (o && typeof o === 'object') { for (const [k, v] of Object.entries(o)) walk(v, [...path, k]); return; }
    leaves += 1;
    const r = path.reduce((x, k) => (x == null ? undefined : x[k]), report);
    if (r !== o) mismatches.push(path.join('.'));
  })(Object.fromEntries(Object.entries(data).filter(([k]) => k !== 'source')), []);
  check(`all ${leaves} values equal report.json at the same path`, mismatches.length === 0, mismatches.slice(0, 5).join(', '));
}

console.log('\n== Full robot and human runs');
runFullChecks(check);
runStaticChecks(check);

console.log(failed ? `\n${failed} check(s) failed` : '\nAll checks passed');
process.exit(failed ? 1 : 0);
