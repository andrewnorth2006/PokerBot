#!/usr/bin/env node
// Checks website/data/robot-full-results.json and human-full-results.json.
// Run on its own or through results-check.mjs (which also checks the pilot).
//
// 1. Internal consistency: confusion matrices against per-action support,
//    precision, recall, F1, accuracy and split counts; best_epoch against the
//    history; hand accounting; no local paths or machine-specific fields.
// 2. Undefined metrics: every metric with no examples or no predictions is
//    stored as 0 in report.json, listed in `coverage`, and never treated as a
//    measured value. The human run must list fold as having no examples.
// 3. Static numbers: the split tables written into data.html match the JSON.
// 4. If the pinned reports are available through Git (or passed with
//    --robot/--human), a fresh build is byte-identical and every copied value
//    equals report.json at the same path.
//
//   node website/dev/full-results-check.mjs [--robot report.json] [--human report.json]
import { readFileSync, readdirSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  ACTIONS, RUNS, buildCoverage, buildResults, outputPath, parseArgs, readReport, serialize,
} from './build-full-results-data.mjs';

const here = dirname(fileURLToPath(import.meta.url));
const close = (a, b) => Math.abs(a - b) <= 1e-12;
const int = (n) => n.toLocaleString('en-US');

export function runFullChecks(check, files = {}) {
  for (const key of Object.keys(RUNS)) {
    const P = `${key}-full`;
    const text = readFileSync(outputPath(key), 'utf8');
    const data = JSON.parse(text);

    check(`${P}: source block points at the pinned report`,
      data.source.run === RUNS[key].run && data.source.file === RUNS[key].file && data.source.commit === RUNS[key].commit);
    check(`${P}: coverage block equals a fresh derivation from the copied data`,
      JSON.stringify(data.coverage) === JSON.stringify(buildCoverage(data)));

    for (const name of ['validation', 'test']) {
      const e = data[name];
      const m = e.confusion_matrix;
      const undef = data.coverage.undefined_metrics[name];
      check(`${P}/${name}: action order is f, cc, cbr`, JSON.stringify(e.action_order) === JSON.stringify(ACTIONS));
      check(`${P}/${name}: confusion matrix is 3x3 integers`,
        m.length === 3 && m.every((r) => r.length === 3 && r.every(Number.isInteger)));
      const total = m.flat().reduce((a, b) => a + b, 0);
      const trace = m[0][0] + m[1][1] + m[2][2];
      check(`${P}/${name}: matrix total equals decision_count (${e.decision_count})`, total === e.decision_count);
      check(`${P}/${name}: decision_count equals dataset.splits.${name}`, e.decision_count === data.dataset.splits[name].decision_count);
      check(`${P}/${name}: accuracy equals trace / total`, close(e.accuracy, trace / total));
      ACTIONS.forEach((a, i) => {
        const p = e.per_action[a];
        const row = m[i].reduce((x, y) => x + y, 0);
        const col = m.reduce((x, r) => x + r[i], 0);
        check(`${P}/${name}/${a}: row sum equals support (${p.support})`, row === p.support);
        check(`${P}/${name}/${a}: support equals dataset action_counts`, p.support === data.dataset.splits[name].action_counts[a]);
        const precision = col ? m[i][i] / col : null;
        const recall = row ? m[i][i] / row : null;
        const f1 = precision !== null && recall !== null
          ? (precision + recall ? (2 * precision * recall) / (precision + recall) : 0) : null;
        const listed = undef[a] || [];
        for (const [k, v] of [['precision', precision], ['recall', recall], ['f1', f1]]) {
          if (v === null) {
            check(`${P}/${name}/${a}: ${k} is undefined, stored as 0 and listed as N/A`, p[k] === 0 && listed.includes(k));
          } else {
            check(`${P}/${name}/${a}: ${k} matches the matrix`, close(p[k], v) && !listed.includes(k));
          }
        }
      });
    }

    const h = data.history;
    const minLoss = Math.min(...h.map((x) => x.validation.loss));
    const argmin = h.find((x) => x.validation.loss === minLoss).epoch;
    check(`${P}: epochs_trained equals history length`, data.epochs_trained === h.length);
    check(`${P}: history epochs are 1..n`, h.every((x, i) => x.epoch === i + 1));
    check(`${P}: every history entry has train loss/accuracy and validation loss/accuracy`,
      h.every((x) => [x.train_loss, x.train_accuracy, x.validation.loss, x.validation.accuracy].every(Number.isFinite)));
    check(`${P}: best_epoch (${data.best_epoch}) has the lowest validation loss in the history`, data.best_epoch === argmin);
    const best = h[data.best_epoch - 1].validation;
    check(`${P}: validation block matches the best epoch in the history`,
      data.validation.loss === best.loss && data.validation.accuracy === best.accuracy);
    check(`${P}: epochs run do not exceed the configured limit`, data.epochs_trained <= data.training.epochs);

    const d = data.dataset;
    const splitSum = (k) => ['train', 'validation', 'test'].reduce((a, s) => a + d.splits[s][k], 0);
    check(`${P}: split hands + hands without examples + skipped hands = unique hands`,
      splitSum('hand_count') + d.hands_without_examples + d.skipped_hand_count === d.deduplication.unique_hands);
    check(`${P}: input hands - duplicates = unique hands`,
      d.deduplication.input_hands - d.deduplication.duplicate_count === d.deduplication.unique_hands);
    check(`${P}: split action counts add up to decisions`,
      ['train', 'validation', 'test'].every((s) => ACTIONS.reduce((a, x) => a + d.splits[s].action_counts[x], 0) === d.splits[s].decision_count));
    check(`${P}: missing_training_actions agrees with coverage`,
      JSON.stringify(d.missing_training_actions) === JSON.stringify(data.coverage.actions_without_examples.train));
    check(`${P}: feature count matches encoder v2 for ${d.encoding_config.max_players} seats`,
      d.encoding_config.encoding_version === 2 && d.feature_count === 394 + 25 * d.encoding_config.max_players);

    if (key === 'human') {
      check(`${P}: fold has zero examples in every split`,
        ['train', 'validation', 'test'].every((s) => data.coverage.actions_without_examples[s].includes('f')));
      check(`${P}: fold precision, recall and F1 are N/A on validation and test`,
        ['validation', 'test'].every((s) => JSON.stringify(data.coverage.undefined_metrics[s].f) === '["precision","recall","f1"]'));
    }
    if (key === 'robot') {
      check(`${P}: every action has examples in every split`,
        Object.values(data.coverage.actions_without_examples).every((x) => x.length === 0)
          && Object.values(data.coverage.undefined_metrics).every((x) => Object.keys(x).length === 0));
    }

    // Static split tables in data.html (written by hand, must match the data).
    const html = readFileSync(resolve(here, '../data.html'), 'utf8');
    const tbl = html.match(new RegExp(`<table id="${key}-split-table">([\\s\\S]*?)</table>`));
    if (!tbl) check(`${P}: data.html has a #${key}-split-table`, false);
    else {
      const rows = [...tbl[1].matchAll(/<tr><th scope="row">([^<]+)<\/th><td class="num">([\d,]+)<\/td><td class="num">([\d,]+)<\/td><\/tr>/g)]
        .map((r) => [r[1], r[2], r[3]]);
      const expected = [['Training', 'train'], ['Validation', 'validation'], ['Test', 'test']]
        .map(([label, s]) => [label, int(d.splits[s].hand_count), int(d.splits[s].decision_count)]);
      expected.push(['Total', int(splitSum('hand_count')), int(splitSum('decision_count'))]);
      check(`${P}: data.html split table matches the JSON`, JSON.stringify(rows) === JSON.stringify(expected),
        JSON.stringify(rows));
    }

    const banned = ['device', 'num_workers', 'num_threads', 'torch_version', 'checkpoint', 'source_path', 'cache_manifest_sha256'];
    const strings = [];
    const keys = [];
    (function walk(o) {
      if (Array.isArray(o)) o.forEach(walk);
      else if (o && typeof o === 'object') for (const [k, v] of Object.entries(o)) { keys.push(k); walk(v); }
      else if (typeof o === 'string') strings.push(o);
    })(data);
    check(`${P}: no absolute paths`, !strings.some((s) => s.startsWith('/') || /^[A-Za-z]:\\/.test(s) || s.includes('/home/')));
    check(`${P}: no machine-specific fields`, !keys.some((k) => banned.includes(k)) && !('source' in data.dataset));

    let report = null;
    try { report = readReport(key, files[key]); } catch (err) {
      console.log(`SKIP  ${P}: rebuild from report.json (not available: ${String(err.message).split('\n')[0]})`);
    }
    if (report) {
      check(`${P}: committed JSON is identical to a fresh build from report.json`, serialize(buildResults(key, report)) === text);
      const mismatches = [];
      let leaves = 0;
      (function walk(o, path) {
        if (o && typeof o === 'object') { for (const [k, v] of Object.entries(o)) walk(v, [...path, k]); return; }
        leaves += 1;
        const r = path.reduce((x, k) => (x == null ? undefined : x[k]), report);
        if (r !== o) mismatches.push(path.join('.'));
      })(Object.fromEntries(Object.entries(data).filter(([k]) => k !== 'source' && k !== 'coverage')), []);
      check(`${P}: all ${leaves} copied values equal report.json at the same path`, mismatches.length === 0, mismatches.slice(0, 5).join(', '));
    }
  }
}

// Static numbers in the HTML pages: <span data-src="robot:test.accuracy"
// data-fmt="pct4">73.2377%</span> must equal the formatted JSON value.
// Paths under `derived.` are computed here from the JSON (the always-check/call
// baseline on the Results page), not stored in it.
const FORMATS = {
  raw: (v) => String(v),
  int: (v) => int(v),
  list: (v) => v.join(', '),
  dec6: (v) => v.toFixed(6),
  pct2: (v) => `${(v * 100).toFixed(2)}%`,
  pct4: (v) => `${(v * 100).toFixed(4)}%`,
  pts1: (v) => (v * 100).toFixed(1),
};

function derive(run) {
  const t = run.test;
  const share = t.per_action.cc.support / t.decision_count;
  return { test_cc_share: share, test_gain_over_cc: t.accuracy - share };
}

export function runStaticChecks(check) {
  const data = Object.fromEntries(Object.keys(RUNS).map((k) => [k, JSON.parse(readFileSync(outputPath(k), 'utf8'))]));
  for (const run of Object.values(data)) run.derived = derive(run);
  const pages = readdirSync(resolve(here, '..')).filter((f) => f.endsWith('.html'));
  let count = 0;
  const bad = [];
  for (const page of pages) {
    const html = readFileSync(resolve(here, '..', page), 'utf8');
    for (const m of html.matchAll(/<(\w+)[^>]*?data-src="(\w+):([\w.]+)"[^>]*?data-fmt="(\w+)"[^>]*>([^<]*)</g)) {
      const [, , run, path, fmt, text] = m;
      count += 1;
      const v = path.split('.').reduce((x, k) => (x == null ? undefined : x[k]), data[run]);
      const want = v === undefined || !FORMATS[fmt] ? undefined : FORMATS[fmt](v);
      if (want !== text) bad.push(`${page} ${run}:${path} shows "${text}", data gives "${want}"`);
    }
  }
  check(`static HTML values: all ${count} data-src numbers match the JSON`, count > 0 && bad.length === 0, bad.slice(0, 5).join('; '));
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  let failed = 0;
  const check = (name, ok, detail = '') => {
    if (ok) console.log(`PASS  ${name}`);
    else { failed += 1; console.log(`FAIL  ${name}${detail ? `: ${detail}` : ''}`); }
  };
  runFullChecks(check, parseArgs(process.argv.slice(2)));
  runStaticChecks(check);
  console.log(failed ? `\n${failed} check(s) failed` : '\nAll checks passed');
  process.exit(failed ? 1 : 0);
}
