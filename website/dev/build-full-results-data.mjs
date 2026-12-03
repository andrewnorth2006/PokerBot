#!/usr/bin/env node
// Builds the full-run results data for the website:
//
//   website/data/robot-full-results.json  from the full robot report
//   website/data/human-full-results.json  from the full human (HandHQ) report
//
// This is separate from build-results-data.mjs, whose labels and provenance are
// specific to the robot pilot. Each report is read read-only from Git at the
// pinned commit below; pass `--robot <file>` or `--human <file>` to read a local
// copy instead:
//
//   node website/dev/build-full-results-data.mjs
//   node website/dev/build-full-results-data.mjs --human path/to/report.json
//
// Values are copied, never retyped or rounded, so every number on the site sits
// at the same path in report.json. Absolute local paths (dataset.source,
// checkpoint) and machine-specific fields (device, num_workers, num_threads,
// torch_version) are left out.
//
// One block is derived rather than copied: `coverage`. The evaluator stores
// precision, recall and F1 as 0 when they are undefined (for example, the
// human run has no fold examples in any split, so fold recall is 0/0).
// `coverage` lists those undefined metrics so the page can show "N/A" instead
// of a misleading 0%. It is computed from the confusion matrices and split
// action counts in the same report and is checked by full-results-check.mjs.
import { execFileSync } from 'node:child_process';
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

export const RUNS = {
  robot: {
    run: 'robot-full-20261201-110818',
    file: 'data/training/robot-full-20261201-110818/report.json',
    commit: '4db10bf22870bccf3352c09e6e23a5d8e56e32ee',
    output: 'robot-full-results.json',
  },
  human: {
    run: 'human-full-20261202-120412',
    file: 'data/training/human-full-20261202-120412/report.json',
    commit: '45e913102c8542acc3698970427567ed182c833e',
    output: 'human-full-results.json',
  },
};

const here = dirname(fileURLToPath(import.meta.url));
export const outputPath = (key) => resolve(here, '../data', RUNS[key].output);
export const ACTIONS = ['f', 'cc', 'cbr'];
const SPLITS = ['train', 'validation', 'test'];

export function readReport(key, file) {
  if (file) return JSON.parse(readFileSync(file, 'utf8'));
  const { commit, file: path } = RUNS[key];
  const text = execFileSync('git', ['show', `${commit}:${path}`], {
    cwd: here, encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'], maxBuffer: 64 * 1024 * 1024,
  });
  return JSON.parse(text);
}

function pick(obj, keys, optional = []) {
  const out = {};
  for (const k of keys) {
    if (!(k in obj)) throw new Error(`report.json is missing "${k}"`);
    out[k] = obj[k];
  }
  for (const k of optional) if (k in obj) out[k] = obj[k];
  return out;
}

const EVAL_KEYS = ['loss', 'accuracy', 'decision_count', 'action_order', 'confusion_matrix', 'per_action'];

// Which metrics are mathematically undefined for an evaluation block:
// recall needs actual examples (row sum > 0), precision needs predictions
// (column sum > 0), F1 needs both.
export function undefinedMetrics(e) {
  const out = {};
  const m = e.confusion_matrix;
  e.action_order.forEach((a, i) => {
    const row = m[i].reduce((x, y) => x + y, 0);
    const col = m.reduce((x, r) => x + r[i], 0);
    const missing = [];
    if (col === 0) missing.push('precision');
    if (row === 0) missing.push('recall');
    if (col === 0 || row === 0) missing.push('f1');
    if (missing.length) out[a] = missing;
  });
  return out;
}

export function buildCoverage(report) {
  const splits = report.dataset.splits;
  const without = {};
  for (const s of SPLITS) without[s] = ACTIONS.filter((a) => splits[s].action_counts[a] === 0);
  return {
    note: 'Derived from the confusion matrices and split action counts in report.json. Metrics listed here are undefined (the evaluator stores them as 0) and are shown as N/A.',
    actions_without_examples: without,
    undefined_metrics: {
      validation: undefinedMetrics(report.validation),
      test: undefinedMetrics(report.test),
    },
  };
}

export function buildResults(key, report) {
  const d = report.dataset;
  return {
    source: { ...pick(RUNS[key], ['run', 'file', 'commit']) },
    coverage: buildCoverage(report),
    dataset: pick(d, [
      'profile', 'encoding_config', 'feature_count', 'split', 'source_file_count',
      'splits', 'deduplication', 'hands_without_examples', 'skipped_hand_count',
      'missing_training_actions',
    ], ['skipped_file_count']),
    training: pick(report.training, ['epochs', 'batch_size', 'learning_rate', 'hidden_dims', 'seed', 'patience', 'save_every']),
    best_epoch: report.best_epoch,
    epochs_trained: report.epochs_trained,
    history: report.history.map((h) => ({
      epoch: h.epoch,
      train_loss: h.train_loss,
      train_accuracy: h.train_accuracy,
      validation: { loss: h.validation.loss, accuracy: h.validation.accuracy },
    })),
    validation: pick(report.validation, EVAL_KEYS),
    test: pick(report.test, EVAL_KEYS),
  };
}

export function serialize(results) {
  return `${JSON.stringify(results, null, 2)}\n`;
}

export function parseArgs(argv) {
  const files = {};
  for (let i = 0; i < argv.length; i += 2) {
    const k = argv[i].replace(/^--/, '');
    if (!(k in RUNS) || !argv[i + 1]) throw new Error(`usage: [--robot report.json] [--human report.json]`);
    files[k] = argv[i + 1];
  }
  return files;
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const files = parseArgs(process.argv.slice(2));
  for (const key of Object.keys(RUNS)) {
    const out = outputPath(key);
    mkdirSync(dirname(out), { recursive: true });
    writeFileSync(out, serialize(buildResults(key, readReport(key, files[key]))));
    console.log(`Wrote ${out}`);
  }
}
