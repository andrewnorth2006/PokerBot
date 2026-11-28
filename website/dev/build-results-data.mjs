#!/usr/bin/env node
// Builds website/data/pilot-results.json from the pilot training report.
//
// The report itself is not committed to the website. By default it is read
// read-only from Git (the `andrew` branch commit below); pass a file path to
// read a local copy instead:
//
//   git fetch origin andrew
//   node website/dev/build-results-data.mjs            # from Git
//   node website/dev/build-results-data.mjs report.json
//
// Values are copied, never retyped or rounded, so the JSON on the site holds
// exactly the numbers in report.json. Absolute local paths (dataset.source,
// checkpoint) and machine-specific fields (device, num_workers, num_threads,
// torch_version) are left out.
import { execFileSync } from 'node:child_process';
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

export const SOURCE = {
  file: 'data/training/robot-pilot/report.json',
  branch: 'andrew',
  commit: '8789da5bcc9dec62f08a7eaa407738e4deab0690',
};

const here = dirname(fileURLToPath(import.meta.url));
export const OUTPUT = resolve(here, '../data/pilot-results.json');

export function readReport(file) {
  if (file) return JSON.parse(readFileSync(file, 'utf8'));
  const text = execFileSync('git', ['show', `${SOURCE.commit}:${SOURCE.file}`], {
    cwd: here, encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'], maxBuffer: 64 * 1024 * 1024,
  });
  return JSON.parse(text);
}

function pick(obj, keys) {
  const out = {};
  for (const k of keys) {
    if (!(k in obj)) throw new Error(`report.json is missing "${k}"`);
    out[k] = obj[k];
  }
  return out;
}

const EVAL_KEYS = ['loss', 'accuracy', 'decision_count', 'action_order', 'confusion_matrix', 'per_action'];

export function buildResults(report) {
  const d = report.dataset;
  return {
    source: { ...SOURCE },
    dataset: pick(d, [
      'profile', 'encoding_config', 'feature_count', 'split', 'source_file_count',
      'splits', 'deduplication', 'hands_without_examples', 'skipped_hand_count',
      'missing_training_actions',
    ]),
    training: pick(report.training, ['epochs', 'batch_size', 'learning_rate', 'hidden_dims', 'seed', 'patience']),
    best_epoch: report.best_epoch,
    epochs_trained: report.epochs_trained,
    history: report.history.map((h) => ({
      epoch: h.epoch,
      train_loss: h.train_loss,
      validation: { loss: h.validation.loss, accuracy: h.validation.accuracy },
    })),
    validation: pick(report.validation, EVAL_KEYS),
    test: pick(report.test, EVAL_KEYS),
  };
}

export function serialize(results) {
  return `${JSON.stringify(results, null, 2)}\n`;
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const results = buildResults(readReport(process.argv[2]));
  mkdirSync(dirname(OUTPUT), { recursive: true });
  writeFileSync(OUTPUT, serialize(results));
  console.log(`Wrote ${OUTPUT}`);
}
