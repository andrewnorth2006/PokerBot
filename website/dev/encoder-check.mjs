// Cross-checks website/assets/js/encoder.js against fixtures produced by the
// repository's Python encoder (src/pokerbot/encoding/encoder.py).
//
// Regenerate fixtures (from repo root, standard library only):
//   PYTHONPATH=src python3 website/dev/make-encoder-fixtures.py > website/dev/fixtures/encoder-v2-fixtures.json
// Run this check (Node 18+, no dependencies):
//   node website/dev/encoder-check.mjs
// The fixture file records the commit of the encoder source it was generated from.

import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import {
  cardIndex, encodeCards, encodeFeatures, encodeLegalActions, maskedSoftmax,
  featureCount, historySlotLength, RANKS, SUITS,
} from '../assets/js/encoder.js';

const here = dirname(fileURLToPath(import.meta.url));
const fx = JSON.parse(readFileSync(join(here, 'fixtures', 'encoder-v2-fixtures.json'), 'utf8'));
let failures = 0;
const report = (ok, name, detail = '') => {
  if (!ok) failures += 1;
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${detail ? `  (${detail})` : ''}`);
};

console.log(`Fixtures from encoder source commit ${fx.encoder_source_commit}, config ${JSON.stringify(fx.config)}`);

// 1. Full 644-value vectors from the Python encoder.
for (const c of fx.states) {
  const got = encodeFeatures(c.input);
  const want = c.expected.features;
  let bad = -1;
  if (got.length === want.length) {
    bad = want.findIndex((v, i) => !(Math.abs(v - got[i]) <= 1e-9));
  }
  const nonzero = want.filter((v) => v !== 0).length;
  report(got.length === want.length && bad === -1, c.name,
    got.length !== want.length ? `length ${got.length} vs ${want.length}` : bad >= 0 ? `first mismatch at ${bad}: ${got[bad]} vs ${want[bad]}` : `644 values equal, ${nonzero} nonzero`);
  // The mask encoder takes action names; rebuild them from the expected mask.
  const names = ['f', 'cc', 'cbr'].filter((_, i) => c.expected.legal_action_mask[i]);
  const mask = encodeLegalActions(names);
  report(JSON.stringify(mask) === JSON.stringify(c.expected.legal_action_mask), `  legal-action mask ${JSON.stringify(mask)}`);
}

// 2. Card indices for all 52 cards: Python encode_cards vs JS cardIndex and the 4 x rank + suit rule.
let cardOk = fx.card_indices.length === 52;
for (const { card, index } of fx.card_indices) {
  const formula = 4 * RANKS.indexOf(card[0]) + SUITS.indexOf(card[1]);
  if (cardIndex(card[0], card[1]) !== index || formula !== index || encodeCards([card]).indexOf(1) !== index) cardOk = false;
}
report(cardOk, 'card index = 4 x rank index + suit index for all 52 cards (matches Python encode_cards)');
for (const { cards, indices } of fx.card_sets) {
  const v = encodeCards(cards);
  const got = v.map((x, i) => (x === 1 ? i : -1)).filter((i) => i >= 0);
  report(JSON.stringify(got) === JSON.stringify(indices), `cards ${cards.join(' ')} -> ${got.join(', ')}`);
}

// 3. Masked softmax, repo example.
const p = maskedSoftmax([2.0, 1.0, 5.0], [true, true, false]).map((x) => x.toFixed(4));
report(JSON.stringify(p) === JSON.stringify(['0.7311', '0.2689', '0.0000']), `masked softmax [2,1,5] / [T,T,F] -> ${p.join(', ')}`);
report(maskedSoftmax([1, 2, 3], [false, false, false]) === null, 'masked softmax with no legal action -> null (None in Python)');

// 4. Length formula and history slot width.
report(featureCount(10, 20) === 644 && 4 * 52 + 4 + 5 * 10 + 2 + 20 * (10 + 9) === 644 && fx.config.feature_count === 644, 'feature count 4x52 + 4 + 5x10 + 2 + 20x(10+9) = 644');
report(featureCount(2, 20) === 444 && featureCount(6, 20) === 544,
  'feature count with 2 seats = 444 (full robot run) and 6 seats = 544 (formula only; the fixtures cover 10 seats)');
report(historySlotLength(10) === 19 && 10 + 3 + 4 + 1 + 1 === 19, 'history slot width 10 + 3 + 4 + 1 + 1 = 19');

console.log(failures ? `\n${failures} check(s) FAILED` : '\nAll checks passed');
process.exit(failures ? 1 : 0);
