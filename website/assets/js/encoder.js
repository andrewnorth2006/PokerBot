// Pure JavaScript mirror of the repository's encoder version 2
// (src/pokerbot/encoding/encoder.py and config.py). No DOM access.
//
// Differences from the Python API, by design:
// - The caller passes per-seat arrays already in hero-first clockwise order
//   (index 0 = acting player) and chip amounts already divided by the big
//   blind. The Python encoder does that reordering and division itself.
// - History entries use `actorOffset`: the actor's index in that same
//   hero-first clockwise seat order (0 = acting player). This is how the
//   Python encoder maps actors (seat_order), not an offset from the button.
// Checked against fixtures produced by the Python encoder: website/dev/encoder-check.mjs

export const RANKS = '23456789TJQKA';
export const SUITS = 'cdhs';
export const ACTION_ORDER = ['f', 'cc', 'cbr'];
export const STREET_ORDER = ['preflop', 'flop', 'turn', 'river'];
export const ENCODING_VERSION = 2;

// Training configuration used by the project (the Python module default is 6 seats;
// training passes 10).
export const MAX_PLAYERS = 10;
export const HISTORY_LENGTH = 20;

export function historySlotLength(maxPlayers = MAX_PLAYERS) {
  return maxPlayers + ACTION_ORDER.length + STREET_ORDER.length + 2;
}

export function featureCount(maxPlayers = MAX_PLAYERS, historyLength = HISTORY_LENGTH) {
  return 4 * 52 + STREET_ORDER.length + 5 * maxPlayers + 2 + historyLength * historySlotLength(maxPlayers);
}

export function cardIndex(rankChar, suitChar) {
  const r = RANKS.indexOf(rankChar);
  const s = SUITS.indexOf(suitChar);
  if (rankChar.length !== 1 || suitChar.length !== 1 || r < 0 || s < 0) {
    throw new Error(`Invalid or unknown card: ${rankChar}${suitChar}`);
  }
  return r * 4 + s;
}

export function cardName(index) {
  return RANKS[Math.floor(index / 4)] + SUITS[index % 4];
}

// 52-value multi-hot vector. Rejects invalid and duplicate cards.
export function encodeCards(cards) {
  const out = new Array(52).fill(0);
  for (const card of cards) {
    if (typeof card !== 'string' || card.length !== 2) throw new Error(`Invalid or unknown card: ${card}`);
    const i = cardIndex(card[0], card[1]);
    if (out[i] === 1) throw new Error(`Duplicate card: ${card}`);
    out[i] = 1;
  }
  return out;
}

export function encodeStreet(street) {
  const i = STREET_ORDER.indexOf(street);
  if (i < 0) throw new Error(`Unknown street: ${street}`);
  const out = [0, 0, 0, 0];
  out[i] = 1;
  return out;
}

function oneHot(index, size) {
  const out = new Array(size).fill(0);
  out[index] = 1;
  return out;
}

function chips(value, name) {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < 0) {
    throw new Error(`${name} must be a finite, nonnegative amount`);
  }
  return value;
}

function padSeats(values, nSeats, maxPlayers, name, map = (v) => v) {
  const arr = values || [];
  if (arr.length !== nSeats) throw new Error(`${name} must have one value per seat`);
  const out = new Array(maxPlayers).fill(0);
  arr.forEach((v, i) => { out[i] = map(v); });
  return out;
}

/**
 * Encode one decision snapshot into the encoder v2 feature vector.
 * state = { hole, flop, turn, river, street, position, nSeats,
 *           stacks, contributions, active, present, pot, toCall, history }
 * Arrays are hero-first; amounts are in big blinds.
 * history = [{ actorOffset, action: 'f'|'cc'|'cbr', street, chips }] oldest to newest.
 */
export function encodeFeatures(state, { maxPlayers = MAX_PLAYERS, historyLength = HISTORY_LENGTH } = {}) {
  const n = state.nSeats;
  if (!Number.isInteger(n) || n < 1 || n > maxPlayers) {
    throw new Error(`The table must contain 1 through ${maxPlayers} seats`);
  }
  const flop = state.flop || [];
  const turn = state.turn || [];
  const river = state.river || [];
  const board = [...flop, ...turn, ...river];
  if (![0, 3, 4, 5].includes(board.length) || flop.length > 3 || turn.length > 1 || river.length > 1) {
    throw new Error("A hold'em board must contain 0, 3, 4, or 5 cards");
  }
  encodeCards(board); // validates duplicates across streets, as the repo does
  const position = state.position;
  if (!Number.isInteger(position) || position < 0 || position >= maxPlayers) {
    throw new Error('Offset must identify a valid seat');
  }

  const features = [
    ...encodeCards(state.hole || []),
    ...encodeCards(board.slice(0, 3)),
    ...encodeCards(board.slice(3, 4)),
    ...encodeCards(board.slice(4, 5)),
    ...encodeStreet(state.street),
    ...oneHot(position, maxPlayers),
    ...padSeats(state.stacks, n, maxPlayers, 'stacks', (v) => chips(v, 'Stacks')),
    ...padSeats(state.contributions, n, maxPlayers, 'contributions', (v) => chips(v, 'Contributions')),
    ...padSeats(state.active, n, maxPlayers, 'active', (v) => (v ? 1 : 0)),
    ...padSeats(state.present, n, maxPlayers, 'present', (v) => (v ? 1 : 0)),
    chips(state.pot ?? 0, 'Pot'),
    chips(state.toCall ?? 0, 'Amount to call'),
    ...encodeHistory(state.history || [], n, maxPlayers, historyLength),
  ];

  const expected = featureCount(maxPlayers, historyLength);
  if (features.length !== expected) throw new Error(`Expected ${expected} features, received ${features.length}`);
  return features;
}

export function encodeHistory(history, nSeats, maxPlayers = MAX_PLAYERS, historyLength = HISTORY_LENGTH) {
  if (historyLength === 0) return [];
  const recent = history.slice(-historyLength);
  const slot = historySlotLength(maxPlayers);
  const out = new Array((historyLength - recent.length) * slot).fill(0);
  for (const rec of recent) {
    if (!Number.isInteger(rec.actorOffset) || rec.actorOffset < 0 || rec.actorOffset >= nSeats) {
      throw new Error(`Unknown historical actor: ${rec.actorOffset}`);
    }
    const a = ACTION_ORDER.indexOf(rec.action);
    if (a < 0) throw new Error(`Unsupported historical action: ${rec.action}`);
    const amount = chips(rec.chips, 'Historical chip amounts');
    if (rec.action === 'f' && amount !== 0) throw new Error('A historical fold must contribute zero chips');
    out.push(...oneHot(rec.actorOffset, maxPlayers), ...oneHot(a, ACTION_ORDER.length), ...encodeStreet(rec.street), amount, 1);
  }
  return out;
}

export function encodeLegalActions(legal) {
  return ACTION_ORDER.map((a) => legal.includes(a));
}

/** Masked softmax as in the repo: illegal logits become -Infinity. Returns null if nothing is legal. */
export function maskedSoftmax(logits, mask) {
  if (!mask.some(Boolean)) return null;
  const masked = logits.map((z, i) => (mask[i] ? z : -Infinity));
  const max = Math.max(...masked);
  const exps = masked.map((z) => (z === -Infinity ? 0 : Math.exp(z - max)));
  const sum = exps.reduce((s, v) => s + v, 0);
  return exps.map((e) => e / sum);
}

/** Named blocks of the 644-value layout, in order: [name, start, length]. */
export function layoutBlocks(maxPlayers = MAX_PLAYERS, historyLength = HISTORY_LENGTH) {
  const blocks = [
    ['Hole cards', 52], ['Flop', 52], ['Turn', 52], ['River', 52], ['Street', 4],
    ['Button offset', maxPlayers], ['Stacks', maxPlayers], ['Street contributions', maxPlayers],
    ['Active', maxPlayers], ['Present', maxPlayers], ['Pot, to call', 2],
    ['History', historyLength * historySlotLength(maxPlayers)],
  ];
  let start = 0;
  return blocks.map(([name, len]) => { const b = { name, start, length: len }; start += len; return b; });
}
