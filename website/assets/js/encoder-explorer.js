// Encoding explorer on the Methodology page. Builds the real encoder v2
// vector (10 seats, 20 history slots, 644 values) with encoder.js, which is
// cross-checked against the repository's Python encoder (dev/encoder-check.mjs).
import {
  RANKS, SUITS, STREET_ORDER, cardIndex, cardName, encodeCards, encodeFeatures,
  layoutBlocks, featureCount, historySlotLength,
} from './encoder.js';
import { SUIT_NAMES, RANK_NAMES } from './suits.js';

const GROUP_LIMIT = { hole: 2, flop: 3, turn: 1, river: 1 };
const GROUP_LABEL = { hole: 'hole cards', flop: 'flop', turn: 'turn', river: 'river' };
const GROUP_TAG = { hole: 'H', flop: 'F', turn: 'T', river: 'R' };
const STREET_GROUPS = { preflop: [], flop: ['flop'], turn: ['flop', 'turn'], river: ['flop', 'turn', 'river'] };

const suitSvg = (s) => `<svg class="suit suit--${s}" viewBox="0 0 100 100" aria-hidden="true" focusable="false"><use href="#suit-${s}"></use></svg>`;
const fmt = (v) => (Number.isInteger(v) ? String(v) : String(Number(v.toFixed(6))));

export function mountExplorer(root) {
  const $ = (sel) => root.querySelector(sel);
  const grid = $('.card-grid');
  const vectorEl = $('.vector');
  const status = $('.explorer-status');
  const readout = $('.explorer-readout');
  const info = $('.cell-info');
  const seatsSel = $('#ex-seats');
  const offsetSel = $('#ex-offset');
  const potIn = $('#ex-pot');
  const callIn = $('#ex-call');
  const copyBtn = $('#ex-copy');
  const copyBox = $('#ex-copy-box');
  const blocks = layoutBlocks();

  const state = { hole: [], flop: [], turn: [], river: [], street: 'preflop', nSeats: 6, position: 0, pot: 0, toCall: 0 };
  let target = 'hole';
  let lastVector = null;
  let lastValid = false;

  // ---- Card grid (4 suit rows x 13 rank columns) --------------------------
  const cardButtons = new Map();
  for (const s of SUITS) {
    for (const r of RANKS) {
      const code = r + s;
      const b = document.createElement('button');
      b.type = 'button';
      b.className = `pick-card${s === 'd' || s === 'h' ? ' is-red' : ''}`;
      b.dataset.card = code;
      b.innerHTML = `<span class="pick-rank">${r === 'T' ? '10' : r}</span>${suitSvg(s)}<span class="pick-tag" aria-hidden="true"></span>`;
      b.addEventListener('click', () => toggleCard(code));
      grid.appendChild(b);
      cardButtons.set(code, b);
    }
  }

  // ---- Vector cells ---------------------------------------------------------
  const cells = new Array(featureCount());
  for (const blk of blocks) {
    const wrap = document.createElement('div');
    wrap.className = 'vblock';
    const isCards = blk.length === 52;
    const isHistory = blk.name === 'History';
    if (isCards) wrap.classList.add('vblock--cards');
    if (isHistory) wrap.classList.add('vblock--history');
    const head = document.createElement('p');
    head.className = 'vblock-head';
    head.innerHTML = `<span>${blk.name}</span> <span class="vblock-range">${blk.start}&ndash;${blk.start + blk.length - 1}</span>`;
    const body = document.createElement('div');
    body.className = 'vcells';
    if (isHistory) body.style.setProperty('--cols', historySlotLength());
    else if (!isCards) body.style.setProperty('--cols', blk.length);
    for (let k = 0; k < blk.length; k += 1) {
      const i = blk.start + k;
      const c = document.createElement('span');
      c.className = 'vcell';
      if (isCards) {
        // Cell for card index k sits in column = rank, row = suit.
        c.style.gridColumn = String(Math.floor(k / 4) + 1);
        c.style.gridRow = String((k % 4) + 1);
      }
      c.dataset.i = String(i);
      body.appendChild(c);
      cells[i] = c;
    }
    wrap.append(head, body);
    vectorEl.appendChild(wrap);
  }

  function describe(i, value) {
    const blk = blocks.find((b) => i >= b.start && i < b.start + b.length);
    const k = i - blk.start;
    const v = fmt(value);
    if (blk.length === 52) {
      const name = cardName(k);
      const ri = RANKS.indexOf(name[0]);
      const si = SUITS.indexOf(name[1]);
      return `${blk.name}: ${name} → 4 × ${ri} + ${si} = ${k} (vector index ${i}, value ${v})`;
    }
    if (blk.name === 'Street') return `Street: ${STREET_ORDER[k]} (vector index ${i}, value ${v})`;
    if (blk.name === 'Button offset') return `Button offset ${k} (vector index ${i}, value ${v})`;
    if (blk.name === 'Pot, to call') return `${k === 0 ? 'Pot' : 'Amount to call'} = ${v} big blinds (vector index ${i})`;
    if (blk.name === 'History') return `History slot ${Math.floor(k / historySlotLength()) + 1}, value ${v} (vector index ${i})`;
    return `${blk.name}, seat ${k} clockwise from the acting player (0 = acting player): ${v} (vector index ${i})`;
  }

  function setInfo(e) {
    const c = e.target.closest('.vcell.is-lit');
    if (!c) return;
    info.textContent = c.dataset.desc;
  }
  vectorEl.addEventListener('pointerover', setInfo);
  vectorEl.addEventListener('focusin', setInfo);

  // ---- State changes ------------------------------------------------------
  function groupOf(code) {
    return Object.keys(GROUP_LIMIT).find((g) => state[g].includes(code));
  }

  function toggleCard(code) {
    const g = groupOf(code);
    if (g) {
      state[g] = state[g].filter((c) => c !== code);
      say(`Removed ${cardLabel(code)} from the ${GROUP_LABEL[g]}.`);
    } else if (state[target].length >= GROUP_LIMIT[target]) {
      say(`The ${GROUP_LABEL[target]} already has ${GROUP_LIMIT[target]} card${GROUP_LIMIT[target] > 1 ? 's' : ''}. Remove one first, or pick a different target.`);
      return;
    } else {
      state[target].push(code);
      say(`Added ${cardLabel(code)} to the ${GROUP_LABEL[target]}.`);
      if (state[target].length === GROUP_LIMIT[target]) advanceTarget();
    }
    update();
  }

  function advanceTarget() {
    const order = ['hole', ...STREET_GROUPS[state.street]];
    const next = order.find((g) => state[g].length < GROUP_LIMIT[g]);
    if (next) setTarget(next);
  }

  function setTarget(g) {
    target = g;
    const radio = root.querySelector(`input[name="ex-target"][value="${g}"]`);
    if (radio) radio.checked = true;
  }

  function setStreet(street) {
    state.street = street;
    const allowed = STREET_GROUPS[street];
    for (const g of ['flop', 'turn', 'river']) if (!allowed.includes(g)) state[g] = [];
    if (target !== 'hole' && !allowed.includes(target)) setTarget('hole');
    root.querySelector(`input[name="ex-street"][value="${street}"]`).checked = true;
  }

  function setSeats(n) {
    state.nSeats = n;
    seatsSel.value = String(n);
    const prev = state.position;
    offsetSel.innerHTML = '';
    for (let k = 0; k < n; k += 1) {
      const o = document.createElement('option');
      o.value = String(k);
      o.textContent = k === 0 ? '0 (on the button)' : String(k);
      offsetSel.appendChild(o);
    }
    state.position = Math.min(prev, n - 1);
    offsetSel.value = String(state.position);
  }

  function readNumber(input) {
    const v = Number(input.value);
    if (input.value.trim() === '' || !Number.isFinite(v) || v < 0) return null;
    return v;
  }

  function say(msg) { status.textContent = msg; }

  function update() {
    // Target radios and counts.
    const allowed = ['hole', ...STREET_GROUPS[state.street]];
    for (const g of Object.keys(GROUP_LIMIT)) {
      const radio = root.querySelector(`input[name="ex-target"][value="${g}"]`);
      radio.disabled = !allowed.includes(g);
      root.querySelector(`[data-count="${g}"]`).textContent = `${state[g].length}/${GROUP_LIMIT[g]}`;
    }
    for (const [code, b] of cardButtons) {
      const g = groupOf(code);
      b.setAttribute('aria-pressed', String(Boolean(g)));
      b.dataset.group = g || '';
      b.querySelector('.pick-tag').textContent = g ? GROUP_TAG[g] : '';
      b.setAttribute('aria-label', `${cardLabel(code)}${g ? `, in ${GROUP_LABEL[g]}` : ''}`);
    }

    const problems = [];
    const pot = readNumber(potIn);
    const toCall = readNumber(callIn);
    if (pot === null) problems.push('Pot must be a number of big blinds, 0 or more.');
    if (toCall === null) problems.push('Amount to call must be a number of big blinds, 0 or more.');
    for (const g of STREET_GROUPS[state.street]) {
      if (state[g].length < GROUP_LIMIT[g]) problems.push(`Pick ${GROUP_LIMIT[g] - state[g].length} more ${GROUP_LABEL[g]} card${GROUP_LIMIT[g] - state[g].length > 1 ? 's' : ''} for the ${state.street}.`);
    }
    if (state.hole.length < 2) problems.push(`Training examples need both hole cards (${state.hole.length}/2 picked).`);

    const n = state.nSeats;
    const full = {
      hole: state.hole, flop: state.flop, turn: state.turn, river: state.river,
      street: state.street, position: state.position, nSeats: n,
      stacks: new Array(n).fill(0), contributions: new Array(n).fill(0),
      active: new Array(n).fill(true), present: new Array(n).fill(true),
      pot: pot ?? 0, toCall: toCall ?? 0, history: [],
    };
    let vector;
    try {
      vector = encodeFeatures(full);
    } catch {
      // Incomplete board: encode everything else with an empty board, then
      // show the partially chosen board cards in their blocks as a preview.
      vector = encodeFeatures({ ...full, flop: [], turn: [], river: [] });
      [['flop', 52], ['turn', 104], ['river', 156]].forEach(([g, start]) => {
        encodeCards(state[g]).forEach((v, k) => { vector[start + k] = v; });
      });
    }
    lastVector = vector;
    lastValid = problems.length === 0;

    let nonzero = 0;
    vector.forEach((v, i) => {
      const c = cells[i];
      const lit = v !== 0;
      if (lit) nonzero += 1;
      c.classList.toggle('is-lit', lit);
      c.classList.toggle('is-frac', lit && v !== 1);
      if (lit) {
        c.tabIndex = 0;
        c.dataset.desc = describe(i, v);
        c.setAttribute('aria-label', c.dataset.desc);
        c.setAttribute('role', 'img');
      } else {
        c.removeAttribute('tabindex');
        c.removeAttribute('aria-label');
        c.removeAttribute('role');
        delete c.dataset.desc;
      }
    });
    readout.innerHTML = `Non-zero coordinates: <strong>${nonzero}</strong> of <strong>${vector.length}</strong>`;
    const problemsEl = $('.explorer-problems');
    problemsEl.textContent = problems.length ? `Not a complete repo input yet: ${problems.join(' ')}` : 'Valid encoder v2 input.';
    problemsEl.classList.toggle('is-ok', !problems.length);
    copyBtn.setAttribute('aria-disabled', String(!lastValid));
  }

  function cardLabel(code) {
    return `${RANK_NAMES[code[0]]} of ${SUIT_NAMES[code[1]]} (${code}, index ${cardIndex(code[0], code[1])})`;
  }

  // ---- Wiring -----------------------------------------------------------------
  root.querySelectorAll('input[name="ex-street"]').forEach((r) => r.addEventListener('change', () => {
    setStreet(r.value);
    advanceTarget();
    say(`Street set to ${r.value}.`);
    update();
  }));
  root.querySelectorAll('input[name="ex-target"]').forEach((r) => r.addEventListener('change', () => { target = r.value; }));
  seatsSel.addEventListener('change', () => { setSeats(Number(seatsSel.value)); update(); });
  offsetSel.addEventListener('change', () => { state.position = Number(offsetSel.value); update(); });
  potIn.addEventListener('input', update);
  callIn.addEventListener('input', update);

  $('#ex-clear').addEventListener('click', () => {
    state.hole = []; state.flop = []; state.turn = []; state.river = [];
    setStreet('preflop'); setTarget('hole'); setSeats(6);
    state.position = 0; offsetSel.value = '0';
    potIn.value = '0'; callIn.value = '0';
    copyBox.hidden = true;
    say('Cleared.');
    update();
  });

  $('#ex-example').addEventListener('click', () => {
    state.hole = ['9d', '9h']; state.flop = []; state.turn = []; state.river = [];
    setStreet('preflop'); setTarget('hole'); setSeats(3);
    state.position = 0; offsetSel.value = '0';
    potIn.value = '1.5'; callIn.value = '1';
    say('Loaded the worked example: 3 players, player 3 on the button, 9d 9h, preflop, pot 1.5, amount to call 1.0. Hole-card coordinates 29 and 30 are lit. Its stacks (10.0, 9.5, 9.0) and street contributions are in the worked-example table above but are not editable here, so they encode as zero.');
    update();
  });

  copyBtn.addEventListener('click', async () => {
    if (!lastValid) { say('Finish the input first: see the message above the vector.'); return; }
    const json = JSON.stringify(lastVector);
    try {
      await navigator.clipboard.writeText(json);
      copyBox.hidden = true;
      say(`Copied ${lastVector.length} values as JSON.`);
    } catch {
      copyBox.value = json;
      copyBox.hidden = false;
      copyBox.select();
      say('Copying is blocked here; the JSON is selected in the box below.');
    }
  });

  setSeats(6);
  root.hidden = false;
  update();
  say('');
}
