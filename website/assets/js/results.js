// Training-run results (Results page). One widget per [data-results] section;
// its data-results-src names the JSON to render:
//   data/robot-full-results.json, data/human-full-results.json
//     (website/dev/build-full-results-data.mjs, from the full-run reports)
//   data/pilot-results.json (website/dev/build-results-data.mjs, robot pilot)
// Every number comes from that JSON. Nothing here is hard-coded.
// Metrics that are undefined (no examples of an action, or no predictions of
// it) are stored as 0 by the evaluator; they are shown here as N/A, never 0%.
// Plain DOM and SVG: no WebGL is needed, and the tables built below are the
// accessible (and print) view of every chart.

const SVG_NS = 'http://www.w3.org/2000/svg';
const NAMES = { f: 'Fold', cc: 'Check/call', cbr: 'Bet/raise' };
const SPLIT_NAMES = { train: 'Training', validation: 'Validation', test: 'Test' };
const METRICS = [['precision', 'Precision'], ['recall', 'Recall'], ['f1', 'F1']];

const int = (n) => n.toLocaleString('en-US');
const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
const dec = (x, d = 4) => x.toFixed(d);
const NA = 'N/A';

// Undefined metrics per action for one evaluation block: from the data's
// coverage block when present, otherwise derived with the same rule (recall
// needs actual examples, precision needs predictions, F1 needs both).
function undefinedFor(data, splitKey) {
  if (data.coverage) return data.coverage.undefined_metrics[splitKey] || {};
  const e = data[splitKey];
  const m = e.confusion_matrix;
  const out = {};
  e.action_order.forEach((a, i) => {
    const row = m[i].reduce((x, y) => x + y, 0);
    const col = m.reduce((x, r) => x + r[i], 0);
    const miss = [];
    if (col === 0) miss.push('precision');
    if (row === 0) miss.push('recall');
    if (!row || !col) miss.push('f1');
    if (miss.length) out[a] = miss;
  });
  return out;
}

// About 4 to 7 round tick values covering [lo, hi].
function niceTicks(lo, hi, target = 5) {
  const raw = (hi - lo) / target;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((k) => k * mag).find((k) => raw <= k);
  const a = Math.floor(lo / step) * step;
  const b = Math.ceil(hi / step) * step;
  const ticks = [];
  for (let v = a; v <= b + step / 1e6; v += step) ticks.push(Number(v.toPrecision(12)));
  const digits = Math.max(0, -Math.floor(Math.log10(step) + 1e-9));
  return { ticks, lo: a, hi: b, digits };
}

function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === 'text') node.textContent = v;
    else if (k === 'class') node.className = v;
    else node.setAttribute(k, v);
  }
  for (const c of [].concat(children)) if (c) node.append(c);
  return node;
}
function svg(tag, attrs = {}) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === 'text') node.textContent = v;
    else node.setAttribute(k, v);
  }
  return node;
}

function onVisible(node, cb, threshold = 0.3) {
  if (!('IntersectionObserver' in window)) { cb(); return; }
  const io = new IntersectionObserver((entries) => {
    if (entries.some((e) => e.isIntersecting)) { io.disconnect(); cb(); }
  }, { threshold });
  io.observe(node);
}

// ---------- Stat cards ----------

function statCards(data, reducedMotion) {
  const t = data.test;
  const v = data.validation;
  const cards = [
    { value: t.accuracy * 100, digits: 2, suffix: '%', label: 'Test accuracy', note: `${int(t.decision_count)} test decisions` },
    { value: v.accuracy * 100, digits: 2, suffix: '%', label: 'Validation accuracy', note: `at the selected epoch, ${int(v.decision_count)} decisions` },
    { value: data.best_epoch, digits: 0, suffix: '', label: 'Best epoch', note: `of ${data.epochs_trained} epochs run (limit ${data.training.epochs})` },
    { value: t.decision_count, digits: 0, suffix: '', label: 'Test decisions', note: `from ${int(data.dataset.splits.test.hand_count)} test hands` },
    { value: data.dataset.feature_count, digits: 0, suffix: '', label: 'Input features', note: `encoding v${data.dataset.encoding_config.encoding_version}, ${data.dataset.encoding_config.max_players} seats` },
  ];
  const dl = el('dl', { class: 'facts pilot-facts' });
  const counters = [];
  for (const c of cards) {
    const finalText = `${c.digits ? c.value.toFixed(c.digits) : int(c.value)}${c.suffix}`;
    const dt = el('dt', { text: finalText });
    const dd = el('dd', {}, [el('strong', { text: c.label }), el('br'), c.note]);
    dl.append(el('div', {}, [dt, dd]));
    counters.push({ dt, c, finalText });
  }
  if (!reducedMotion) {
    onVisible(dl, () => {
      const start = performance.now();
      const duration = 1100;
      counters.forEach(({ dt, finalText }) => dt.setAttribute('aria-label', finalText));
      const step = (now) => {
        const k = Math.min(1, (now - start) / duration);
        const e = 1 - Math.pow(1 - k, 3);
        for (const { dt, c, finalText } of counters) {
          const x = c.value * e;
          dt.textContent = k < 1 ? `${c.digits ? x.toFixed(c.digits) : int(Math.round(x))}${c.suffix}` : finalText;
        }
        if (k < 1) requestAnimationFrame(step);
        else counters.forEach(({ dt }) => dt.removeAttribute('aria-label'));
      };
      requestAnimationFrame(step);
    }, 0.4);
  }
  return dl;
}

// ---------- Loss and accuracy curves ----------

const CURVES = {
  loss: {
    title: 'Training and validation loss by epoch.',
    axis: 'Loss',
    train: (x) => x.train_loss,
    val: (x) => x.validation.loss,
    tick: (v, d) => v.toFixed(Math.max(2, d)),
    read: (v) => dec(v),
    trainName: 'Training loss',
    valName: 'Validation loss',
  },
  accuracy: {
    title: 'Training and validation accuracy by epoch.',
    axis: 'Accuracy',
    train: (x) => x.train_accuracy,
    val: (x) => x.validation.accuracy,
    tick: (v, d) => `${(v * 100).toFixed(Math.max(0, d - 2))}%`,
    read: (v) => pct(v, 2),
    trainName: 'Training accuracy',
    valName: 'Validation accuracy',
  },
};

function curveChart(data, reducedMotion, width, metric = 'loss') {
  const C = CURVES[metric];
  const h = data.history;
  // Size the viewBox to the container so labels stay near their CSS pixel size.
  const W = Math.round(Math.max(340, Math.min(960, width || 720)));
  const narrow = W < 560;
  const H = narrow ? 300 : 360;
  const m = { l: 62, r: 16, t: 18, b: 52 };
  const values = h.flatMap((x) => [C.train(x), C.val(x)]);
  const { ticks, lo, hi, digits } = niceTicks(Math.min(...values), Math.max(...values), narrow ? 4 : 6);
  const n = h.length;
  const X = (epoch) => m.l + ((epoch - 1) / (n - 1)) * (W - m.l - m.r);
  const Y = (v) => m.t + (1 - (v - lo) / (hi - lo)) * (H - m.t - m.b);

  const fig = el('figure', { class: `widget pilot-chart pilot-loss pilot-curve--${metric}` });
  fig.append(el('figcaption', {}, [
    el('strong', { text: C.title }),
    metric === 'loss'
      ? ` Masked cross-entropy, ${n} epochs. The marked epoch ${data.best_epoch} has the lowest validation loss; the trainer keeps that checkpoint and evaluates it on test once.`
      : ` Share of decisions where the top predicted action matches the recorded action, ${n} epochs. The checkpoint is chosen by validation loss, not accuracy.`,
  ]));

  const legend = el('ul', { class: 'pilot-legend' });
  legend.append(
    el('li', {}, [el('span', { class: 'pilot-swatch pilot-swatch--train', 'aria-hidden': 'true' }), C.trainName]),
    el('li', {}, [el('span', { class: 'pilot-swatch pilot-swatch--val', 'aria-hidden': 'true' }), C.valName]),
    el('li', {}, [el('span', { class: 'pilot-swatch pilot-swatch--best', 'aria-hidden': 'true' }), `Best epoch (${data.best_epoch})`]),
  );
  fig.append(legend);

  const plot = el('div', { class: 'pilot-plot' });
  const s = svg('svg', {
    viewBox: `0 0 ${W} ${H}`, class: 'pilot-svg', role: 'img', tabindex: '0',
    'aria-label': `Line chart of training and validation ${metric} over ${n} epochs. Use the left and right arrow keys to read each epoch. The full values are in the table below.`,
  });

  // Grid and y axis
  for (const v of ticks) {
    s.append(svg('line', { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), class: 'pilot-grid' }));
    s.append(svg('text', { x: m.l - 8, y: Y(v) + 4, 'text-anchor': 'end', class: 'pilot-tick', text: C.tick(v, digits) }));
  }
  for (const x of h) {
    if (x.epoch === 1 || x.epoch % (narrow ? 4 : 2) === 0) {
      s.append(svg('text', { x: X(x.epoch), y: H - m.b + 18, 'text-anchor': 'middle', class: 'pilot-tick', text: String(x.epoch) }));
    }
  }
  s.append(svg('line', { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, class: 'pilot-axis' }));
  s.append(svg('text', { x: (m.l + W - m.r) / 2, y: H - 10, 'text-anchor': 'middle', class: 'pilot-axis-label', text: 'Epoch' }));
  s.append(svg('text', { x: 14, y: (m.t + H - m.b) / 2, 'text-anchor': 'middle', class: 'pilot-axis-label', transform: `rotate(-90 14 ${(m.t + H - m.b) / 2})`, text: C.axis }));

  // Best epoch marker
  const best = h[data.best_epoch - 1];
  s.append(svg('line', { x1: X(best.epoch), x2: X(best.epoch), y1: m.t, y2: H - m.b, class: 'pilot-best-line' }));
  s.append(svg('text', { x: X(best.epoch) - 6, y: m.t + 12, 'text-anchor': 'end', class: 'pilot-best-label', text: `best epoch ${best.epoch}` }));

  const path = (get) => h.map((x, i) => `${i ? 'L' : 'M'}${X(x.epoch).toFixed(1)},${Y(get(x)).toFixed(1)}`).join(' ');
  const train = svg('path', { d: path(C.train), class: 'pilot-line pilot-line--train' });
  const val = svg('path', { d: path(C.val), class: 'pilot-line pilot-line--val' });
  s.append(train, val);
  s.append(svg('circle', { cx: X(best.epoch), cy: Y(C.val(best)), r: 6, class: 'pilot-best-dot' }));

  // Hover cursor
  const cursor = svg('g', { class: 'pilot-cursor', visibility: 'hidden' });
  const cLine = svg('line', { y1: m.t, y2: H - m.b, class: 'pilot-cursor-line' });
  const cTrain = svg('circle', { r: 5, class: 'pilot-cursor-dot pilot-cursor-dot--train' });
  const cVal = svg('circle', { r: 5, class: 'pilot-cursor-dot pilot-cursor-dot--val' });
  cursor.append(cLine, cTrain, cVal);
  s.append(cursor);
  const hit = svg('rect', { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, class: 'pilot-hit' });
  s.append(hit);

  const tip = el('div', { class: 'pilot-tip', role: 'status', 'aria-live': 'polite', hidden: '' });
  plot.append(s, tip);
  fig.append(plot);

  let current = null;
  function show(i) {
    current = i;
    const x = h[i];
    cursor.setAttribute('visibility', 'visible');
    cLine.setAttribute('x1', X(x.epoch)); cLine.setAttribute('x2', X(x.epoch));
    cTrain.setAttribute('cx', X(x.epoch)); cTrain.setAttribute('cy', Y(C.train(x)));
    cVal.setAttribute('cx', X(x.epoch)); cVal.setAttribute('cy', Y(C.val(x)));
    const lines = [el('strong', { text: `Epoch ${x.epoch}${x.epoch === data.best_epoch ? ' (best)' : ''}` })];
    lines.push(el('span', { text: `Training loss ${dec(x.train_loss)}` }));
    if (Number.isFinite(x.train_accuracy)) lines.push(el('span', { text: `Training accuracy ${pct(x.train_accuracy, 2)}` }));
    lines.push(el('span', { text: `Validation loss ${dec(x.validation.loss)}` }));
    lines.push(el('span', { text: `Validation accuracy ${pct(x.validation.accuracy, 2)}` }));
    tip.replaceChildren(...lines);
    tip.hidden = false;
    const box = s.getBoundingClientRect();
    const scale = box.width / W;
    const left = X(x.epoch) * scale;
    tip.classList.toggle('is-left', left > box.width * 0.6);
    tip.style.left = `${left}px`;
    tip.style.top = `${Math.min(Y(C.train(x)), Y(C.val(x))) * scale}px`;
  }
  function hide() { current = null; cursor.setAttribute('visibility', 'hidden'); tip.hidden = true; }
  function fromPointer(ev) {
    const box = s.getBoundingClientRect();
    const vx = ((ev.clientX - box.left) / box.width) * W;
    const i = Math.round(((vx - m.l) / (W - m.l - m.r)) * (n - 1));
    show(Math.max(0, Math.min(n - 1, i)));
  }
  hit.addEventListener('pointermove', fromPointer);
  hit.addEventListener('pointerdown', fromPointer);
  hit.addEventListener('pointerleave', hide);
  s.addEventListener('focus', () => show(current ?? data.best_epoch - 1));
  s.addEventListener('blur', hide);
  s.addEventListener('keydown', (ev) => {
    const moves = { ArrowLeft: -1, ArrowRight: 1, Home: -n, End: n };
    if (!(ev.key in moves)) return;
    ev.preventDefault();
    show(Math.max(0, Math.min(n - 1, (current ?? data.best_epoch - 1) + moves[ev.key])));
  });

  // Draw-on when scrolled into view
  if (!reducedMotion) {
    for (const p of [train, val]) {
      const len = p.getTotalLength();
      p.style.strokeDasharray = `${len}`;
      p.style.strokeDashoffset = `${len}`;
    }
    fig.classList.add('is-drawing');
    onVisible(fig, () => requestAnimationFrame(() => {
      fig.classList.add('is-drawn');
      for (const p of [train, val]) p.style.strokeDashoffset = '0';
    }));
  } else {
    fig.classList.add('is-drawn');
  }

  // Table view (one per widget, attached to the loss chart)
  if (metric === 'loss') {
    const hasTrainAcc = h.every((x) => Number.isFinite(x.train_accuracy));
    const table = el('table', {}, [
      el('caption', { text: `Loss and accuracy by epoch` }),
      el('thead', {}, el('tr', {}, [
        el('th', { scope: 'col', text: 'Epoch' }),
        el('th', { scope: 'col', class: 'num', text: 'Training loss' }),
        hasTrainAcc ? el('th', { scope: 'col', class: 'num', text: 'Training accuracy' }) : null,
        el('th', { scope: 'col', class: 'num', text: 'Validation loss' }),
        el('th', { scope: 'col', class: 'num', text: 'Validation accuracy' }),
      ])),
      el('tbody', {}, h.map((x) => el('tr', x.epoch === data.best_epoch ? { class: 'is-best' } : {}, [
        el('th', { scope: 'row', text: x.epoch === data.best_epoch ? `${x.epoch} (best)` : String(x.epoch) }),
        el('td', { class: 'num', text: dec(x.train_loss) }),
        hasTrainAcc ? el('td', { class: 'num', text: pct(x.train_accuracy, 2) }) : null,
        el('td', { class: 'num', text: dec(x.validation.loss) }),
        el('td', { class: 'num', text: pct(x.validation.accuracy, 2) }),
      ]))),
    ]);
    fig.append(el('details', { class: 'pilot-details' }, [
      el('summary', { text: 'Show the values as a table' }),
      el('div', { class: 'table-wrap' }, table),
    ]));
  }
  return fig;
}

// ---------- Confusion matrix ----------

const HEAT = ['#10221b', '#1e5640', '#2a9d8f', '#8fd3c4', '#e3b448'];
function heat(t) {
  const x = Math.max(0, Math.min(1, t)) * (HEAT.length - 1);
  const i = Math.min(HEAT.length - 2, Math.floor(x));
  const f = x - i;
  const a = HEAT[i].match(/\w\w/g).map((c) => parseInt(c, 16));
  const b = HEAT[i + 1].match(/\w\w/g).map((c) => parseInt(c, 16));
  const rgb = a.map((v, k) => Math.round(v + (b[k] - v) * f));
  return { bg: `rgb(${rgb.join(',')})`, dark: t >= 0.55 };
}

function confusionMatrix() {
  const wrap = el('figure', { class: 'widget pilot-chart pilot-cm' });
  const caption = el('figcaption');
  const table = el('table', { class: 'pilot-cm-table' });
  const tip = el('p', { class: 'pilot-cm-readout small', 'aria-live': 'polite' });
  wrap.append(caption, el('div', { class: 'pilot-cm-scroll' }, table), tip);

  function render(e, splitName) {
    caption.replaceChildren(
      el('strong', { text: `Confusion matrix, ${splitName.toLowerCase()} split.` }),
      ` Rows are the actual action, columns the predicted action. Colour and percentage are row-normalised (share of each actual action). ${int(e.decision_count)} decisions.`,
    );
    const order = e.action_order;
    const thead = el('thead', {}, [
      el('tr', {}, [el('td', { class: 'pilot-cm-corner' }), el('th', { scope: 'colgroup', colspan: String(order.length), class: 'pilot-cm-axis', text: 'Predicted action' })]),
      el('tr', {}, [el('th', { scope: 'col', class: 'pilot-cm-axis', text: 'Actual action' }), ...order.map((a) => el('th', { scope: 'col', text: NAMES[a] }))]),
    ]);
    const tbody = el('tbody');
    e.confusion_matrix.forEach((row, i) => {
      const total = row.reduce((x, y) => x + y, 0);
      const tr = el('tr', {}, el('th', { scope: 'row', text: NAMES[order[i]] }));
      if (total === 0) {
        // No recorded examples of this action: row shares are undefined.
        row.forEach((count, j) => {
          const label = `Actual ${NAMES[order[i]].toLowerCase()}, predicted ${NAMES[order[j]].toLowerCase()}: not applicable, there are no recorded ${NAMES[order[i]].toLowerCase()} decisions in this split.`;
          const td = el('td', { tabindex: '0', 'aria-label': label, title: label, class: 'pilot-cm-cell is-na' },
            [el('span', { class: 'pilot-cm-pct', text: NA }), el('span', { class: 'pilot-cm-count', text: 'no examples' })]);
          const say = () => { tip.textContent = label; };
          td.addEventListener('pointerenter', say);
          td.addEventListener('focus', say);
          tr.append(td);
        });
        tbody.append(tr);
        return;
      }
      row.forEach((count, j) => {
        const share = count / total;
        const c = heat(share);
        const label = `Actual ${NAMES[order[i]].toLowerCase()}, predicted ${NAMES[order[j]].toLowerCase()}: ${int(count)} decisions, ${pct(share)} of actual ${NAMES[order[i]].toLowerCase()} (${int(total)})${i === j ? ', correct' : ''}.`;
        const td = el('td', {
          tabindex: '0', 'aria-label': label, title: label,
          class: `pilot-cm-cell${c.dark ? ' is-dark' : ''}${i === j ? ' is-diag' : ''}`,
        }, [el('span', { class: 'pilot-cm-pct', text: pct(share) }), el('span', { class: 'pilot-cm-count', text: int(count) })]);
        td.style.setProperty('--cell', c.bg);
        const say = () => { tip.textContent = label; };
        td.addEventListener('pointerenter', say);
        td.addEventListener('focus', say);
        tr.append(td);
      });
      tbody.append(tr);
    });
    table.replaceChildren(thead, tbody);
    tip.textContent = 'Hover or focus a cell for its count and row share.';
  }
  return { node: wrap, render };
}

// ---------- Per-action metrics ----------

function perAction() {
  const wrap = el('figure', { class: 'widget pilot-chart pilot-pa' });
  const caption = el('figcaption');
  const list = el('div', { class: 'pilot-pa-groups' });
  const tableWrap = el('div', { class: 'table-wrap' });
  wrap.append(caption, list, el('details', { class: 'pilot-details' }, [el('summary', { text: 'Show the values as a table' }), tableWrap]));

  function render(e, splitName, animate, undef = {}) {
    const isNa = (a, k) => (undef[a] || []).includes(k);
    const naActions = Object.keys(undef);
    caption.replaceChildren(
      el('strong', { text: `Per-action precision, recall and F1, ${splitName.toLowerCase()} split.` }),
      ' Support is the number of decisions whose actual action is that class.',
      naActions.length ? ` N/A marks metrics that are undefined because there are no examples (or no predictions) of that action; the evaluator stores them as 0, but they are not measured scores.` : '',
    );
    const groups = e.action_order.map((a) => {
      const p = e.per_action[a];
      const bars = METRICS.map(([k, name]) => {
        const na = isNa(a, k);
        const fill = el('span', { class: `pilot-bar-fill pilot-bar-fill--${a}` });
        fill.dataset.w = na ? '0' : String(p[k] * 100);
        return el('div', { class: `pilot-bar-row${na ? ' is-na' : ''}` }, [
          el('span', { class: 'pilot-bar-name', text: name }),
          el('span', { class: 'pilot-bar-track', role: 'img', 'aria-label': na ? `${NAMES[a]} ${name.toLowerCase()} not applicable (no examples)` : `${NAMES[a]} ${name.toLowerCase()} ${dec(p[k])}` }, fill),
          el('span', { class: 'pilot-bar-value', text: na ? NA : dec(p[k]) }),
        ]);
      });
      return el('div', { class: `pilot-pa-group${naActions.includes(a) ? ' is-na' : ''}` }, [
        el('h4', {}, [el('span', { class: `pilot-swatch pilot-swatch--${a}`, 'aria-hidden': 'true' }), NAMES[a], el('span', { class: 'pilot-pa-support', text: p.support === 0 ? 'no examples' : `support ${int(p.support)}` })]),
        ...bars,
      ]);
    });
    list.replaceChildren(...groups);
    const fills = [...list.querySelectorAll('.pilot-bar-fill')];
    const grow = () => fills.forEach((f) => { f.style.width = `${f.dataset.w}%`; });
    if (animate) { fills.forEach((f) => { f.style.width = '0%'; }); onVisible(list, () => requestAnimationFrame(() => requestAnimationFrame(grow))); } else grow();

    tableWrap.replaceChildren(el('table', {}, [
      el('caption', { text: `Per-action metrics, ${splitName.toLowerCase()} split` }),
      el('thead', {}, el('tr', {}, [el('th', { scope: 'col', text: 'Action' }), ...METRICS.map(([, nm]) => el('th', { scope: 'col', class: 'num', text: nm })), el('th', { scope: 'col', class: 'num', text: 'Support' })])),
      el('tbody', {}, e.action_order.map((a) => el('tr', {}, [
        el('th', { scope: 'row', text: NAMES[a] }),
        ...METRICS.map(([k]) => el('td', { class: 'num', text: isNa(a, k) ? NA : dec(e.per_action[a][k], 6) })),
        el('td', { class: 'num', text: int(e.per_action[a].support) }),
      ]))),
    ]));
  }
  return { node: wrap, render };
}

// ---------- Class balance ----------

function classBalance(data, reducedMotion) {
  const order = data.test.action_order;
  const fig = el('figure', { class: 'widget pilot-chart pilot-balance' });
  fig.append(el('figcaption', {}, [
    el('strong', { text: 'Actual actions per split.' }),
    (() => {
      const d = data.dataset;
      const used = ['train', 'validation', 'test'].reduce((x, k) => x + d.splits[k].hand_count, 0);
      const hands = used === d.deduplication.unique_hands
        ? `${int(used)} hands`
        : `${int(used)} hands with examples (of ${int(d.deduplication.unique_hands)} unique hands)`;
      return ` ${hands} from ${int(d.source_file_count)} source files, split by ${d.split.group_by} (${d.split.algorithm}, seed ${d.split.seed}).`;
    })(),
  ]));
  const absent = order.filter((a) => ['train', 'validation', 'test'].every((k) => data.dataset.splits[k].action_counts[a] === 0));
  const legend = el('ul', { class: 'pilot-legend' }, order.map((a) => el('li', {}, [
    el('span', { class: `pilot-swatch pilot-swatch--${a}`, 'aria-hidden': 'true' }),
    absent.includes(a) ? `${NAMES[a]} (0 in every split)` : NAMES[a],
  ])));
  fig.append(legend);
  const rows = el('div', { class: 'pilot-balance-rows' });
  const tableRows = [];
  for (const [key, name] of Object.entries(SPLIT_NAMES)) {
    const sp = data.dataset.splits[key];
    const bar = el('div', { class: 'pilot-stack' });
    for (const a of order) {
      const share = sp.action_counts[a] / sp.decision_count;
      if (sp.action_counts[a] === 0) continue;
      const label = `${name}: ${NAMES[a].toLowerCase()} ${int(sp.action_counts[a])} of ${int(sp.decision_count)} decisions (${pct(share)})`;
      const seg = el('span', { class: `pilot-stack-seg pilot-stack-seg--${a}`, tabindex: '0', role: 'img', 'aria-label': label, title: label }, el('span', { text: pct(share) }));
      seg.style.flexGrow = String(share);
      bar.append(seg);
    }
    rows.append(el('div', { class: 'pilot-balance-row' }, [
      el('span', { class: 'pilot-balance-name' }, [el('strong', { text: name }), el('span', { class: 'muted', text: `${int(sp.hand_count)} hands · ${int(sp.decision_count)} decisions` })]),
      bar,
    ]));
    tableRows.push(el('tr', {}, [
      el('th', { scope: 'row', text: name }),
      el('td', { class: 'num', text: int(sp.hand_count) }),
      el('td', { class: 'num', text: int(sp.decision_count) }),
      ...order.map((a) => el('td', { class: 'num', text: int(sp.action_counts[a]) })),
    ]));
  }
  fig.append(rows);
  fig.append(el('details', { class: 'pilot-details' }, [
    el('summary', { text: 'Show the values as a table' }),
    el('div', { class: 'table-wrap' }, el('table', {}, [
      el('caption', { text: 'Hands, decisions and actual actions per split' }),
      el('thead', {}, el('tr', {}, [el('th', { scope: 'col', text: 'Split' }), el('th', { scope: 'col', class: 'num', text: 'Hands' }), el('th', { scope: 'col', class: 'num', text: 'Decisions' }), ...order.map((a) => el('th', { scope: 'col', class: 'num', text: NAMES[a] }))])),
      el('tbody', {}, tableRows),
    ])),
  ]));
  if (!reducedMotion) {
    fig.classList.add('is-growing');
    onVisible(fig, () => requestAnimationFrame(() => requestAnimationFrame(() => fig.classList.remove('is-growing'))));
  }
  return fig;
}

// ---------- Setup summary ----------

function setup(data) {
  const d = data.dataset;
  const t = data.training;
  const rows = [
    ['Dataset profile', d.profile],
    ['Seats, history length', `${d.encoding_config.max_players} seats, last ${d.encoding_config.history_length} actions (encoding v${d.encoding_config.encoding_version}, ${d.feature_count} features)`],
    ['Source', `${int(d.source_file_count)} source files${'skipped_file_count' in d ? ` (${int(d.skipped_file_count)} skipped)` : ''}, ${int(d.deduplication.input_hands)} hands in, ${int(d.deduplication.unique_hands)} unique (${int(d.deduplication.duplicate_count)} duplicates)`],
    ['Hands without examples', `${int(d.hands_without_examples)} hands without eligible decisions, ${int(d.skipped_hand_count)} skipped hands`],
    ['Actions missing from training', d.missing_training_actions.length ? d.missing_training_actions.map((a) => NAMES[a]).join(', ') : 'none'],
    ['Split', `${d.split.algorithm} grouped by ${d.split.group_by}, seed ${d.split.seed}, ${pct(d.split.validation_fraction, 0)} validation / ${pct(d.split.test_fraction, 0)} test`],
    ['Network', `MLP, ${d.feature_count} inputs, hidden layers ${t.hidden_dims.join(', ')}, 3 outputs`],
    ['Training', `up to ${t.epochs} epochs, batch ${t.batch_size}, learning rate ${t.learning_rate}, early-stopping patience ${t.patience}, seed ${t.seed}`],
    ['Epochs run', `${data.epochs_trained}; best epoch ${data.best_epoch}`],
  ];
  const dl = el('dl', { class: 'kv panel pilot-setup' });
  for (const [k, v] of rows) dl.append(el('dt', { text: k }), el('dd', { text: v }));
  return dl;
}

// ---------- Mount ----------

export async function mountResults(root, { reducedMotion }) {
  const status = root.querySelector('[data-results-status]');
  const body = root.querySelector('[data-results-body]');
  const src = root.dataset.resultsSrc || 'data/pilot-results.json';
  const label = root.dataset.resultsLabel || 'pilot';
  let data;
  try {
    const res = await fetch(new URL(`../../${src}`, import.meta.url));
    if (!res.ok) throw new Error(String(res.status));
    data = await res.json();
  } catch {
    if (status) status.textContent = `The ${label} results could not be loaded. The numbers are in ${src} on this site.`;
    return;
  }

  const stats = statCards(data, reducedMotion);
  const chartWidth = (body.parentElement || root).clientWidth - 42;
  const hasAccuracy = data.history.every((x) => Number.isFinite(x.train_accuracy));
  // Side by side when .grid-2 has two columns (same breakpoint as style.css).
  const twoUp = hasAccuracy && window.matchMedia('(min-width: 56.25rem)').matches;
  const curveWidth = twoUp ? chartWidth / 2 - 20 : chartWidth;
  const loss = curveChart(data, reducedMotion, curveWidth, 'loss');
  const acc = hasAccuracy ? curveChart(data, reducedMotion, curveWidth, 'accuracy') : null;
  const cm = confusionMatrix();
  const pa = perAction();

  const buttons = ['test', 'validation'].map((k) => el('button', { type: 'button', class: 'seg-btn', 'data-split': k, 'aria-pressed': String(k === 'test'), text: SPLIT_NAMES[k] }));
  const toggle = el('div', { class: 'segmented', role: 'group', 'aria-label': 'Evaluation split for the confusion matrix and per-action metrics' }, buttons);
  const show = (key, animate) => {
    buttons.forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.split === key)));
    cm.render(data[key], SPLIT_NAMES[key]);
    pa.render(data[key], SPLIT_NAMES[key], animate, undefinedFor(data, key));
  };
  buttons.forEach((b) => b.addEventListener('click', () => show(b.dataset.split, false)));
  show('test', !reducedMotion);

  body.replaceChildren(
    stats,
    el('h3', { text: hasAccuracy ? 'Training curves' : 'Training curve' }),
    acc ? el('div', { class: 'grid-2 pilot-pair pilot-curves' }, [loss, acc]) : loss,
    el('h3', { text: 'Classification by action' }),
    el('div', { class: 'pilot-toolbar' }, [el('span', { class: 'small muted', text: 'Split:' }), toggle]),
    el('div', { class: 'grid-2 pilot-pair' }, [cm.node, pa.node]),
    el('h3', { text: 'Data and setup' }),
    el('div', { class: 'grid-2 pilot-pair' }, [classBalance(data, reducedMotion), setup(data)]),
  );
  if (status) status.remove();
  body.hidden = false;
}
