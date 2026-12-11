// MLP diagram of the final human model (644 -> 512 -> 256 -> 128 -> 3, drawn
// with a representative subset of nodes) and a masked-softmax demo with
// user-controlled, illustrative logits.
// Nothing here is output from the trained model.
import { maskedSoftmax } from './encoder.js';

const NS = 'http://www.w3.org/2000/svg';
const LAYERS = [
  { size: 644, shown: 8, label: ['644 inputs'] },
  { size: 512, shown: 8, label: ['512 hidden', 'ReLU'] },
  { size: 256, shown: 7, label: ['256 hidden', 'ReLU'] },
  { size: 128, shown: 6, label: ['128 hidden', 'ReLU'] },
  { size: 3, shown: 3, label: ['3 logits'], names: ['fold', 'check/call', 'bet/raise'] },
];
const OUT = LAYERS.length - 1;
const ACTIONS = ['Fold', 'Check/call', 'Bet/raise'];
const REPO_EXAMPLE = { logits: [2.0, 1.0, 5.0], legal: [true, true, false] };

function el(name, attrs = {}, parent) {
  const n = document.createElementNS(NS, name);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, String(v));
  if (parent) parent.appendChild(n);
  return n;
}

export function mountMlp(root, { reducedMotion }) {
  const netHost = root.querySelector('.mlp-net-svg');
  const W = 540;
  const H = 330;
  const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-labelledby': 'mlp-svg-title mlp-svg-desc' });
  el('title', { id: 'mlp-svg-title' }, svg).textContent = 'Network diagram: 644 to 512 to 256 to 128 to 3';
  el('desc', { id: 'mlp-svg-desc' }, svg).textContent = 'Five layers drawn left to right with a few representative nodes each: 644 inputs, three hidden layers of 512, 256 and 128 units, and 3 outputs for fold, check/call and bet/raise. Lines show the fully connected weights between layers.';
  const gEdges = el('g', { class: 'mlp-edges' }, svg);
  const gPulses = el('g', { class: 'mlp-pulses' }, svg);
  const gNodes = el('g', { class: 'mlp-nodes' }, svg);

  const xs = [48, 142, 236, 330, 420];
  const nodePos = LAYERS.map((layer, li) => {
    const top = 46;
    const bottom = H - 58;
    const n = layer.shown;
    const gap = li === OUT ? 62 : Math.min(30, (bottom - top) / (n - 1 + 1.4));
    const span = gap * (n - 1) + (li < OUT ? gap * 1.4 : 0);
    const y0 = (top + bottom) / 2 - span / 2;
    return Array.from({ length: n }, (_, i) => {
      const extra = li < OUT && i === n - 1 ? gap * 1.4 : 0; // room for the ellipsis before the last node
      return { x: xs[li], y: y0 + i * gap + extra };
    });
  });

  // Edges between consecutive layers.
  const edges = [];
  for (let li = 0; li < OUT; li += 1) {
    for (const a of nodePos[li]) {
      for (const b of nodePos[li + 1]) {
        el('line', { x1: a.x, y1: a.y, x2: b.x, y2: b.y }, gEdges);
        edges.push({ li, a, b });
      }
    }
  }

  // Nodes, ellipses and labels.
  const outputNodes = [];
  LAYERS.forEach((layer, li) => {
    nodePos[li].forEach((p, i) => {
      const c = el('circle', { cx: p.x, cy: p.y, r: li === OUT ? 13 : 8, class: li === OUT ? `mlp-node mlp-node--out mlp-node--a${i}` : 'mlp-node' }, gNodes);
      if (li === OUT) outputNodes.push(c);
      if (li === OUT) {
        const t = el('text', { x: p.x + 22, y: p.y + 5, class: 'mlp-out-label' }, gNodes);
        t.textContent = layer.names[i];
      }
    });
    if (li < OUT) {
      const pts = nodePos[li];
      const ey = (pts[pts.length - 2].y + pts[pts.length - 1].y) / 2;
      [-7, 0, 7].forEach((dy) => el('circle', { cx: xs[li], cy: ey + dy, r: 1.8, class: 'mlp-ellipsis' }, gNodes));
    }
    const lx = li === OUT ? xs[li] - 14 : xs[li];
    const label = el('text', { x: lx, y: H - 26, 'text-anchor': li === OUT ? 'start' : 'middle', class: 'mlp-layer-label' }, gNodes);
    layer.label.forEach((line, k) => {
      el('tspan', { x: lx, dy: k ? 14 : 0 }, label).textContent = line;
    });
  });
  netHost.appendChild(svg);

  // ---- Activation pulses (decorative) -------------------------------------
  let running = false;
  let raf = 0;
  let visible = false;
  const pulses = [];
  if (!reducedMotion) {
    for (let k = 0; k < 9; k += 1) {
      pulses.push({ node: el('circle', { r: 3.2, class: 'mlp-pulse' }, gPulses), path: null, t: Math.random(), speed: 0.35 + Math.random() * 0.2 });
    }
  }
  const pick = (arr) => arr[Math.floor(Math.random() * arr.length)];
  function newPath() {
    let a = pick(nodePos[0]);
    const path = [a];
    for (let li = 1; li <= OUT; li += 1) { a = pick(nodePos[li]); path.push(a); }
    return path;
  }
  pulses.forEach((p) => { p.path = newPath(); });
  let last = 0;
  function frame(now) {
    raf = 0;
    const dt = last ? Math.min(0.05, (now - last) / 1000) : 0;
    last = now;
    for (const p of pulses) {
      p.t += dt * p.speed;
      if (p.t >= OUT) { p.t = 0; p.path = newPath(); }
      const seg = Math.floor(p.t);
      const f = p.t - seg;
      const e = f < 0.5 ? 2 * f * f : 1 - Math.pow(-2 * f + 2, 2) / 2;
      const a = p.path[seg];
      const b = p.path[seg + 1];
      p.node.setAttribute('cx', (a.x + (b.x - a.x) * e).toFixed(1));
      p.node.setAttribute('cy', (a.y + (b.y - a.y) * e).toFixed(1));
      p.node.setAttribute('opacity', (Math.sin(f * Math.PI) * 0.9 + 0.1).toFixed(2));
    }
    if (running) raf = requestAnimationFrame(frame);
  }
  function setRunning() {
    const want = pulses.length > 0 && visible && !document.hidden;
    if (want === running) return;
    running = want;
    last = 0;
    if (running && !raf) raf = requestAnimationFrame(frame);
    if (!running && raf) { cancelAnimationFrame(raf); raf = 0; }
  }
  if (pulses.length && 'IntersectionObserver' in window) {
    new IntersectionObserver((entries) => { visible = entries.some((e) => e.isIntersecting); setRunning(); }).observe(svg);
    document.addEventListener('visibilitychange', setRunning);
  }

  // ---- Masked softmax demo ----------------------------------------------------
  const sliders = [...root.querySelectorAll('input[type="range"][data-logit]')];
  const toggles = [...root.querySelectorAll('input[type="checkbox"][data-legal]')];
  const logitOut = [...root.querySelectorAll('[data-logit-out]')];
  const bars = [...root.querySelectorAll('[data-bar]')];
  const probOut = [...root.querySelectorAll('[data-prob]')];
  const readout = root.querySelector('.softmax-readout');

  function compute() {
    const logits = sliders.map((s) => Number(s.value));
    const legal = toggles.map((t) => t.checked);
    logits.forEach((z, i) => { logitOut[i].textContent = z.toFixed(1); });
    const probs = maskedSoftmax(logits, legal);
    root.classList.toggle('is-none', probs === null);
    bars.forEach((b, i) => {
      const p = probs ? probs[i] : 0;
      b.style.transform = `scaleX(${p})`;
      b.closest('.softmax-row').classList.toggle('is-illegal', !legal[i]);
      probOut[i].textContent = probs ? p.toFixed(4) : '-';
      outputNodes[i].style.setProperty('--p', String(p));
      outputNodes[i].classList.toggle('is-illegal', !legal[i]);
    });
    readout.textContent = probs
      ? `Probabilities: ${ACTIONS.map((a, i) => `${a} ${probs[i].toFixed(4)}`).join(', ')}.`
      : 'No legal action: no decision (inference returns None).';
  }
  sliders.forEach((s) => s.addEventListener('input', compute));
  toggles.forEach((t) => t.addEventListener('change', compute));
  root.querySelector('[data-preset="repo"]').addEventListener('click', () => {
    sliders.forEach((s, i) => { s.value = String(REPO_EXAMPLE.logits[i]); });
    toggles.forEach((t, i) => { t.checked = REPO_EXAMPLE.legal[i]; });
    compute();
  });

  root.hidden = false;
  compute();
}
