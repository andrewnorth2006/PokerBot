// Stacked split bar on the Data page. Numbers are read from the page's own
// data table (the source of truth), never hard-coded here.
export function mountSplitChart(root, { reducedMotion }) {
  const table = document.getElementById(root.dataset.source);
  if (!table) return;
  const rows = [...table.tBodies[0].rows].map((tr) => ({
    name: tr.cells[0].textContent.trim(),
    hands: Number(tr.cells[1].textContent.replace(/,/g, '')),
    decisions: Number(tr.cells[2].textContent.replace(/,/g, '')),
    handsText: tr.cells[1].textContent.trim(),
    decisionsText: tr.cells[2].textContent.trim(),
  }));
  const foot = table.tFoot && table.tFoot.rows[0];
  const totals = foot ? { hands: foot.cells[1].textContent.trim(), decisions: foot.cells[2].textContent.trim() } : null;

  const bar = root.querySelector('.split-bar');
  const legend = root.querySelector('.split-legend');
  const tip = root.querySelector('.split-tip');
  const total = root.querySelector('.split-total');
  const buttons = [...root.querySelectorAll('[data-measure]')];

  const segs = rows.map((r, i) => {
    const s = document.createElement('div');
    s.className = `split-seg split-seg--${i}`;
    s.tabIndex = 0;
    s.setAttribute('role', 'listitem');
    const label = document.createElement('span');
    label.className = 'split-seg-label';
    s.appendChild(label);
    bar.appendChild(s);
    const li = document.createElement('li');
    li.innerHTML = `<span class="split-swatch split-seg--${i}" aria-hidden="true"></span><span class="split-legend-name"></span> <span class="split-legend-value"></span>`;
    li.querySelector('.split-legend-name').textContent = r.name;
    legend.appendChild(li);
    return { s, label, li };
  });

  let measure = 'hands';
  function render() {
    const sum = rows.reduce((a, r) => a + r[measure], 0);
    rows.forEach((r, i) => {
      const { s, label, li } = segs[i];
      const text = `${r.name}: ${r[`${measure}Text`]} ${measure}`;
      s.style.flexGrow = String(r[measure] / sum);
      s.setAttribute('aria-label', text);
      s.dataset.tip = text;
      label.textContent = r[`${measure}Text`];
      li.querySelector('.split-legend-value').textContent = `${r[`${measure}Text`]} ${measure}`;
    });
    if (total && totals) total.textContent = `Total: ${totals[measure]} ${measure}`;
    buttons.forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.measure === measure)));
    hideTip();
  }

  function showTip(seg) {
    tip.textContent = seg.dataset.tip;
    tip.hidden = false;
    const r = seg.getBoundingClientRect();
    const p = root.getBoundingClientRect();
    const x = Math.min(Math.max(r.left - p.left + r.width / 2, 70), p.width - 70);
    tip.style.left = `${x}px`;
    tip.style.top = `${r.top - p.top}px`;
  }
  function hideTip() { tip.hidden = true; }

  segs.forEach(({ s }) => {
    s.addEventListener('pointerenter', () => showTip(s));
    s.addEventListener('pointerleave', hideTip);
    s.addEventListener('focus', () => showTip(s));
    s.addEventListener('blur', hideTip);
  });
  buttons.forEach((b) => b.addEventListener('click', () => { measure = b.dataset.measure; render(); }));

  root.hidden = false;
  render();
  if (!reducedMotion && 'IntersectionObserver' in window) {
    root.classList.add('is-growing');
    const io = new IntersectionObserver((entries) => {
      if (entries.some((e) => e.isIntersecting)) {
        io.disconnect();
        requestAnimationFrame(() => root.classList.remove('is-growing'));
      }
    }, { threshold: 0.4 });
    io.observe(root);
  }
}
