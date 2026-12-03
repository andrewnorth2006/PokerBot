// Site entry module. Everything here is an enhancement: every page is complete
// without JavaScript. Page widgets are loaded with dynamic import() only when
// their container exists on the page.
import { initReveal, initProgress, initCountUp } from './reveal.js';

const root = document.documentElement;
root.classList.add('js');

const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
const reducedData = window.matchMedia('(prefers-reduced-data: reduce)').matches
  || Boolean(navigator.connection && navigator.connection.saveData);

initProgress();
if (!reducedMotion) initReveal();
initCountUp(document.querySelectorAll('[data-countup]'), { reducedMotion });

function hasWebGL() {
  try {
    const c = document.createElement('canvas');
    const ok = Boolean(c.getContext('webgl2') || c.getContext('webgl'));
    return ok;
  } catch {
    return false;
  }
}

function whenVisible(el, cb) {
  if (!('IntersectionObserver' in window)) { cb(); return; }
  const io = new IntersectionObserver((entries) => {
    if (entries.some((e) => e.isIntersecting)) { io.disconnect(); cb(); }
  }, { rootMargin: '200px' });
  io.observe(el);
}

async function load(selector, modulePath, exportName, options = {}) {
  const el = document.querySelector(selector);
  if (!el) return;
  try {
    const mod = await import(modulePath);
    mod[exportName](el, { reducedMotion, ...options });
  } catch {
    // Leave the static content in place if a module fails to load.
  }
}

// Like load(), but mounts the widget on every matching element (the Results
// page has one results widget per training run).
async function loadAll(selector, modulePath, exportName, options = {}) {
  const els = document.querySelectorAll(selector);
  if (!els.length) return;
  try {
    const mod = await import(modulePath);
    els.forEach((el) => mod[exportName](el, { reducedMotion, ...options }));
  } catch {
    // Leave the static content in place if a module fails to load.
  }
}

const hero = document.querySelector('[data-hero]');
if (hero) {
  hero.dataset.mode = 'static';
  if (!reducedMotion && !reducedData && hasWebGL()) {
    whenVisible(hero, () => load('[data-hero]', './hero.js', 'mountHero'));
  }
}

load('[data-pipeline]', './pipeline.js', 'mountPipeline');
load('[data-explorer]', './encoder-explorer.js', 'mountExplorer');
load('[data-mlp]', './mlp.js', 'mountMlp');
loadAll('[data-split-chart]', './chart.js', 'mountSplitChart');
loadAll('[data-results]', './results.js', 'mountResults');
