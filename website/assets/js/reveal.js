// Scroll reveal, reading-progress bar and key-fact count-up.

// Only elements that start below the viewport are hidden, so nothing that is
// already on screen flashes when the module runs.
export function initReveal() {
  if (!('IntersectionObserver' in window)) return;
  const targets = [...document.querySelectorAll('main section, main .reveal-item')];
  const io = new IntersectionObserver((entries) => {
    for (const e of entries) {
      if (e.isIntersecting) {
        e.target.classList.add('is-revealed');
        io.unobserve(e.target);
      }
    }
  }, { rootMargin: '0px 0px -8% 0px', threshold: 0.05 });
  const vh = window.innerHeight;
  for (const el of targets) {
    if (el.closest('.is-pending')) continue;
    if (el.getBoundingClientRect().top > vh) {
      el.classList.add('is-pending');
      io.observe(el);
    }
  }
}

export function initProgress() {
  const bar = document.querySelector('.scroll-progress span');
  if (!bar) return;
  let queued = false;
  const update = () => {
    queued = false;
    const max = document.documentElement.scrollHeight - window.innerHeight;
    const f = max > 0 ? Math.min(1, Math.max(0, window.scrollY / max)) : 0;
    bar.style.transform = `scaleX(${f})`;
  };
  const onScroll = () => { if (!queued) { queued = true; requestAnimationFrame(update); } };
  window.addEventListener('scroll', onScroll, { passive: true });
  window.addEventListener('resize', onScroll, { passive: true });
  update();
}

// Counts the numeric part of each [data-countup] element up from zero, then
// restores the element's original text exactly. Values show instantly with
// reduced motion and without JavaScript (the HTML holds the final text).
export function initCountUp(elements, { reducedMotion }) {
  if (reducedMotion || !elements.length || !('IntersectionObserver' in window)) return;
  const run = (el) => {
    const finalText = el.textContent;
    const parts = finalText.split(/(\d[\d,]*)/);
    const targets = parts.map((p) => (/^\d[\d,]*$/.test(p) ? Number(p.replace(/,/g, '')) : null));
    const duration = 1100;
    const start = performance.now();
    const fmt = (n) => n.toLocaleString('en-US');
    el.setAttribute('aria-label', finalText);
    const step = (now) => {
      const t = Math.min(1, (now - start) / duration);
      const k = 1 - Math.pow(1 - t, 3);
      if (t < 1) {
        el.textContent = parts.map((p, i) => (targets[i] === null ? p : fmt(Math.round(targets[i] * k)))).join('');
        requestAnimationFrame(step);
      } else {
        el.textContent = finalText;
        el.removeAttribute('aria-label');
      }
    };
    requestAnimationFrame(step);
  };
  const io = new IntersectionObserver((entries) => {
    for (const e of entries) {
      if (e.isIntersecting) { io.unobserve(e.target); run(e.target); }
    }
  }, { threshold: 0.6 });
  elements.forEach((el) => io.observe(el));
}
