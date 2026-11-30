// Interactive pipeline on the Overview page. The markup (stages and their
// detail text) is in index.html; this module only reveals it and adds the
// tab behavior. Without JavaScript the static SVG diagram is shown instead.
export function mountPipeline(root) {
  const tabs = [...root.querySelectorAll('[role="tab"]')];
  const panels = tabs.map((t) => document.getElementById(t.getAttribute('aria-controls')));
  if (!tabs.length || panels.some((p) => !p)) return;

  let current = -1;

  function select(index, focus) {
    const prev = current;
    current = index;
    tabs.forEach((tab, i) => {
      const on = i === index;
      const stage = tab.closest('.pipe-stage');
      tab.setAttribute('aria-selected', String(on));
      tab.tabIndex = on ? 0 : -1;
      stage.classList.toggle('is-selected', on);
      stage.classList.toggle('is-done', i < index);
      // The gold fill runs stage by stage from the old selection to the new one.
      const steps = prev < 0 ? 0 : (index > prev ? i - prev : prev - i);
      stage.style.setProperty('--fill-delay', `${Math.min(Math.max(steps, 0), 6) * 40}ms`);
      panels[i].hidden = !on;
    });
    const panel = panels[index];
    panel.classList.remove('is-entering');
    if (prev >= 0 && prev !== index) {
      panel.style.setProperty('--pipe-dir', index > prev ? '1' : '-1');
      void panel.offsetWidth; // restart the entrance if it was mid-way
      panel.classList.add('is-entering');
    }
    if (focus) tabs[index].focus();
  }

  tabs.forEach((tab, i) => {
    tab.addEventListener('click', () => select(i, false));
    tab.addEventListener('keydown', (e) => {
      const last = tabs.length - 1;
      let next = null;
      if (e.key === 'ArrowRight' || e.key === 'ArrowDown') next = i === last ? 0 : i + 1;
      else if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') next = i === 0 ? last : i - 1;
      else if (e.key === 'Home') next = 0;
      else if (e.key === 'End') next = last;
      if (next !== null) { e.preventDefault(); select(next, true); }
    });
  });

  const fallback = document.querySelector('[data-pipeline-static]');
  if (fallback) fallback.hidden = true;
  panels.forEach((p) => p.addEventListener('animationend', () => p.classList.remove('is-entering')));
  root.hidden = false;
  select(0, false);
}
