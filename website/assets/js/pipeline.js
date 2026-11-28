// Interactive pipeline on the Overview page. The markup (stages and their
// detail text) is in index.html; this module only reveals it and adds the
// tab behavior. Without JavaScript the static SVG diagram is shown instead.
export function mountPipeline(root) {
  const tabs = [...root.querySelectorAll('[role="tab"]')];
  const panels = tabs.map((t) => document.getElementById(t.getAttribute('aria-controls')));
  if (!tabs.length || panels.some((p) => !p)) return;

  function select(index, focus) {
    tabs.forEach((tab, i) => {
      const on = i === index;
      tab.setAttribute('aria-selected', String(on));
      tab.tabIndex = on ? 0 : -1;
      tab.closest('.pipe-stage').classList.toggle('is-selected', on);
      tab.closest('.pipe-stage').classList.toggle('is-done', i < index);
      panels[i].hidden = !on;
    });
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
  root.hidden = false;
  select(0, false);
}
