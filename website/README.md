# Project website

Static project website for Poker AI Bot (STAT 3654, Virginia Tech, Fall 2026, Team 1).

## What is here

Plain HTML, one stylesheet and a few small ES modules. No build step, no framework, no external fonts, CDNs or analytics; the only third-party code is a vendored copy of three.js. All links are relative, so the site also works under a GitHub Pages project path such as `/PokerBot/`.

**Works without JavaScript; JavaScript adds visualizations.** Every page is complete with JavaScript off. The interactive pieces are progressive enhancements, and each has a static fallback.

| File | Contents |
|---|---|
| `index.html` | Overview: 3D hero, problem, interactive pipeline, key facts, related-work placeholder |
| `data.html` | Data source, eligibility rules, splits, known-card limitation, split-size chart |
| `methodology.html` | Preprocessing, encoding (with the encoding explorer), model, masking (with the network and softmax demo), training, evaluation, inference |
| `results.html` | Preliminary verification-run results, caveats, conclusion and future work |
| `ethics.html` | Ethics and responsible use |
| `demo.html` | Planned web demo (placeholder) and terminal play |
| `team.html` | Members, course details, links |
| `assets/style.css` | All styles: dark felt theme matching the web app in `app/` (one system sans font stack, mono for code), reduced motion, light print styles |
| `assets/favicon.svg` | Site icon |
| `assets/js/main.js` | Entry module on every page: adds the `js` class, progress bar, scroll reveal, key-fact count-up, and loads the page widgets below with dynamic `import()` |
| `assets/js/reveal.js` | Scroll reveal, reading-progress bar, count-up |
| `assets/js/hero.js` | three.js hero scene (index only) |
| `assets/js/suits.js` | Suit glyph paths shared by the hero and the card picker |
| `assets/js/pipeline.js` | Interactive pipeline tabs (index) |
| `assets/js/encoder.js` | Pure JS mirror of the repo's encoder v2 (no DOM) |
| `assets/js/encoder-explorer.js` | Encoding explorer UI (methodology) |
| `assets/js/mlp.js` | Network diagram and masked-softmax demo (methodology) |
| `assets/js/chart.js` | Split-size chart (data); reads its numbers from the page's table |
| `vendor/three/` | three.js 0.185.1 (MIT), see `vendor/README.md` |
| `dev/` | Encoder cross-check: `make-encoder-fixtures.py`, `encoder-check.mjs`, `fixtures/` (not loaded by the site) |
| `.nojekyll` | Tells GitHub Pages to serve files as-is |

The header, nav and footer are repeated in each page. If you change one, change all seven. Navigation is plain links and never depends on JavaScript.

### Graceful degradation

- **No JavaScript** (or opened via `file://`, where browsers block ES modules): all text, tables and the static SVG diagrams are shown; each interactive widget shows a short `<noscript>` note instead.
- **No WebGL, or three.js fails to load**: the hero keeps its static SVG table scene. `main.js` only loads three.js on the Overview page when WebGL is available, motion is not reduced and the browser has not asked to save data (`prefers-reduced-data` or Save-Data).
- **`prefers-reduced-motion: reduce`**: no 3D scene (static SVG hero), no pulses, scroll reveal or count-up; widgets work without animated transitions.
- The hero canvas is `aria-hidden` and decorative; its render loop pauses when off-screen or when the tab is hidden, the pixel ratio is capped (2, or 1.5 on narrow screens), and GPU resources are disposed on `pagehide`.
- The widgets on the Methodology page use **illustrative inputs** you control. None of them shows output from the trained model.

## Preview locally

ES modules need a web server (they do not load from `file://`):

```sh
cd website && python3 -m http.server 8000
```

Then open http://localhost:8000/.

## Developer checks

From the repository root:

```sh
# JS encoder vs the repo's Python encoder (standard library only, no PyTorch)
PYTHONPATH=src python3 website/dev/make-encoder-fixtures.py > website/dev/fixtures/encoder-v2-fixtures.json
node website/dev/encoder-check.mjs

# Syntax check every module
for f in website/assets/js/*.js; do node --input-type=module --check < "$f"; done

# HTML validation. The default preset flags two intentional patterns (lowercase
# doctype, role="region" on scrollable table wrappers); everything else is clean.
npx html-validate@8.18.2 website/*.html
```

The browser checks used for this branch (link and anchor resolution, console errors, overflow at 360/390/1280 px, widget assertions, WebGL through SwiftShader, no-JS and reduced-motion passes) were run with Playwright from outside the repo and are described in the pull request.

## Open TODOs

Missing information is marked in the pages as a highlighted `<mark class="todo">[TODO: ...]</mark>`. Find them with `grep -n 'class="todo"' website/*.html`.

| Page | TODOs |
|---|---:|
| `index.html` | 1 (related work and citations) |
| `data.html` | 3 (final dataset size, license/anonymization, data visualizations) |
| `methodology.html` | 0 |
| `results.html` | 8 (final results, metrics, loss curves, baselines, pros/cons, play evaluation, figure, conclusion) |
| `ethics.html` | 3 (site policy citations, release/licensing decision, license/anonymization), plus one `[TODO]` shown as an example in the Transparency section |
| `demo.html` | 2 (live demo URL, screenshot) |
| `team.html` | 8 (3 contribution percentages, roles, repo access, paper, slides, demo link) |

## Publishing with GitHub Pages

GitHub's Pages settings only let a branch deploy serve from `/` (root) or `/docs`, not from `/website`. Two options:

**(a) GitHub Actions (keeps the `website/` folder).** In Settings > Pages, set Source to "GitHub Actions", then add a workflow such as `.github/workflows/pages.yml` (not included in this change):

```yaml
name: Deploy website
on:
  push:
    branches: [main]
    paths: ["website/**"]
  workflow_dispatch:
permissions:
  contents: read
  pages: write
  id-token: write
concurrency:
  group: pages
  cancel-in-progress: true
jobs:
  deploy:
    runs-on: ubuntu-latest
    environment:
      name: github-pages
      url: ${{ steps.deployment.outputs.page_url }}
    steps:
      - uses: actions/checkout@v4
      - uses: actions/configure-pages@v5
      - uses: actions/upload-pages-artifact@v3
        with:
          path: website
      - id: deployment
        uses: actions/deploy-pages@v4
```

**(b) Move to `/docs`.** Copy or move the contents of `website/` into `docs/` and choose "Deploy from a branch", folder `/docs`. Note that `docs/` already holds project documentation, so the site files would sit next to it.

Before enabling Pages, keep in mind:

- The repository is private. Pages for private repositories requires a GitHub plan that supports it.
- A Pages site is public on the internet even when the repository is private. The team should decide whether that is acceptable.
