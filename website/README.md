# Project website

Static project website for Poker AI Bot (STAT 3654, Virginia Tech, Fall 2026, Team 1).

## What is here

Plain HTML, a shared stylesheet, a results stylesheet, and small ES modules. No build step, no framework, no external fonts, CDNs or analytics; the only third-party code is a vendored copy of three.js. All links are relative, so the site also works under a GitHub Pages project path such as `/PokerBot/`.

**Core page text works without JavaScript; JavaScript adds visualizations.**
The results widgets require JavaScript to render their charts; the Results page
also has a static summary table of both full runs, and each widget's no-JS
fallback links to its JSON. Other widgets have static fallbacks.

The Results page shows the completed full robot and full human (HandHQ) runs,
the earlier robot pilot and the historical human verification run. Updating
repository reports does not automatically update the website: rerun the
builders below and update the hand-written numbers that the checks cover.

| File | Contents |
|---|---|
| `index.html` | Overview: 3D hero, problem, interactive pipeline, key facts, related-work placeholder. The only page with the import map for three.js |
| `data.html` | Data source, eligibility rules, splits, known-card limitation, split-size chart |
| `methodology.html` | Preprocessing, encoding (with the encoding explorer), model, masking (with the network and softmax demo), training, evaluation, inference |
| `results.html` | Static summary of both full runs, interactive sections for the full robot run, the full human run and the robot pilot, the team's chart sheets, caveats (not a win rate, not directly comparable, no human folds), the historical verification run, sources and remaining evaluation TODOs |
| `ethics.html` | Ethics and responsible use |
| `demo.html` | Placeholder for a hosted demo URL and terminal play; the local Streamlit app already exists in `app/` |
| `team.html` | Members, course details, links |
| `assets/style.css` | Shared styles: dark felt theme matching the web app in `app/` (one system sans font stack, mono for code), reduced motion, light print styles |
| `assets/results.css` | Styles for the results widgets |
| `assets/js/results.js` | One widget per `[data-results]` section, reading the JSON named in `data-results-src`: stat cards, loss and (when recorded) accuracy curves, confusion matrix, per-action metrics, action mix per split, run settings. Undefined metrics (no examples or no predictions of an action) are shown as N/A |
| `data/robot-full-results.json`, `data/human-full-results.json` | Sanitized metrics from the pinned full-run reports, plus a derived `coverage` block listing undefined metrics |
| `data/pilot-results.json` | Sanitized metrics from the pinned robot-pilot report |
| `assets/img/results/` | The full runs' `training-summary.png` chart sheets (by Andrew North), resized to 1200 px WebP. Sources: `data/training/robot-full-20261201-110818/plots/` (commit `c6e7182`) and `data/training/human-full-20261202-120412/plots/` (commit `45e9131`) |
| `assets/favicon.svg` | Site icon |
| `assets/js/main.js` | Entry module on every page: adds the `js` class, progress bar, scroll reveal, key-fact count-up, and loads the page widgets below with dynamic `import()` |
| `assets/js/reveal.js` | Scroll reveal, reading-progress bar, count-up |
| `assets/js/hero.js` | three.js hero scene (index only): renderer, quality tiers, post-processing, the deal, input, teardown |
| `assets/js/hero-physics.js` | Closed-form motion for the hero: chip toss (arc, bounce, rim wobble), card deal (hop and slide), card flip |
| `assets/js/hero-fx.js` | Hero shaders: background gradient, contact shadows, dust motes, sparks, hover glow, chip/card/rim material patches |
| `assets/js/hero-textures.js` | Hero canvas textures: felt colour/normal/roughness, card atlas, chip mask, dealer button |
| `assets/js/suits.js` | Suit glyph paths shared by the hero and the card picker |
| `assets/js/pipeline.js` | Interactive pipeline tabs (index) |
| `assets/js/encoder.js` | Pure JS mirror of the repo's encoder v2 (no DOM) |
| `assets/js/encoder-explorer.js` | Encoding explorer UI (methodology), including the 644-column vector strip. It demos the 10-seat layout of the full human run only; a 2-seat (444, full robot run) view would need a layout switch that rebuilds the vector, strip and seat controls, plus 2-seat fixtures, so it is not included. `encoder.js` itself takes `maxPlayers` |
| `assets/js/mlp.js` | Network diagram and masked-softmax demo (methodology). Draws the default 644 &rarr; 256 &rarr; 128 &rarr; 3 network; the caption notes that the full runs used 512, 256, 128 |
| `assets/js/chart.js` | Split-size charts (data, one per run); each reads its numbers from the page's table |
| `vendor/three/` | three.js 0.185.1 (MIT) and 11 unmodified addons from the same package, see `vendor/README.md` |
| `dev/` | Encoder fixtures/checks; `build-results-data.mjs` (pilot) and `build-full-results-data.mjs` (full runs) data builders; `results-check.mjs`, which checks the pilot and runs `full-results-check.mjs` for the full runs (not loaded by the site) |
| `.nojekyll` | Tells GitHub Pages to serve files as-is |

The header, nav and footer are repeated in each page. If you change one, change all seven. Navigation is plain links and never depends on JavaScript.

### Graceful degradation

- **No JavaScript** (or opened via `file://`, where browsers block ES modules): static text, tables and SVG diagrams remain visible; widgets show `<noscript>` notes. The dynamically generated pilot metrics are available through the linked JSON instead.
- **No WebGL, or three.js fails to load** (or the WebGL context is lost): the hero keeps, or goes back to, its static SVG table scene. After a context loss the scene is rebuilt when the browser restores the context. `main.js` only loads three.js on the Overview page when WebGL is available, motion is not reduced and the browser has not asked to save data (`prefers-reduced-data` or Save-Data).
- **`prefers-reduced-motion: reduce`**: no 3D scene (static SVG hero), no pulses, scroll reveal or count-up; widgets work without animated transitions.
- The hero canvas is `aria-hidden` and decorative; its render loop pauses when off-screen or when the tab is hidden, the pixel ratio is capped (2, or 1.5 on narrow screens, lower on slower tiers), and GPU resources are disposed on `pagehide`. Switching on reduced motion while the page is open returns the hero to the static scene.
- The widgets on the Methodology page use **illustrative inputs** you control. None of them shows output from the trained model.

## The 3D hero

The Overview hero is a lit poker table. On load one hand is dealt: hole cards slide out from the deck, the blinds and a call are tossed into the pot, the 2c 3d 4h flop is dealt and turned face up, the turn and river cards are dealt face down, and the As Kh hand is turned over. After that every chip and card rests on the felt; only the camera (pointer parallax, a slow drift and a scroll-linked dolly), the dust in the light and the sparks of a landing chip keep moving.

Controls:

- Click or tap the table to toss a chip into the pot. Clicking a player's seat tosses that player's top chip; anywhere else, the chip comes from the viewer. A chip lands only on a pile that has settled, so nothing hovers.
- Hovering a seat or the pot (mouse only) lights it with a soft gold glow.
- The **Toss a chip** button under the table does the same from the keyboard.

All motion is closed-form (`hero-physics.js`): each chip and card lands exactly on its resting spot and then stays there.

**Quality tiers.** `hero.js` starts on a tier picked from the screen size, CPU count, device memory and GPU name (software renderers start on `low`), then times about 60 frames and steps down a tier while the average frame takes longer than 24 ms.

| Tier | Pixel ratio cap | Shadow map | Bloom | MSAA | Dust motes |
|---|---|---|---|---|---|
| `high` | 2 | 2048 | on | 4x | 130 |
| `medium` | 1.5 | 1024 | on | 2x | 90 |
| `low` | 1 | 512 | off | none | 50 |

Shadow maps are re-rendered only while something moves. The active tier is written to `data-quality` on the hero section. For testing, `index.html?hero-quality=low` (or `medium`, `high`) forces a starting tier; the frame timing can still step it down.

**Rendering.** PBR materials (`MeshPhysicalMaterial` felt with sheen and procedural normal/roughness maps, a clear-coated leather rail, a metal gold trim) lit by `RoomEnvironment` image-based lighting, one warm spot light with soft shadows, and contact shadows under every stack and card. Chips, cards and contact shadows are three `InstancedMesh` draws. When the vendored addons load, the frame goes through `EffectComposer` (RenderPass, UnrealBloomPass, OutputPass) with PBR Neutral tone mapping; the background shader reproduces the page's `--felt-gradient`, so the opaque canvas blends into the hero.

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

# Rebuild the full-run data from the pinned reports (only when they change).
node website/dev/build-full-results-data.mjs

# Verify the pilot and full-run metrics against their pinned source reports,
# and the hand-written numbers in the pages against the JSON.
node website/dev/results-check.mjs

# Syntax check every module
for f in website/assets/js/*.js; do node --input-type=module --check < "$f"; done

# HTML validation. The default preset flags two intentional patterns (lowercase
# doctype, role="region" on scrollable table wrappers); everything else is clean.
npx html-validate@8.18.2 website/*.html
```

For the 3D hero, `data-mode` (`static` or `webgl`) and `data-quality` on the hero section show what is running; `?hero-quality=high` forces the full pipeline.

Earlier browser checks (link and anchor resolution, console errors, overflow at
360/390/1280 px, widget assertions, WebGL through SwiftShader, no-JS and
reduced-motion passes) were run with Playwright outside the repo and described
in the original pull request. They are historical checks, not a claim that the
browser suite was rerun for this documentation update.

## Results data sources

`dev/build-results-data.mjs` reads the robot-pilot report from pinned commit
`8789da5bcc9dec62f08a7eaa407738e4deab0690` and writes `data/pilot-results.json`.
Its labels and provenance are pilot-specific; it is not used for the full runs.

`dev/build-full-results-data.mjs` reads the full-run reports from Git and writes
`data/robot-full-results.json` and `data/human-full-results.json`:

| Run | Report | Commit |
|---|---|---|
| Robot full | `data/training/robot-full-20261201-110818/report.json` | `4db10bf22870bccf3352c09e6e23a5d8e56e32ee` |
| Human full | `data/training/human-full-20261202-120412/report.json` | `45e913102c8542acc3698970427567ed182c833e` |

Both builders copy values without rounding and omit absolute paths and
machine-specific fields (device, workers, threads, torch version, cache
manifest hash). The full-run builder also writes a derived `coverage` block:
the human run has zero fold labels in every split, so its fold precision,
recall and F1 (stored as 0 by the evaluator's undefined-metric convention)
are listed there and shown as N/A, never 0%.

`dev/full-results-check.mjs` (also run by `results-check.mjs`) checks each
file against its confusion matrices, history and split counts, checks that a
fresh build is byte-identical and every copied value equals `report.json`,
checks the split tables in `data.html`, and checks every hand-written number
marked `data-src="robot:..."`/`"human:..."` with a `data-fmt` in any page.

## Open TODOs

Missing information is marked in the pages as a highlighted `<mark class="todo">[TODO: ...]</mark>`. Find them with `rg -n 'class="todo"' website/*.html`. The counts below reflect
the current HTML, not missing work in the repository training pipeline.

| Page | TODOs |
|---|---:|
| `index.html` | 1 (related work and citations) |
| `data.html` | 1 (license/anonymization of the phh-dataset and HandHQ data) |
| `methodology.html` | 0 |
| `results.html` | 4 (baselines, pros/cons, play evaluation, conclusion) |
| `ethics.html` | 3 (site policy citations, release/licensing decision, license/anonymization), plus one `[TODO]` shown as an example in the Transparency section |
| `demo.html` | 2 (hosted demo URL, screenshot; the local app is already implemented) |
| `team.html` | 8 (3 contribution percentages, roles, repo access, paper, slides, demo link) |

## Hosting

The site deploys from `website/` (excluding `website/dev/`) to GitHub Pages at https://andrewnorth2006.github.io/PokerBot/ through [`.github/workflows/pages.yml`](../.github/workflows/pages.yml). The workflow only runs on the default branch `main`: on pushes that touch `website/**` or the workflow file, or when started by hand from the Actions tab.

The workflow is already on `main`; no intermediate branch merge is needed.
Repository Settings > Pages > Build and deployment must use "GitHub Actions".
Check the deployment run in Actions for current publication status. Only files
inside `website/` (except `dev/`) are published, so repository-root reports and
charts are not automatically hosted on Pages.

Local preview is unchanged: `cd website && python3 -m http.server 8000`.
