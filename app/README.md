# PokerBot demo app

A Streamlit app on top of `src/pokerbot` (CPU only).

- **Decision explorer**: enter hole cards, board, street, seats, stacks, bets, pot, and a short
  action history. You get:
  - a 3D table of the spot (opponents' cards face down, folded seats mucked, dealer button,
    acting seat highlighted);
  - the legal-action mask;
  - the model's masked fold / check-call / bet-raise probabilities as gold bars plus an arc of
    the legal split, when a model is loaded. Illegal actions get a hatched empty track, a dimmed
    label and the text "illegal"; the most likely legal action is the brightest bar and is named
    in the middle of the arc;
  - the encoded feature vector as an interactive heatmap. Each row is a card block, a player
    block or one history slot, and rows are grouped and labelled by block (cards, street,
    position, players, pot, history) with a rule between blocks. Hover a cell for its block,
    section, name, index and value; the section pills filter rows. A segment table and the
    nonzero features are listed below it.

  Without a model the explorer uses the standard human setup (`max_players=10`,
  `history_length=20`, 644 features). With a model it uses the encoding config stored in the
  checkpoint: seat count, seat table, heatmap and table all follow it. A heads-up model
  (`max_players=2`, e.g. 444 features with 20 history slots) fixes the explorer at 2 players and
  starts from a heads-up example spot.
- **Play vs bot**: heads-up hands against the loaded model, drawn on the same 3D table with
  animated dealing, chips tossed in for bets, folds slid to the muck, board cards flipping, a
  showdown reveal, and the pot pushed to the winner (see [The 3D table](#the-3d-table)). The game is the repo's `HeadsUpGame` (PokerKit rules and payouts)
  with `policy_action` sampling and the fixed `raise_size` rule, the same as `src/play.py`. The
  bot's cards are never sent to the browser before showdown. This tab needs a model. Any
  compatible checkpoint works, since supported encoding configs have at least two seats.
  A heads-up model matches the player count, but stack depth and opponents can still differ
  from training. A 10-seat model can encode heads-up play; that alone does not establish
  good heads-up strategy, and the app flags the larger seat capacity.

| File | Role |
| --- | --- |
| `core.py` | Building, encoding, labelling and predicting a spot; heads-up play helpers |
| `table.py` | Table JSON for the 3D component (hides opponent cards) |
| `charts.py` | Plotly figures |
| `streamlit_app.py` | The UI only |
| `static/table3d/` | The table component: `index.html` (Streamlit protocol, WebGL / reduced-motion / data-saver checks, 2D fallback), `table3d.js` (three.js scene and animations), `assets.js` (procedural textures), `effects.js` (post-processing, loaded only on the high quality tier), vendored three.js and addons |
| `../.streamlit/config.toml` | Dark felt theme |

## Install and run

From the repository root, in the project's Python environment (3.12 tested):

```bash
.venv/bin/python -m pip install -r requirements-app.txt
PYTHONPATH=src .venv/bin/python -m streamlit run app/streamlit_app.py
```

Run it from the repo root so Streamlit picks up `.streamlit/config.toml` (the theme). The app
adds `src` to the import path itself, so `PYTHONPATH=src` is optional.

## Choosing a model

The full robot checkpoint and earlier robot pilot checkpoint are committed on
`main`. The app does not load either automatically. Choose a model by one of
these methods:

- set `POKERBOT_CHECKPOINT=/path/to/best.pt` before starting the app (prefills the sidebar path),
- type a path in the sidebar, or
- upload a `.pt` file in the sidebar.

Real models come from the training commands in
[docs/TRAINING_AND_PLAY.md](../docs/TRAINING_AND_PLAY.md) (`src/train_human.py` or
`src/train_robot.py`, which write `best.pt` to the chosen `--output-dir`).

Once loaded, the sidebar names the model: file name, seat count ("heads-up (2 players)" or
"up to N players"), history length, feature count, encoding version, and the dataset profile,
best epoch and validation loss/accuracy when the checkpoint stores them (nothing is filled in
when it does not). If the checkpoint is missing, unreadable, or its weights do not match its
encoding config, the sidebar says why and the app keeps running without a model (default
10-seat explorer, no probabilities, play off).

### Model picker

The sidebar's **Checkpoint** picker lists the repo's known checkpoints (Robot full, Robot pilot,
Human full), then "Custom path or upload" (the path box and uploader above) and "No model
(encoding only)". Only checkpoints whose file exists are offered. A missing one, currently the
Human full `best.pt` (not in git), gets a note in the sidebar saying how to load a local copy
(custom path, upload, or `POKERBOT_CHECKPOINT`). If that file is placed at
`data/training/human-full-20261202-120412/best.pt`, the Human full entry becomes selectable. As
with any checkpoint, the seat count, history length and feature count shown come from the
checkpoint's own encoding config, not from the picker. The picker starts on:

1. the model `POKERBOT_CHECKPOINT` names: the matching known entry if it is one, otherwise
   "Custom path or upload" with the path filled in;
2. otherwise Robot full, if its file is present;
3. otherwise no model.

This default supersedes the earlier statement under "Choosing a model" that the app does not
load either robot checkpoint automatically: with the picker, Robot full loads on start when
`POKERBOT_CHECKPOINT` is unset. Choose "No model (encoding only)" to start without one.

For a checkpoint loaded from a path, the sidebar also shows the test accuracy, test decision
count and best epoch from the `report.json` next to it, only when that report's encoding config
and best epoch match the checkpoint (an `epoch-0005.pt` beside a best-epoch-20 report shows
none). Uploaded files have no report, so they show only what the checkpoint stores.

If a model never saw a fold label, the sidebar warns that its fold probability isn't
meaningful and a caption repeats it under every probability chart and in the play log. The app
detects this from, in order: the matching `report.json` (`action_counts` with `f: 0` in the
train split, or `f` in `missing_training_actions`); else the checkpoint's stored validation
results (0 fold examples); else, if neither records fold counts, the run directory name
`human-full-20261202-120412`. The full human run is flagged by its report. Tests:
`ModelPickerTests` in `tests/test_app_core.py` and the picker cases in
`tests/test_web_app_smoke.py`.

### Completed robot and human models

The full robot checkpoint is
`data/training/robot-full-20261201-110818/best.pt`: heads-up, 444 features,
encoding v2, selected epoch 20. From the repository root:

```bash
POKERBOT_CHECKPOINT=data/training/robot-full-20261201-110818/best.pt \
  PYTHONPATH=src .venv/bin/python -m streamlit run app/streamlit_app.py
```

The earlier pilot remains at `data/training/robot-pilot/best.pt`. No branch
checkout is required. Both models set the explorer to two players.

The full human run's local checkpoint is
`data/training/human-full-20261202-120412/best.pt` (ten-seat capacity, 644 features,
selected epoch 19). Its report and plots are tracked, but its checkpoints are
currently local; a fresh clone does not contain those weights. Set
`POKERBOT_CHECKPOINT` to your copy or upload it. The human run has no fold examples
in any split, so its reported accuracy does not evaluate folding. See
[completed run results](../DEEP_LEARNING_IMPLEMENTATION.md#11-results-historical-baseline-verification-and-data-limitations).

### Toy demo model (seconds on CPU)

To try the app without the datasets, train a toy model on the synthetic hands used by the
unit tests (`tests/test_training.py`, `tests/test_training_robot.py`):

```bash
PYTHONPATH=src .venv/bin/python app/train_demo_model.py ~/.cache/pokerbot-demo
POKERBOT_CHECKPOINT=~/.cache/pokerbot-demo/best.pt PYTHONPATH=src .venv/bin/python -m streamlit run app/streamlit_app.py
```

Pick an output directory outside the repo (the script refuses to overwrite an existing
`best.pt`). Those fixtures are a few scripted hands repeated, so the model just memorises
them. **It is not the project's model, and its outputs say nothing about the project's
results.** The checkpoint carries a `demo_note`, and the app shows a "Toy demo model" badge and
warning when it is loaded.

## Offline use, WebGL and the 2D fallback

- three.js is vendored, so the app needs no CDN or internet access. Plotly's JavaScript ships
  with Streamlit.
- The table checks for WebGL. Without it (WebGL disabled, no GPU and no software rendering,
  or the 3D module fails to start) it draws a 2D HTML/CSS table from the same data and says so
  in the corner. Everything else works the same.
- Drag to orbit and scroll to zoom. The camera sways gently while idle.
- With data saver on (`Save-Data` / `prefers-reduced-data`) the table starts in 2D and offers a
  "Load 3D table" button.

## The 3D table

`app/table.py` sends one JSON table per Streamlit run; `table3d.js` diffs it against the table
it showed last and animates only what changed. A state it has already shown (the same JSON,
also after Streamlit re-creates the iframe) is drawn at rest without replaying anything; the
key it keeps in `sessionStorage` is a hash of that JSON, never card data. If a newer table
arrives while an animation runs, the remaining steps play fast or finish instantly, so the
animation never holds up the next action.

- **At rest everything lies on the felt.** Cards sit at half their thickness above it, chip
  `k` of a column at `(k + 1/2)` chip heights, and each has a soft contact shadow under it, plus
  the spotlight's shadow map on the higher tiers.
- **Physical motion only.** Bets are chips tossed from the player's stack under gravity, with a
  whole number of tumbles, a small bounce and a damped wobble before they lie flat. Cards are
  pitched from the deck along a low arc and skid to rest, and turn over about their long edge
  (lifting by half their width). Folded cards slide face down to the muck; bets slide into the
  pot between streets, and the pot slides to the winner at the end of the hand, where a burst of
  gold sparks falls back to the felt and the winning hole cards glow at showdown.
- **Ambient motion** is limited to a slow camera sway, dust in the light cone, the pulsing ring
  in front of the seat to act, and the glow.
- **Materials and light**: physically based felt (fibre normal and roughness maps, sheen),
  padded leather rail, brass trim and lacquered wood, lit by a warm spotlight with soft PCF
  shadows, a hemisphere fill, a cool rim light and a `RoomEnvironment` reflection map. All
  textures (the 52-card atlas, chip faces, felt) are drawn on canvases at start-up.
- **Draw calls**: all cards are one `InstancedMesh` (the face is a per-instance atlas index), all
  chips another (the denomination colour is the instance colour), and all contact shadows a
  third.
- **Hover and click**: hovering a seat, a card, a chip stack or the pot shows a tooltip (stack,
  bet, last action; a card the browser does not know reads "Hidden card"). Clicking a seat (or
  its label, which is a keyboard-focusable button) moves the camera to that seat. The buttons in
  the corner switch between an overview, your seat and a top-down view; Escape goes back to the
  overview.
- **Quality tiers**: the table starts on the high tier (bloom and vignette post-processing,
  2048 px shadows, pixel ratio up to 2) or the medium tier on small screens, measures the first
  frames and steps down (medium: no post-processing, 1024 px shadows, pixel ratio up to 1.5;
  low: contact shadows only, pixel ratio 1, no dust) if it runs below about 42 fps. For testing,
  `localStorage.setItem('pokerTable.quality', 'high' | 'medium' | 'low')` fixes the tier.
- **Pausing and fallbacks**: rendering stops while the table is off screen (for example in the
  other tab) or the browser tab is hidden. With `prefers-reduced-motion` nothing animates: each
  table is drawn at rest and frames are rendered only when something changes. If the WebGL
  context is lost the table waits for it to come back and rebuilds; any start-up or render error
  switches to the 2D view.

## three.js license

`static/table3d/three.module.min.js`, `static/table3d/OrbitControls.js` and everything under
`static/table3d/addons/` (EffectComposer, RenderPass, UnrealBloomPass, ShaderPass, OutputPass and
their shaders, VignetteShader, RoomEnvironment, Timer) are unmodified copies from the npm
`three@0.170.0` (r170) tarball, MIT License, Copyright 2010-2024 three.js authors. The file list
and full notice are in [static/table3d/LICENSE-three.txt](static/table3d/LICENSE-three.txt). The
addons keep their `examples/jsm/` folder layout so the `three/addons/` import map entry resolves
them.

## Tests

```bash
PYTHONPATH=src:tests .venv/bin/python -m unittest test_app_core test_web_app_smoke
```

`test_app_core.py` covers the pure logic: encoding layout, inputs, model probabilities, the
feature grid, and the table JSON, including that opponent cards stay hidden until showdown.
`test_web_app_smoke.py` checks the Plotly figures and runs the app with `streamlit.testing.v1.AppTest`
(skipped if Streamlit or Plotly is not installed), including a heads-up checkpoint and an unusable
one. The checkpoints in these tests are tiny untrained ones written with `save_checkpoint`. To also
check a real checkpoint, point `POKERBOT_CHECKPOINT` at it; those tests are skipped otherwise:

```bash
POKERBOT_CHECKPOINT=data/training/robot-full-20261201-110818/best.pt PYTHONPATH=src:tests .venv/bin/python -m unittest test_app_core test_web_app_smoke
```

The 3D component is JavaScript; it was previously checked by
driving the running app in headless Chrome with SwiftShader WebGL (full hands, rest heights of
chips and cards, console errors), with reduced motion, and with WebGL disabled.
