# PokerBot demo app

A Streamlit app on top of `src/pokerbot` (CPU only).

- **Decision explorer**: enter hole cards, board, street, seats, stacks, bets, pot, and a short
  action history. You get:
  - a 3D table of the spot (opponents' cards face down, folded seats mucked, dealer button,
    acting seat highlighted);
  - the legal-action mask;
  - the model's masked fold / check-call / bet-raise probabilities as interactive bars (illegal
    actions greyed out and labelled), when a model is loaded;
  - the encoded feature vector as an interactive heatmap. Each row is a card block, a player
    block or one history slot. Hover a cell for its section, name, index and value; the section
    pills filter rows. A segment table and the nonzero features are listed below it.

  Without a model the explorer uses the standard human setup (`max_players=10`,
  `history_length=20`, 644 features). With a model it uses the encoding config stored in the
  checkpoint.
- **Play vs bot**: heads-up hands against the loaded model, drawn on the same 3D table with
  animated dealing, bets sliding in, folds mucked, board cards flipping, a showdown reveal, and
  the pot pushed to the winner. The game is the repo's `HeadsUpGame` (PokerKit rules and payouts)
  with `policy_action` sampling and the fixed `raise_size` rule, the same as `src/play.py`. The
  bot's cards are never sent to the browser before showdown. This tab needs a model. Any
  checkpoint works, since every encoding config has at least two seats; a 10-seat model playing
  heads-up is outside what it was mostly trained on.

| File | Role |
| --- | --- |
| `core.py` | Building, encoding, labelling and predicting a spot; heads-up play helpers |
| `table.py` | Table JSON for the 3D component (hides opponent cards) |
| `charts.py` | Plotly figures |
| `streamlit_app.py` | The UI only |
| `static/table3d/` | The table component: `index.html` (Streamlit protocol, WebGL check, 2D fallback), `table3d.js` (three.js scene), vendored three.js |
| `../.streamlit/config.toml` | Dark felt theme |

## Install and run

From the repository root, in the project's Python environment (3.12 tested):

```bash
pip install -r requirements-app.txt
PYTHONPATH=src streamlit run app/streamlit_app.py
```

Run it from the repo root so Streamlit picks up `.streamlit/config.toml` (the theme). The app
adds `src` to the import path itself, so `PYTHONPATH=src` is optional.

## Choosing a model

No checkpoint is committed. Either:

- set `POKERBOT_CHECKPOINT=/path/to/best.pt` before starting the app (prefills the sidebar path),
- type a path in the sidebar, or
- upload a `.pt` file in the sidebar.

Real models come from the training commands in
[docs/TRAINING_AND_PLAY.md](../docs/TRAINING_AND_PLAY.md) (`src/train_human.py` or
`src/train_robot.py`, which write `best.pt` to the chosen `--output-dir`).

### Toy demo model (seconds on CPU)

To try the app without the datasets, train a toy model on the synthetic hands used by the
unit tests (`tests/test_training.py`, `tests/test_training_robot.py`):

```bash
PYTHONPATH=src python app/train_demo_model.py ~/.cache/pokerbot-demo
POKERBOT_CHECKPOINT=~/.cache/pokerbot-demo/best.pt PYTHONPATH=src streamlit run app/streamlit_app.py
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

## three.js license

`static/table3d/three.module.min.js` and `static/table3d/OrbitControls.js` are unmodified
copies from npm `three@0.170.0` (r170), MIT License, Copyright 2010-2024 three.js authors. The
full notice is in [static/table3d/LICENSE-three.txt](static/table3d/LICENSE-three.txt).

## Tests

```bash
python -m pytest tests/test_app_core.py tests/test_web_app_smoke.py
```

`test_app_core.py` covers the pure logic: encoding layout, inputs, model probabilities, the
feature grid, and the table JSON, including that opponent cards stay hidden until showdown.
`test_web_app_smoke.py` checks the Plotly figures and runs the app with `streamlit.testing.v1.AppTest`
(skipped if Streamlit or Plotly is not installed). The 3D component is JavaScript; it was checked by
hand in headless Chromium with SwiftShader WebGL and with WebGL disabled.
