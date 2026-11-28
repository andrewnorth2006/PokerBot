# PokerBot demo app

A small Streamlit app on top of `src/pokerbot` (CPU only):

- **Decision explorer**: enter hole cards, board, street, seats, stacks, bets, pot, and a
  short action history. The app shows the legal-action mask, the encoded feature vector
  (per-segment chart with feature labels, segment table, nonzero features, total width), and,
  when a model is loaded, the model's masked fold / check-call / bet-raise probabilities.
  Without a model it uses the standard human setup (`max_players=10`, `history_length=20`,
  644 features); with a model it uses the encoding config stored in the checkpoint.
- **Play vs bot**: heads-up hands against the loaded model using the repo's `HeadsUpGame`
  (PokerKit rules and payouts), `policy_action` sampling, and the fixed `raise_size` rule,
  the same as `src/play.py`. It needs a model. Any checkpoint works, since every encoding
  config has at least two seats; a 10-seat model playing heads-up is outside what it
  was mostly trained on.

`app/core.py` holds the logic as plain functions; `app/streamlit_app.py` is only the UI.

## Install and run

From the repository root, in the project's Python environment (3.12 tested):

```bash
pip install -r requirements-app.txt
PYTHONPATH=src streamlit run app/streamlit_app.py
```

The app also adds `src` to the import path itself, so `PYTHONPATH=src` is optional.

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
results.** The checkpoint carries a `demo_note`, and the app shows a warning when it is loaded.

## Tests

```bash
python -m pytest tests/test_app_core.py tests/test_web_app_smoke.py
```

The smoke test uses `streamlit.testing.v1.AppTest` and is skipped if Streamlit is not installed.
