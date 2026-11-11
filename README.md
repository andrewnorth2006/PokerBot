# PokerBot

A student project that predicts the action a human poker player takes from a game state. Given what one player can see right before they act (their cards, the board, stacks, pot, betting so far), the model outputs a probability for each legal action. It is trained on PHH hand histories, using only decisions by humans whose own cards are known (Pluribus's own moves are never labels).

```text
PHH files -> parser -> generate_states -> state_to_numeric -> model -> evaluation
```

Details, data contracts, and the work-package plan are in [docs/SPEC.md](docs/SPEC.md).

## Repo layout

```text
src/parse_PHH.py              PHH text -> hand dict (fixed line layout, being rewritten)
src/generate_states.py        hand dict -> PokerState decision snapshots
src/state_dataclasses.py      PokerState, GameState, ActionRecord, TargetAction
src/encoder/                  PokerState -> numeric feature vector, mask, label
src/generate_states_documentation.md   notes on generate_states
main.py                       parses one PHH file and prints the hand dict
real_data/phh-dataset/        dataset submodule (empty until you init it, see Setup)
docs/SPEC.md                  spec, contracts, work packages
```

There is no `tests/` folder, `requirements.txt`, or training code yet.

## Setup

**Dataset.** The dataset is a shallow submodule of https://github.com/uoftcprg/phh-dataset. After cloning:

```bash
git submodule update --init
```

**Short on disk?** The full shallow checkout is about 18 GB (16 GB files, 1.8 GB git data), almost all of it `data/handhq` (21,782 `.phhs` files). `data/pluribus` (10,000 files) and `data/wsop` (83 files) are about 40 MB on disk. To fetch only those two, run these one at a time (stop if the clone fails, or the sparse step would apply to this repo instead):

```bash
git submodule init real_data/phh-dataset && mkdir -p .git/modules/real_data
git clone --filter=blob:none --depth 1 --no-checkout --separate-git-dir=.git/modules/real_data/phh-dataset https://github.com/uoftcprg/phh-dataset.git real_data/phh-dataset
git -C real_data/phh-dataset sparse-checkout set --cone data/pluribus data/wsop
git -C real_data/phh-dataset fetch --depth 1 --filter=blob:none origin e47fbd5816372360bade4de5d712346fe1bb70f6
git -C real_data/phh-dataset checkout e47fbd5816372360bade4de5d712346fe1bb70f6
```

This leaves about 50 MB in total. `git submodule status` then shows the pinned commit as initialised.

**Python.** Use Python 3.12 (`tomllib`, needed by the planned parser rewrite, requires 3.11+). `.venv/` is no longer tracked, so create your own: `python3.12 -m venv .venv`. If you used the old committed `.venv`, delete and re-create it. The current code uses only the standard library; `requirements.txt` is still to come (WP0).

**What runs today.** Parse one Pluribus-style file (defaults to `real_data/phh-dataset/data/pluribus/30/0.phh`):

```bash
python3 main.py [path/to/file.phh]
```

The parser works on Pluribus-style `.phh` files only. It fails on other layouts (for example the double-quoted `antonius-blom-2009.phh`), on HandHQ `.phhs` multi-hand files, and on float chip amounts. `generate_states` runs on parsed Pluribus hands and only exposes the acting player's hole cards, but it is still being tested and hardened (open items in [spec section 3](docs/SPEC.md#3-what-exists-today-verified-in-code)). TODO: test commands once `tests/` exists (WP0, WP6).

## Status

- [x] Draft parser for Pluribus-style files
- [x] Draft `PokerState`, `GameState`, `generate_states`
- [x] Draft encoder (544 features, not yet run on real states)
- [x] Repo hygiene: `.venv` and caches untracked, submodule config, `main.py` path (part of WP0)
- [ ] Tests, `requirements.txt` (rest of WP0)
- [ ] Flexible parser, hand validation (WP1, WP2)
- [ ] Working, leak-free `generate_states` with Pluribus filter (WP3)
- [ ] Encoder wired to real states (WP4)
- [ ] Dataset builder with split by hand (WP5)
- [ ] Fixtures and end-to-end smoke test (WP6)
- [ ] Baselines, model, training, demo (WP7 to WP9)

## Original plan

The earlier plan (CFR / Deep CFR self-play and a simulator) is now an optional stretch goal. See [Out of scope and stretch](docs/SPEC.md#9-out-of-scope-and-stretch) in the spec.
