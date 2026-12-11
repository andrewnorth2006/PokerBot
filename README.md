# PokerBot - Andrew North, Joshua Cidron, and Max Miller

PokerBot is our STAT 3654 final project. It learns to predict a player's next
action in no-limit Texas hold'em from recorded hand histories. The model chooses
between fold, check/call, and bet/raise. We also built a terminal game and a
Streamlit app for trying the saved models.

## How it works

The input is a PHH or PHHS hand-history file. The program parses each hand,
removes duplicate records, and replays the actions in order. Immediately before
an eligible player acts, it records that player's cards, the public cards,
stacks, bets, pot, position, and previous actions. It then converts the snapshot
to numbers and uses the player's recorded action as the training label.

Only players whose two hole cards can be recovered from the log provide training
examples. Other players' actions still update the hand, but their hidden cards
never enter the model input. A saved model applies the game's legal-action mask
before returning probabilities. It predicts an action type, not a bet size; the
play programs use a fixed rule to size raises.

There are two training profiles: a ten-seat profile for human hand histories and
a two-seat profile for robot hands where both players' cards are known. The
training scripts use whole-hand train, validation, and test splits. They save a
validation-selected `best.pt` checkpoint and a `report.json` with the test
results. The full runs and their reports are already in `data/training/`.

## Requirements and setup

Use Python 3.11 or newer. Run these commands from the repository root. The app
requirements also install PyTorch and PokerKit, which the training and play
commands need.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-app.txt
```

The saved checkpoints and the app can be used without downloading training
data. To run the hand-history examples or train on the small human sample, put
the public PHH dataset at `real_data/phh-dataset`. This repository records the
dataset at commit `e47fbd5816372360bade4de5d712346fe1bb70f6`. In a fresh
clone, use:

```bash
git clone https://github.com/uoftcprg/phh-dataset.git real_data/phh-dataset
git -C real_data/phh-dataset checkout e47fbd5816372360bade4de5d712346fe1bb70f6
```

If that directory is already populated, use the copy you have. The large robot
corpus used for the full run is separate from the small PHH dataset; see
[Training and Play](docs/TRAINING_AND_PLAY.md) for its preparation workflow.

## Run the project

Open the app to inspect a poker decision or play a heads-up hand against a
saved checkpoint. It loads the full robot model by default when the checkpoint
is present. You can select the human model or another checkpoint in the sidebar.

```bash
PYTHONPATH=src .venv/bin/python -m streamlit run app/streamlit_app.py
```

To inspect hand histories from the downloaded PHH dataset, parse a file first,
then replay and encode it. The second command prints hand and decision counts;
it does not train a model or write a dataset.

```bash
PYTHONPATH=src .venv/bin/python main.py real_data/phh-dataset/data/human_hands/abs_hand1.phhs --parse-only
PYTHONPATH=src .venv/bin/python main.py real_data/phh-dataset/data/human_hands/abs_hand1.phhs --max-players 10 --skip-invalid
```

To train a new human model from the sample hands, choose a new output directory.
The script writes `best.pt` and `report.json` there. Full-corpus training needs
the separate preparation workflow linked above.

```bash
.venv/bin/python src/train_human.py real_data/phh-dataset/data/human_hands \
  --output-dir data/training/my-human-run --skip-invalid
```

For a heads-up robot dataset with complete cards for both players, use the
robot training command:

```bash
.venv/bin/python src/train_robot.py path/to/heads-up-hands \
  --output-dir data/training/my-robot-run
```

To play against either saved model in the terminal:

```bash
.venv/bin/python src/play.py data/training/robot-full-20261201-110818/best.pt --hands 20
.venv/bin/python src/play_multi.py data/training/human-full-20261202-120412/best.pt --players 6 --hands 20
```

Run the test suite with:

```bash
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
```

## Results and limits

The saved robot model reached 73.24% action accuracy on its test decisions;
the saved human model reached 79.19%. These numbers measure agreement with
recorded actions, not poker winnings. The human training data has no fold
labels, so its fold output cannot be evaluated meaningfully. The two accuracy
figures also come from different datasets and should not be treated as a direct
comparison of playing strength. The full metrics and class counts are in each
run's `report.json`.

## Repository map

- `src/pokerbot/data/`: parsing, card recovery, and deduplication
- `src/pokerbot/game/`: hand replay and betting-state checks
- `src/pokerbot/encoding/`: numeric features and legal-action masks
- `src/pokerbot/learning/`: data preparation, model training, and inference
- `src/pokerbot/play/`: the playable poker environment and terminal runner
- `app/`: Streamlit demo and decision explorer
- `website/`: static project site
- `tests/`: parser, encoding, training, play, and app checks

More details on the implementation and large-data commands are in
[the source guide](src/README.md) and [the training guide](docs/TRAINING_AND_PLAY.md).
