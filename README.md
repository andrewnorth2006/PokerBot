# PokerBot

Supervised poker action learning from human and robot hand histories.
See [the source guide](src/README.md) for the directory map and interfaces.

**Human-data limitation:** only decisions by players with complete recoverable
hole cards become examples. The completed HandHQ run has **zero fold labels**
in every split. The robot run includes fold labels because both holdings are
known. Neither model's action accuracy is a poker win rate.

## Current direction — supervised MLP imitation

We are building supervised examples that pair a player's pre-action information
with their observed action. The bundled Pluribus hands currently serve as
pipeline fixtures. Full robot and HandHQ human training runs have completed;
this pipeline does not filter labels by player name.

```text
PHH / PHHS → iter_hands (deduplicated) → generate_states → readable PokerState objects
PokerState objects → encode_states → numeric inputs and separate labels
encoded examples → supervised MLP → validation-selected checkpoint → legal action probabilities
```

Small raw-data runs work in memory. Large runs use resumable preparation and
compressed disk-backed training shards. See [src/README.md](src/README.md) for the preprocessing
interfaces, eligibility rules, output contract, and training usage.

Preprocessing now validates clockwise betting order, rejects logs ending with
an outstanding decision, and deduplicates source hands before emitting examples.
Duplicate provenance is retained; conflicting copies of a site hand stop the run
unless cache preparation explicitly uses `--skip-file-errors` to exclude the
whole conflicting file.
One immutable `EncodingConfig` controls table capacity, history length, and
encoder version. Encoded examples carry this configuration for validation when
combining future training batches. The encoder feature layout is unchanged.

The encoder currently produces 544 features with six seats and 20 historical
actions, plus a separate legal-action mask and target. Labels use the order
`f`, `cc`, `cbr`. Raise targets are raise-to totals in big blinds; historical
amounts are chips added. The generator keeps raw chip values and only the acting
player's known hole cards. Unknown-card decisions are skipped but still replayed.

Run a bundled hand through the pipeline from the repository root:

```bash
PYTHONPATH=src python3 main.py
PYTHONPATH=src python3 main.py path/to/hand.phh
PYTHONPATH=src python3 main.py real_data/phh-dataset/data/human_hands/abs_hand1.phhs --parse-only
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
```

Train a discrete action policy on the human samples (PyTorch required):

```bash
.venv/bin/python -m pip install -r requirements-training.txt
PYTHONPATH=src .venv/bin/python src/train_human.py real_data/phh-dataset/data/human_hands \
  --output-dir data/training/run1 --skip-invalid
```

The training CLI defaults to ten-seat encoding, a 256/128-unit MLP, and at most
20 epochs. It uses approximately 80/10/10 train/validation/test splits, assigned
by a seeded hash of each deduplicated source hand. Every decision from a hand
stays in one split. Validation loss selects `best.pt` and triggers early stopping;
the selected model is then evaluated on test once. `report.json` records the
splits, skipped hands, epoch history, losses, accuracy, per-action metrics, and
confusion matrices. Choose a new output directory for each run. Training outputs
are **not ignored globally**: selected robot and human checkpoints and both full-run reports
are tracked. Caches and several older runs are ignored by `.gitignore`; check
`git status` before adding generated artifacts.

The three outputs are fold, check/call, and bet/raise. There is no bet-size
prediction or size loss; chip amounts remain useful input context. Illegal
actions receive zero probability during training, evaluation, and inference.
`load_policy(...).predict(state)` accepts an unlabelled `PokerState` and returns
action probabilities, or `None` if its rules-provided legal actions are empty.
See [training and inference details](src/README.md#training-and-inference).
For the network architecture, tensor shapes, loss, and weight updates, see
[Deep Learning Implementation](DEEP_LEARNING_IMPLEMENTATION.md).

### Completed training results

Both full runs completed 20 CUDA epochs with hidden widths `512 256 128`, batch
size 2,048, and learning rate 0.0003. These run settings differ from CLI defaults.

| Run | Selected epoch | Test decisions | Test accuracy | Saved results |
|---|---:|---:|---:|---|
| Robot heads-up | 20 | 80,169,555 | 73.2377% | [Report and charts](data/training/robot-full-20261201-110818/) |
| Human HandHQ | 19 | 1,672,022 | 79.1889% | [Report and charts](data/training/human-full-20261202-120412/) |

Selection uses validation loss. The accuracies are not a direct comparison of
model strength: datasets, split grouping, seat capacity, and action coverage
differ. Human fold performance is not evaluated. See
[completed runs and limitations](DEEP_LEARNING_IMPLEMENTATION.md#11-results-historical-baseline-verification-and-data-limitations)
and [logging and chart commands](docs/TRAINING_AND_PLAY.md#saved-results-and-charts).
The full robot and human checkpoints are tracked, including each run's `best.pt`.
The [app guide](app/README.md#choosing-a-model) explains model selection.

### Choose human or robot training

Use `src/train_human.py` for the human workflow above, or the dedicated
`src/train_robot.py` for a separate heads-up robot model:

```bash
.venv/bin/python src/train_robot.py path/to/robot-hands.phhs \
  --output-dir data/training/robot-run1
```

The robot entry point fixes the encoder to two seats (444 features with the
default 20-action history). Supply a PHH/PHHS file or a bounded directory of
heads-up **no-limit** robot hands, such as files from an ACPC `2p_nolimit`
directory. Both players must have complete recoverable hole cards, and both
players' actions become labels, including folds. Only the acting player's cards
enter each decision's features. Robot identity comes from the dataset you choose;
the program does not identify bots by name.

Each run trains fresh weights and saves its own `best.pt` and `report.json`.
Use distinct output directories for human and robot models; existing run files
are protected against overwriting. The robot profile is recorded in the report
and checkpoint. Training options such as `--epochs`, `--device`, and
`--history-length` work for both scripts. See [robot training details](src/README.md#robot-heads-up-training).

To choose a saved model later, select its checkpoint (with `src` on `PYTHONPATH`):

```python
from pokerbot.learning.trainer import load_policy

policy = load_policy("data/training/robot-run1/best.pt")
# Or load the human run's best.pt instead.
probabilities = policy.predict(state)  # Current pre-action PokerState.
```

The checkpoint restores its own encoder configuration. The robot model supports
heads-up states; it cannot accept larger tables. Use `src/play.py` to play a
checkpoint in a complete heads-up terminal game with a fixed legal sizing rule.

### Large datasets and terminal play

See [Training and Play on DGX Spark](docs/TRAINING_AND_PLAY.md) for complete
commands, memory limits, source selection, resume behavior, and evaluation.

```bash
# Prepare a selected heads-up no-limit robot folder, initially limited to 40 files.
.venv/bin/python src/build_dataset.py path/to/2p_nolimit \
  --profile robot-headsup --max-files 40 --output-dir data/cache/robot-pilot

# Train from disk; only shards/batches are loaded into memory.
.venv/bin/python src/train_robot.py data/cache/robot-pilot --cache \
  --output-dir data/training/robot-pilot --device cuda --batch-size 512 --num-workers 2

# Install the optional game engine, then play the selected checkpoint.
.venv/bin/python -m pip install -r requirements-play.txt
.venv/bin/python src/play.py data/training/robot-pilot/best.pt --stack-bb 200
```

Preparation tracks duplicates on disk and commits progress per source file.
Cached training saves `last.pt` after each epoch for interrupted-run recovery.
Add `--resume` to the same preparation/training command to resume. Robot cache
preparation groups recognized ACPC filenames by competition year and run number;
raw-data training retains its original hand-based splits.

Terminal games alternate positions, reset stacks each hand, and report net big
blinds. They handle folds, all-ins, showdown and tied pots through PokerKit.
Actions are `f`, `c`, `r TOTAL`, `a`, and `q`. Use `--benchmark 1000 --opponent
calling` (or `random`) for automated paired games. The model still predicts only
action types; bet sizing is a fixed rule, not a learned output.

Parsing requires Python 3.11+ (standard-library `tomllib`). Files may contain a
single hand or numbered TOML sections such as `[1]`, `[2]`, and so on. Fields can
appear in any order, with comments, multiline arrays, and either TOML quote style.
The content determines the format, so a collection also works with a `.phh` suffix.
Unsectioned concatenations with duplicate fields are rejected as invalid TOML.

```python
from pokerbot.data.phh import load_hands, parse_hand, parse_hands

hands = load_hands("path/to/collection.phhs")  # Always a list, including single PHH files.
# parse_hands(raw_text, source_path) also returns a list.
# parse_hand(raw_text, source_path) returns one dict and rejects multi-hand input.
```

Each hand keeps a unique file/section ID, the original site hand ID, source path,
physical seat numbers, and optional site/currency/time metadata. Times and dates
are stored as ISO strings for JSON export. Missing `finishing_stacks` and `winnings`
are empty lists; the two outcomes are never substituted for each other. Unknown
cards (`????`) and show/muck events are preserved in the original action sequence.
The PHH `inf` marker for unknown starting stacks becomes `None` (JSON `null`), with
zero-based seats listed in `metadata["unknown_stack_players"]`. The marker's meaning
is documented in the [PHH starting-stack specification](https://phh.readthedocs.io/en/stable/required.html#starting-stacks).
No stack values are guessed. Parsing preserves these hands; replay currently
requires known, finite stacks and rejects unsupported betting setups separately.
Signed blind entries found in some human records are preserved without taking
their absolute value; they also require a later replay policy.

`generate_states` uses `recover_hole_cards` from `src/pokerbot/data/cards.py` to recover
complete two-card holdings from initial deals and later show/muck (`sm`) events
in memory. The separate optional export utility saves only hands with at least
one known holding. Each exported JSONL record contains the parsed hand and action log,
plus a seat-aligned `known_hole_cards` array and `card_recovery_version`.
For example, `[null, ["As", "Kh"], null]` means only the second player's cards
are known. Partial reveals do not qualify until both cards are known. Mucking
or a later unknown reveal never erases cards already recovered. Conflicting
cards or duplicates across players/the board are rejected and reported.

When ready to process the human samples directly in memory:

```bash
PYTHONPATH=src python3 main.py real_data/phh-dataset/data/human_hands --max-players 10 --skip-invalid
```

The optional export utility accepts a single PHH/PHHS file or a directory searched recursively.
It writes the selected hands and a `.jsonl.report.json` companion with selection
counts and invalid-card reasons. Source files are never edited or deleted.
Generated files under `data/processed/` are ignored by Git. Saved card mappings
are checked against the action log when loaded.

Card visibility and replay eligibility are separate checks: a hand with known
cards but missing starting stacks is explicitly rejected by replay.
`--skip-invalid` lets a batch continue and records the failures in `--report`;
without that option, a replay/encoding error stops the run. A rejected hand
contributes no examples, including from its earlier decisions. `main.py` currently
encodes examples in memory and reports counts; it does not save feature tensors
or train an MLP. Existing JSONL exports can also be loaded, but no export step
is needed for the current workflow.

For a hand where only one or two players reveal cards, every player's actions
still update the pot, stacks, bets, and public history. Only decisions belonging
to players with complete known holdings become examples, including their earlier
preflop/flop decisions. A snapshot contains only the acting player's own cards
and the board/history available immediately before their action. Other players'
revealed cards, future board cards, and outcomes are excluded from features.
Reconstruction works when calling `generate_states` directly on parsed hands
as well as when loading saved JSONL.

The human samples include tables larger than six players. Use a consistent
`--max-players 10` configuration for them: this produces 644 features per decision
with the existing 20-action history. Six-seat mode remains 544 features. Choose
one feature configuration for the eventual model and use it throughout training
and inference.

In the earlier validation run, before deduplication and stricter turn-order checks,
the 30 human sample files contained 29,910 records.
Of these, 4,775 had known cards and 25,135 had no complete known holding.
With ten-seat encoding, 3,967 records produced 25,385 decisions. Another
53 have no decision by a known-card player (for example, a big blind shows after
the small blind folds). Replay rejects 755: 613 have unknown starting stacks,
101 have signed blind entries, and 41 have other unsupported blind layouts.
Optional diagnostic reports retain counts and individual rejection reasons.
These are record counts, not deduplicated hands: the selected samples have
4,605 distinct `(venue, source_hand_id)` pairs. Default preprocessing now
deduplicates source hands; these historical counts have not been regenerated.

In code, the preprocessing helper passes each snapshot's original blind to the encoder:

```python
from pokerbot.data.pipeline import iter_hands, encode_states
from pokerbot.game.replay import generate_states
from pokerbot.encoding.config import EncodingConfig

config = EncodingConfig(max_players=10)
for hand in iter_hands("path/to/collection.phhs"):
    states = generate_states(hand)
    examples = encode_states(states, config=config)
```

Snapshots retain hand/source identity, original acting seat, action index, and
schema version. They also carry raw `min_raise_to`/`max_raise_to` bounds for
future size constraints; the encoder's feature layout is unchanged. Split future
training/validation data by complete source hand, using the deduplicator's
`metadata["source_hand_key"]`; file/section IDs alone do not identify copies.

Current scope: standard no-limit hold'em, one board, ordinary small/big blinds,
and zero or uniform non-all-in antes. Heads-up forced contributions are normalized
to actual player order in the parser, following the
[PHH specification](https://phh.readthedocs.io/en/stable/required.html).
Raise reopening tracks each player's last wager and the last full raise, including
cumulative short all-ins; see [TDA Rule 49](https://www.pokertda.com/view-poker-tda-rules/).
Unsupported replay events and setups raise errors. Parsing supports both the
Pluribus PHH layout and the obfuscated human PHHS collections.
The encoder defaults to at most six players (`--max-players` can change this).
Replay uses decimal arithmetic for chip updates so fractional all-ins do not
leave tiny positive stacks, and accepts recorded folds when checking is free.
Replay reconstructs decision states; it does not award showdown/side-pot payouts
or resolve exceptional out-of-turn rulings. The shared `src/pokerbot/learning/trainer.py`
implements supervised action imitation; it does not simulate poker games.

## Earlier design

The original CFR/self-play proposal is archived in [Historical Design](docs/HISTORICAL_DESIGN.md).
It describes an earlier direction, not the current supervised implementation.
