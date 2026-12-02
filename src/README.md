# Source guide

The preprocessing pipeline produces readable decision states and encoded examples
in memory for small runs, or in disk-backed shards for large runs.
`pokerbot/learning/trainer.py` batches these examples into tensors, trains a discrete
action MLP, evaluates it, and saves a checkpoint/report. Importing these modules
does not process any files or start training. See
[Training and Play](../docs/TRAINING_AND_PLAY.md) for the DGX Spark workflow.

```text
PHH / PHHS files
    -> parse hands
    -> deduplicate source hands and retain source references
    -> recover complete known hole cards
    -> replay every player's actions
    -> readable pre-action PokerState objects with separate targets
    -> numeric inputs, legal-action masks, and observed-action labels
    -> shared trainer: masked action classification, validation, saved policy
```

## Which decisions qualify?

One player's complete two-card holding is sufficient, even at a six-player
table. Cards may be known from the initial deal or recovered from later
show/muck (`sm`) events. Both cards must be known; a single exposed card is
insufficient. Unknown or mucked cards never erase an earlier complete reveal.

If only player 3 reveals, only player 3's decisions become examples. Their
earlier decisions, including preflop actions, qualify because they knew their
own cards at the time. Everyone else's actions still update the pot, stacks,
bets, active-player flags, and public history. They do not produce labels.
If nobody has a complete known holding, the hand returns no states. A revealed
player who never made a decision also contributes no examples.

Each snapshot is taken immediately before the target action. It includes only
the acting player's hole cards and the public board/history available then.
Other players' recovered holdings, later board cards, and outcomes are not
features. The observed next action is a separate target, not part of the input.
Conflicting holdings and duplicate physical cards are rejected.

## Directory map

Start with `train_human.py` or `train_robot.py`. Both use the same learning code;
only the dataset requirements and encoder defaults differ.

```text
src/
├── build_dataset.py        # Resumable disk-backed dataset preparation
├── play.py                 # Terminal games and automated benchmarks
├── train_human.py          # Human training command (10-seat default)
├── train_robot.py          # Robot training command (2 seats, both holdings known)
└── pokerbot/
    ├── data/
    │   ├── phh.py         # Parse and normalize PHH/PHHS
    │   ├── cards.py       # Recover cards; optional JSONL export
    │   ├── deduplication.py
    │   └── pipeline.py    # Load hands and validate encoded examples
    ├── game/
    │   ├── state.py       # Readable state records and betting rules
    │   └── replay.py      # Reconstruct pre-action decision snapshots
    ├── encoding/
    │   ├── config.py      # Immutable feature-layout configuration
    │   ├── numeric.py     # Numeric state and target records
    │   └── encoder.py     # Convert readable states into features
    ├── play/
    │   ├── environment.py # PokerKit adapter and executable policies
    │   └── terminal.py    # Interactive play and baseline benchmarks
    └── learning/
        ├── cache.py       # SQLite deduplication and compressed tensor shards
        ├── dataset.py     # Dataset profiles and whole-hand splits
        ├── trainer.py     # MLP, fitting, metrics, checkpoints, inference
        └── robot.py       # Robot training profile and Python API
```

`../main.py` is the preprocessing command: inspect hands, replay/encode them,
and optionally save a diagnostic report. Tests live in `../tests/`.

Run the training scripts directly from the repository root; they locate the
package automatically. For Python imports, preprocessing, or module commands,
set `PYTHONPATH=src`. For example, the optional card export utility is now
`PYTHONPATH=src .venv/bin/python -m pokerbot.data.cards --help`.

Use Python 3.11+ and put `src` on the Python import path. Python 3.12 has been
used for the completed runs; preprocessing needs no third-party packages.
Use `.venv/bin/python` for project commands and tests. The following is an
example for future use; it processes data only when executed:

```python
from pokerbot.data.pipeline import iter_hands, encode_states, validate_encoded_examples
from pokerbot.game.replay import generate_states
from pokerbot.encoding.config import EncodingConfig
from pokerbot.data.deduplication import DeduplicationReport

source = "real_data/phh-dataset/data/human_hands"
config = EncodingConfig(max_players=10, history_length=20)
report = DeduplicationReport()

for hand in iter_hands(source, report=report):
    states = generate_states(hand)  # Readable intermediate objects; [] if ineligible.
    examples = encode_states(states, config=config)
    validate_encoded_examples(examples, config=config)
    # Consume encoded examples directly, or use train_human.py or train_robot.py for a full run.
    # Nothing is written to disk by these calls.
```

`iter_hands` accepts a file or recursively searches a folder for `.phh` and
`.phhs` files in sorted path order. Records retain their order within a file.
Deduplication is enabled by default. It parses files and retains unique parsed
hands in memory until the full input has been checked, then emits them in order
of first occurrence. This catches conflicting copies before any examples can
be generated. Large corpora should instead use `build_dataset.py`, which already
provides disk-backed deduplication in SQLite and compressed tensor shards. In
the raw pipeline, encoded vectors are still produced one hand at a time.
An explicitly supplied existing JSONL file is supported for compatibility;
there is no requirement to create one. Folder discovery selects raw files only.

## Source deduplication and provenance

`iter_hands` deduplicates across every file in that call. Prefer one call covering
the whole corpus before creating splits; separate calls do not share a duplicate
index. `deduplicate_hands(parsed_hands)` provides the same operation for an
existing iterable of parsed dictionaries.

- When both are available, identity uses venue and the original site hand ID.
  Identical IDs at different venues remain distinct.
- Without both identity fields, identical normalized record content is used as
  a fallback. File paths and derived summaries do not affect that fingerprint.
  Equivalent numeric formatting, action whitespace, and inline comments are ignored.
- The first identical copy is kept. Metadata gains a stable `source_hand_key`
  and `source_copies`, containing each original hand ID, path, and record number.
  These fields provide traceability; they are not feature inputs.
- Copies with the same site identity but different content are a hard error.
  This includes different reveals, stacks, actions, or recorded outcomes. We do
  not merge partial copies or guess which is authoritative. The error identifies
  the conflicting sources; `--skip-invalid` does not suppress it.
- A fresh `DeduplicationReport` records input count, unique count, and each dropped
  copy's reference. Optional CLI diagnostic reports include these details.

Content fallback cannot distinguish two genuinely different hands whose complete
records are identical and lack reliable site identity. Conversely, differently
formatted semantic records beyond the normalizations above may remain distinct
or produce a conflict. Keep original site IDs when collecting future data.
For raw inspection only, `iter_hands(source, deduplicate=False)` retains all
records and streams one file at a time. The CLI's `--parse-only` uses this mode.

## Betting order validation

Replay tracks the next actor clockwise. Preflop action starts after the big
blind; heads-up this is the button/small blind. Postflop it starts after the
button, skipping folded and all-in players. Raises require responses in order,
including a return to earlier callers when needed. All-in runouts require no
extra betting actions when nobody can contest further betting.

Out-of-turn actions, premature board deals, board deals after a fold win, and
logs ending with an outstanding betting decision are rejected. An invalid hand
returns no snapshots, even when some earlier actions were valid. The final
betting round present in the log must be closed; this check does not prove that
a log ending cleanly between streets contains the entire original hand.
Show/muck events are not betting turns, and showdown reveal order is not enforced.
Recorded out-of-turn exceptions requiring a floor ruling are not repaired.
The supported order follows the [Poker TDA rules](https://www.pokertda.com/view-poker-tda-rules/).

You can stop after `generate_states` to inspect or later persist the readable
states. Encoding is a separate step so changing the feature layout does not
require replaying hands if those intermediate states are eventually cached.
`encode_states` returns a list for one hand; it raises without returning a
partial list if encoding fails. Keep processing one hand at a time to avoid
accumulating all feature vectors in memory.

## Encoded output contract

Each `NumericTrainingExample` contains:

- `state.features`: numeric input values, with chip amounts normalized by the
  hand's original big blind.
- `state.legal_action_mask`: flags in the fixed order fold, check/call, bet/raise.
- `target.action`: class index `0`, `1`, or `2` in that same order.
- `target.amount`: raise-to total in big blinds for a bet/raise; otherwise `None`.
- `state.metadata` and `state.decision_index`: source identity and traceability;
  these are not input features.
- `state.encoding_version`: identifies the encoder's conventions.
- `state.metadata["encoding_config"]`: the configuration used for this example,
  recorded separately from features for compatibility checks.

Readable states keep raw chip amounts. Historical action amounts represent
chips added; a raise target represents the total contribution for that street.
The encoder retains the most recent configured number of actions and pads
shorter histories and smaller tables.

With 20 historical actions, `max_players=6` produces 544 features and
`max_players=10` produces 644. The human samples include tables larger than six.
Choose one `max_players` and `history_length` configuration for a model and use
it consistently during training and inference. A table exceeding the configured
maximum is rejected, not truncated. These options do not change how many
players must reveal cards: one remains sufficient.

`EncodingConfig` is immutable and validates table capacity, history length,
and supported encoding version. `DEFAULT_ENCODING_CONFIG` derives its defaults
from the existing encoder: six seats, 20 actions, version 2. The CLI uses these
same defaults in `main.py`; raw human training defaults to ten seats, and robot
training fixes two. Cached training restores its saved layout.
`config.feature_count` gives the expected MLP input size.

`encode_states(states, config=config)` stamps and checks each result. Existing
`max_players`/`history_length` keyword calls remain supported, but cannot be
combined with `config`. When loading or combining future training batches,
call `validate_encoded_examples(batch, config=model_config)` to reject missing
configuration stamps, mixed settings, stale versions, or incorrect vector sizes.
Equal vector lengths alone do not prove equal layouts. Direct calls to the
low-level encoder bypass this wrapper's configuration stamp and checks.

Save `config.to_dict()` alongside future datasets/model checkpoints and reload
it with `EncodingConfig(**saved_config)`. At inference, pass that configuration's
`max_players` and `history_length` to the encoder as well. The underlying encoder
implementation and feature layout have not changed.

## Running later

These commands are provided for later execution; setting up the code does not
run them. From the repository root:

```bash
# Inspect parsing only.
PYTHONPATH=src .venv/bin/python main.py path/to/hands.phhs --parse-only

# Replay and encode a file or directory in memory; display counts and failures.
PYTHONPATH=src .venv/bin/python main.py path/to/hands --max-players 10 --history-length 20 --skip-invalid
```

No hand/state/feature dataset is saved by `main.py`. Its optional `--report`
argument writes diagnostic counts, duplicate references, encoding configuration,
and skipped-hand reasons only. Existing
export helpers in `pokerbot/data/cards.py` are separate, explicitly invoked utilities.

Malformed source files stop parsing. Hands with no known-card decisions are
passed over normally. Unsupported replay or encoding raises `ValueError`; the
CLI's `--skip-invalid` option reports those hands and continues. A rejected hand
contributes no examples, including decisions preceding its failure. Direct
Python callers can catch `ValueError` around each hand to implement the same
policy while retaining the source ID and reason.

## Training and inference

Preprocessing requires only Python 3.11+. Training additionally requires PyTorch;
install it in the project environment if needed:

```bash
.venv/bin/python -m pip install -r requirements-training.txt
PYTHONPATH=src .venv/bin/python src/train_human.py real_data/phh-dataset/data/human_hands \
  --output-dir data/training/run1 --skip-invalid
```

Run commands from the repository root. The training CLI defaults to ten seats
and 20 historical actions (644 features), while the preprocessing CLI and
`DEFAULT_ENCODING_CONFIG` retain their six-seat defaults. The training API
accepts an explicit `EncodingConfig`; the saved model always uses its own
configuration at inference.

The default network is an MLP with hidden layers of 256 and 128 ReLU units and three
output logits in `ACTION_ORDER`: `f`, `cc`, `cbr`. It learns each observed next
action from its pre-action state, including earlier decisions by players whose
own cards are recovered from later reveals. There is no future-street target,
bet-size output, or size loss. `target.amount` is unused by training. Real chip
amounts in the public history, pot, stacks, and contributions remain inputs.

The raw-input workflow (cached-mode differences follow below):

1. Deduplicate the complete source corpus, then assign each source hand by a
   SHA-256 hash of its `source_hand_key` and seed. Defaults are approximately
   80% train, 10% validation, and 10% test. Ratios describe hands, not decisions.
   Membership is independent of file path/order and remains stable as hands
   are added, provided identity, seed, and fractions stay the same.
2. Replay and encode whole hands with the existing information-visibility rules.
   `--skip-invalid` reports unsupported hands and continues; it never preserves
   only the early decisions of an invalid hand. Parsing failures and conflicting
   copies remain hard errors. Empty splits cause an actionable error; there is
   no fallback that reuses training examples for evaluation.
3. Train with Adam and masked cross-entropy, using only the train split for
   gradient updates. Illegal logits become negative infinity before the loss
   or softmax. Labels must be legal, masks must be boolean and nonempty for
   decisions, and features must remain finite in float32.
4. Save `best.pt` whenever validation loss improves. Stop after five consecutive
   epochs without improvement by default, or at the epoch limit. Reload the
   best checkpoint and evaluate it on test once.
5. Write `report.json` containing source identities for each split, class counts,
   skipped-hand reasons, training options/history (including `train_loss` and
   `train_accuracy` per epoch), the selected epoch, validation
   and test loss/accuracy, per-action precision/recall/F1/support, and confusion
   matrices. Confusion rows are actual actions; columns are predicted actions,
   both ordered `f`, `cc`, `cbr`. Undefined precision/recall/F1 are reported as zero.
   Missing training classes are printed explicitly and recorded in
   `dataset.missing_training_actions`; accuracy cannot establish performance
   on an action with no held-out examples.

`best.pt` contains weights, hidden-layer dimensions, encoder configuration,
action ordering, selected epoch/validation metrics, and training options. It is
an inference checkpoint; it does not contain optimizer state for resuming a run.
The report and model are written only inside the chosen output directory.
A new run refuses existing `best.pt`, `last.pt`, `report.json`, or `epoch-*.pt`
files in its output directory. Cached recovery uses `--resume` and `last.pt`.

Useful options include `--epochs`, `--batch-size`, `--learning-rate`,
`--hidden-dims 256 128`, `--seed`, `--validation-fraction`, `--test-fraction`,
`--patience`, `--max-players`, `--history-length`, `--num-threads`, and
`--device auto|cpu|cuda`. Auto selects CUDA when available. Seeds control model
initialization, batch shuffling, and splits; exact numeric results can still
differ across hardware/PyTorch versions. A CPU run is useful for reproducibility
checks. The default seed is 42; the default CPU thread count is four.

Load the policy and use a readable pre-action state without a target:

```python
from pokerbot.learning.trainer import load_policy

policy = load_policy("data/training/run1/best.pt")  # CPU by default.
# state is a PokerState with the current board, own cards, public history,
# stacks, metadata['big_blind'], and legal_actions from the rules engine.
probabilities = policy.predict(state)
# {'f': ..., 'cc': ..., 'cbr': ...}, with exactly zero for illegal actions.
# None means this player has no decision to make.
```

`predict` does not read `state.target`. The caller supplies fresh legal actions
from the game engine: an out-of-turn, folded, or all-in player has no decision.
All-in opponents remain in the inputs as active seats with zero stacks; folded
opponents remain present but inactive. For already encoded inputs,
`policy.predict_numeric(numeric_state)` checks its configuration stamp and
returns the same output. All-false inference masks return `None`, avoiding an
undefined softmax. Training never includes these non-decisions as a fourth class.

Raw-input training holds examples and tensors in memory. For large corpora,
`build_dataset.py` creates compressed shards and a completed manifest; pass its
directory to either trainer with `--cache`. The encoder configuration and split
membership are restored from that cache. Robot caches default to ACPC year/run
groups; human caches default to source-hand splits. Large hand identities and
rejection diagnostics remain in `index.sqlite`, not the compact training report.
Cache preparation can use `--skip-file-errors` to roll back and exclude an entire
failed source file, including duplicate conflicts; raw loading remains strict.
Cached runs can recover interrupted training with `--resume` and identical
options, using the last completed epoch in `last.pt`. Completed runs cannot resume.
`--num-workers` controls cache-loading workers, and `--save-every N` saves optional
inference snapshots every N completed epochs. Training accuracy uses predictions
before each batch update; validation uses the final weights for that epoch.
Console output includes phase durations, throughput, and checkpoint status;
these timings are not stored in `report.json`.
There is no learned feature scaler; normalization by big blinds is unchanged.
`play.py` combines the action model with a fixed legal sizing rule.

Run the full test suite (training tests require PyTorch; game tests also require
the dependencies in `requirements-play.txt`):

```bash
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
```

## Robot heads-up training

`train_robot.py` provides a separate entry point using the shared trainer:

```bash
.venv/bin/python src/train_robot.py path/to/robot-hands.phhs \
  --output-dir data/training/robot-run1 --epochs 20
```

Supply one PHH/PHHS file or a deliberately selected folder of heads-up no-limit
robot files. The local ACPC archive also contains fixed-limit and three-player
games; do not point this command at the whole archive. Raw inputs remain in memory;
prepare a disk-backed cache for large runs. The standard `train_human.py` command remains the
human workflow and retains its ten-seat CLI default.

The robot command fixes `max_players=2` (444 features with 20 historical actions)
and requires complete recoverable hole cards for both players. Both players
provide observed-action targets. The profile cannot verify that named players
are robots; choose the appropriate source files. It uses the existing private
card visibility rules, legal-action masking, validation selection, and test
evaluation. `--skip-invalid` reports whole hands rejected for player count,
missing cards, or unsupported replay. Parser failures, including fixed-limit
files, and duplicate conflicts still stop the run.

The Python equivalent is:

```python
from pokerbot.learning.robot import run_robot_training
from pokerbot.learning.trainer import load_policy

report = run_robot_training("path/to/robot-hands.phhs", "data/training/robot-run1",
                            epochs=20, device="cpu")
policy = load_policy(report["checkpoint"])
probabilities = policy.predict(state)  # Unlabelled heads-up PokerState.
```

`history_length` is configurable; other training options match `run_training`.
The wrapper fixes `config` and `dataset_profile`, so do not supply those two
arguments. Reports record `dataset.profile` and checkpoints record
`training_options.dataset_profile` as `robot-headsup`. Old checkpoints remain
loadable. Use the checkpoint path to choose a model at inference or in `play.py`.
The neural network does not predict bet sizes.

Raw-input splits use deduplicated source-hand identity. Robot cache preparation
defaults to `acpc-run` grouping by year and run number for recognized filenames,
with whole-file fallback. This keeps recognized seat permutations and matches
within a group, but is not a guarantee of deal independence for other archive
conventions or generalization to unseen bots.

## Completed full runs

The robot run uses 444 inputs and selects epoch 20; the human HandHQ run uses
644 inputs and selects epoch 19. Both completed 20 CUDA epochs with hidden widths
`512 256 128`, batch size 2,048, and learning rate 0.0003. Their reports include
all epoch metrics, test confusion matrices, per-action scores, and data coverage.
See [full results](../DEEP_LEARNING_IMPLEMENTATION.md#11-results-historical-baseline-verification-and-data-limitations)
for the numbers and [saved artifacts](../docs/TRAINING_AND_PLAY.md#saved-results-and-charts)
for results text and chart generation. These settings do not change CLI defaults.

The completed human run has zero fold labels in all splits, just like the earlier
human sample. Undefined zero scores in its JSON are not measured fold accuracy;
the charts mark unsupported fold metrics as not evaluated.

## Current limits

Replay supports standard no-limit hold'em with one board, ordinary small/big
blinds, known finite starting stacks, and zero or uniform non-all-in antes.
Unknown stacks are preserved by parsing but rejected for replay. Signed blinds
and other unsupported forced-bet layouts are also rejected. Replay reconstructs
decision states and validates ordinary betting order; it does not settle
showdown/side-pot payouts or resolve exceptional out-of-turn rulings.

The replay engine does not settle payouts; the separate live-game environment
uses PokerKit for complete heads-up settlement. Large-dataset preparation is
single-process and parses one bounded source file at a time. Cached training
loads one shard per worker. See the training/play guide for limits and commands.

Default preprocessing now deduplicates source hands. Training must still keep
all decisions from a source hand within the same split: `pokerbot/learning/dataset.py` uses
`source_hand_key`, not decision index or file/section ID. Any future learned
preprocessing statistics must be fit on the train split only. Revealed-card
selection underrepresents early folders; it does not provide an unbiased sample
of all human decisions. Held-out imitation metrics do not establish profitability
or an equilibrium strategy, and hand-level splits do not measure generalization
to entirely unseen players/sites.

The November 25, 2026 human-sample check produced 24,307 eligible decisions from
3,798 unique hands, with **zero fold labels** across all splits. This is more
severe than just underrepresenting folds: that corpus cannot teach folding from
positive examples. Keep the fold output for datasets that include known-card
fold decisions; never fabricate hole cards for the excluded players.
