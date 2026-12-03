# Deep Learning Implementation

This document explains the supervised neural network implemented in
[src/pokerbot/learning/trainer.py](src/pokerbot/learning/trainer.py): what it predicts, how its weights learn,
how poker rules constrain its output, and how a trained model is evaluated
and used. It describes the current implementation rather than a proposed design.

Last reviewed against the implementation and saved full-run reports: **December 2, 2026**.
Both human and heads-up robot training use this learning code. Large datasets
use the disk-backed pipeline in [cache.py](src/pokerbot/learning/cache.py).

## 1. Learning objective

The model learns to predict **the action a player actually took immediately
after a recorded decision state**.

Each example contains three separate pieces:

| Piece | Meaning | Used by |
|---|---|---|
| Feature vector `x` | Information available to the acting player before their action | Neural network |
| Action label `y` | The recorded next action | Training loss and evaluation |
| Legal-action mask `m` | Which action classes the game rules currently permit | Output masking |

The action ordering is fixed throughout the encoder, network, loss, saved model,
and inference code:

| Class index | Code | Meaning |
|---:|---|---|
| 0 | `f` | Fold |
| 1 | `cc` | Check when nothing is owed; otherwise call |
| 2 | `cbr` | Bet or raise |

This is a three-class classification task. The model predicts whether to
bet/raise as one of its choices, without predicting the amount. Although
the in-memory encoder retains `target.amount`, `make_loader` does not include it in
training batches, and the disk cache does not store that target amount.
Historical bet amounts, stacks, and pot sizes remain input
context.

The learning signal is agreement with recorded actions. There is no reward
based on winnings, self-play, counterfactual regret calculation, or future-street
prediction in this implementation.

## 2. What reaches the network

Input width depends on [EncodingConfig](src/pokerbot/encoding/config.py).
With `history_length=20`, the supported workflows use:

| Workflow | Player capacity | Input features |
|---|---:|---:|
| Raw heads-up robot training (`train_robot.py`) | 2, fixed | 444 |
| Six-player human representation (`--max-players 6`) | 6 | 544 |
| Raw human training CLI default (`train_human.py`) | 10 | 644 |
| Cached training (`--cache`) | Loaded from the cache | Loaded from the cache |

The encoder lays them out as follows:

| Feature block | 2 seats | 6 seats | 10 seats |
|---|---:|---:|---:|
| Acting player's two cards in one 52-card vector | 52 | 52 | 52 |
| Flop, turn, and river in separate 52-card vectors | 156 | 156 | 156 |
| Betting street | 4 | 4 | 4 |
| Acting player's offset from the button | 2 | 6 | 10 |
| Stacks, current contributions, active flags, and seat-presence flags | 8 | 24 | 40 |
| Pot and amount to call | 2 | 2 | 2 |
| Most recent 20 actions | 220 | 300 | 380 |
| **Total** | **444** | **544** | **644** |

Card vectors mark the cards present with ones and other cards with zeros.
Seats are ordered relative to the acting player, with that player first.
Shorter histories and smaller tables are padded. Each history slot contains
the actor, action type, street, chips added, and a presence flag.

Chip amounts are divided by the hand's original big blind. There is no
additional learned scaler or feature standardization in the training code.

The feature vector does not include its target action, source identifiers,
future board cards, or opponents' private cards. A later reveal may recover
the acting player's own holding for an earlier example, because those cards
were already known to that player at the decision.

The legal-action mask stays separate from the network inputs. Rules are
enforced on the network's outputs rather than learned as another prediction.

The shared encoder and `run_training` Python API default to six seats. The robot
wrapper fixes two seats; the raw human CLI defaults to ten. Cache preparation
defaults to the robot profile with two seats, or ten seats for `--profile standard`.
Cached training restores the saved configuration and rejects conflicting explicit
encoder options. Training and inference must use the same configuration, which
is stored in the checkpoint. Player capacity is not an exact-player-count filter:
select six-player source data separately when that is the intended population.

### Parser-to-encoder workflow

Both populations share the following transformations:

```text
PHH / PHHS files
  -> parse_hands: normalized hand dictionaries
  -> source-hand deduplication and split assignment
  -> encode_hand: dataset-profile eligibility checks
  -> generate_states: card recovery, chronological replay, decision snapshots
  -> encode_states -> encode_training_example
  -> numeric features + separate target + legal-action mask
```

1. **Parse and normalize.** `parse_hands` reads single-hand PHH documents or
   multi-hand PHHS tables using TOML parsing. It validates required fields and
   requires no-limit Texas Hold'em (`NT`). Heads-up blinds and antes are reversed
   into player order according to PHH conventions; player identities, stacks,
   and action identifiers retain source order. Results and source metadata are
   retained separately from network features.
2. **Deduplicate.** `hand_identity` uses venue plus original hand ID when both
   exist, otherwise a normalized content fingerprint. Identical copies contribute
   examples once; conflicting copies of the same source identity are errors
   (the cache-only file-skipping option below can exclude the conflicting file).
   Raw-input loading holds the deduplicated corpus in memory; the cache builder
   maintains global identities and source references in SQLite.
3. **Recover cards and select eligible players.** `recover_hole_cards` combines
   initial deals and later showdown reveals without guessing hidden cards.
   Conflicting holdings and duplicate physical cards are rejected. The
   `robot-headsup` profile requires exactly two players and complete recoverable
   holdings for both. Human data uses `standard`: one player's complete holding
   is enough, and only players with complete holdings contribute examples.
   A six-player human hand with only player 3's cards revealed can therefore
   supply player 3's earlier decisions. All six players' actions are still replayed.
   Human/robot identity is determined by source selection, not name classification.
4. **Replay and capture.** `generate_states` initializes `GameState`, posts forced
   contributions, validates actions, and replays the log chronologically. It
   captures a `PokerState` immediately before each eligible fold, check/call, or
   bet/raise. The observed action becomes a separate `TargetAction`. Dealer and
   show/muck events are not prediction targets. Only the acting player's private
   cards and the board visible at that time appear in a snapshot's input fields.
5. **Encode and validate.** `encode_states` calls `encode_training_example`, which
   encodes the state, target, and legal mask separately. Player blocks start with
   the acting player; the latest 20 actions are retained in chronological order
   and shorter histories are left-padded. It checks the configuration, feature
   width, finite values, mask types, and legality of the recorded target. A failed
   hand never returns a partially encoded set of examples.

For six-player human encoding, use `EncodingConfig(max_players=6,
history_length=20)` or `--max-players 6`; robot encoding uses `max_players=2`.
Hands without any recoverable complete holding produce no human examples.
Unknown stacks and unsupported replay setups are rejected rather than invented.
`--skip-invalid` can record and skip eligibility/replay/encoding failures;
malformed files, unsupported variants, and duplicate conflicts still stop the run
with that option alone. Without it, eligibility/replay/encoding failures also
stop the build. Cache preparation additionally supports `--skip-file-errors`:
it skips an entire unreadable, oversized, or invalid source file, including one
with a duplicate conflict, and records the reason in `index.sqlite`'s
`skipped_files` table. Any partial contributions from that file are rolled back.
The manifest records `skipped_file_count` when this option is enabled. Cache
storage failures, interrupts, and changes to previously completed sources still stop
preparation. This option does not apply to raw-input training.

## 3. Network architecture

`MLP` is a feedforward multilayer perceptron built with PyTorch. Here `D` is
444, 544, or 644 for the configurations above:

```text
D input features
    ↓ Linear(D, 256)
    ↓ ReLU
256 hidden activations
    ↓ Linear(256, 128)
    ↓ ReLU
128 hidden activations
    ↓ Linear(128, 3)
3 action logits: [fold, check/call, bet/raise]
```

A linear layer learns weights and biases. ReLU applies `max(0, value)` to
each hidden activation, allowing the network to learn nonlinear relationships
between cards, positions, amounts, and previous actions.

For a single example, the forward calculation is:

```text
h1 = ReLU(W1 x + b1)
h2 = ReLU(W2 h1 + b2)
z  = W3 h2 + b3
```

`z` contains raw scores called **logits**. Larger scores indicate greater
relative preference, but logits are not probabilities.

With default hidden widths, the two-seat network has **147,203 trainable
parameters**, the six-seat network has **172,803**, and the ten-seat network has
**198,403**, including biases. Hidden-layer widths can be changed with
`--hidden-dims`.

The history is flattened into the input vector. This network has no recurrent
state, attention layers, or separate card embeddings. It also has no dropout,
batch normalization, or bet-size prediction head.

## 4. Batches and tensor shapes

Raw-input training uses `make_loader` to convert all encoded examples into a
`TensorDataset` and `DataLoader`. Cached training instead uses `ShardBatches`
and `cache_loaders` to load compressed tensor shards incrementally. Both supply:

| Tensor | Data type | Shape for a batch of size `B` |
|---|---|---|
| Features | `torch.float32` | `[B, D]`, where `D` is the saved feature count |
| Action labels | `torch.long` | `[B]` |
| Legal-action masks | `torch.bool` | `[B, 3]` |
| Network logits | Floating point | `[B, 3]` |

The default batch size is 64. Raw-input training shuffles rows using a seeded
generator. Cached training shuffles shard order and rows within each shard using
the seed and epoch; it does not construct a global permutation of all examples.
Workers receive disjoint shards, and shard boundaries can produce smaller
batches. Validation and test data are not shuffled. `--num-workers` defaults to
zero and is supported only with `--cache`.

Cache preparation writes gzip-compressed PyTorch shards with at most 4,096
decisions by default, flushing remaining buffers at each source-file boundary.
It parses one whole source file at a time, with a default 64 MiB raw-file limit;
memory use includes the parsed file, per-hand replay, and shard buffers. Training
loads individual shards instead of materializing the complete corpus as tensors.

Before batching, the code rejects incompatible encoder configurations, invalid
class indices, illegal target actions, nonboolean or empty decision masks,
and nonfinite features. It also checks that features remain finite after
conversion to float32.

## 5. Legal actions and probabilities

`masked_logits` replaces the score of every illegal action with negative
infinity:

```python
logits.masked_fill(~legal_masks, float('-inf'))
```

Softmax then converts the remaining scores into probabilities. For a legal
action `a`, the probability is:

```text
P(a | x, m) = exp(z[a]) / sum(exp(z[j]) for legal actions j)
```

For an illegal action, the probability is zero. Legal probabilities sum to one.
The same masking function is used in training, validation, testing, and
inference.

For example, these illustrative scores and mask:

```text
Logits:        [2.0, 1.0, 5.0]
Legal mask:    [True, True, False]
Masked logits: [2.0, 1.0, -infinity]
Probabilities: [0.7311, 0.2689, 0.0000]
```

The raise probability is zero despite having the largest original score.
The model cannot override the rules mask.

Folded players, all-in players, and players waiting for their turn should have
no decision request. The caller supplies current legal actions from the game
engine. Inference returns `None` for an empty legal-action set instead of
applying softmax to three negative infinities. Such non-decisions do not become
a fourth training class.

Opponent status is also represented in the inputs: a folded opponent is present
but inactive; an all-in opponent can remain active with a zero stack.

## 6. Loss and weight updates

`train_epoch` uses **cross-entropy loss** on the masked logits and integer
action labels. For one example with recorded action `y`:

```text
loss = -log(P(y | x, m))
```

For the illustrative probabilities above, if the recorded action was check/call,
the loss is approximately `-log(0.2689) = 1.3133`. Assigning greater probability
to that recorded action reduces the loss.

The implementation passes logits directly to `cross_entropy`; it does not
apply softmax first. Cross-entropy handles the probability calculation
internally. Inference applies softmax explicitly because its result must be
readable probabilities.

For each batch, training performs:

```python
optimizer.zero_grad(set_to_none=True)
logits = model(features)
loss = torch.nn.functional.cross_entropy(
    masked_logits(logits, legal_masks), actions
)
loss.backward()
optimizer.step()
```

These steps clear old gradients, calculate predictions and loss, propagate
gradients backward through the network, and update weights and biases.

The optimizer is **Adam**, with a default learning rate of `0.001`. Adam
maintains statistics of previous gradients to adapt parameter updates.
There is no learning-rate scheduler, explicit weight decay, class weighting,
or action resampling in the current training loop.

An epoch is one pass through the training examples. Reported training loss
is the example-weighted average of batch losses collected as weights change
through that epoch. Each decision has equal weight, so hands with more eligible
decisions contribute more terms to the objective. Training accuracy is likewise
collected from each batch's masked predictions before its weight update;
`train_epoch` returns both mean loss and accuracy. It is not a separate evaluation
of the final epoch weights on the training split.

## 7. Splits, validation, and model selection

[dataset.py](src/pokerbot/learning/dataset.py) deduplicates the complete input corpus
before assigning each source hand to a split in raw-input mode. The disk-backed
cache builder can instead group complete files or recognized ACPC year/run IDs
before assigning splits. A SHA-256 hash of the seed and source-hand identity
(or cache group identity) determines membership. Defaults are approximately
80% train, 10% validation, and 10% test by hand or group count, respectively.

Keeping a hand together prevents closely related decisions from that hand
appearing in both training and evaluation. The ratios are approximate, and
decision counts can have different proportions because hands vary in length.

Robot cache preparation defaults to `--split-by acpc-run`: recognized filenames
are grouped by competition year and run number across bot matchups and seat
permutations. Unrecognized names fall back to whole-file groups. This reduces
leakage among related records but does not prove independent deals throughout
an archive. Standard/human cache preparation defaults to `--split-by hand`;
`--split-by file` is also supported. Raw-input training uses hand-level splits
for both profiles. A prepared cache fixes membership: the training seed changes
initialization and shuffling, not the saved splits.

| Split | Updates network weights? | Purpose |
|---|---|---|
| Training | Yes | Minimize action-prediction loss |
| Validation | No | Select the checkpoint and determine early stopping |
| Test | No | Evaluate the selected checkpoint after training |

After each training epoch, `evaluate` switches to evaluation mode and disables
gradient tracking with `torch.inference_mode()`.

Whenever validation loss is strictly lower than the previous best, the code
saves `best.pt`. Selection uses **validation loss**, not validation accuracy.
Training stops after five consecutive epochs without improvement by default,
or after the configured epoch limit, which defaults to 20.

Once training finishes, the code reloads the best checkpoint and evaluates it
on the test split once for that run. Validation and test examples never enter
an optimizer update. Empty splits cause an error rather than reusing training
examples as evaluation data.

## 8. Metrics and saved artifacts

Evaluation predicts the legal action with the largest logit and records:

| Metric | Meaning |
|---|---|
| Loss | Average negative log-probability assigned to recorded actions |
| Accuracy | Fraction of examples where the highest-scoring legal action matches the recorded action |
| Precision per action | Among predictions of an action, the fraction that were correct |
| Recall per action | Among recorded examples of an action, the fraction predicted correctly |
| F1 per action | Harmonic mean of precision and recall |
| Support per action | Number of recorded examples of that action |
| Confusion matrix | Counts of recorded actions against predicted actions |

Confusion-matrix rows are recorded actions and columns are predicted actions,
both in `f`, `cc`, `cbr` order. Undefined precision, recall, and F1 are reported
as zero; support shows whether an action was actually evaluated.

Training writes the following artifacts:

- **`best.pt`**: network weights, hidden-layer dimensions, encoder configuration,
  action ordering, checkpoint format version, selected epoch, validation metrics,
  and training options. It is an inference checkpoint and does not contain
  optimizer state for resuming training.
- **`report.json`**: split counts, missing training classes, training options,
  epoch history (including `train_loss`, `train_accuracy`, and validation metrics),
  selected epoch, and validation/test metrics. Raw-input reports
  include hand identities and rejection details; cached datasets keep those
  potentially large diagnostics in `index.sqlite`.
- **`last.pt`**: cached runs only; model and optimizer state, CPU/CUDA random
  states, history, original options, and the selected best checkpoint, saved
  after each completed training-and-validation epoch. This is the recovery
  artifact used by `--resume`.
- **`epoch-NNNN.pt`**: optional inference/play snapshots controlled by
  `--save-every N`. The default `0` disables them; `1` saves every completed
  epoch, and `5` saves epochs 5, 10, 15, etc. These contain the same inference
  fields as `best.pt`, without optimizer state. They do not change validation
  selection, and stopping between scheduled snapshots does not force an extra
  final snapshot.

The checkpoint is first written to a temporary file and then replaces the
previous best checkpoint from that run. Other checkpoints and the completed
report are also published atomically. Starting a new run refuses an output
directory containing `best.pt`, `last.pt`, `report.json`, or `epoch-*.pt` files.

Cache preparation separately produces `index.sqlite`, `.pt.gz` shards, and
`manifest.json`. The manifest is published only after selected input processing
finishes (including explicitly allowed skips) and all splits contain eligible
decisions. It records the encoding, source and split options, duplicate counts,
usable hands, decisions,
action counts, and shard list. Training refuses an incomplete cache.

Preparation resumes at **source-file boundaries**: repeat the original build
command with `--resume`. Completed files are reread and verified by SHA-256;
uncommitted shards are cleaned up and the interrupted file is processed again.
Changed preparation settings or changed/missing completed sources are rejected.

Cached training resumes at **epoch boundaries**: repeat the original training
command with `--resume`. It requires `last.pt` and no completed `report.json`.
The cache manifest hash, encoder, and training options must match, including
`--save-every`. A partially completed epoch is repeated. If no epoch was committed,
start a fresh run in a new output directory. Raw-input training cannot resume,
and continuing a completed model on another cache is not implemented.

## 9. Inference with a saved model

`load_policy` reads the checkpoint, verifies the action order and supported
encoder version, reconstructs the architecture, loads the weights, and returns
an `ActionPolicy`. Loading defaults to CPU; another device can be supplied.

Given a current readable `PokerState`:

```python
from pokerbot.learning.trainer import load_policy

policy = load_policy("data/training/run1/best.pt")
probabilities = policy.predict(state)
```

`state` must contain the acting player's information, current rules-provided
`legal_actions`, and `metadata['big_blind']`. It does not need a training target.

`predict` encodes the state using the saved configuration and runs the model
without gradients. It returns a dictionary with `f`, `cc`, and `cbr`
probabilities, or `None` if there is no decision. `predict_numeric` supports
already encoded states and checks their configuration stamps.

The policy API returns probabilities. The implemented play layer in
[environment.py](src/pokerbot/play/environment.py) samples an action from them
and uses a fixed sizing rule: open preflop to 3 BB, otherwise add half the pot
after calling to the current highest bet, clamped to the engine's legal bounds.
Sizing is not learned. `src/play.py` provides heads-up terminal play backed by
PokerKit; it can load `best.pt` or a numbered epoch snapshot. Each session loads
one checkpoint once. A six- or ten-seat model can encode a smaller table through
padding, but the implemented play environment is heads-up, not a six-player game.

## 10. Running and reproducing training

From the repository root:

```bash
.venv/bin/python -m pip install -r requirements-training.txt

PYTHONPATH=src .venv/bin/python src/train_human.py \
  real_data/phh-dataset/data/human_hands \
  --output-dir data/training/run1 \
  --epochs 20 \
  --batch-size 64 \
  --learning-rate 0.001 \
  --hidden-dims 256 128 \
  --seed 42 \
  --skip-invalid
```

That raw human command uses ten player slots because the sample collection
contains larger tables. For a selected six-player corpus, use `--max-players 6`.
For large datasets, prepare a cache first. These are template paths to replace
with the selected source directories:

```bash
# Heads-up robot data: two seats and ACPC year/run grouping by default.
.venv/bin/python src/build_dataset.py path/to/robot-headsup \
  --profile robot-headsup --output-dir data/cache/robot-run1

# Human data: explicitly request the six-seat representation.
.venv/bin/python src/build_dataset.py path/to/six-player-human-hands \
  --profile standard --max-players 6 --skip-invalid \
  --output-dir data/cache/human-six-seat

# Run after the corresponding cache is complete; layouts are loaded from it.
.venv/bin/python src/train_robot.py data/cache/robot-run1 --cache \
  --output-dir data/training/robot-run1 --save-every 1

.venv/bin/python src/train_human.py data/cache/human-six-seat --cache \
  --output-dir data/training/human-six-seat --save-every 1
```

Add `--resume` to the unchanged preparation or cached-training command after an
interruption, subject to the boundary and matching-option rules in section 8.
Change preprocessing settings by building a new cache; change model widths or
optimization settings by starting a new training run with a separate output folder.
Cached training fixes eligibility and splits during preparation, so do not pass
`--skip-invalid` or nondefault split fractions to the cached training command.

`--skip-invalid` reports unsupported replay/encoding hands and excludes each
whole hand. Parsing errors and conflicting duplicate identities still stop
the run. This raw-input mode holds examples and tensors in memory. For large
corpora, use `build_dataset.py` followed by training with `--cache`; see
[Training and Play](docs/TRAINING_AND_PLAY.md).

Device selection defaults to CUDA when available, otherwise CPU. Use
`--device cpu` or `--device cuda` to select explicitly. The default CPU thread
count is four and can be changed with `--num-threads`.

Console output now includes the run configuration and GPU name, training and
validation durations and decisions per second, checkpoint saves, early-stopping
status, and final test timing. CUDA phase timing synchronizes queued GPU work.
These timings are console diagnostics; they are not saved in `report.json`.

In raw-input training the seed controls split membership, model initialization,
and training-batch shuffling. For cached training, preparation determines splits
and the training seed controls initialization and shuffling. Results can still
differ across hardware and PyTorch versions.
Encoder settings and model widths are stored so inference reconstructs the
same input layout and architecture.

## 11. Results, historical baseline, verification, and data limitations

### Completed full robot run

The saved [full-run report](data/training/robot-full-20261201-110818/report.json)
contains 20 completed CUDA epochs using 444 input features, hidden widths
`512 → 256 → 128`, batch size 2,048, learning rate 0.0003, eight data-loader
workers, and seed 42. These are this run's settings; the defaults described
above remain unchanged. Snapshots were saved every five epochs.

After removing 14,284,628 duplicate hands, the dataset contains 157,255,372 unique
hands and 826,128,101 decisions, grouped into splits by ACPC year/run:

| Split | Hands | Decisions |
|---|---:|---:|
| Training | 124,413,908 | 653,679,719 |
| Validation | 17,508,370 | 92,278,827 |
| Test | 15,333,094 | 80,169,555 |

All three actions are represented in every split. Epoch **20** was selected by
minimum validation loss (**0.592882**), with **72.8215%** validation accuracy.
Its test loss is **0.590016** and test accuracy is **73.2377%**. Epoch 16 had
slightly higher validation accuracy, but accuracy does not select the checkpoint.

| Test action | Precision | Recall | F1 |
|---|---:|---:|---:|
| Fold | 74.33% | 76.95% | 75.61% |
| Check/call | 75.25% | 76.62% | 75.93% |
| Bet/raise | 69.29% | 66.17% | 67.70% |

The largest off-diagonal confusion is recorded bet/raise predicted as check/call:
8,237,178 decisions, or 31.28% of recorded bets/raises. These metrics measure
agreement with recorded robot actions, not poker win rate or profitability.

The [chart sheet (PNG)](data/training/robot-full-20261201-110818/plots/training-summary.png)
and [PDF](data/training/robot-full-20261201-110818/plots/training-summary.pdf)
show training/validation loss and accuracy, the test confusion matrix, test
precision/recall/F1, validation F1 by action, and split action distributions.
The [plotting script](data/training/robot-full-20261201-110818/plots/plot_results.py)
regenerates the charts from `report.json` using Matplotlib and NumPy, without
loading checkpoints or retraining. These plotting packages are separate from
the training requirements.

### Completed full human run

The [HandHQ report](data/training/human-full-20261202-120412/report.json) records
20 completed CUDA epochs using 644 input features (ten-seat capacity), hidden
widths `512 → 256 → 128`, batch size 2,048, learning rate 0.0003, eight workers,
and seed 42. Splits use source-hand grouping. The selected checkpoint is epoch
**19**, with validation loss **0.444175** and accuracy **79.1750%**. Its test loss
is **0.444247** and test accuracy is **79.1889%**.

| Split | Usable hands | Decisions |
|---|---:|---:|
| Training | 2,177,523 | 13,400,861 |
| Validation | 272,802 | 1,682,306 |
| Test | 271,307 | 1,672,022 |

The cache records 21,460,814 unique input hands, of which 2,721,632 supply the
16,755,189 decisions above. It also records 17,833,321 hands without examples,
905,861 skipped hands, and 149 skipped source files. These rejected or ineligible
hands are not additional training examples.

**Every split has zero fold labels.** Fold precision, recall, and F1 are stored
as zero by the evaluator's undefined-metric convention; fold performance was
not evaluated. The charts use N/A or omit the unsupported fold curve.

| Test action | Precision | Recall | F1 |
|---|---:|---:|---:|
| Fold | N/A (no examples) | N/A | N/A |
| Check/call | 81.85% | 90.01% | 85.73% |
| Bet/raise | 70.58% | 54.56% | 61.55% |

The [results text](data/training/human-full-20261202-120412/results.txt),
[original console log](data/training/human-full-20261202-120412/training.txt),
[chart sheet](data/training/human-full-20261202-120412/plots/training-summary.png),
[PDF](data/training/human-full-20261202-120412/plots/training-summary.pdf), and
[separate PNGs and generation scripts](data/training/human-full-20261202-120412/plots/)
are saved alongside the report. The full human and robot checkpoints are tracked
in Git, including `best.pt`, the five-epoch snapshots, and `last.pt`.

The higher human test accuracy does not establish a stronger poker model:
action coverage, source population, table capacity, and split grouping differ.
Both evaluations measure imitation, not winnings. The human data's known-card
selection still excludes decisions whose acting player's holding cannot be
recovered, including the missing fold examples.

### Historical human baseline and verification

The previously documented three-epoch CPU verification run on November 25, 2026
reported 24,307 eligible decisions from 3,798 usable unique hands. These are
historical human-sample results, not totals for either completed full run:

| Split | Hands | Decisions |
|---|---:|---:|
| Training | 3,075 | 19,582 |
| Validation | 338 | 2,162 |
| Test | 385 | 2,563 |

Epoch 2 had the lowest validation loss and was selected. Its test accuracy
was approximately **71.1%**. The recorded artifact location was
`data/training/baseline-2026-11-25/`, whose artifacts are not tracked. Its `report.json`
was not present during the November 28 documentation review, so these historical
metrics were not independently revalidated.

**These eligible human examples contain zero fold labels in every split.**
That corpus supplies no positive examples for learning the fold class, and
the reported accuracy does not measure fold performance. The training code
prints missing classes and records them in `dataset.missing_training_actions`.
Known-card fold examples are needed to train and evaluate folding.

The existing revealed-card selection also biases which players' decisions
qualify. Hand-level evaluation measures imitation on that selected population;
it does not establish profitable play, equilibrium behavior, or generalization
to entirely new players or sites.

This coverage limitation applies to that human sample, not automatically to
robot data. The robot profile can supply folds because both holdings must be
recoverable. Check each completed cache's `manifest.json` or each run's
`report.json` for its actual action coverage and final counts; progress counts
from an unfinished build are not final dataset totals.

Current regression coverage lives in [tests/test_training.py](tests/test_training.py),
[tests/test_training_robot.py](tests/test_training_robot.py),
[tests/test_cache.py](tests/test_cache.py), and the parser, replay, encoder, and
play tests. It covers masking, split isolation, checkpoint round trips, early
stopping, epoch snapshots, cache recovery, worker coverage, and seeded CPU
resume equivalence. Run the suite from the repository root:

```bash
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests
```

For the November 28 documentation review, the three build/training CLI help
commands completed successfully, instantiated `MLP` models confirmed the feature
and parameter counts above, and all local document links and whitespace checks
passed. Before committing the accompanying training changes on November 28,
`PYTHONPATH=src .venv/bin/python -m unittest discover -s tests` passed all **106
tests**. CUDA training was not rerun during this review; historical CUDA smoke
checks do not establish validation of the current working tree.

The December 2 documentation update checked the current training/cache code,
both saved full-run reports, local document links and anchors, shell/Python
example syntax, CLI help entry points, and whitespace. The website pilot-data
checker also passed. Training and the full regression suite were not rerun;
the 106-test result above remains a historical result.

## 12. Code reference

| File / entry point | Responsibility |
|---|---|
| [src/build_dataset.py](src/build_dataset.py) | Disk-backed cache preparation CLI |
| [src/train_human.py](src/train_human.py), [src/train_robot.py](src/train_robot.py) | Human and robot training entry points |
| [src/pokerbot/data/phh.py](src/pokerbot/data/phh.py) | PHH/PHHS parsing, normalization, and supported-hand validation |
| [src/pokerbot/data/deduplication.py](src/pokerbot/data/deduplication.py) | Source identities and normalized duplicate fingerprints |
| [src/pokerbot/data/cards.py](src/pokerbot/data/cards.py) | Recover complete holdings from deal/show events |
| [src/pokerbot/game/replay.py](src/pokerbot/game/replay.py) | Replay action logs and capture pre-action states |
| [src/pokerbot/game/state.py](src/pokerbot/game/state.py) | Readable states and replay betting rules |
| [src/pokerbot/learning/cache.py](src/pokerbot/learning/cache.py) | Resumable preparation, grouped splits, manifests, and shard loaders |
| [src/pokerbot/learning/robot.py](src/pokerbot/learning/robot.py) | Two-seat robot training wrapper |
| [src/pokerbot/learning/trainer.py](src/pokerbot/learning/trainer.py): `MLP` | Network architecture and forward pass |
| [src/pokerbot/learning/trainer.py](src/pokerbot/learning/trainer.py): `make_loader` | Tensor conversion and batching |
| [src/pokerbot/learning/trainer.py](src/pokerbot/learning/trainer.py): `masked_logits` | Hard legal-action constraints |
| [src/pokerbot/learning/trainer.py](src/pokerbot/learning/trainer.py): `train_epoch` | Loss, backpropagation, and optimizer updates |
| [src/pokerbot/learning/trainer.py](src/pokerbot/learning/trainer.py): `evaluate` | Evaluation loss and classification metrics |
| [src/pokerbot/learning/trainer.py](src/pokerbot/learning/trainer.py): `run_training` | Training lifecycle, validation selection, and final test |
| [src/pokerbot/learning/trainer.py](src/pokerbot/learning/trainer.py): `save_checkpoint`, `load_policy`, `ActionPolicy` | Saved-model persistence and inference |
| [src/pokerbot/learning/dataset.py](src/pokerbot/learning/dataset.py) | Dataset assembly, source-hand splits, and coverage reporting |
| [src/pokerbot/encoding/config.py](src/pokerbot/encoding/config.py) | Input-layout configuration and feature count |
| [src/pokerbot/encoding/encoder.py](src/pokerbot/encoding/encoder.py) | Feature, mask, and label encoding |
| [src/pokerbot/data/pipeline.py](src/pokerbot/data/pipeline.py) | Input loading and encoded-example validation |
| [src/pokerbot/play/environment.py](src/pokerbot/play/environment.py) | Heads-up game observations, sampled actions, and fixed bet sizing |
