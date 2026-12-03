# Large datasets and terminal play on DGX Spark

The workflow is now **prepare once → stream batches into training → load a
checkpoint for terminal play or automated games**. Small raw-data training
commands remain available. Use prepared caches for large corpora.

## Why the old path does not scale

The raw-data path keeps all unique parsed hands, then all encoded Python
examples, then full split tensors in RAM. It is useful for small experiments.
The local archive inspected during development contains about 214 GiB of ACPC
files and 16 GiB of HandHQ files. Those include unsupported variants and repeated
hands; raw size is not a count of usable decisions.

A heads-up feature vector has 444 float32 values. At 100 million decisions, dense
features alone would occupy 177.6 GB, before labels, masks, or Python objects.
The new cache compresses small tensor shards on disk and loads one shard per
worker. Actual compressed size depends on the selected data; measure a subset
before planning the full build. SQLite indexes and provenance also consume disk.

DGX Spark uses ARM and shared CPU/GPU memory, so system RAM and the GPU's reported
memory are not separate budgets. Keep room for the OS, preprocessing, loading,
and CUDA allocations. See [NVIDIA's platform overview](https://docs.nvidia.com/dgx/dgx-spark-porting-guide/latest/overview.html).
The completed full runs used CUDA-enabled PyTorch; the original training host
reported a GB10 GPU. Check the machine where you run these commands. Keep a working
ARM/CUDA PyTorch installation rather than replacing it with an x86 wheel.

## 1. Prepare a bounded robot dataset

Run commands from the repository root. Select a **heads-up no-limit** directory;
the whole ACPC archive also contains fixed-limit and three-player games.

```bash
ROBOT_HANDS=zenodo/data/annual-computer-poker-competition/competitions/2012/logs/acpc_2012_2p_nolimit/acpc/2012/logs/2p_nolimit

.venv/bin/python src/build_dataset.py "$ROBOT_HANDS" \
  --profile robot-headsup \
  --output-dir data/cache/robot-pilot \
  --max-files 40
```

This pilot selects the first 40 PHH/PHHS files in deterministic directory order.
It is a reproducible engineering sample, not a representative sample of all bots.
Use a new cache directory and a larger limit, or omit `--max-files`, after checking
coverage, storage, memory, and throughput. A finished cache is immutable; it
cannot be extended in place. A model run must use one complete cache.

Preparation:

- Parses one source file at a time and reuses the existing eligibility/replay rules.
- Keeps global duplicate identities and source references in `index.sqlite`,
  rather than a Python dictionary containing the corpus.
- Writes compressed `.pt.gz` tensor shards, normally at most 4,096 decisions
  each. Small remaining buffers flush at source-file boundaries.
- Records rejected hands, duplicate copies, and hand/split membership in SQLite;
  the compact manifest contains counts rather than every hand's metadata.
- Publishes `manifest.json` only after all selected sources are processed or
  explicitly skipped and every split has eligible decisions. A late failure
  cannot leave an incomplete cache that training will accept.

Robot caches default to `--split-by acpc-run`: filenames matching
`YYYY-....run-N....` are grouped by year and run number, across bot names and
seat permutations. This is a conservative grouping rule for the bundled ACPC
layout, not a proof of independent deals across the entire archive. Other names
fall back to whole-file groups. Keep raw file names and inspect other archive
conventions before combining years/collections. A single match/file will usually
leave empty splits and fail explicitly; provide more groups.

`--split-by hand` retains the old source-hand hash split, useful for a single-file
smoke test but weaker for related robot deals. `--split-by file` groups complete
files. Hash fractions are approximate. No empty split falls back to training data.

The input parser preserves full TOML support by parsing each source file whole.
`--max-file-mib 64` rejects oversized files before parsing them. Memory is bounded
by the largest permitted parsed file, per-hand replay, and shard buffers; it is
not strictly one hand at a time. Split unusually large PHHS inputs or deliberately
raise the cap. Preparation is currently single-process; loading during training
can use multiple workers.

`--skip-invalid` records replay/eligibility failures. Malformed files, unsupported
variants, and conflicting duplicate identities remain errors by default. Add
`--skip-file-errors` to exclude an entire source file on parsing, encoding, size,
read, or duplicate-conflict errors and continue. A rejected file contributes no
hands or shards, including those processed before its error. Earlier committed
files are retained. Paths and reasons are printed and stored in the SQLite
`skipped_files` table; the final report includes `skipped_file_count`.
Cache storage failures, changed committed inputs, and interrupts still stop the build.
On resume, failed files are retried; keep the same skip options.
Robot profiles require two players with both holdings recoverable; human profiles
do not.

## 2. Resume interrupted preparation

Repeat the **same command and options**, adding `--resume`:

```bash
.venv/bin/python src/build_dataset.py "$ROBOT_HANDS" \
  --profile robot-headsup --output-dir data/cache/robot-pilot \
  --max-files 40 --resume
```

Each completed source file commits its SQLite rows and shard references. On
resume, committed sources are checked by content hash and skipped; an interrupted
file is processed again and uncommitted shards are removed. Resume rejects changed
configuration or changed/missing completed sources. A malformed uncommitted
source may be repaired before resuming. Only one process may build a given cache.
Do not train or manually edit a cache while preparing it.

## 3. Train from the cache on the GPU

```bash
.venv/bin/python src/train_robot.py data/cache/robot-pilot --cache \
  --output-dir data/training/robot-pilot \
  --device cuda --batch-size 512 --num-workers 2 --epochs 20
```

The encoder layout and dataset splits come from the cache. Training shuffles
shard order and rows within shards each epoch; validation and test membership stay
fixed. Workers receive disjoint shards. This is bounded-memory shuffling, not a
uniform permutation of the full corpus. PyTorch's iterable loading model supports
this approach; workers must partition their input to avoid repetitions
([PyTorch documentation](https://docs.pytorch.org/docs/stable/data.html)).

Start with two workers and batch size 512, then measure. More workers can increase
memory use and compete with GPU access to shared memory. The MLP is small: a
GPU does not guarantee faster training on small datasets. Compare CPU and GPU
throughput on the pilot before committing to a long run. Do not infer full-corpus
training time from raw archive size alone.

Each epoch prints training loss and training accuracy alongside validation loss
and accuracy. Training accuracy counts the masked predictions made during the
training pass, before each batch updates the weights; it does not require a
second pass over the training split. Validation uses the weights at the end of
the epoch. Both accuracies are fractions from 0 to 1 (for example, 0.750 is 75%).
The epoch history in `report.json` and cached-run `last.pt` also saves
`train_accuracy`. Older resumed epochs retain their original metrics; missing
training accuracy is not reconstructed. To save console output as text, append
`2>&1 | tee -a training.txt` to the training command (use `set -o pipefail` in
Bash to preserve a training failure's exit status).

The startup log records the source and output paths, cache/resume mode, encoder
layout, GPU name, PyTorch version, and training options (including batch size,
workers, threads, learning rate, hidden layers, seed, and patience). Split sizes
are printed separately. Each completed training/validation phase reports wall
time and decisions per second, including data loading. Epoch totals include
checkpoint saves. Final test timing and elapsed time for the current invocation
are also printed; resumed runs do not include time spent in earlier invocations.
GPU phase boundaries synchronize before measuring elapsed time. Timing is console
output only, so it does not change the reproducible metrics in saved history.

Checkpoint messages identify new best models, unchanged best models, numbered
snapshots, and recovery saves. Each epoch reports the early-stopping counter and
best epoch. Resuming prints the last completed epoch and the next epoch to run.
Phase timings are printed at phase completion, not as periodic progress updates.

Output files:

- `best.pt`: validation-selected model for inference and play.
- `last.pt`: cached-run recovery state, saved after each complete epoch, including
  model, optimizer, random states, history, and the selected best checkpoint.
- `report.json`: published when the run completes, including final test metrics.

To keep playable snapshots during training, add `--save-every 1` to either
training command. After each epoch finishes training and validation, it writes
`epoch-0001.pt`, `epoch-0002.pt`, and so on in the training output directory.
Use `--save-every 5` for epochs 5, 10, 15, etc.; the default `0` disables these
extra files. A run stopping between scheduled snapshots does not create an
extra final snapshot. `best.pt` still updates whenever validation loss improves,
regardless of this option.

For example, once the full cache has finished building:

```bash
.venv/bin/python src/train_robot.py data/cache/robot/11-27-26_full --cache \
  --output-dir data/training/robot-full \
  --device cuda --batch-size 512 --num-workers 2 --epochs 20 --save-every 1
```

After the first epoch checkpoint appears, open another terminal and run:

```bash
.venv/bin/python src/play.py data/training/robot-full/epoch-0001.pt \
  --device cpu --hands 20 --stack-bb 200
```

Checkpoint files are published with an atomic rename, so play does not read a
partially written model. Each play session loads its model once; start a new
session to try a later epoch. CPU play leaves GPU training resources available.
Numbered snapshots contain weights and inference settings, not optimizer state;
use `last.pt` via `--resume` for interrupted cached training. Keep the original
`--save-every` setting when resuming. Snapshots accumulate until manually removed.
This option only changes training outputs; it does not modify cache building,
the cache format, or any existing cache files.

After interruption, repeat the same training command with `--resume`. The partial
epoch is repeated; this is epoch-boundary recovery, not minibatch-boundary recovery.
The cache manifest hash and all training options must match. If interruption
happens before the first completed epoch, rerun without `--resume` in a fresh
output directory. Completed runs with `report.json` cannot be resumed/overwritten;
choose a new output directory for another experiment.

Keep the test set for final evaluation, rather than selecting experiments from
test scores. Training still learns observed actions, not optimal play or expected
profit. Improving data coverage precedes increasing network size.

### Tune model and training parameters

Set parameters on the command line when running `src/train_robot.py` or
`src/train_human.py`; both use the same training options. You do not need to edit
Python files for ordinary experiments. List the available options with:

```bash
.venv/bin/python src/train_robot.py --help
.venv/bin/python src/train_human.py --help
```

These are the actual CLI defaults, which differ from some pilot commands above:

| Option | Default | What it controls |
| --- | --- | --- |
| `--hidden-dims` | `256 128` | Hidden-layer widths, one number per layer. `512 256 128` creates three hidden layers. Larger networks need more compute and can overfit. |
| `--learning-rate` | `0.001` | Adam optimizer step size. For example, `0.0003` makes smaller updates. |
| `--batch-size` | `64` | Maximum examples per optimizer update. Larger batches use more memory; shard boundaries can produce smaller batches. |
| `--epochs` | `20` | Maximum passes through the training split. The same model keeps learning across shards and epochs. |
| `--save-every` | `0` | Keep a playable `epoch-NNNN.pt` every N completed epochs; `1` saves every epoch, `0` disables snapshots. |
| `--patience` | `5` | Stop after this many epochs without a new lowest validation loss. |
| `--seed` | `42` | Model initialization and training shuffle randomness. With `--cache`, this does not change the saved dataset splits. |
| `--device` | `auto` | Use `cuda`, `cpu`, or automatic CUDA selection when available. |
| `--num-workers` | `0` | Cache-loading worker processes. Only supported with `--cache`; more workers increase memory use. |
| `--num-threads` | `4` | PyTorch CPU thread count in the training process. |

For example, reuse the robot cache to train a larger network with a lower learning
rate and a separate output directory:

```bash
.venv/bin/python src/train_robot.py data/cache/robot-pilot --cache \
  --output-dir data/training/robot-larger-lr0003 \
  --hidden-dims 512 256 128 --learning-rate 0.0003 \
  --batch-size 512 --epochs 40 --patience 8 \
  --seed 42 --device cuda --num-workers 2 --num-threads 4
```

For human training, use `src/train_human.py`, the human cache, and a separate human
output directory. Each new run starts with fresh weights. Changing output folders
does not continue the previous model. `--resume` only restores an interrupted
cached run with its original cache and training options; continuing a completed
model on another cache is not implemented.

For comparisons, keep the cache and seed fixed and change one parameter at a
time. Compare validation loss and per-action metrics in each `report.json`, then
check playing behavior. The report records the training settings and epoch
history; `best.pt` contains the model selected by lowest validation loss, which
may be from an earlier epoch than the last one. Training reads the cache without
deleting it, so these experiments can reuse the same cached files.

### Parameters that require a new cache

Set these on `src/build_dataset.py` before training. A completed cache fixes its
feature layout, selected data, and train/validation/test membership:

| Preparation option | Default | Effect |
| --- | --- | --- |
| `--profile` | `robot-headsup` | Select robot eligibility or `standard` for human data. Keep separate cache folders. |
| `--max-players` | `2` for robot; `10` for standard | Seat capacity in the encoding. Robot training requires two seats. |
| `--history-length` | `20` | Number of past actions represented in each input. Changing this changes the input width. |
| `--split-by` | `acpc-run` for robot; `hand` for standard | Group related examples before assigning splits; `file` is also available. |
| `--validation-fraction`, `--test-fraction` | `0.1` each | Fractions assigned to validation and test, approximately by the chosen grouping. |
| `--seed` | `42` | Seed used to assign dataset splits during preparation. |
| `--shard-size` | `4096` | Maximum decisions per compressed shard; affects loading and memory use. |
| `--skip-invalid` | Off | Exclude whole hands that fail eligibility/replay/encoding; retain their rejection reasons. |
| `--skip-file-errors` | Off | Exclude entire failed source files, including malformed input or duplicate conflicts; record reasons in SQLite. |

Use a new cache output directory when changing these options or the source data.
Cached training restores the encoder configuration automatically; passing a
conflicting history length or seat capacity fails. Split and eligibility options
belong on the cache-building command, not the cached training command.

### Where to edit the implementation

For changes beyond the command-line options:

- [trainer.py](../src/pokerbot/learning/trainer.py): `MLP` defines the Linear/ReLU
  network, `run_training` constructs Adam, and `main` defines CLI defaults.
  Dropout, weight decay, and learning-rate schedules have no CLI options yet.
- [config.py](../src/pokerbot/encoding/config.py) and
  [encoder.py](../src/pokerbot/encoding/encoder.py): feature layout and encoding.
  Changes to the feature representation require rebuilding caches and training
  compatible models.
- [environment.py](../src/pokerbot/play/environment.py): executable action
  selection and the fixed bet-sizing rule. These control how predictions become
  poker actions; the model still does not learn bet sizes.

## Human datasets

To cache the HandHQ corpus while skipping bad hands and failed source files:

```bash
mkdir -p data/cache/human
set -o pipefail
.venv/bin/python -u src/build_dataset.py zenodo/data/handhq \
  --profile standard --max-players 10 --skip-invalid --skip-file-errors \
  --output-dir data/cache/human \
  2>&1 | tee -a data/cache/human/build.log
```

Run inside tmux to keep preprocessing running after disconnecting. If interrupted,
repeat the command with `--resume`; the existing log is preserved by `tee -a`.

```bash
.venv/bin/python src/build_dataset.py real_data/phh-dataset/data/human_hands \
  --profile standard --max-players 10 --skip-invalid \
  --output-dir data/cache/human-pilot

.venv/bin/python src/train_human.py data/cache/human-pilot --cache \
  --output-dir data/training/human-pilot --device cuda \
  --batch-size 512 --num-workers 2
```

The standard profile defaults to hand-level splits and ten seats. Larger human
corpora use the same workflow with a new cache directory, subject to parser
support. A larger dataset of showdown-only holdings still does not supply
known-card folds; caching does
not fix selection bias.

### Full human training with a saved console log

After `data/cache/human/manifest.json` exists, this matches the completed full
human run's settings. It creates a new output directory and saves stdout and
stderr while displaying them in the terminal:

```bash
set -o pipefail
run_dir="data/training/human-full-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$run_dir"
.venv/bin/python -u src/train_human.py data/cache/human --cache \
  --output-dir "$run_dir" --epochs 20 --batch-size 2048 \
  --learning-rate 0.0003 --hidden-dims 512 256 128 \
  --num-workers 8 --num-threads 4 --save-every 5 \
  --patience 5 --seed 42 --device cuda \
  2>&1 | tee "$run_dir/training.txt"
```

For recovery, set `run_dir` to the interrupted run's original directory, keep
its settings, add `--resume`, and use `tee -a` to append. Do not generate a fresh
timestamp for a resume. For robot training, use `src/train_robot.py`, the completed
robot cache path, and a separate robot output directory with the same settings.

### Saved results and charts

The completed runs are `robot-full-20261201-110818` and
`human-full-20261202-120412` under `data/training/`. Both completed 20 epochs;
validation loss selected epochs 20 and 19 respectively. See
[full-run metrics and caveats](../DEEP_LEARNING_IMPLEMENTATION.md#11-results-historical-baseline-verification-and-data-limitations).
The human cache still has no fold examples in any split.

`report.json` is the metrics source. `training.txt` is the captured console log
when the run was launched with `tee`. `results.txt` is a readable export from
the report, including settings, dataset counts, epoch history, and final and
per-epoch evaluation details; it does not reconstruct console timing or warnings.
These text exports and charts are post-processing artifacts, not automatic
outputs of the trainer.

The [robot charts](../data/training/robot-full-20261201-110818/plots/training-summary.png)
and [human charts](../data/training/human-full-20261202-120412/plots/training-summary.png)
include loss, accuracy, confusion matrix, precision/recall/F1, per-action F1 across
epochs, and action distributions. Each run's plot directory also contains six
separate PNGs. Fold metrics without examples are shown as not evaluated.

To regenerate the saved artifacts from the repository root:

```bash
# Additional plotting dependencies; not needed for training itself.
.venv/bin/python -m pip install matplotlib numpy
.venv/bin/python data/training/robot-full-20261201-110818/plots/plot_results.py
.venv/bin/python data/training/human-full-20261202-120412/plots/write_results.py
.venv/bin/python data/training/human-full-20261202-120412/plots/plot_results.py
```

Each script writes beside its own run's report or in its `plots/` directory,
replacing previously generated outputs. No checkpoints are loaded or retrained.
The human writer reads the adjacent `report.json`; the plotting scripts also
accept an optional report path, but still write into their own script directory.
They are run-specific, so adapt labels and coverage handling before reusing them
for another population. Training artifacts are not globally ignored by Git;
review files before committing, particularly large checkpoints.

## 4. Play against a checkpoint

Run commands from the repository root. Install the optional game dependency in
the same environment for either terminal interface:

```bash
.venv/bin/python -m pip install -r requirements-play.txt
```

Use `src/play.py` for heads-up play, or `src/play_multi.py` for one human against
multiple bots. The multiplayer entry point is separate from the existing
heads-up CLI and Streamlit app.

### Heads-up: one human against one bot

```bash
.venv/bin/python src/play.py data/training/robot-pilot/best.pt \
  --hands 20 --stack-bb 200
```

The terminal supports `f` (fold), `c` (check/call), `r TOTAL` (raise-to chips),
`a` (all-in), and `q` (quit). It displays legal raise bounds and actual call cost.
Blinds are 1/2 chips. Starting stacks reset each hand and positions alternate;
results accumulate in big blinds. Use the stack depth appropriate to the model's
training data. The robot ACPC example above has 200 BB starting stacks.

Use `src/play.py --help` to see play settings. `--hands` defaults to 20,
`--stack-bb` to 100, `--seed` to 42, and `--device` to `cpu` (`cuda` is also
available). These change the session, not the saved model weights. Select a
different trained experiment by passing its `best.pt` path. Automated sessions
use `--benchmark HANDS` and `--opponent calling` or `random`.

PokerKit supplies dealing rules, legal bets, all-in runouts, showdown evaluation,
uncalled-chip returns, ties, and payout settlement. See its
[game simulation examples](https://pokerkit.readthedocs.io/en/stable/examples.html).
The adapter uses the same seat order, chip units, action-history amounts, and
feature encoding as training. A model receives only its own cards and current
public information. The terminal hides bot cards until showdown.

The neural policy predicts three action types; it does **not** predict sizes.
The first executable policy samples from the legal probabilities, opens to 3 BB
preflop, and otherwise raises by half the pot after calling, clamped to the legal
minimum/maximum. This sizing rule materially affects playing performance.

Pass any compatible human or robot `best.pt` to select the opponent. A model with
capacity for ten seats can encode a heads-up game, but that does not establish
that it learned good heads-up strategy. `src/play.py` supports only heads-up,
no rake, and a single board. For a six-player table, use the multiplayer command
below. Neither interface runs a tournament session.

To log completed hands, add `--log data/sessions/robot-session.jsonl`. Logs include
both players' private cards after the hand for offline analysis, including folded
cards, so treat logs as debugging output. Existing log files are never overwritten.
Quitting mid-hand excludes that hand from results and the log.

### Multiplayer: you against five bots using the human model

Use the completed human checkpoint to start a six-player table:

```bash
.venv/bin/python src/play_multi.py \
  data/training/human-full-20261202-120412/best.pt \
  --players 6 --stack-bb 100 --hands 20
```

The human checkpoint is tracked in Git and included in a fresh clone.
If your copy is elsewhere, substitute its path in the command above.
All five bots use the same checkpoint and sample actions separately. Each bot
sees only its own hole cards and public information, including prior actions.

`--players` includes you: `6` means one human and five bots. The script accepts
3 to 10 total players, subject to the checkpoint's seat capacity. The human
checkpoint supports up to ten seats and keeps its **644-feature encoding** even
at a six-player table; unused seats are padded. The two-seat robot checkpoints
cannot be used here and are rejected with a capacity error.

| Setting | Default | Meaning |
| --- | --- | --- |
| `--players` | `6` | Total seats, including the human |
| `--hands` | `20` | Maximum hands in the session |
| `--stack-bb` | `100` | Starting stack per player, in big blinds |
| `--seed` | `42` | Seed for reproducible deals and bot action sampling |
| `--device` | `cpu` | Model inference device; `cuda` is also supported |

Use `.venv/bin/python src/play_multi.py --help` for available options. Blinds
are 1/2 chips, so 100 BB starts each player with 200 chips. Positions rotate
each hand while bot identities stay in the same clockwise order relative to
you. Stacks reset each hand; your net result accumulates across completed hands.
The display shows positions, stacks, current bets, and folded/all-in status.

At your turn, enter:

- `f` to fold, when legal.
- `c` to check or call, including calling all-in with a short stack.
- `r TOTAL` to raise to a total chip contribution for the current betting round.
  For example, after betting 2 chips, `r 10` adds 8 more. Use the displayed
  minimum and maximum raise bounds.
- `a` to raise all-in, when raising is legal.
- `q` to quit; an unfinished hand is excluded from your session result.

After each completed hand, press Enter to continue or `q` to stop. The script
shows net results for each player and reveals the cards of players who reached
showdown; folded opponents' cards stay hidden. PokerKit handles all-in runouts,
side pots, ties, and payouts. The bots use the same fixed sizing rule described
above: open to 3 BB preflop, otherwise raise by half the pot after calling,
clamped to legal bounds. Bet sizing is not learned.

The human training run contained **no fold examples**, so it had no positive
fold labels to learn from. Its 79.1889% test action accuracy does not measure
folding ability or poker win rate. Supporting six-player inputs also does not
establish playing strength against five opponents.

`src/play_multi.py` provides interactive play only; it has no `--log`,
`--benchmark`, or `--report` options. Automated evaluation below uses the
heads-up `src/play.py` interface.

## 5. Automated evaluation

```bash
.venv/bin/python src/play.py data/training/robot-pilot/best.pt \
  --benchmark 1000 --opponent calling --stack-bb 200 \
  --report data/sessions/robot-vs-calling.json

.venv/bin/python src/play.py data/training/robot-pilot/best.pt \
  --benchmark 1000 --opponent random --stack-bb 200 \
  --report data/sessions/robot-vs-random.json
```

Each pair repeats a seeded deal with the model switching seats. Reports include
net BB, BB/100, and an approximate confidence interval computed from pair means.
The number of hands must be even. The calling baseline always checks/calls; the
random baseline chooses uniformly among legal action types with the same fixed
sizing rule. Neither is a strong opponent. Manual games help find behavior bugs;
repeated automated games are needed to estimate performance. Beating these
baselines does not establish profitability or equilibrium play.

## Next improvements

Full robot and human training runs have now completed. Priorities include
known-card human fold coverage, learned or bucketed bet sizing, and stronger
benchmark opponents. For a new corpus or machine, measure preprocessing time,
compressed bytes per decision, and CPU/GPU throughput on a pilot before scaling.
File-parallel preprocessing, a streaming TOML reader, and finer checkpoint
recovery are later throughput/reliability improvements if measurement warrants
those changes. A completed run does not establish storage requirements or
eligibility for a different archive; validate new selections independently.
