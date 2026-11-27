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
The current environment has CUDA-enabled PyTorch and a GB10 GPU. Keep a working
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
- Publishes `manifest.json` only after every selected source has passed. A late
  duplicate conflict cannot leave a partial cache that training will accept.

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
variants, and conflicting duplicate identities remain errors. Robot profiles
require two players with both holdings recoverable; human profiles do not.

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

The run writes:

- `best.pt`: validation-selected model for inference and play.
- `last.pt`: cached-run recovery state, saved after each complete epoch, including
  model, optimizer, random states, history, and the selected best checkpoint.
- `report.json`: published when the run completes, including final test metrics.

After interruption, repeat the same training command with `--resume`. The partial
epoch is repeated; this is epoch-boundary recovery, not minibatch-boundary recovery.
The cache manifest hash and all training options must match. If interruption
happens before the first completed epoch, rerun without `--resume` in a fresh
output directory. Completed runs with `report.json` cannot be resumed/overwritten;
choose a new output directory for another experiment.

Keep the test set for final evaluation, rather than selecting experiments from
test scores. Training still learns observed actions, not optimal play or expected
profit. Improving data coverage precedes increasing network size.

## Human datasets

```bash
.venv/bin/python src/build_dataset.py real_data/phh-dataset/data/human_hands \
  --profile standard --max-players 10 --skip-invalid \
  --output-dir data/cache/human-pilot

.venv/bin/python src/train_human.py data/cache/human-pilot --cache \
  --output-dir data/training/human-pilot --device cuda \
  --batch-size 512 --num-workers 2
```

The standard profile defaults to hand-level splits and ten seats. Larger human
corpora can use the same cache path, subject to parser support. A larger dataset
of showdown-only holdings still does not supply known-card folds; caching does
not fix selection bias.

## 4. Play against a checkpoint

Install the optional game dependency in the same environment:

```bash
.venv/bin/python -m pip install -r requirements-play.txt

.venv/bin/python src/play.py data/training/robot-pilot/best.pt \
  --hands 20 --stack-bb 200
```

The terminal supports `f` (fold), `c` (check/call), `r TOTAL` (raise-to chips),
`a` (all-in), and `q` (quit). It displays legal raise bounds and actual call cost.
Blinds are 1/2 chips. Starting stacks reset each hand and positions alternate;
results accumulate in big blinds. Use the stack depth appropriate to the model's
training data. The robot ACPC example above has 200 BB starting stacks.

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
that it learned good heads-up strategy. This environment supports only heads-up,
no rake, and a single board. It is not a six-player table or tournament session.

To log completed hands, add `--log data/sessions/robot-session.jsonl`. Logs include
both players' private cards after the hand for offline analysis, including folded
cards, so treat logs as debugging output. Existing log files are never overwritten.
Quitting mid-hand excludes that hand from results and the log.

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

First measure preprocessing time, compressed bytes per decision, and CPU/GPU
training throughput on the pilot, then expand the selected bot/run coverage.
Next add learned or bucketed bet sizing and stronger benchmark opponents.
File-parallel preprocessing, a streaming TOML reader, and finer checkpoint
recovery are later throughput/reliability improvements if measurement warrants
those changes. Do not start a full 214 GiB conversion before checking pilot
storage requirements and eligibility counts.
