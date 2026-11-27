# Deep Learning Implementation

This document explains the supervised neural network implemented in
[src/pokerbot/learning/trainer.py](src/pokerbot/learning/trainer.py): what it predicts, how its weights learn,
how poker rules constrain its output, and how a trained model is evaluated
and used. It describes the current implementation rather than a proposed design.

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
preprocessing retains `target.amount`, `make_loader` does not include it in
training batches. Historical bet amounts, stacks, and pot sizes remain input
context.

The learning signal is agreement with recorded actions. There is no reward
based on winnings, self-play, counterfactual regret calculation, or future-street
prediction in this implementation.

## 2. What reaches the network

The training CLI defaults to `max_players=10` and `history_length=20`.
[EncodingConfig](src/pokerbot/encoding/config.py) gives this configuration **644 input
features**. The encoder lays them out as follows:

| Feature block | Values with the training CLI defaults |
|---|---:|
| Acting player's two cards, represented together in a 52-card vector | 52 |
| Flop cards, turn card, and river card in separate 52-card vectors | 156 |
| Betting street | 4 |
| Acting player's offset from the button | 10 |
| Stacks, current contributions, active flags, and seat-presence flags | 40 |
| Pot and amount to call | 2 |
| Most recent 20 actions, with 19 values per action slot | 380 |
| **Total** | **644** |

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

The legal-action mask stays separate from the 644 network inputs. Rules are
enforced on the network's outputs rather than learned as another prediction.

The preprocessing defaults and the Python training API's default configuration
still use six seats, producing 544 features. The CLI explicitly selects ten
seats. Training and inference must use the same configuration, which is stored
in the checkpoint.

## 3. Network architecture

`MLP` is a feedforward multilayer perceptron built with PyTorch:

```text
644 input features
    ↓ Linear(644, 256)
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

The default ten-seat network has **198,403 trainable parameters**, including
biases. Hidden-layer widths can be changed with `--hidden-dims`.

The history is flattened into the input vector. This network has no recurrent
state, attention layers, or separate card embeddings. It also has no dropout,
batch normalization, or bet-size prediction head.

## 4. Batches and tensor shapes

`make_loader` converts encoded examples into a `TensorDataset` and `DataLoader`:

| Tensor | Data type | Shape for a batch of size `B` |
|---|---|---|
| Features | `torch.float32` | `[B, 644]` with the default CLI configuration |
| Action labels | `torch.long` | `[B]` |
| Legal-action masks | `torch.bool` | `[B, 3]` |
| Network logits | Floating point | `[B, 3]` |

The default batch size is 64; the last batch can be smaller. Training batches
are shuffled using a seeded generator. Validation and test batches are not
shuffled.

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
decisions contribute more terms to the objective.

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

Each successful run writes two main artifacts (cached runs also save `last.pt`
with optimizer/RNG state for epoch-boundary recovery):

- **`best.pt`**: network weights, hidden-layer dimensions, encoder configuration,
  action ordering, checkpoint format version, selected epoch, validation metrics,
  and training options. It is an inference checkpoint and does not contain
  optimizer state for resuming training.
- **`report.json`**: split counts, missing training classes, training options,
  epoch history, selected epoch, and validation/test metrics. Raw-input reports
  include hand identities and rejection details; cached datasets keep those
  potentially large diagnostics in `index.sqlite`.

The checkpoint is first written to a temporary file and then replaces the
previous best checkpoint from that run. Starting a new run refuses to overwrite
an existing `best.pt` or `report.json`; choose another output directory.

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

The policy returns probabilities; it does not automatically sample an action
or execute a bet. An execution layer must choose an action and supply a legal
amount when that action is bet/raise.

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

`--skip-invalid` reports unsupported replay/encoding hands and excludes each
whole hand. Parsing errors and conflicting duplicate identities still stop
the run. This raw-input mode holds examples and tensors in memory. For large
corpora, use `build_dataset.py` followed by training with `--cache`; see
[Training and Play](docs/TRAINING_AND_PLAY.md).

Device selection defaults to CUDA when available, otherwise CPU. Use
`--device cpu` or `--device cuda` to select explicitly. The default CPU thread
count is four and can be changed with `--num-threads`.

The seed controls split membership, model initialization, and training-batch
shuffling. Results can still differ across hardware and PyTorch versions.
Encoder settings and model widths are stored so inference reconstructs the
same input layout and architecture.

## 11. Current verification and data limitation

The three-epoch CPU verification run on November 25, 2026 used 24,307 eligible
decisions from 3,798 unique hands:

| Split | Hands | Decisions |
|---|---:|---:|
| Training | 3,075 | 19,582 |
| Validation | 338 | 2,162 |
| Test | 385 | 2,563 |

Epoch 2 had the lowest validation loss and was selected. Its test accuracy
was approximately **71.1%**. Artifacts are saved locally under
`data/training/baseline-2026-11-25/`, which is ignored by Git.

**These eligible human examples contain zero fold labels in every split.**
That corpus supplies no positive examples for learning the fold class, and
the reported accuracy does not measure fold performance. The training code
prints missing classes and records them in `dataset.missing_training_actions`.
Known-card fold examples are needed to train and evaluate folding.

The existing revealed-card selection also biases which players' decisions
qualify. Hand-level evaluation measures imitation on that selected population;
it does not establish profitable play, equilibrium behavior, or generalization
to entirely new players or sites.

The implementation was verified with 82 tests, including learning on separable
labels, illegal-action masking and gradients, split isolation, checkpoint
round trips, early stopping, and seeded CPU reproducibility. A CUDA training,
evaluation, and inference check also completed successfully. See
[tests/test_training.py](tests/test_training.py) for training-specific coverage.

## 12. Code reference

| File / entry point | Responsibility |
|---|---|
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
