# PokerBot
This is the repo for my poker bot that I want to set up.

# __VERY IMPORTANT TO UNDERSTAND THAT THIS UNDERREPRESENTS EARLY FOLDERS, ONLY TRAINED ON SHOWDOWN HANDS__

## Current direction — supervised MLP imitation

We are building supervised examples that pair a player's pre-action information
with their observed action. The bundled Pluribus hands currently serve as
pipeline fixtures. The parser accepts human PHHS collections for the planned
training dataset; this pipeline does not filter labels by player name.

```text
PHH / PHHS → iter_hands (deduplicated) → generate_states → readable PokerState objects
PokerState objects → encode_states → numeric inputs and separate labels
encoded examples → supervised MLP → validation-selected checkpoint → legal action probabilities
```

The active workflow runs in memory; saving intermediate hands or states is
optional future work. See [src/README.md](src/README.md) for the preprocessing
interfaces, eligibility rules, output contract, and training usage.

Preprocessing now validates clockwise betting order, rejects logs ending with
an outstanding decision, and deduplicates source hands before emitting examples.
Duplicate provenance is retained; conflicting copies of a site hand stop the run.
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
python3 -m unittest discover -s tests -v
```

Train a discrete action policy on the human samples (PyTorch required):

```bash
.venv/bin/python -m pip install -r requirements-training.txt
PYTHONPATH=src .venv/bin/python src/training.py real_data/phh-dataset/data/human_hands \
  --output-dir data/training/run1 --skip-invalid
```

The training CLI defaults to ten-seat encoding, a 256/128-unit MLP, and at most
20 epochs. It uses approximately 80/10/10 train/validation/test splits, assigned
by a seeded hash of each deduplicated source hand. Every decision from a hand
stays in one split. Validation loss selects `best.pt` and triggers early stopping;
the selected model is then evaluated on test once. `report.json` records the
splits, skipped hands, epoch history, losses, accuracy, per-action metrics, and
confusion matrices. Choose a new output directory for each run. Generated runs
under `data/training/` are ignored by Git.

The three outputs are fold, check/call, and bet/raise. There is no bet-size
prediction or size loss; chip amounts remain useful input context. Illegal
actions receive zero probability during training, evaluation, and inference.
`load_policy(...).predict(state)` accepts an unlabelled `PokerState` and returns
action probabilities, or `None` if its rules-provided legal actions are empty.
See [training and inference details](src/README.md#training-and-inference).
For the network architecture, tensor shapes, loss, and weight updates, see
[Deep Learning Implementation](DEEP_LEARNING_IMPLEMENTATION.md).

Parsing requires Python 3.11+ (standard-library `tomllib`). Files may contain a
single hand or numbered TOML sections such as `[1]`, `[2]`, and so on. Fields can
appear in any order, with comments, multiline arrays, and either TOML quote style.
The content determines the format, so a collection also works with a `.phh` suffix.
Unsectioned concatenations with duplicate fields are rejected as invalid TOML.

```python
from parse_PHH import load_hands, parse_hand, parse_hands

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

`generate_states` uses `recover_hole_cards` from `src/prepare_hands.py` to recover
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
from preprocessing import iter_hands, encode_states
from generate_states import generate_states
from encoding_config import EncodingConfig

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
or resolve exceptional out-of-turn rulings. The separate `src/training.py`
implements supervised action imitation; it does not simulate poker games.

## Historical design — superseded by the supervised direction above

The October project brief below is retained for context. Its CFR/self-play plan
and instructions against observed-action labels no longer describe the current
training objective.


# Poker Strategy Model

**From PHH Records to Game-Theoretic Learning**

**Project Brief — October 18, 2026**

**Focus:** Parsing, state construction, target generation, and training.

---

## 1. Project Overview

### Objective

Develop a neural poker policy that returns a probability for each legal action given the acting player's information.

Historical Poker Hand History (PHH) files are used to reconstruct decision situations. They are **not** treated as demonstrations of optimal play.

| Input | Output | Not a Training Label |
|---|---|---|
| PHH-derived decision state | Probability distribution over legal actions | The action Pluribus actually took |

### System Architecture

```text
PHH Hand Files
    |
    v
parse_PHH.py
    |   Parse and normalize hand events
    v
state_dataclasses.py
    |   Define typed state and action records
    v
generate_states.py
    |   Produce decision-time snapshots
    v
Game Engine + Self-Play
    |   Generate counterfactual values / regrets
    v
Neural Strategy Learner
    |   Learn action probabilities
    v
Evaluation
    |   Test performance and strategy quality
```

**Note:** `state_dataclasses.py` defines the data structures used across the pipeline. It is not necessarily a separate execution stage.

### Core Design Rule

The historical Pluribus choice (fold, call, raise, or its amount) may be necessary to **replay** a hand, but it will **not** be the model's supervised target.

Training signals must come from a separate game-theoretic procedure.

---

## 2. PHH-to-Machine-Readable Data Pipeline

PHH files record game setup, card deals, and an ordered sequence of table/dealer events.

The pipeline reconstructs the game and captures the state **immediately before each player decision**.

### Existing Files

| File | Responsibility |
|---|---|
| `parse_PHH.py` | Read PHH fields and action notation; validate, normalize, and replay a hand into ordered events/state information. |
| `state_dataclasses.py` | Define typed containers such as `PokerState` and `ActionRecord`; maintain consistent seat ordering and field definitions. |
| `generate_states.py` | Bridge parsed hands to training inputs: step through the hand, take a snapshot for every eligible acting player, and serialize the decision records. |

### Example Decision Record

Illustrative schema, **not actual PHH data**:

```json
{
  "hand_id": "example_001",
  "decision_index": 7,
  "acting_seat": 2,
  "street": "flop",
  "hole_cards": ["As", "Qh"],
  "board": ["Kd", "7s", "2h"],
  "pot": 120,
  "stacks": [940, 880, 1000],
  "bets_to_call": 40,
  "prior_actions": ["..."],
  "legal_actions": ["fold", "call", "raise"],
  "legal_raise_bounds": [80, 880]
}
```

The actual implementation must define chip-unit conventions, whether raise amounts are **raise-to** totals, and how missing hole cards are represented.

### State Construction Requirements

- **Information safety:** Include only the acting player's known hole cards, public board, visible stacks, betting history, and other information legally available at that point. Do not leak opponents' unrevealed cards or future reveals.

- **Decision-based records:** Create one record for each eligible **acting-player decision**. A single hand may yield multiple records from different players' perspectives, but not a record for every non-acting seat at every step.

- **Unknown cards:** If a player's hole cards are not available in PHH, mark them as unknown, model a belief over hidden cards, or exclude that record from a training procedure requiring known private cards. Never fabricate observed cards.

- **Legal actions:** Represent legal-action masks, minimum/maximum raises, stack constraints, and the difference between check/call and bet/raise in a consistent way.

- **Reproducibility:** Retain source file, hand ID, decision index, acting seat, and schema version.

---

## 3. Learning Without Pluribus Action Labels

**Parsing alone cannot produce an equilibrium policy.**

A rules-accurate game environment and a strategy-learning procedure are required to evaluate decisions under hidden information.

### Proposed Research Direction: CFR-Style Self-Play

**Step 1 — Reconstruct or Simulate**

Initialize valid information states. Sample unseen cards and opponents' private information consistently with poker rules.

**Step 2 — Traverse Decisions**

Use self-play, sampled game-tree traversals, or rollouts over legal action and bet-size choices.

**Step 3 — Generate Training Signals**

Estimate counterfactual action values and regrets.

**Do not label examples with the historical Pluribus move.**

**Step 4 — Train the Networks**

Approximate regrets/advantages, derive policies using regret matching, and optionally train an average-policy network.

**Step 5 — Evaluate Independently**

Compare against heuristic policies and prior model checkpoints across different opponents, seats, stacks, table sizes, and random seeds.

### Nash Equilibrium: What We Are Approximating

Let:

- $I$ represent the information available to the acting player.
- $\pi(a \mid I)$ represent the probability of choosing legal action $a$.
- $u_i$ represent the expected payoff for player $i$.

A strategy profile $\pi^*$ is a Nash equilibrium if no player can improve expected payoff by changing only their own strategy while all others keep theirs fixed.

The Nash equilibrium condition is:

$$
u_i(\pi^*) \geq u_i(\pi_i',\pi_{-i}^*)
$$

For each player $i$ and any unilateral deviation $\pi_i'$.

### CFR and Regret Minimization

There is not a single, straightforward "Nash equation" to use as a per-state supervised loss.

Counterfactual Regret Minimization (CFR) instead iteratively estimates how much better each action would have performed compared with the current strategy.

These **regrets** can be used to update strategy probabilities.

Neural networks can approximate regrets or average strategies in large games.

### Guarantees and Limitations

**Two-player zero-sum games**

Under standard CFR assumptions, sufficiently low average regret leads to an approximate Nash equilibrium.

**Multiplayer games**

Low regret and strong self-play performance do **not**, in general, establish convergence to a Nash equilibrium.

Exploitability is also harder to measure.

**No-limit bet sizes**

A finite set of allowed bet sizes is an **action abstraction**, not the full no-limit game.

**PHH coverage**

PHH-derived states are valuable for validating parsing and studying realistic decision situations.

They do **not** contain the counterfactual payoffs needed for training. The simulator or learning procedure must generate those estimates.

---

## 4. Proposed Project Directory

The three Python files shown as **EXISTS** are the currently identified files.

All other modules and directories below are **proposals**, not implemented components.

```text
poker-model/
│
├── parse_PHH.py                   # EXISTS
├── state_dataclasses.py           # EXISTS
├── generate_states.py             # EXISTS
│
├── data/                          # PROPOSED
│   ├── raw/
│   │   └── phh/
│   │       └── Original PHH files
│   │
│   ├── interim/
│   │   └── parsed/
│   │       └── Normalized hand representations
│   │
│   └── processed/
│       └── states/
│           └── Serialized decision snapshots
│
├── simulator/                     # PROPOSED
│   ├── game_engine.py
│   ├── legal_actions.py
│   └── rollout.py
│
├── training/                      # PROPOSED
│   ├── build_targets.py
│   ├── models.py
│   ├── replay_buffer.py
│   └── train.py
│
├── evaluation/                    # PROPOSED
│   ├── baselines.py
│   └── evaluate_policy.py
│
├── tests/                         # PROPOSED
│
├── configs/                       # PROPOSED
│   └── default.yaml
│
├── requirements.txt               # PROPOSED
│
└── README.md                      # PROPOSED
```

### Directory Responsibilities

**`data/`**

Stores original PHH records, normalized hand representations, and generated decision snapshots.

**`simulator/`**

Contains the poker game environment used to generate additional gameplay and evaluate actions.

- `game_engine.py`: Rules, transitions, and payouts.
- `legal_actions.py`: Legal moves and bet-size rules.
- `rollout.py`: Sampled game continuations.

**`training/`**

Contains the strategy-learning system.

- `build_targets.py`: Generates regret or strategy targets.
- `models.py`: Defines neural networks.
- `replay_buffer.py`: Stores self-play experience.
- `train.py`: Runs the optimization loop.

**`evaluation/`**

Measures the trained policy's performance against reference agents and other checkpoints.

**`tests/`**

Validates parsing, poker rules, state generation, and training-system correctness.

### Interfaces Between Modules

| Interface | Contract |
|---|---|
| Parser → State Generator | Validated deterministic hand replay with normalized card, seat, and action events. |
| State Generator → Training | Player-specific decision record, legal-action mask, metadata, and stable schema version. No observed-action target. |
| Simulator → Training | Counterfactual value/regret estimates and sampled strategies over legal action and bet-size choices. |

### Data Class Consideration

If `TargetAction` currently stores the observed next action, consider renaming it to `ObservedAction` and using it strictly for replay or debugging.

Actual training targets should be represented separately as regret vectors or probability distributions.

---

## 5. Implementation Roadmap

Complete and test the input pipeline before building a large neural learner.

Validate game-theoretic learning in a small, tractable poker game before moving to multiplayer no-limit hold'em.

### M1 — PHH Parsing

**Deliverable:** Canonical hand representation.

**Definition of Done:**

- PHH files parse reliably.
- Stack and pot transitions are correct.
- Malformed inputs are rejected with clear errors.
- Tests confirm the validity of reconstructed hands.

### M2 — Decision States

**Deliverable:** Dataset of acting-player snapshots.

**Definition of Done:**

- Correct acting seat and street.
- Correct legal actions.
- No hidden-information leakage.
- Stable serialization and consistent field definitions.

### M3 — Simulation

**Deliverable:** Small rules-accurate game engine.

**Definition of Done:**

- Reproducible rollouts.
- Correct terminal payouts.
- Correct betting transitions.
- Support for all-ins and side pots.
- Unit tests covering game rules.

### M4 — Strategy Learning

**Deliverable:** CFR-style baseline and neural extension.

**Definition of Done:**

- Training targets originate from self-play/regret estimates.
- Pluribus actions are not used as target labels.
- Regret and policy diagnostics are tracked.
- Neural models can generate action distributions.

### M5 — Evaluation

**Deliverable:** Held-out matches and benchmarks.

**Definition of Done:**

- Evaluate across seats, seeds, stacks, and opponents.
- Compare with baseline strategies.
- Report uncertainty and limitations.
- Measure performance through actual game outcomes.

---

## 6. Quality Checks Before Training

### Replay Correctness

Verify:

- Final chip balances
- Fold wins
- Showdowns
- All-in behavior
- Side pots
- Raise-to semantics

### Information Integrity

Decision records must never contain another player's private cards or future information unavailable at decision time.

### Dataset Splitting

Split by complete hand, not by individual decision row.

This prevents related snapshots from leaking between training and evaluation datasets.

### Coverage Metrics

Track decision counts by:

- Street
- Table size
- Stack depth
- Legal action type
- Percentage with known acting-player hole cards

---

## 7. Open Research Decisions

| Decision | Current Direction |
|---|---|
| Starting game | Test CFR on Kuhn or Leduc poker, then scale toward hold'em and multiway games. |
| Learning algorithm | Compare sampled CFR / Deep CFR-style approaches against simpler baselines. |
| Bet abstraction | Start with fold/check/call and a documented finite collection of legal bet/raise sizes. |
| How PHH is used | Parsing tests, realistic state coverage, and possibly starting-state sampling; not behavior cloning of Pluribus moves. |

---

## 8. Glossary

| Term | Meaning |
|---|---|
| PHH | Poker Hand History: machine-readable record of setup, deals, and actions. |
| Decision snapshot | Data visible to the acting player immediately before making a decision. |
| Information set | The histories a player cannot distinguish based on what they observe. |
| Policy / strategy | Probability distribution over available legal actions. |
| Counterfactual value | Estimated action payoff considering possible hidden information and other players' behavior. |
| Regret | Estimated value of choosing a particular action rather than following the current strategy. |
| Self-play | Training games involving the agent, earlier checkpoints, or other training policies. |
| Action abstraction | Reduced menu of actions or bet sizes used to make computation tractable. |

---

## 9. References

### PHH Format

[Poker Hand History Specification](https://phh.readthedocs.io/)

Documentation covering PHH fields, notation, and hand structure.

### PokerKit

[PokerKit Documentation](https://pokerkit.readthedocs.io/)

Poker rules, state management, and hand-history support.

### Deep Counterfactual Regret Minimization

Brown, Lerer, Gross, and Sandholm (2019).

*Deep Counterfactual Regret Minimization*, ICML.

[PMLR Research Paper](https://proceedings.mlr.press/v97/brown19b.html)

---

## Team Summary

**Parsing is not learning.**

The existing files are intended to turn PHH histories into correct, player-specific decision inputs.

A future simulation and self-play learning system will produce regret estimates or strategy targets independently of the recorded Pluribus actions.

The trained network will output probabilities over legal actions and be tested using actual poker outcomes and appropriate game-theoretic diagnostics.

> **Project Status:** This document describes the planned architecture based on the existing filenames and stated goals. It is not a code audit, and proposed components have not been verified as implemented.
