# Historical design — superseded


The October project brief below is retained for context. Its CFR/self-play plan
and instructions against observed-action labels no longer describe the current
training objective. For the implemented pipeline and completed runs, use the
[current implementation guide](../DEEP_LEARNING_IMPLEMENTATION.md) and
[training/play workflow](TRAINING_AND_PLAY.md). The proposal below is preserved
as historical context, not a current requirements document.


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
