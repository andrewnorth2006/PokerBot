# `generate_states.py`

## Purpose

`generate_states.py` converts one parsed poker hand into a sequence of `PokerState` training examples.

The PHH parser tells us **what happened during the hand**. `GameState` reconstructs **what the table currently looks like**. `generate_states.py` walks through the actions chronologically and captures a frozen snapshot immediately before each eligible player decision.

Conceptually:

```text
PHH file
   ↓
parse_PHH.py
   ↓
Parsed hand dictionary
   ↓
GameState.from_hand()
   ↓
Replay actions one at a time
   ↓
Snapshot state before eligible decisions
   ↓
list[PokerState]
```

---

## Main Responsibility

For every action in the hand:

```text
1. Parse the raw PHH action.
2. Look at the CURRENT GameState.
3. Determine whether this action should become a training example.
4. If yes:
       create PokerState from the current state
       use the upcoming action as the target
5. Apply the action to GameState.
6. Continue to the next action.
```

The ordering is critical.

We always create the training example **before** applying the target action.

Correct:

```text
Current state
     ↓
Player is about to act
     ↓
Create PokerState
     ↓
Store upcoming action as target
     ↓
Apply action
     ↓
Continue
```

Incorrect:

```text
Apply action
     ↓
Create PokerState
```

The incorrect version would leak information about the target into the model input.

---

## Input

`generate_states()` receives the dictionary produced by `parse_PHH.py`.

Example:

```python
hand = {
    "metadata": {...},

    "players": [
        "MrWhite",
        "Gogo",
        "Budd",
        "Eddie",
        "Bill",
        "Pluribus"
    ],

    "starting_stacks": [...],

    "blinds_or_straddles": [...],
    "antes": [...],

    "actions": [
        "d dh p1 AsKh",
        "p3 f",
        "p4 cbr 250",
        "p5 cc",
        ...
    ],

    "finishing_stacks": [...]
}
```

The exact parsed schema can change, but `generate_states.py` should not need to understand the original PHH file layout. That is the parser's responsibility.

---

## Output

The output should be:

```python
list[PokerState]
```

For example:

```python
[
    PokerState(...),
    PokerState(...),
    PokerState(...),
]
```

Each `PokerState` represents **one player decision**.

A single poker hand may therefore create many training examples.

Example:

```text
Hand #100

p1 raises     → PokerState #1
p2 folds      → PokerState #2
p3 calls      → PokerState #3
p4 folds      → PokerState #4
p5 calls      → PokerState #5
p6 raises     → PokerState #6
...
```

However, we should only create strategy-model examples when the acting player's required private information, especially their hole cards, is known.

Unknown-hole-card player actions still need to be applied to `GameState`, even when they don't create a training example.

---

## Main Function

The main entry point should be:

```python
def generate_states(hand: dict) -> list[PokerState]:
    pass
```

Its high-level structure should eventually look roughly like:

```python
def generate_states(hand: dict) -> list[PokerState]:

    states = []

    game_state = GameState.from_hand(hand)

    decision_index = 0

    for raw_action in hand["actions"]:

        action = parse_action(raw_action)

        if is_training_decision(game_state, action):

            poker_state = create_poker_state(
                hand=hand,
                game_state=game_state,
                action=action,
                decision_index=decision_index
            )

            states.append(poker_state)

            decision_index += 1

        game_state.apply_action(action)

    return states
```

The important point is that `generate_states()` itself should remain relatively simple.

---

## `parse_action()`

Purpose:

> Convert one raw PHH action string into a predictable internal format.

Example:

```text
p3 cbr 600
```

could become:

```python
{
    "type": "player",
    "player": 2,
    "action": "cbr",
    "amount": 600,
    "cards": []
}
```

Dealer action:

```text
d db Ah7c2s
```

might become:

```python
{
    "type": "dealer",
    "player": None,
    "action": "db",
    "amount": 0,
    "cards": ["Ah", "7c", "2s"]
}
```

`parse_action()` should primarily understand **PHH syntax**.

It should not need to modify the poker table.

---

## `GameState`

`generate_states.py` uses `GameState`, but should not duplicate its functionality.

`GameState` handles things like:

```text
current stacks
current pot
current street bets
board
street
active/folded players
hole cards
action history
```

And:

```python
game_state.apply_action(action)
```

should handle modifying those values.

For example:

```text
p3 cbr 600
```

may cause:

```text
p3 stack decreases
pot increases
p3 current bet changes
action history updated
```

`generate_states.py` should not contain that accounting logic.

---

## `is_training_decision()`

Purpose:

> Decide whether the upcoming action should produce a `PokerState`.

For example:

```python
def is_training_decision(
    game_state: GameState,
    action: dict
) -> bool:
    pass
```

Dealer actions should return:

```python
False
```

because dealing cards is not a player decision.

Player actions may return `True` if we have enough information to train from them.

One important check will likely be:

```python
player in game_state.hole_cards
```

because the strategy model needs to know the acting player's private cards.

So:

```text
p3 action
hole cards known
    → create training example

p4 action
hole cards unknown
    → don't create example
    → still apply action to GameState
```

This lets us extract decisions from **any player whose cards are known**, rather than hardcoding everything around Pluribus.

---

## `create_poker_state()`

Purpose:

> Copy the current mutable `GameState` into a frozen `PokerState`.

Example signature:

```python
def create_poker_state(
    hand: dict,
    game_state: GameState,
    action: dict,
    decision_index: int
) -> PokerState:
    pass
```

This function should fill:

```python
PokerState(
    metadata=...,
    decision_index=...,

    player=...,
    position=...,

    hole_cards=...,
    board=...,
    street=...,

    pot=...,
    stacks=...,

    bets=...,
    to_call=...,

    active_players=...,

    action_history=...,
    legal_actions=...,

    target=...
)
```

The values must describe the game **before `action` occurs**.

---

## Copy Mutable Values

This is very important.

`GameState` changes throughout the hand. `PokerState` must not change afterward.

So don't do:

```python
stacks=game_state.stacks
```

Do:

```python
stacks=game_state.stacks.copy()
```

Same idea for:

```python
board=game_state.board.copy()
bets=game_state.bets.copy()
active_players=game_state.active_players.copy()
action_history=game_state.action_history.copy()
```

Otherwise several training examples could accidentally reference the same lists.

For example:

```text
State #1 stacks ─┐
State #2 stacks ─┼── same list object
State #3 stacks ─┘
```

Then replaying later actions could corrupt earlier states.

We want:

```text
State #1 → independent snapshot
State #2 → independent snapshot
State #3 → independent snapshot
```

---

## Target Action

The upcoming action becomes the label.

For example, suppose the current state is:

```text
pot = 800
p3 needs 200 to call
board = Ah 7c 2s
```

and the next PHH action is:

```text
p3 cbr 900
```

The `PokerState` represents:

```text
INPUT

pot = 800
to_call = 200
board = Ah 7c 2s
stacks = [...]
bets = [...]
history = [...]
...
```

while:

```python
target = TargetAction(
    action="cbr",
    amount=...
)
```

represents what the player actually chose.

Later we may resolve `cbr` into:

```text
bet
raise
```

and `cc` into:

```text
check
call
```

but we don't need to solve every final training-label decision inside the initial replay implementation.

---

## Decision Index

`decision_index` identifies the generated examples within a hand.

Example:

```text
Hand abc123

decision_index = 0
decision_index = 1
decision_index = 2
decision_index = 3
```

It is primarily useful for debugging.

If a generated example is wrong, we can trace:

```text
hand_id = abc123
decision_index = 2
```

back to the original hand.

---

## Player Identity

Internally, continue using player array indices:

```text
p1 → 0
p2 → 1
p3 → 2
p4 → 3
p5 → 4
p6 → 5
```

So:

```python
PokerState.player = 2
```

means the third player in that hand's player ordering.

Do not make the strategy representation depend on names such as:

```text
MrWhite
Pluribus
Bill
```

Names can remain in metadata/debugging information if useful.

---

## Position

Eventually:

```python
position
```

should describe the acting player's table position, such as:

```text
BTN
SB
BB
UTG
...
```

But position calculation can be implemented separately.

For the first working version of `generate_states.py`, it is acceptable to leave position incomplete while validating the hand replay.

---

## Legal Actions

Eventually each state should contain:

```python
legal_actions
```

For example:

```python
["fold", "call", "raise"]
```

or:

```python
["check", "bet"]
```

This should be calculated from `GameState`.

Again, this does not have to be solved before basic state generation works.

---

## What Should NOT Happen in `generate_states.py`

This file should **not** handle ML preprocessing.

Do not normalize:

```text
stacks → big blinds
pot → big blinds
bets → percentages
cards → one-hot vectors
actions → tensor IDs
```

here.

Keep raw poker values.

The later pipeline should be:

```text
generate_states.py
        ↓
raw PokerState
        ↓
encoder / preprocessing
        ↓
normalized numerical representation
        ↓
PyTorch tensors
        ↓
model
```

---

## First Milestone

Before processing the entire Pluribus dataset, `generate_states.py` should successfully process **one hand**.

For each decision, print something like:

```text
-----------------------------
Decision 3

Player: 5
Street: flop
Hole cards: ['As', 'Kh']
Board: ['7c', '2s', 'Jh']

Pot: 850
Bets: [0, 200, 0, 200, 0, 0]
Stacks: [...]

To call: 200

Previous actions:
...

Target:
cbr 600
-----------------------------
```

Then manually compare that state against the original PHH hand.

Only after we're confident that:

```text
pot
stacks
bets
cards
street
player status
action history
target
```

are all correct should we run the generator across thousands of hands.

---

## File Responsibility Summary

```text
parse_PHH.py
    PHH → parsed hand

state_dataclasses.py
    structures + GameState mechanics

generate_states.py
    replay hand and capture decision snapshots

encoder.py          ← later
    PokerState → normalized model input

dataset.py          ← later
    load examples for training
```

`generate_states.py` does not play poker and does not train the model. It coordinates the replay and records what the table looked like whenever a trainable decision occurred.
