# PokerBot: Behavioral Human Modeling Spec

Status: DRAFT for team review. Written against branch `max` at commit 6250b34, then updated after the baseline cleanup commits (hygiene, parser key rename, `main.py`), the merge of `origin/main` (PR #6, `generate_states.py`) and the hole-card leak fix.
Replaces the scope in the README (CFR, Deep CFR, simulator, milestones M1 to M5).

Reading time: about 15 minutes in full. Section 10 lists the decisions we need from you. Short on time: read sections 1, 2, the table in 8, and 10.

---

## 1. Summary

We build a supervised model that predicts **what a human poker player actually did** at a decision point.

- **Input:** a no-limit hold'em game state seen by one player right before they act: their two hole cards, the board, stacks, pot, amount to call, position, and the betting so far.
- **Output:** a probability for each legal action (fold, check/call, bet/raise), masked so illegal actions get probability 0.
- **Data:** PHH hand histories. Only decisions by humans whose own cards are known are used. Pluribus's own moves are never labels.
- **Demo:** a script that takes one state, prints the action probabilities, and shows a table of held-out accuracy and log loss for our model versus two baselines (uniform over legal actions, most frequent legal action).

A good result is "clearly beats both baselines on hands the model never saw." We are not claiming it plays well. Human actions are noisy, so we do not expect high accuracy.

---

## 2. Pipeline

```mermaid
flowchart LR
  A[PHH files<br/>.phh and .phhs] --> B[parser<br/>parse_PHH.py]
  B --> C[hand dict]
  C --> V[validate_hand<br/>chips conserved]
  V --> D[generate_states.py]
  D --> E[PokerState<br/>decision snapshots]
  E --> F[state_to_numeric.py]
  F --> G[features + legal mask + label]
  G --> H[split by hand<br/>train / val / test]
  H --> I[model]
  I --> J[evaluation<br/>vs baselines]
```

Text version: `PHH file -> parse -> hand dict -> validate -> generate_states -> PokerState list -> encode -> (X, mask, y) -> split by hand -> train -> evaluate`.

One rule to remember: a snapshot is taken **before** the action is applied, and the action becomes the label. The label must never be visible in the features.

---

## 3. What exists today (verified in code)

I ran the current code on real PHH files to check the earlier research. Findings below are as of the original check; the **Status** column says what has changed since.

| # | Finding | Where | Status |
|---|---|---|---|
| 1 | The parser reads fields by line number (`split_data[8]`, `[9]`, ...). It happens to work on Pluribus files, which have a fixed layout. It crashes on `antonius-blom-2009.phh` (double-quoted values: `invalid literal for int(): '"PO"'`). | `src/parse_PHH.py` | open (WP1) |
| 2 | PHH files are valid TOML. Python 3.11+ `tomllib.loads` parsed a Pluribus file, the Antonius file with comments, and a multi-hand `.phhs` file with no custom code. This replaces fragile line parsing. | checked locally | info |
| 3 | Human data (HandHQ, ~21.6M hands in the dataset) is stored as **`.phhs` files holding many hands** (`[1]`, `[2]`, ...). The parser handles one hand per file. | `parse_hand` | open (WP1) |
| 4 | HandHQ chip amounts are **floats** (`0.25`, `1.75`). `int(...)` fails on them. HandHQ has `winnings`, not `finishing_stacks`, plus `venue`, `time`, `seats`, `table`. Time values come back from TOML as `datetime.time`, which `save_hand` cannot write as JSON. | `parse_hand`, `save_hand` | open (WP1) |
| 5 | The parser outputs the key `blinds`; `GameState.from_hand` and `_derive_*` read `blinds_or_straddles`. Running `generate_states` on a parsed Pluribus hand raises `KeyError: 'blinds_or_straddles'`. | `generate_states.py`, `state_dataclasses.py` | **fixed**: the parser now outputs `blinds_or_straddles`; `generate_states.py` also accepts both spellings |
| 6 | `parse_action("d db Kd7s2h")` returns only `['Kd','7s']` (loop uses `len(action_list)` instead of the card string length). `parse_action("p1 cc")` never sets the action (`==` instead of `=`). Defaults are Python types (`int`, `str`), not values, so a fold's `TargetAction.amount` becomes the class `int`. | `generate_states.py` | **fixed** (PR #6: `cards`, `cc`, defaults, `p10+`) |
| 7 | **Leak:** `create_poker_state` passes `game_state.hole_cards.copy()`, a dict of every player's cards, into `PokerState.hole_cards`, which is typed as the hero's `list[str]`. It must be only the acting player's two cards. | `generate_states.py` | **fixed**: `create_poker_state` now stores only the acting player's two cards as a list; `GameState.hole_cards` stays the per-seat dict. A test for it is still WP3 |
| 8 | Hidden cards appear as `'d dh p1 ????'`. Today that parses to cards `['??','??']` and would count as "known". Showdown reveals appear as `'p1 sm 7d6d'` (or `'p4 sm'` with no cards when mucked). Neither is handled. | `parse_action` | partly fixed (PR #6: `sm` cards parsed); `????` still counts as known; WP3 |
| 9 | `ActionRecord` has no `street` field, but the encoder's `encode_history` raises if a record has no street. Any state with a non-empty history will fail to encode. | `state_dataclasses.py`, `state_to_numeric.py` | open (WP3 + WP4) |
| 10 | `PokerState.metadata` defaults to `None` and `create_poker_state` never sets it, so `hand_id` is lost. The encoder needs `big_blind` as a separate argument that nothing supplies. | both | partly fixed (PR #6: `metadata` copied from the hand); `big_blind` still missing |
| 11 | `is_training_player` is a stub (`pass`). No Pluribus handling exists. `validate_hand` is a stub. | both | partly: `is_training_player` only checks that cards were dealt, no Pluribus filter; `validate_hand` still a stub |
| 12 | The encoder is mostly implemented (merged Nov 11), though its docstring still says unfinished. It encodes **544 features** with default settings. It has never been run on real `PokerState`s. | `src/encoder/` | open (WP4) |
| 13 | `real_data/phh-dataset` is recorded as a **gitlink** (mode 160000, commit `e47fbd5`) but there is **no `.gitmodules` file**. `git submodule update --init` will fail with no URL. Upstream is `https://github.com/uoftcprg/phh-dataset`. The folder is empty locally. | repo root | **fixed**: `.gitmodules` added (shallow, pinned `e47fbd5`); see 10.7 for sparse checkout |
| 14 | `.venv/` and `__pycache__/*.pyc` are tracked in git. `main.py` hardcodes `/home/anorth/.hermes/...`. There is no `tests/`, no `requirements.txt`. | repo root | **fixed**: `.venv` and `.pyc` untracked and ignored, `main.py` takes a path argument; still no `tests/` or `requirements.txt` (WP0) |
| 15 | PHH hole cards for humans are hidden except at showdown (HandHQ). Pluribus-session files and the WSOP 2023 hands show **all** players' cards. | dataset samples | info |

Dataset measurements (shallow submodule at `e47fbd5`, measured by checking it out on a large disk): 10,000 Pluribus `.phh` files, 83 WSOP files, 5 top-level example files and 21,782 HandHQ `.phhs` files in 27 site/stake folders (one sampled file holds 995 hands). Current parser plus `generate_states` on these files: Pluribus 9,992 of 10,000 run cleanly (91,238 states, Pluribus's own seat not yet filtered; the 8 failures are float finishing stacks such as `9950.0`), WSOP 0 of 83, the top-level examples 0 of 5 (quoted values) and HandHQ 0 of 20 sampled (`false` where an int is expected). That is the scope of WP1. Per-source decision counts below are still estimates until WP5 measures them.

---

## 4. Data contracts

Conventions used everywhere:
- Seats are **0-based** internally (`p1` in PHH is seat 0). All per-seat lists use PHH order (`players[i]` matches `starting_stacks[i]`).
- Chips are `float` in the dicts (HandHQ has cents). The encoder divides by the big blind, so models see big blinds, not raw chips.
- Cards are 2-character strings (`"Ah"`, rank `23456789TJQKA`, suit `cdhs`). A single `d db` action with several cards is split into 2-character cards in chronological order.
- Metadata (team decision) = identifier info, never used as a feature. Game info = blinds, antes, stacks, players, actions, cards, board.

### 4.1 Parsed hand dict (parser output)

```python
hand = {
  # identifiers: NOT features
  "metadata": {
    "hand_id": "pluribus/30/0.phh",        # str, unique. For .phhs: "<path>#<section>"
    "source_file": "data/pluribus/30/0.phh",
    "source": "pluribus" | "handhq" | "wsop" | "other",   # derived from path
    "variant": "NT",                        # str; only "NT" (no-limit hold'em) is used
    "extra": {...}                          # every other non-game field as str/num:
                                            # hand, venue, table, seats, time, day, month,
                                            # year, event, author, currency_symbol, ...
  },
  # game info
  "antes": [float, ...],                    # len n
  "blinds_or_straddles": [float, ...],      # len n  (PHH name kept, replaces "blinds")
  "min_bet": float,                         # PHH min bet; equals the big blind in sampled files
  "starting_stacks": [float, ...],          # len n
  "players": [str, ...],                    # len n; names only used for the Pluribus filter
  "actions": [str, ...],                    # raw PHH action strings, in order
  "finishing_stacks": [float, ...] | None,  # Pluribus, WSOP
  "winnings": [float, ...] | None,          # HandHQ
  # derived by the parser from `actions` so downstream code does not re-scan
  "board": [str, ...],                      # flat, chronological, 2-char cards (0, 3, 4 or 5)
  "hole_cards": [[str, str] | None, ...],   # len n; None when never shown ("????" or no reveal)
}
```

What changes versus today:
- `blinds` becomes `blinds_or_straddles` (already done in the parser).
- `metadata` loses `num_players` and `min_bet`. `num_players` is `len(players)`; `min_bet` moves to the top level as game info.
- `hole_cards` becomes a per-seat list (today it is a list of concatenated strings in deal order, with `"????"` entries). It also includes cards revealed by `sm` actions.
- `board` becomes a flat list of 2-char cards (today a list of strings like `"7d5h9d"`).
- Chips become floats. All values must be JSON-safe (convert `datetime.time` to `str`).
- Parse with `tomllib` (or pokerkit, see 10.3). Fields are looked up by name, so field order and extra fields no longer matter. One `.phhs` file yields many hands.

### 4.2 Parsed action (inside `generate_states`)

Keep today's shape, fix the defaults to real values and add `sm`:

```python
{"type": "d"|"p", "action": "db"|"dh"|"cbr"|"cc"|"f"|"sm",
 "player": int | None,       # 0-based; None for board deals
 "amount": float | None,     # cbr only: raise-to total for this street (PHH convention)
 "cards": list[str]}         # [] when none
```
`player` parsing must handle `p10` and above (today it reads only the last digit).

### 4.3 `PokerState` (generate_states output)

```python
@dataclass
class ActionRecord:
    player: int
    action: str        # "f" | "cc" | "cbr"
    amount: float      # chips ADDED by this action (increment)
    street: str        # NEW: "preflop" | "flop" | "turn" | "river"

@dataclass
class PokerState:
    decision_index: int         # order among kept decisions in this hand
    player: int                 # acting seat (hero), 0-based
    offset_from_button: int     # 0 = button; seat n-1 is the button in PHH
    position: str               # "BTN" | "SB" | "BB" | "UTG" | "UTG + k" (readable only)
    hole_cards: list[str]       # EXACTLY the hero's 2 cards, never a dict, never others'
    board: list[str]
    street: str
    pot: float                  # includes antes, blinds, all chips already committed
    stacks: list[float]         # per seat, remaining chips before this action
    bets: list[float]           # per seat, chips put in on THIS street so far
    to_call: float
    active_players: list[bool]  # False once folded
    big_blind: float            # NEW: = hand["min_bet"]
    action_history: list[ActionRecord] = field(default_factory=list)
    legal_actions: list[str] = field(default_factory=list)      # subset of ACTION_ORDER
    target: TargetAction | None = None                          # the label, NOT a feature
    metadata: dict = field(default_factory=dict)                # hand_id, source, player_name, ...
```

`TargetAction.amount` is the **raise-to total** for the street (PHH convention) and is `None` for `f` and `cc`. `ActionRecord.amount` is **chips added**. Both are documented in the dataclass. `GameState.hole_cards` goes away (hero cards come from `hand["hole_cards"][seat]`).

Legal actions (v1): `cc` always. `f` only if `to_call > 0`. `cbr` only if `stack > to_call` and at least one other active player has chips left. Check and call are one class.

### 4.4 `NumericPokerState` and the feature vector

Keep the existing dataclasses in `numeric_dataclasses.py`. The vector is hero-relative (hero seat first, then clockwise). Default `max_players = 6`, `history_length = 20`: **544 features**.

| Block | Size | Notes |
|---|---|---|
| hero cards | 52 | multi-hot, index = rank*4 + suit (`2c`=0, `As`=51) |
| flop / turn / river cards | 52 + 52 + 52 | unreached streets are zeros |
| street | 4 | one-hot |
| position | 6 | one-hot of `offset_from_button` |
| players | 24 | stacks (BB), street bets (BB), active flag, seat present flag; 6 each |
| pot, to_call | 2 | in big blinds |
| history | 20 x 15 = 300 | per slot: actor (6), action (3), street (4), chips added in BB (1), present (1); oldest first, left padded |

Also carried, not fed to the model: `legal_action_mask` (bool, one per class), `metadata`, `encoding_version`.

Open sizing question: `MAX_PLAYERS = 6` drops hands with 7 to 9 seats (HandHQ has them). Either skip them (v1) or raise it (see 10.5).

### 4.5 Labels

**v1 (ship first): 3 classes**, order `("f", "cc", "cbr")` as already in the encoder. `y` is the class index. Raise amounts are ignored in v1.

**v2 (stretch): size buckets.** Replace `cbr` with a few size classes so we can predict "how much." Proposed, based on the raise's chips added beyond the call, divided by the pot after calling (`r`):

| Class | Meaning |
|---|---|
| 0 | fold |
| 1 | check/call |
| 2 | raise, `r` <= 0.5 pot |
| 3 | raise, 0.5 < `r` <= 1.0 pot |
| 4 | raise, `r` > 1.0 pot, not all-in |
| 5 | all-in (raise-to uses the whole stack) |

Buckets need a per-class legality rule (min-raise and stack limits). That needs the last raise size, which `GameState` does not track yet. Therefore v2 depends on 10.2 (min_bet) being resolved and is not in v1.

**Rule:** the label must be legal under the mask. If not, drop the decision and count it. (HandHQ sample hand 2 shows `p2 f` apparently with nothing to call, so this does occur.) An illegal label would make the masked loss infinite.

### 4.6 Stored dataset

`data/processed/{train,val,test}.npz` with arrays `X` float32 `[N, 544]`, `mask` bool `[N, C]`, `y` int64 `[N]`, plus `hand_id`, `source`, `street` string arrays, and `encoding_version` / config in a sidecar `meta.json`. `data/` stays out of git.

---

## 5. Data rules

**Included hands:** `variant == "NT"`, parses cleanly, passes `validate_hand`, at most `MAX_PLAYERS` seats. Everything skipped is counted by reason and printed.

**Included decisions** (all must hold):
1. The acting seat is not Pluribus.
2. The acting player's 2 hole cards are known (not `????`, not unrevealed).
3. The player is not already all-in (nobody acts when all-in).
4. The label is in the legal mask.

All actions, including Pluribus's and players with unknown cards, are still **applied** to the game state so the replay stays correct.

**Pluribus:** identify by `players[seat] == "Pluribus"` (exact match, tested). Its decisions are never labels. Humans in the same hands are kept as labels. The Pluribus files show all six players' cards, with five human pros and one bot per hand, so they are our best source of human decisions with complete information. Open: what "obscure" meant to the team, and whether the `b` folders (`100b`, `101b`, ...) have a different human/bot mix. I could not confirm that from the dataset docs, so check before trusting the names (10.1).

**Known biases** (put these in the final write-up):
- **Showdown bias in HandHQ.** Cards are only shown by players who reached showdown, and a player who reached showdown never folded. So HandHQ-derived labels contain almost **no folds** by construction, and over-represent calls and raises. A model trained on it alone will rarely predict fold.
- **Elite-opponent bias in Pluribus files.** The humans are strong pros playing against a bot, in 6-max, 100-big-blind stacks. This does not match the HandHQ low-to-mid stakes population.
- **WSOP 2023** is only 83 televised hands. Useful for tests, too small to train on.
- **Position/seat conventions.** PHH assumes the last seat is the button. For heads-up, HandHQ sample hand 2 shows `p2` acting first preflop while `blinds_or_straddles = [0.25, 0.5]`, which does not match the current 2-player branch of `_derive_player_position`. Derive who acts first by replay and test heads-up explicitly.
- Per-source and per-street label counts are reported in WP5 so the bias is visible.

**Splitting:** split by **hand**, never by decision. `bucket = hash(hand_id) % 100`: under 80 train, 80 to 89 val, 90 and up test. Use a stable hash (for example `hashlib.sha1`, not Python's `hash`) so everyone gets the same split. The test set is touched only for the final report. Stretch: also hold out whole Pluribus session folders, since hands within a session share players.

---

## 6. Model, training, evaluation

**Models (in order):**
1. Baselines (no learning): **uniform over legal actions**, and **most frequent action among legal actions** (frequency from train only; optionally per street).
2. **Multinomial logistic regression** on the 544 features with legal-action masking. Quick, and tells us how much signal is in the features.
3. **Small MLP:** `544 -> 256 -> 128 -> C`, ReLU, dropout 0.1 (about 175k parameters). Masking: `logits.masked_fill(~mask, -1e9)` then cross entropy. AdamW, learning rate 1e-3, batch 512, early stopping on validation log loss, 3 random seeds.

**Metrics** (all on the test split, mean and spread over seeds):
- Log loss (negative log likelihood of the human's action). Primary.
- Top-1 accuracy.
- Breakdown by street and by source (pluribus / handhq / wsop), plus per-class recall (watch whether fold is ever predicted).
- A plain confusion matrix.

**Hardware:** a laptop CPU is enough. The data is a few hundred thousand rows at most, the model is tiny, and training takes minutes. No GPU is needed. Use Python 3.12 (the repo `.venv` is 3.12; the system Python here is 3.15, which may lack PyTorch wheels). Dependencies: `numpy`, `torch` (or `scikit-learn` for logistic regression), `pytest`, optionally `pokerkit`. Add `requirements.txt`.

**Size estimate:** the Pluribus files should give on the order of 50k to 100k human decisions (10,000 hands, five humans, a few actions each). This is a guess; WP5 reports the real number.

---

## 7. Testing and the end-to-end harness

Everything lives in `tests/` (pytest). Fast tests run on every change; slow tests are marked `slow` and need the dataset.

**Unit tests per stage**
- Parser: one fixture per file style (Pluribus `.phh`, Antonius-style with comments and double quotes, HandHQ `.phhs` with floats and `????`, WSOP). Checks field names, types, `hole_cards` per seat, `board` split into 2-char cards, JSON-serializable output.
- `parse_action`: every action kind, including `d db Kd7s2h` (3 cards), `p1 cc`, `p10 f`, `p4 sm` (no cards), `p2 sm 7d6d`, `d dh p1 ????`.
- `generate_states`: hand-written expected snapshots for a short hand (pot, stacks, to_call, legal actions, history, label). Checks that `state.hole_cards` has exactly the hero's cards, and that no other seat's cards appear anywhere in the object.
- Pluribus filter: a hand where `players[5] == "Pluribus"` yields no state for seat 5 but still yields the others.
- Encoder: output length is 544, card indices (`2c`=0, `As`=51), seat rotation, padding, and that changing `target` does not change `features`.
- Split: same `hand_id` always lands in the same split; no `hand_id` in two splits.

**Parse-all-files test (slow).** Walk every `.phh` and `.phhs` under the dataset path (env var `PHH_DATA`, skipped if absent). Assert: no unhandled exceptions; each skipped hand has a recorded reason; the skip rate is printed and below a threshold we agree on.

**Consistency check (`validate_hand`).** Replay the hand with our `GameState` and compare to the file:
- Pluribus and WSOP: `finishing_stacks[i]` equals replayed final stack, and total chips are conserved (sum of starting = sum of finishing).
- HandHQ: only `winnings` is given, and its exact meaning (and rake) is unverified. Check total committed chips against `winnings` best-effort and report mismatches; do not block on them until we understand it.
- Option: replay with `pokerkit` as the independent referee (see 10.3).

**End-to-end smoke test.** A tiny fixture set in `tests/fixtures/` (about 10 hands: Pluribus, WSOP-style, HandHQ-style with and without showdown, heads-up, an all-in, a 6-player). One command runs parse -> validate -> states -> encode -> split -> train 2 epochs -> evaluate and asserts: runs under a minute, finite loss, test log loss below uniform baseline on the fixtures' own training set (it should memorize), outputs have the right shape and sum to 1 over legal actions. This is issue #2 ("e2e testing after training"), but we build it **early** so every work package can run it.

---

## 8. Work packages

Sizes: S under half a day, M about a day, L two or more days. Suggested owners come from who wrote the related code (git history). Adjust freely.

| ID | Title | Size | Depends on | Existing issue |
|---|---|---|---|---|
| WP0 | Repo hygiene, dataset submodule, test scaffolding | S | none | none |
| WP1 | Flexible PHH parser (`.phh` and `.phhs`, TOML, floats) | M | WP0 | task 3 (no issue) |
| WP2 | `validate_hand` and parse-all-files report | M | WP1 | task 3 (no issue) |
| WP3 | Fix and harden `generate_states` (leak, Pluribus filter, showdown cards) | L | contract in section 4 (WP1 output for integration) | task 1 (no issue) |
| WP4 | Finish the encoder and wire it to `PokerState` | M | contract in section 4 (WP3 for integration) | #3 |
| WP5 | Dataset builder: filter, encode, split by hand, coverage report | M | WP1, WP3, WP4 | #5 |
| WP6 | Fixtures and end-to-end smoke harness | M | contract in section 4 | #2 |
| WP7 | Baselines and metrics | S | WP5 shape (use the section 4.6 format first) | #4 (part) |
| WP8 | Model and training script (logistic regression, MLP) | M | WP5 (can start on random data) | #4 |
| WP9 | README rewrite and demo script | S | WP8 | none |

### WP0: Repo hygiene, dataset submodule, test scaffolding (S)
- **Goal:** everyone can clone, install, and run tests the same way.
- **Files:** `.gitmodules` (new), `.gitignore`, `requirements.txt`, `pytest.ini` or `pyproject.toml`, `tests/__init__.py`, `tests/conftest.py`, `main.py` (remove the hardcoded path only).
- **Status:** `.gitmodules` (shallow, commit `e47fbd5`), `.gitignore`, untracking `.venv` and `.pyc`, and the `main.py` path fix are done. Remaining: `requirements.txt`, pin Python 3.12, `tests/` scaffolding with `src/` importable, and the sparse-checkout decision (10.7).
- **Actions:** add `.gitmodules` for `https://github.com/uoftcprg/phh-dataset` at the recorded commit `e47fbd5` (decide shallow clone or not, section 10.7); `git rm -r --cached .venv` and `__pycache__`, add them to `.gitignore`; pin Python 3.12; make `src/` importable from tests.
- **Acceptance:** fresh clone + `git submodule update --init` + `pip install -r requirements.txt` + `pytest` runs (even with zero real tests); `git ls-files` shows no `.venv` or `.pyc`.
- **Conflicts:** none beyond `main.py`, which WP5 replaces. Land this first.

### WP1: Flexible PHH parser (M)
- **Goal:** parse any file in the dataset into the section 4.1 dict, by field name.
- **Files:** `src/parse_PHH.py`, `tests/test_parser.py`.
- **Actions:** `tomllib`-based `parse_hand`; `iter_hands(path)` that yields one dict per hand for `.phh` and `.phhs`; floats; `hand_id` including the section for `.phhs`; derive `board` and `hole_cards` (including `sm` reveals, `????` to `None`); stringify times; clear errors for missing required fields.
- **Acceptance:** all four sample files parse (Pluribus, Antonius, HandHQ `.phhs`, WSOP); a malformed file raises a specific error naming the field; no positional indexing remains.
- **Conflicts:** owns `parse_PHH.py`. `validate_hand` moves to a new file (WP2) so WP1 and WP2 do not collide.

### WP2: `validate_hand` and parse-all-files report (M)
- **Goal:** prove parsed hands are consistent, and know how much of the dataset is usable.
- **Files:** `src/validate_hand.py` (new), `tests/test_validate.py`, `tests/test_parse_all.py` (slow), optional `scripts/parse_report.py`.
- **Actions:** implement the checks from section 7; try pokerkit as the referee on a sample and report whether it agrees with our replay; write a report of parsed / skipped (by reason) / invalid counts per source.
- **Acceptance:** Pluribus hands: replayed finishing stacks match the file for 100% of hands (or each exception is explained); parse-all test runs on the full dataset; the report is saved in the PR.
- **Conflicts:** reads `GameState` from `state_dataclasses.py` (owned by WP3). Coordinate; do not edit it.

### WP3: Fix and harden `generate_states` (L)
- **Goal:** correct, leak-free decision snapshots from the section 4.1 dict.
- **Files:** `src/generate_states.py`, `src/state_dataclasses.py`, `tests/test_generate_states.py`; update `src/generate_states_documentation.md`.
- **Actions:** fix `parse_action` bugs (findings 6 and 8) and `p10+`; `from_hand` uses `blinds_or_straddles`; hero cards only (finding 7); add `ActionRecord.street`, `PokerState.big_blind`, `metadata` with `default_factory=dict`, filled with `hand_id` and source; implement `is_training_player` (Pluribus filter, section 5); drop decisions with unknown cards, already-all-in, or illegal label; handle all-in calls correctly (stack must not go negative); legal-action rules from 4.3; position labels checked for heads-up.
- **Acceptance:** hand-written expected snapshots pass; a test proves no opponent card appears in any `PokerState`; Pluribus seat never produces a state; running on all Pluribus files produces states with zero exceptions.
- **Conflicts:** owns `state_dataclasses.py`. WP4 needs `ActionRecord.street` and `big_blind`, so **merge the dataclass changes first** (a 20-line PR) and WP4 can rebase.

### WP4: Finish the encoder and wire it to `PokerState` (M)
- **Goal:** `encode_example(PokerState) -> (features, mask, label)` that works on real states.
- **Files:** `src/encoder/state_to_numeric.py`, `src/encoder/numeric_dataclasses.py`, `tests/test_encoder.py`.
- **Actions:** remove the "unfinished" docstring; read `state.big_blind` instead of an argument; resolve the TODO validations; add `encode_example`; decide the history `street` source (record vs inferred); add the v1 label (3 classes); leave v2 buckets behind a flag if time allows.
- **Acceptance:** vector length 544 for default settings; encoding is deterministic; changing `state.target` leaves `features` unchanged; invalid input raises `ValueError`; works on states from WP3 or the WP6 fixtures.
- **Conflicts:** `state_dataclasses.py` (see WP3). Otherwise independent.

### WP5: Dataset builder (M)
- **Goal:** one command turns the dataset into train/val/test arrays plus a coverage report.
- **Files:** `src/build_dataset.py` (new), `main.py` (replace with a small CLI), `tests/test_split.py`.
- **Actions:** walk files, parse, validate, generate, filter by section 5, encode, split by hand hash, write section 4.6 files; print counts by source, street, class, legal-mask pattern, skip reasons, and percent with known hero cards; `--sources` flag (see 10.4); `--limit` for quick runs.
- **Acceptance:** deterministic output (same files, same split); no `hand_id` appears in two splits (tested); coverage report shows fold share per source so the HandHQ bias is visible.
- **Conflicts:** replaces `main.py`. Can start with stubs while WP1, WP3, WP4 land.

### WP6: Fixtures and end-to-end smoke harness (M)
- **Goal:** a fast safety net everyone can run.
- **Files:** `tests/fixtures/*.phh|.phhs`, `tests/expected/*.json`, `tests/test_e2e.py`, `scripts/smoke.sh` (or a Makefile target).
- **Actions:** hand-pick about 10 hands (section 7) and write expected snapshots by hand, so the answer key is independent of our code; build the smoke command; document how to run it in the PR.
- **Acceptance:** `pytest -m "not slow"` passes in under a minute; the smoke test fails if any stage's contract is broken (try it by reverting one fix).
- **Conflicts:** none (new files). Expected values depend on the section 4 contract, so write that part first and keep it in sync.

### WP7: Baselines and metrics (S)
- **Goal:** the numbers the model must beat.
- **Files:** `src/eval/baselines.py`, `src/eval/metrics.py`, `tests/test_metrics.py`.
- **Actions:** uniform-over-legal and most-frequent-legal baselines; log loss, accuracy, per-street and per-source breakdown, confusion matrix; one `evaluate(model_or_baseline, dataset)` entry point.
- **Acceptance:** on a toy dataset with known answers the metrics match hand-computed values; baseline log loss for uniform equals the mean of `log(number of legal actions)`.
- **Conflicts:** none.

### WP8: Model and training (M)
- **Goal:** train and compare logistic regression and the MLP with legal-action masking.
- **Files:** `src/model.py`, `src/train.py`, `tests/test_train.py`.
- **Actions:** masked softmax; seeded runs; early stopping on validation log loss; save the best checkpoint and a results JSON; read `.npz` from WP5 (develop on random data of the right shape until then).
- **Acceptance:** masked-out classes always get probability exactly 0; training loss goes down on the fixtures; results table in the PR compares model vs both baselines on the test split, mean over 3 seeds.
- **Conflicts:** none with others.

### WP9: README rewrite and demo (S)
- **Goal:** a new teammate understands the project in five minutes, and we can demo.
- **Files:** `README.md`, `src/demo.py`.
- **Actions:** replace the CFR-era README with this scope (link to this spec); mark `generate_states_documentation.md` as current; a demo that loads a checkpoint, takes a state JSON, and prints probabilities.
- **Acceptance:** the demo runs from the README commands on a fresh clone.
- **Conflicts:** edits `README.md` only.

### Suggested split across 4 people
- **A:** WP0, then WP1, then WP2.
- **B:** WP3 (the biggest and riskiest), then helps WP5.
- **C:** WP4, then WP5.
- **D:** WP6, then WP7, WP8, WP9.

Merge-conflict hot spots: `state_dataclasses.py` (WP3 and WP4; land the dataclass PR first), `main.py` (WP0 then WP5), `README.md` (WP9 only). Critical path: WP0, WP1, WP3, WP5, WP8.

### Existing GitHub issues
| Issue | Verdict |
|---|---|
| #2 Testing Logic ("e2e testing after training") | Valid, maps to WP6. Re-scope: build the harness **early**, not after training. |
| #3 Need to merge finished generate states and state_to_numeric | Valid, maps to WP3 + WP4 (integration is blocked by findings 5, 7, 9, 10). |
| #4 Training logic | Valid, maps to WP7 + WP8. Needs a description; this spec can be the body. |
| #5 Save hands for training | Valid, maps to WP5. It assumes HandHQ showdown filtering only; update it for Pluribus-session humans and the fold bias (section 5). |

No existing issue is obsolete. What **is** obsolete is the README's scope: the "do not label with Pluribus moves, use regrets" rule is replaced by "label with the human's action, never Pluribus's," and milestones M3 (simulator), M4 (CFR), M5 (game outcomes) are out of scope. No issues exist yet for the parser (task 3), `generate_states` testing (task 1), or hygiene, so those need new issues (WP0 to WP3, WP9).

---

## 9. Out of scope and stretch

**Out of scope:** the rules-accurate simulator, side pots beyond what replay needs, CFR / Deep CFR on hold'em, game-outcome evaluation, multiplayer self-play, exploitability, opponent modeling or player identification from names.

**Stretch (only after the main pipeline and report are done):**
- Bet-size buckets (v2 labels, section 4.5).
- Held-out-session test split.
- Extra features: simple hand-strength features (pair, flush draw, equity bucket), which often help much more than raw cards.
- CFR self-play on Kuhn or Leduc poker with OpenSpiel, as a separate small demo that is not connected to the PHH pipeline. Good for the "game theory" story, but it does not feed the supervised model.

---

## 10. Open decisions for the team

1. **What does "obscure Pluribus" mean?** My reading and recommendation: **(A)** never use Pluribus seat decisions as labels, keep the humans in the same hands (they have known cards), and keep Pluribus's moves in the action history. Alternatives: **(B)** drop every hand that contains Pluribus (leaves only HandHQ + WSOP, with the fold bias), **(C)** hide names so the model cannot see identities (names are not features anyway, so this is already true). Also confirm whether the `b` folders differ (human/bot mix).
2. **`min_bet`.** Recommendation: game info at the top level of the hand dict, used as `big_blind` (it equals the big blind in every sampled file; check hands with straddles). Not an input feature. It becomes necessary for legal min-raise sizing in v2.
3. **Adopt pokerkit?** Options: (i) keep our parser and `GameState`, use pokerkit only as a test referee in WP2 (recommended: low risk, independent check); (ii) use pokerkit's PHH reader for parsing and our code for states; (iii) full pokerkit engine for states. Cost of (ii)/(iii): API learning time and depending on its action semantics. I have not run pokerkit here; confirm its API before committing.
4. **Which sources to train on.** Recommendation: v1 trains on **Pluribus-session humans + WSOP** (complete card info, normal fold rates), and treats HandHQ showdown hands as an optional extra experiment, because they have almost no folds. This differs from issue #5's emphasis.
5. **Bet-size buckets and player cap.** Ship 3 classes in v1 (recommended) and revisit the section 4.5 buckets later. `MAX_PLAYERS`: keep 6 and skip larger tables, or raise to 9?
6. **Who owns what.** The table above suggests owners from git history; confirm and put names on the issues.
7. **Submodule checkout.** `.gitmodules` now exists with `shallow = true` and the recorded commit `e47fbd5` (the upstream default branch head is that same commit). Measured sizes: the full shallow init takes about 3 minutes and 18 GB (16 GB of files plus 1.8 GB of git data); `data/handhq` is almost all of it (16 GB, largest site folder 3.6 GB), `data/pluribus` is about 40 MB on disk (5 MB of content) and `data/wsop` 348 KB. A sparse checkout of only `data/pluribus` and `data/wsop` totals about 50 MB, which is all v1 needs (10.4). The working commands are in the README under "Short on disk?". Remaining decision: keep the full shallow init as the default, or make sparse the default and add HandHQ folders only for the optional experiment. Also decide whether to keep the pin at `e47fbd5`.
8. **Evaluation target.** Is "beats both baselines on log loss, with a per-source breakdown" a good enough finish line for the course, or does the instructor expect something else (accuracy threshold, a played-hand demo)?
