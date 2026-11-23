# Preprocessing for supervised poker imitation

The current pipeline produces readable decision states and encoded examples
in memory. Training, batching into tensors, and dataset persistence are separate
future work. Importing these modules does not process any files.

```text
PHH / PHHS files
    -> parse hands
    -> deduplicate source hands and retain source references
    -> recover complete known hole cards
    -> replay every player's actions
    -> readable pre-action PokerState objects with separate targets
    -> numeric inputs, legal-action masks, and observed-action labels
    -> future training code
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

## Modules and interfaces

| Module | Responsibility |
| --- | --- |
| `parse_PHH.py` | Parse standalone PHH or PHHS TOML collections; normalize setup and source metadata. |
| `deduplication.py` | Identify repeated source hands, reject conflicting copies, and retain provenance and counts. |
| `prepare_hands.py` | Recover cards via `recover_hole_cards`; also contains optional export helpers that the in-memory workflow does not call. |
| `state_dataclasses.py` | Maintain replay state and define readable `PokerState`, `ActionRecord`, and `TargetAction` objects. |
| `generate_states.py` | Replay a parsed hand and return eligible pre-action states. |
| `preprocessing.py` | Iterate input files and encode readable states with a consistent configuration. |
| `encoding_config.py` | Immutable `EncodingConfig`, shared defaults, supported encoder version, and expected feature count. |
| `encoder/` | Convert a state and its target into numeric representations. |
| `../main.py` | Run the pipeline when explicitly invoked and display counts or optionally write a diagnostic report. |

Use Python 3.11+ and put `src` on the Python import path. The project's `.venv`
currently provides Python 3.12.3; preprocessing needs no third-party packages.
Use `.venv/bin/python` for project commands and tests. The following is an
example for future use; it processes data only when executed:

```python
from preprocessing import iter_hands, encode_states, validate_encoded_examples
from generate_states import generate_states
from encoding_config import EncodingConfig
from deduplication import DeduplicationReport

source = "real_data/phh-dataset/data/human_hands"
config = EncodingConfig(max_players=10, history_length=20)
report = DeduplicationReport()

for hand in iter_hands(source, report=report):
    states = generate_states(hand)  # Readable intermediate objects; [] if ineligible.
    examples = encode_states(states, config=config)
    validate_encoded_examples(examples, config=config)
    # Hand examples to your future training code here.
    # Nothing is written to disk by these calls.
```

`iter_hands` accepts a file or recursively searches a folder for `.phh` and
`.phhs` files in sorted path order. Records retain their order within a file.
Deduplication is enabled by default. It parses files and retains unique parsed
hands in memory until the full input has been checked, then emits them in order
of first occurrence. This catches conflicting copies before any examples can
be generated. Large corpora may eventually need a disk-backed deduplication
index. Encoded vectors are still produced one hand at a time.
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
same defaults. `config.feature_count` gives the expected MLP input size.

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
export helpers in `prepare_hands.py` are separate, explicitly invoked utilities.

Malformed source files stop parsing. Hands with no known-card decisions are
passed over normally. Unsupported replay or encoding raises `ValueError`; the
CLI's `--skip-invalid` option reports those hands and continues. A rejected hand
contributes no examples, including decisions preceding its failure. Direct
Python callers can catch `ValueError` around each hand to implement the same
policy while retaining the source ID and reason.

## Current limits and future training handoff

Replay supports standard no-limit hold'em with one board, ordinary small/big
blinds, known finite starting stacks, and zero or uniform non-all-in antes.
Unknown stacks are preserved by parsing but rejected for replay. Signed blinds
and other unsupported forced-bet layouts are also rejected. Replay reconstructs
decision states and validates ordinary betting order; it does not settle
showdown/side-pot payouts or resolve exceptional out-of-turn rulings.

Training code will need to convert lists to arrays/tensors, create batches,
define the MLP and losses, and manage splits and persistence. Readable decision
states are the intended optional checkpoint for later reuse; encoded arrays
can also be cached once the encoder configuration is settled. Neither cache
is required for the current workflow.

Default preprocessing now deduplicates source hands. Training must still keep
all decisions from a source hand within the same split: use `source_hand_key`
as the grouping identifier, not decision index or file/section ID. Split
assignment itself remains part of future training work. Fit learned preprocessing statistics on the training split
only. Revealed-card selection underrepresents early folders; it does not provide
an unbiased sample of all human decisions.
