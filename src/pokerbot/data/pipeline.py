"""In-memory source loading and encoding around readable decision states.

Use iter_hands -> generate_states -> encode_states. Nothing in this module
writes datasets or trains a model; callers decide how to consume the results.
"""

from collections.abc import Iterable, Iterator
from pathlib import Path
from math import isfinite

from pokerbot.encoding.numeric import NumericPokerState, NumericTrainingExample
from pokerbot.encoding.encoder import ACTION_ORDER, encode_training_example
from pokerbot.encoding.config import DEFAULT_ENCODING_CONFIG, EncodingConfig
from pokerbot.data.deduplication import DeduplicationReport, deduplicate_hands
from pokerbot.data.phh import load_hands
from pokerbot.data.cards import load_prepared_hands
from pokerbot.game.state import PokerState


def iter_hands(source: str | Path, *, deduplicate: bool = True,
               report: DeduplicationReport | None = None) -> Iterator[dict]:
    """Read a PHH/PHHS file or recursively visit a folder in sorted path order.

    Parsing is deferred until iteration. By default all unique parsed hands are
    held until duplicate conflicts have been checked across the input. Existing JSONL may
    be supplied explicitly for compatibility; folders select raw PHH/PHHS only.
    Parse errors propagate with source context instead of dropping records.
    """
    raw = _iter_raw_hands(source)
    if deduplicate:
        yield from deduplicate_hands(raw, report=report)
    else:
        if report is not None:
            raise ValueError('A deduplication report requires deduplicate=True')
        yield from raw


def _iter_raw_hands(source: str | Path) -> Iterator[dict]:
    source = Path(source)
    if source.is_dir():
        paths = sorted(path for path in source.rglob('*')
                       if path.is_file() and path.suffix.lower() in ('.phh', '.phhs'))
        if not paths:
            raise ValueError(f'{source}: no PHH/PHHS files found')
    else:
        paths = [source]
    for path in paths:
        if path.suffix.lower() == '.jsonl':
            yield from load_prepared_hands(path)
        else:
            yield from load_hands(path)


def encode_states(
    states: Iterable[PokerState], *, config: EncodingConfig | None = None,
    max_players: int | None = None, history_length: int | None = None,
) -> list[NumericTrainingExample]:
    """Encode readable states in memory with separate inputs and labels.

    Call once per hand to bound memory use and avoid returning a partial hand
    if encoding fails. Empty states (no eligible decisions) return an empty
    list. Source metadata and targets are not added to the input feature vector.
    """
    if config is not None and (max_players is not None or history_length is not None):
        raise ValueError('Pass config or individual encoding options, not both')
    if config is None:
        config = EncodingConfig(
            max_players=DEFAULT_ENCODING_CONFIG.max_players if max_players is None else max_players,
            history_length=DEFAULT_ENCODING_CONFIG.history_length if history_length is None else history_length,
        )
    examples = [encode_training_example(
        state, big_blind=state.metadata['big_blind'],
        max_players=config.max_players, history_length=config.history_length,
    ) for state in states]
    for example in examples:
        example.state.metadata['encoding_config'] = config.to_dict()
    validate_encoded_examples(examples, config=config)
    return examples


def validate_encoded_examples(
    examples: Iterable[NumericTrainingExample], *, config: EncodingConfig = DEFAULT_ENCODING_CONFIG,
) -> None:
    """Reject incompatible features, invalid masks, and illegal action labels.

    Call with the model's config when combining hand outputs. Vector length
    alone is insufficient: different player/history settings can have equal size.
    """
    for example in examples:
        validate_encoded_states([example.state], config=config)
        action = example.target.action
        if type(action) is not int or not 0 <= action < len(ACTION_ORDER):
            raise ValueError('Target action must be a valid action class index')
        if not example.state.legal_action_mask[action]:
            raise ValueError('Target action is illegal in its decision state')


def validate_encoded_states(
    states: Iterable[NumericPokerState], *, config: EncodingConfig = DEFAULT_ENCODING_CONFIG,
    allow_no_action: bool = False,
) -> None:
    """Validate training or unlabelled inference inputs against a model config."""
    for state in states:
        if (state.metadata.get('encoding_config') != config.to_dict()
                or state.encoding_version != config.encoding_version
                or len(state.features) != config.feature_count
                or len(state.legal_action_mask) != len(ACTION_ORDER)):
            raise ValueError('Encoded example does not match the expected EncodingConfig')
        if any(type(flag) is not bool for flag in state.legal_action_mask):
            raise ValueError('Legal-action masks must contain booleans')
        if not allow_no_action and not any(state.legal_action_mask):
            raise ValueError('A decision must have at least one legal action')
        if any(not isinstance(value, (int, float)) or not isfinite(value)
               for value in state.features):
            raise ValueError('Features must contain finite numbers')
