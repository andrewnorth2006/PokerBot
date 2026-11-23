"""In-memory source loading and encoding around readable decision states.

Use iter_hands -> generate_states -> encode_states. Nothing in this module
writes datasets or trains a model; callers decide how to consume the results.
"""

from collections.abc import Iterable, Iterator
from pathlib import Path

from encoder.numeric_dataclasses import NumericTrainingExample
from encoder.state_to_numeric import ACTION_ORDER, encode_training_example
from encoding_config import DEFAULT_ENCODING_CONFIG, EncodingConfig
from deduplication import DeduplicationReport, deduplicate_hands
from parse_PHH import load_hands
from prepare_hands import load_prepared_hands
from state_dataclasses import PokerState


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
    """Reject mixed/stale feature configurations before future batching/training.

    Call with the model's config when combining hand outputs. Vector length
    alone is insufficient: different player/history settings can have equal size.
    """
    for example in examples:
        state = example.state
        if (state.metadata.get('encoding_config') != config.to_dict()
                or state.encoding_version != config.encoding_version
                or len(state.features) != config.feature_count
                or len(state.legal_action_mask) != len(ACTION_ORDER)):
            raise ValueError('Encoded example does not match the expected EncodingConfig')
