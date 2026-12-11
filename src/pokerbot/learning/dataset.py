"""Build in-memory action datasets with stable, source-hand-level splits."""

from dataclasses import asdict, dataclass
import hashlib
import math
from pathlib import Path

from pokerbot.data.deduplication import DeduplicationReport
from pokerbot.encoding.numeric import NumericTrainingExample
from pokerbot.encoding.encoder import ACTION_ORDER
from pokerbot.encoding.config import EncodingConfig
from pokerbot.game.replay import generate_states
from pokerbot.data.pipeline import encode_states, iter_hands
from pokerbot.data.cards import recover_hole_cards


SPLITS = ('train', 'validation', 'test')
DATASET_PROFILES = ('standard', 'robot-headsup')


def validate_split_fractions(validation_fraction: float, test_fraction: float) -> None:
    if (not math.isfinite(validation_fraction) or not math.isfinite(test_fraction)
            or validation_fraction <= 0 or test_fraction <= 0
            or validation_fraction + test_fraction >= 1):
        raise ValueError('Validation and test fractions must be positive and sum to less than 1')


def hand_split(source_hand_key: str, *, seed: int = 42,
               validation_fraction: float = 0.1, test_fraction: float = 0.1) -> str:
    """Hash source identity, never individual decisions or source file order.

    Fractions are approximate. Adding a hand does not move existing hands;
    changing the seed or fractions changes the split assignment.
    """
    validate_split_fractions(validation_fraction, test_fraction)
    if not isinstance(source_hand_key, str) or not source_hand_key:
        raise ValueError('Splitting requires a nonempty source_hand_key')
    # Split the source hand once, never its individual decisions. This keeps
    # different streets of the same hand out of each other's evaluation split.
    digest = hashlib.sha256(f'{seed}:{source_hand_key}'.encode()).digest()
    fraction = int.from_bytes(digest[:8], 'big') / (1 << 64)
    if fraction < test_fraction:
        return 'test'
    if fraction < test_fraction + validation_fraction:
        return 'validation'
    return 'train'


@dataclass
class TrainingData:
    examples: dict[str, list[NumericTrainingExample]]
    report: dict


def encode_hand(hand: dict, config: EncodingConfig, dataset_profile: str):
    """Apply identical eligibility checks for in-memory and disk-backed training."""
    if dataset_profile not in DATASET_PROFILES:
        raise ValueError(f'Unknown dataset profile: {dataset_profile}')
    if dataset_profile == 'robot-headsup':
        if config.max_players != 2 or len(hand['starting_stacks']) != 2:
            raise ValueError('Robot heads-up training requires exactly two players')
        if not all(recover_hole_cards(hand)):
            raise ValueError('Robot heads-up training requires known hole cards for both players')
    return encode_states(generate_states(hand), config=config)


def load_training_data(
    source: str | Path, *, config: EncodingConfig, seed: int = 42,
    validation_fraction: float = 0.1, test_fraction: float = 0.1,
    skip_invalid: bool = False,
    dataset_profile: str = 'standard',
) -> TrainingData:
    """Deduplicate globally, assign whole hands, then replay/encode each hand.

    Unsupported hands may be reported and skipped; parsing errors and duplicate
    identity conflicts always stop the run. No portion of an invalid hand survives.
    All encoded examples are retained in memory for the initial training workflow.
    """
    validate_split_fractions(validation_fraction, test_fraction)
    if dataset_profile not in DATASET_PROFILES:
        raise ValueError(f'Unknown dataset profile: {dataset_profile}')
    if dataset_profile == 'robot-headsup' and config.max_players != 2:
        raise ValueError('Robot heads-up training requires max_players=2')
    examples = {split: [] for split in SPLITS}
    hand_keys = {split: [] for split in SPLITS}
    skipped = []
    no_examples = 0
    deduplication = DeduplicationReport()
    for hand in iter_hands(source, report=deduplication):
        metadata = hand['metadata']
        key = metadata['source_hand_key']
        split = hand_split(key, seed=seed, validation_fraction=validation_fraction,
                           test_fraction=test_fraction)
        try:
            encoded = encode_hand(hand, config, dataset_profile)
        except ValueError as exc:
            if not skip_invalid:
                raise
            skipped.append({'hand_id': metadata['hand_id'], 'source_hand_key': key,
                            'split': split, 'reason': str(exc)})
            continue
        if not encoded:
            no_examples += 1
            continue
        examples[split].extend(encoded)
        hand_keys[split].append(key)

    empty = [split for split in SPLITS if not examples[split]]
    if empty:
        counts = {split: len(hand_keys[split]) for split in SPLITS}
        raise ValueError(
            f'No eligible decisions in split(s): {", ".join(empty)}; eligible hands: {counts}. '
            'Supply more hands or choose a different seed/split fractions. '
            f'Hands without examples: {no_examples}; rejected hands: {len(skipped)}.'
        )
    report = {
        'source': str(Path(source).resolve()),
        'profile': dataset_profile,
        'encoding_config': config.to_dict(),
        'feature_count': config.feature_count,
        'deduplication': asdict(deduplication),
        'hands_without_examples': no_examples,
        'skipped_hands': skipped,
        'split': {'algorithm': 'sha256-source-hand-v1', 'seed': seed,
                  'validation_fraction': validation_fraction, 'test_fraction': test_fraction},
        'splits': {},
    }
    for split in SPLITS:
        counts = [0] * len(ACTION_ORDER)
        for example in examples[split]:
            counts[example.target.action] += 1
        report['splits'][split] = {
            'hand_count': len(hand_keys[split]), 'decision_count': len(examples[split]),
            'source_hand_keys': sorted(hand_keys[split]),
            'action_counts': dict(zip(ACTION_ORDER, counts)),
        }
    report['missing_training_actions'] = [
        action for action, count in report['splits']['train']['action_counts'].items() if not count
    ]
    return TrainingData(examples, report)
