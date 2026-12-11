"""Deduplicate normalized source hands before any decision examples are emitted."""

from collections.abc import Iterable
from copy import deepcopy
from dataclasses import dataclass, field
from decimal import Decimal
import hashlib
import json


@dataclass
class DeduplicationReport:
    input_hands: int = 0
    unique_hands: int = 0
    duplicates: list[dict] = field(default_factory=list)


_SOURCE_FIELDS = {'hand_id', 'source_path', 'source_record', 'source_hand_key',
                  'source_copies', 'schema_version', 'unknown_stack_players'}


def _canonical(value):
    # Treat equivalent numeric spellings (100 and 100.0) identically, while
    # keeping strings, booleans, and null distinct from numeric amounts.
    if type(value) in (int, float):
        return ['number', format(Decimal(str(value)).normalize(), 'f')]
    if isinstance(value, dict):
        return ['object', [[key, _canonical(item)] for key, item in sorted(value.items())]]
    if isinstance(value, list):
        return ['array', [_canonical(item) for item in value]]
    return [type(value).__name__, value]


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(_canonical(value), ensure_ascii=False,
                                     separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _payload(hand: dict) -> dict:
    # Derived summaries and export caches do not change the source hand.
    payload = {key: value for key, value in hand.items()
               if key not in ('metadata', 'board', 'hole_cards', 'known_hole_cards',
                              'card_recovery_version')}
    payload['metadata'] = {key: value for key, value in hand.get('metadata', {}).items()
                           if key not in _SOURCE_FIELDS}
    payload['actions'] = [' '.join(action.split('#', 1)[0].split())
                          for action in hand['actions']]
    return payload


def _source(hand: dict) -> dict:
    metadata = hand.get('metadata') or {}
    return {key: metadata.get(key) for key in ('hand_id', 'source_path', 'source_record')}


def hand_identity(hand: dict) -> tuple[str, str]:
    """Return the shared source identity and content fingerprint for deduplication."""
    metadata = hand.get('metadata') or {}
    venue, original_id = metadata.get('venue'), metadata.get('source_hand_id')
    fingerprint = _digest(_payload(hand))
    if isinstance(venue, str) and venue.strip() and original_id is not None:
        return 'site:' + _digest([venue.strip().casefold(), str(original_id)]), fingerprint
    return 'content:' + fingerprint, fingerprint


def deduplicate_hands(hands: Iterable[dict], *, report: DeduplicationReport | None = None) -> list[dict]:
    """Keep the first identical copy and retain all file/record references.

    Prefer venue + original site hand ID. Without both, use the full normalized
    record's content hash. Same site ID with differing content is a hard error,
    including differing card visibility: never silently pick or combine copies.
    Consume and validate the complete input before returning any hand so a late
    identity conflict cannot leave an already-emitted, ambiguous training label.
    """
    report = report if report is not None else DeduplicationReport()
    if report.input_hands or report.unique_hands or report.duplicates:
        raise ValueError('Use a fresh DeduplicationReport for each input batch')
    # Finish the entire pass before returning hands: a conflicting copy near
    # the end must invalidate the run before any labels are consumed.
    seen = {}
    for hand in hands:
        report.input_hands += 1
        metadata = hand.get('metadata') or {}
        venue, original_id = metadata.get('venue'), metadata.get('source_hand_id')
        key, fingerprint = hand_identity(hand)
        source = _source(hand)
        if key in seen:
            previous_fingerprint, previous = seen[key]
            if fingerprint != previous_fingerprint:
                raise ValueError(
                    f'Conflicting copies of source hand {original_id!r} at {venue!r}: '
                    f'{previous["metadata"]["source_copies"][0]} versus {source}'
                )
            previous['metadata']['source_copies'].append(source)
            report.duplicates.append({'source_hand_key': key, 'kept': _source(previous),
                                      'duplicate': source})
            continue
        independent = deepcopy(hand)
        independent.setdefault('metadata', {}).update(source_hand_key=key, source_copies=[source])
        seen[key] = fingerprint, independent
        report.unique_hands += 1
    return [hand for _, hand in seen.values()]
