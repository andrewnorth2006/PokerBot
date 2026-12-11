"""Recover private cards and save selected hands for later decision generation."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from pokerbot.data.phh import load_hands, validate_variant


def recover_hole_cards(hand: dict) -> list[list[str] | None]:
    """Recover each player's own cards from initial deals and later show events.

    Only complete two-card holdings qualify. Unknown/partial reveals never
    erase known cards. Conflicting holdings and duplicate physical cards fail
    explicitly, including collisions with the eventual board. This is an
    offline reconstruction; the complete mapping must never become features.
    """
    validate_variant((hand.get('metadata') or {}).get('variant'))
    count = len(hand['starting_stacks'])
    # Scan the full log first so an early decision can use cards revealed at
    # showdown. Replay later exposes only that decision maker's own cards.
    observed = [set() for _ in range(count)]
    board = []
    for index, raw in enumerate(hand['actions']):
        tokens = raw.split('#', 1)[0].split()
        is_deal = tokens[:2] == ['d', 'dh']
        is_show = len(tokens) >= 2 and tokens[0].startswith('p') and tokens[1] == 'sm'
        is_board = tokens[:2] == ['d', 'db']
        if not (is_deal or is_show or is_board):
            continue
        if is_show and len(tokens) == 2:
            continue  # Muck without a reveal.
        expected = 4 if is_deal else 3
        if len(tokens) != expected:
            raise ValueError(f'Action {index}: malformed card event {raw!r}')
        token = tokens[-1]
        if not token or len(token) % 2:
            raise ValueError(f'Action {index}: malformed cards {token!r}')
        cards = [token[i:i + 2] for i in range(0, len(token), 2)]
        if not is_board and (len(cards) > 2 or (is_deal and len(cards) != 2)):
            raise ValueError(f'Action {index}: expected hold\'em hole cards')
        for card in cards:
            if card != '??' and (card[0] not in '23456789TJQKA' or card[1] not in 'cdhs'):
                raise ValueError(f'Action {index}: invalid card {card!r}')
        known = [card for card in cards if card != '??']
        if len(known) != len(set(known)):
            raise ValueError(f'Action {index}: duplicate card in a card event')
        if is_board:
            board.extend(known)
            continue
        player_token = tokens[2] if is_deal else tokens[0]
        if (not player_token.startswith('p') or not player_token[1:].isdigit()
                or not 1 <= int(player_token[1:]) <= count):
            raise ValueError(f'Action {index}: invalid player {player_token!r}')
        player = int(player_token[1:]) - 1
        observed[player].update(known)
        if len(observed[player]) > 2:
            raise ValueError(f'Conflicting hole cards for player {player_token}')

    all_cards = board + [card for holding in observed for card in holding]
    if len(all_cards) != len(set(all_cards)):
        raise ValueError('Duplicate card across players or board')
    # Stable ordering makes JSON round trips and repeated recovery deterministic.
    recovered = [sorted(cards) if len(cards) == 2 else None for cards in observed]
    if 'known_hole_cards' in hand and hand['known_hole_cards'] != recovered:
        raise ValueError('Saved known_hole_cards disagree with the action log')
    return recovered


def prepare_hand(hand: dict) -> dict | None:
    """Return an independent, enriched hand, or None if nobody's cards are known."""
    cards = recover_hole_cards(hand)
    if not any(cards):
        return None
    prepared = deepcopy(hand)
    prepared['known_hole_cards'] = cards
    prepared['card_recovery_version'] = 1
    return prepared


def save_prepared_hands(hands, output_path: str | Path) -> dict:
    """Write only hands with complete known holdings as JSONL, plus skip details.

    Unknown stacks and unsupported betting setups are retained: they are separate
    replay eligibility decisions. Original PHH/PHHS files are never changed.
    """
    output_path = Path(output_path)
    if output_path.suffix.lower() != '.jsonl':
        raise ValueError('Prepared-hand output must end in .jsonl')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report = {'input_hands': 0, 'saved_hands': 0, 'known_player_hands': 0,
              'no_known_cards': 0, 'invalid_cards': [], 'unknown_stack_hands': 0}
    temporary = None
    try:
        with NamedTemporaryFile(mode='w', encoding='utf-8', dir=output_path.parent,
                                prefix=output_path.name + '.', suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
            for hand in hands:
                report['input_hands'] += 1
                try:
                    prepared = prepare_hand(hand)
                except ValueError as exc:
                    report['invalid_cards'].append({
                        'hand_id': (hand.get('metadata') or {}).get('hand_id'),
                        'reason': str(exc),
                    })
                    continue
                if prepared is None:
                    report['no_known_cards'] += 1
                    continue
                stream.write(json.dumps(prepared, allow_nan=False) + '\n')
                report['saved_hands'] += 1
                report['known_player_hands'] += sum(cards is not None for cards in prepared['known_hole_cards'])
                report['unknown_stack_hands'] += any(stack is None for stack in prepared['starting_stacks'])
        temporary.replace(output_path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    report_path = output_path.with_suffix(output_path.suffix + '.report.json')
    report_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report


def load_prepared_hands(file_path: str | Path):
    """Yield saved JSONL hands, verifying card recovery against each action log."""
    with Path(file_path).open(encoding='utf-8') as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                hand = json.loads(line)
                if not isinstance(hand, dict) or hand.get('card_recovery_version') != 1:
                    raise ValueError('Unsupported prepared-hand record')
                if 'known_hole_cards' not in hand:
                    raise ValueError('Missing known_hole_cards')
                if prepare_hand(hand) is None:
                    raise ValueError('Prepared hand has no known cards')
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f'{file_path}, line {line_number}: {exc}') from exc
            yield hand


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='A PHH/PHHS file or directory')
    parser.add_argument('--output', type=Path, required=True, help='Destination .jsonl file')
    args = parser.parse_args()
    paths = (sorted(p for p in args.source.rglob('*') if p.suffix.lower() in ('.phh', '.phhs'))
             if args.source.is_dir() else [args.source])
    if not paths:
        parser.error('No PHH/PHHS input files found')
    if args.output.suffix.lower() != '.jsonl':
        parser.error('--output must end in .jsonl')
    if args.output.resolve() in {path.resolve() for path in paths}:
        parser.error('Output must not overwrite an input file')
    report = save_prepared_hands((h for p in paths for h in load_hands(p)), args.output)
    print(json.dumps({**report, 'invalid_cards': len(report['invalid_cards'])}, indent=2))
    print(f'Saved: {args.output}')
    print(f'Report: {args.output}.report.json')


if __name__ == '__main__':
    main()
