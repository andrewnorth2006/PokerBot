"""Streamlit-free helpers for the demo app: build, encode, label, predict, and play."""

import io
from pathlib import Path

from pokerbot.encoding.config import EncodingConfig
from pokerbot.encoding.encoder import ACTION_ORDER, STREET_ORDER, state_to_numeric
from pokerbot.game.state import ActionRecord, PokerState
from pokerbot.play.environment import HeadsUpGame, policy_action

# The human/standard training setup (src/train_human.py defaults): 644 features.
DEFAULT_CONFIG = EncodingConfig(max_players=10, history_length=20)
ACTION_NAMES = {'f': 'fold', 'cc': 'check/call', 'cbr': 'bet/raise'}
BOARD_SIZES = {'preflop': 0, 'flop': 3, 'turn': 4, 'river': 5}
# Card index order documented in encoder.encode_cards: rank-major, suits c/d/h/s.
CARDS = [rank + suit for rank in '23456789TJQKA' for suit in 'cdhs']


def parse_cards(text: str) -> list[str]:
    """'As Kh', 'AsKh' or 'as,kh' -> ['As', 'Kh']."""
    compact = ''.join(text.replace(',', ' ').split())
    if len(compact) % 2:
        raise ValueError(f'Cards must be rank+suit pairs, got {text!r}')
    return [compact[i].upper() + compact[i + 1].lower() for i in range(0, len(compact), 2)]


def parse_history(text: str, *, default_street: str) -> list[ActionRecord]:
    """One action per line: SEAT ACTION [CHIPS_ADDED] [STREET], e.g. '1 cbr 6 preflop'."""
    records = []
    for number, line in enumerate(text.strip().splitlines(), 1):
        tokens = line.split()
        if not tokens:
            continue
        if not 2 <= len(tokens) <= 4:
            raise ValueError(f'History line {number}: expected SEAT ACTION [CHIPS] [STREET]')
        amount = float(tokens[2]) if len(tokens) > 2 else 0
        records.append(ActionRecord(int(tokens[0]), tokens[1].lower(),
                                    int(amount) if amount == int(amount) else amount,
                                    street=tokens[3].lower() if len(tokens) > 3 else default_street))
    return records


def suggested_legal_actions(to_call: float, hero_stack: float) -> list[str]:
    """A starting guess for the explorer only; the live game takes these from PokerKit."""
    return (['f'] if to_call > 0 else []) + ['cc'] + (['cbr'] if hero_stack > to_call else [])


def build_state(*, hole_cards: str, board: str, street: str, hero: int, button: int,
                stacks: list[float], bets: list[float], active: list[bool], pot: float,
                big_blind: float, history: str = '', legal_actions: list[str] | None = None) -> PokerState:
    """A decision snapshot for the hero; to_call is derived from the bets."""
    cards, board_cards = parse_cards(hole_cards), parse_cards(board)
    if len(cards) != 2:
        raise ValueError('Enter exactly two hole cards')
    if street not in BOARD_SIZES or len(board_cards) != BOARD_SIZES[street]:
        raise ValueError(f'The {street} needs {BOARD_SIZES.get(street)} board cards, got {len(board_cards)}')
    if len(set(cards + board_cards)) != len(cards + board_cards):
        raise ValueError('A card appears twice')
    seats = len(stacks)
    if not 0 <= hero < seats or not 0 <= button < seats:
        raise ValueError('Hero and button must be seats at the table')
    to_call = max(bets) - bets[hero]
    if legal_actions is None:
        legal_actions = suggested_legal_actions(to_call, stacks[hero])
    return PokerState(
        decision_index=0, player=hero, offset_from_button=(hero - button) % seats,
        position=f'button offset {(hero - button) % seats}', hole_cards=cards, board=board_cards,
        street=street, pot=pot, stacks=list(stacks), bets=list(bets), to_call=to_call,
        active_players=list(active), action_history=parse_history(history, default_street=street),
        legal_actions=list(legal_actions), metadata={'big_blind': big_blind})


def encode(state: PokerState, config: EncodingConfig = DEFAULT_CONFIG):
    return state_to_numeric(state, big_blind=state.metadata['big_blind'],
                            max_players=config.max_players, history_length=config.history_length)


def _seat(i: int) -> str:
    return 'hero' if i == 0 else f'hero+{i}'


def feature_layout(config: EncodingConfig = DEFAULT_CONFIG) -> tuple[list[dict], list[str]]:
    """Segments (name, start, stop) and one label per feature, in state_to_numeric's order.

    Derived from the config and encoder constants; checked against config.feature_count.
    """
    n, k = config.max_players, config.history_length
    blocks = [(f'cards: {name}', [f'{name} {card}' for card in CARDS])
              for name in ('hole', 'flop', 'turn', 'river')]
    blocks.append(('street', [f'street {s}' for s in STREET_ORDER]))
    blocks.append(('button offset', [f'offset {i}' for i in range(n)]))
    for name, prefix in (('stacks (BB)', 'stack'), ('bets (BB)', 'bet'), ('active', 'active'),
                         ('seat present', 'present')):
        blocks.append((name, [f'{prefix} {_seat(i)}' for i in range(n)]))
    blocks += [('pot (BB)', ['pot']), ('to call (BB)', ['to call'])]
    slot = ([f'actor {_seat(i)}' for i in range(n)] + [f'action {a}' for a in ACTION_ORDER]
            + [f'street {s}' for s in STREET_ORDER] + ['chips added (BB)', 'present'])
    blocks.append((f'history ({k} slots)',
                   [f'h{j + 1:02d} {label}' for j in range(k) for label in slot]))
    segments, labels = [], []
    for name, names in blocks:
        segments.append({'segment': name, 'start': len(labels), 'stop': len(labels) + len(names)})
        labels.extend(names)
    if len(labels) != config.feature_count:
        raise AssertionError(f'Layout has {len(labels)} features; config expects {config.feature_count}')
    return segments, labels


def feature_grid(config: EncodingConfig = DEFAULT_CONFIG) -> list[dict]:
    """Heatmap rows: one per card block, one per history slot, one per other segment."""
    segments, _ = feature_layout(config)
    slot = config.max_players + len(ACTION_ORDER) + len(STREET_ORDER) + 2
    rows = []
    for segment in segments:
        history = segment['segment'].startswith('history')
        step = slot if history else segment['stop'] - segment['start']
        for j, start in enumerate(range(segment['start'], segment['stop'], step)):
            name = f'history h{j + 1:02d}' if history else segment['segment']
            rows.append({'row': name, 'segment': segment['segment'], 'indices': list(range(start, start + step))})
    return rows


def explain(state: PokerState, config: EncodingConfig = DEFAULT_CONFIG, policy=None) -> dict:
    """Everything the decision explorer shows; probabilities is None without a model."""
    numeric = encode(state, config)
    segments, labels = feature_layout(config)
    for segment in segments:
        values = numeric.features[segment['start']:segment['stop']]
        segment.update(width=len(values), nonzero=sum(v != 0 for v in values))
    return {'features': numeric.features, 'labels': labels, 'segments': segments,
            'legal_mask': dict(zip(ACTION_ORDER, numeric.legal_action_mask)),
            'probabilities': policy.predict(state) if policy is not None else None}


def load_model(source: str | Path | bytes):
    """(ActionPolicy, info) from a checkpoint path or uploaded bytes."""
    import torch
    from pokerbot.learning.trainer import load_policy

    opener = (lambda: io.BytesIO(source)) if isinstance(source, bytes) else (lambda: Path(source).expanduser())
    checkpoint = torch.load(opener(), map_location='cpu', weights_only=True)
    policy = load_policy(opener())
    options = checkpoint.get('training_options', {})
    return policy, {'encoding': policy.config.to_dict(), 'features': policy.config.feature_count,
                    'hidden_dims': checkpoint['hidden_dims'], 'epoch': checkpoint.get('epoch'),
                    'dataset_profile': options.get('dataset_profile'), 'demo_note': checkpoint.get('demo_note')}


# Heads-up play: HeadsUpGame (PokerKit rules) plus the repo's policy_action/raise_size.

def new_hand(hand_number: int, *, seed: int = 42, stack_bb: int = 100) -> tuple[HeadsUpGame, int]:
    """Same convention as the terminal: positions alternate, stacks reset each hand."""
    return HeadsUpGame(seed=seed + hand_number, starting_stacks=(stack_bb * 2,) * 2), 1 - hand_number % 2


def describe(state: PokerState, action: str, amount=None) -> str:
    if action == 'f':
        return 'folds'
    if action == 'cc':
        return 'checks' if state.to_call == 0 else f'calls {min(state.to_call, state.stacks[state.player])}'
    return f'{"raises" if max(state.bets) else "bets"} to {amount}'


def play_bot(game: HeadsUpGame, human: int, policy, rng) -> list[str]:
    """Let the bot act until it is the human's turn or the hand ends; returns log lines."""
    log = []
    while not game.finished and game.observation().player != human:
        state = game.observation()
        probabilities = policy.predict(state)
        action, amount = policy_action(policy, state, rng)
        game.step(action, amount)
        shown = ', '.join(f'{ACTION_NAMES[a]} {p:.0%}' for a, p in probabilities.items() if a in state.legal_actions)
        log.append(f'{state.street} | Bot: {describe(state, action, amount)} (model: {shown})')
    return log
