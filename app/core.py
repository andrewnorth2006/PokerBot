"""Streamlit-free helpers for the demo app: build, encode, label, predict, and play."""

import io
import json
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

# Default explorer spots (blinds 1/2, stacks 200, chips added per action as the encoder sees them).
# 3 players, button = seat 2: button opens to 6, SB folds, BB calls; on the flop BB bets 6.
# 2 players (HeadsUpGame convention, seat 1 = button/SB): button raises to 6, BB calls; on the
# flop BB bets 6. In both the hero is the button and must respond.
EXAMPLE_SPOTS = {
    3: {'hero': 2, 'button': 2, 'pot': 19.0, 'stack': [199.0, 188.0, 194.0], 'bet': [0.0, 6.0, 0.0],
        'active': [False, True, True], 'history': '2 cbr 6 preflop\n0 f 0 preflop\n1 cc 4 preflop\n1 cbr 6 flop'},
    2: {'hero': 1, 'button': 1, 'pot': 18.0, 'stack': [188.0, 194.0], 'bet': [6.0, 0.0],
        'active': [True, True], 'history': '1 cbr 5 preflop\n0 cc 4 preflop\n0 cbr 6 flop'},
}


def default_seats(config: EncodingConfig) -> int:
    """Explorer starting table size: 2 for a heads-up model, otherwise 3 (never above the config)."""
    return min(3, config.max_players)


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
    # Keep these labels in the same order as the encoder so a heatmap cell can
    # be traced back to the numeric input the model received.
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


class ModelLoadError(ValueError):
    """A checkpoint the app cannot use; the message says why, for the fallback notice."""


def load_model(source: str | Path | bytes):
    """(ActionPolicy, info) from a checkpoint path or uploaded bytes; ModelLoadError if unusable."""
    import torch
    from pokerbot.learning.trainer import load_policy

    if not isinstance(source, bytes):
        path = Path(source).expanduser()
        if not path.is_file():
            raise ModelLoadError(f'Checkpoint not found: {path}')
    opener = (lambda: io.BytesIO(source)) if isinstance(source, bytes) else (lambda: path)
    try:
        checkpoint = torch.load(opener(), map_location='cpu', weights_only=True)
        policy = load_policy(opener())
    except Exception as exc:  # torch/pickle errors, bad keys, version or shape mismatches
        raise ModelLoadError(f'Unreadable or incompatible checkpoint ({type(exc).__name__}: {exc})') from exc
    config = policy.config  # load_policy's strict load already rejects weights of the wrong width
    try:
        feature_layout(config)
    except AssertionError as exc:
        raise ModelLoadError(f'The explorer cannot lay out this encoding config: {exc}') from exc
    options = checkpoint.get('training_options') or {}
    validation = checkpoint.get('validation') or {}
    return policy, {'encoding': config.to_dict(), 'features': config.feature_count,
                    'max_players': config.max_players, 'history_length': config.history_length,
                    'encoding_version': checkpoint['encoding_config'].get('encoding_version'),
                    'heads_up': config.max_players == 2, 'hidden_dims': checkpoint['hidden_dims'],
                    'epoch': checkpoint.get('epoch'), 'dataset_profile': options.get('dataset_profile'),
                    'validation': {k: validation[k] for k in ('loss', 'accuracy', 'decision_count')
                                   if k in validation},
                    'validation_support': _action_support(validation),
                    'demo_note': checkpoint.get('demo_note')}


def _action_support(validation: dict) -> dict:
    """Examples per action in the checkpoint's stored validation results (empty if not stored)."""
    per_action = validation.get('per_action')
    if not isinstance(per_action, dict):
        return {}
    return {action: per_action[action]['support'] for action in ACTION_ORDER
            if isinstance(per_action.get(action), dict) and isinstance(per_action[action].get('support'), int)}


# Model picker: checkpoints the app knows by name, relative to the repository root. Only entries whose
# file exists are offered; a missing one gets its own note (missing_note) in the sidebar. Seat count,
# history length and feature width always come from the loaded checkpoint's encoding config, never
# from this list.
REPO_ROOT = Path(__file__).resolve().parents[1]
CUSTOM_CHOICE = 'Custom path or upload'
NO_MODEL_CHOICE = 'No model (encoding only)'
KNOWN_MODELS = (
    {'key': 'robot-full', 'label': 'Robot full', 'path': 'data/training/robot-full-20261201-110818/best.pt'},
    {'key': 'robot-pilot', 'label': 'Robot pilot', 'path': 'data/training/robot-pilot/best.pt'},
    {'key': 'human-full', 'label': 'Human full', 'path': 'data/training/human-full-20261202-120412/best.pt',
     'missing_note': 'best.pt is not in git; only its report.json, results and plots are'},
)
# Runs known to have no fold labels in their training data. Used only when neither the checkpoint
# nor a matching report.json next to it records fold counts: the human run's report.json has
# action_counts f=0 in every split and missing_training_actions ['f'].
NO_FOLD_RUN_DIRS = frozenset({'human-full-20261202-120412'})


def known_models(root: Path | None = None) -> list[dict]:
    """KNOWN_MODELS with an absolute 'file' and whether it exists ('available'); root defaults to REPO_ROOT."""
    root = REPO_ROOT if root is None else root
    return [{**model, 'file': Path(root) / model['path'], 'available': (Path(root) / model['path']).is_file()}
            for model in KNOWN_MODELS]


def initial_choice(models: list[dict], env_path: str = '') -> tuple[str, str]:
    """(picker option, custom path) to start with.

    POKERBOT_CHECKPOINT wins: a known available model if it points at one, else the custom path.
    Without it, the full robot model if present, else no model.
    """
    env_path = env_path.strip()
    if env_path:
        target = Path(env_path).expanduser().resolve()
        for model in models:
            if model['available'] and model['file'].resolve() == target:
                return model['label'], ''
        return CUSTOM_CHOICE, env_path
    robot_full = next((m for m in models if m['key'] == 'robot-full' and m['available']), None)
    return (robot_full['label'], '') if robot_full else (NO_MODEL_CHOICE, '')


def run_report(path: str | Path, info: dict) -> dict | None:
    """Facts from the report.json next to a checkpoint file, or None.

    The report is used only if its encoding config and best epoch match the loaded checkpoint, so a
    report from another run (or another epoch's checkpoint) is never shown as this model's result.
    """
    report_path = Path(path).expanduser().parent / 'report.json'
    try:
        report = json.loads(report_path.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(report, dict) or not isinstance(report.get('dataset'), dict):
        return None
    dataset = report['dataset']
    if dataset.get('encoding_config') != info['encoding'] or report.get('best_epoch') != info.get('epoch'):
        return None
    test = report.get('test') if isinstance(report.get('test'), dict) else {}
    splits = dataset.get('splits') if isinstance(dataset.get('splits'), dict) else {}
    fold_counts = {}
    for split, data in splits.items():
        counts = data.get('action_counts') if isinstance(data, dict) else None
        if isinstance(counts, dict) and isinstance(counts.get('f'), int):
            fold_counts[split] = counts['f']
    missing = dataset.get('missing_training_actions')
    return {'file': str(report_path), 'best_epoch': report['best_epoch'],
            'test': {k: test[k] for k in ('accuracy', 'loss', 'decision_count')
                     if isinstance(test.get(k), (int, float)) and not isinstance(test.get(k), bool)},
            'fold_counts': fold_counts,
            'missing_training_actions': list(missing) if isinstance(missing, list) else []}


def report_label(report: dict) -> str | None:
    """'Test accuracy ...' from a matching report.json, or None if it has no test accuracy."""
    test = report.get('test') or {}
    if 'accuracy' not in test:
        return None
    parts = [f'Test accuracy {test["accuracy"]:.2%}']
    if 'decision_count' in test:
        parts.append(f'on {test["decision_count"]:,} decisions')
    parts.append(f'(best epoch {report["best_epoch"]}, from {Path(report["file"]).parent.name}/report.json)')
    return ' '.join(parts)


def no_fold_reason(info: dict, report: dict | None = None, path: str | Path | None = None) -> str | None:
    """Why the model never learned to fold, or None. Uses recorded data first, the run directory last."""
    if report and (report['fold_counts'] or 'f' in report['missing_training_actions']):
        counts = report['fold_counts']
        if 'f' in report['missing_training_actions'] or counts.get('train') == 0:
            shown = ', '.join(f'{split} {count:,}' for split, count in counts.items())
            if shown:
                return f'its report.json counts these fold labels per split: {shown}.'
            return "its report.json lists fold ('f') under missing_training_actions."
        return None
    support = (info.get('validation_support') or {})
    if 'f' in support:
        if support['f'] == 0:
            return ('the validation results saved in the checkpoint have 0 fold examples. No report.json '
                    'with training counts sits next to it.')
        return None
    if path is not None and Path(path).expanduser().parent.name in NO_FOLD_RUN_DIRS:
        return (f'it sits in the {Path(path).expanduser().parent.name} run directory, whose training data had '
                'no fold labels. Neither the checkpoint nor a matching report.json records fold counts.')
    return None


def no_fold_warning(reason: str) -> str:
    return ('This model never had fold as a training label, so its fold probability means nothing. '
            f'Source: {reason}')


def model_label(info: dict, name: str) -> str:
    """One line naming the loaded model, built only from keys present in the checkpoint."""
    seats = 'heads-up (2 players)' if info['heads_up'] else f'up to {info["max_players"]} players'
    parts = [seats, f'history {info["history_length"]}', f'{info["features"]} features']
    if info.get('encoding_version') is not None:
        parts.append(f'encoding v{info["encoding_version"]}')
    if info.get('dataset_profile'):
        parts.append(f'profile {info["dataset_profile"]}')
    if info.get('epoch') is not None:
        parts.append(f'best epoch {info["epoch"]}')
    validation = info.get('validation') or {}
    if 'loss' in validation:
        parts.append(f'validation loss {validation["loss"]:.3f}')
    if 'accuracy' in validation:
        parts.append(f'validation accuracy {validation["accuracy"]:.1%}')
    return f'{name}: ' + ', '.join(parts)


def model_note(info: dict) -> str:
    """How the app uses the model's seat count."""
    if info['heads_up']:
        return ('Heads-up model: the decision explorer and the play table both run with 2 players, '
                'matching its training.')
    return (f'{info["max_players"]}-seat model: the explorer allows 2 to {info["max_players"]} players, but '
            'Play vs bot is heads-up, which is outside most of what this model was trained on.')


def fallback_message(error: Exception) -> str:
    return (f'Could not use this checkpoint. {str(error).rstrip(".")}. The app keeps running without a model: '
            f'the explorer uses the default {DEFAULT_CONFIG.max_players}-seat layout ({DEFAULT_CONFIG.feature_count} '
            'features) and shows no probabilities, and Play vs bot is off.')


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
