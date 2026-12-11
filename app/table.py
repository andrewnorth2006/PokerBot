"""Turn a decision snapshot or a live heads-up game into the JSON the table component draws.

Seats are listed from the hero clockwise (index 0 is always the hero). An opponent's
cards are None (face down) while they hold them, [] once folded, and appear only at
showdown, so hidden cards never reach the browser. Play events carry their street so the
component can sweep bets and deal the board between streets in the order they happened.
"""

from pokerbot.encoding.encoder import STREET_ORDER
from pokerbot.game.state import PokerState
from pokerbot.play.environment import HeadsUpGame

HIDDEN = [None, None]


def action_text(action: str, amount=0, raise_to=None) -> str:
    if action == 'f':
        return 'Fold'
    if action == 'cc':
        return f'Call {amount:g}' if amount else 'Check'
    return f'Bet/raise to {raise_to:g}' if raise_to is not None else f'Bet/raise +{amount:g}'


def _last_actions(records, seats: int) -> list[str | None]:
    """Most recent action text per seat from (player, text) pairs."""
    last = [None] * seats
    for player, text in records:
        last[player] = text
    return last


def table_from_state(state: PokerState) -> dict:
    """Explorer view: the hero is to act; opponents' cards stay face down."""
    n = len(state.stacks)
    order = [(state.player + i) % n for i in range(n)]
    button = (state.player - state.offset_from_button) % n
    last = _last_actions([(r.player, action_text(r.action, r.amount)) for r in state.action_history], n)
    seats = [{
        'name': 'Hero' if seat == state.player else f'Seat {seat}',
        'position': 'BTN' if seat == button else '',
        'stack': state.stacks[seat], 'bet': state.bets[seat], 'active': bool(state.active_players[seat]),
        'cards': list(state.hole_cards) if seat == state.player else (HIDDEN if state.active_players[seat] else []),
        'last': last[seat],
    } for seat in order]
    return {'mode': 'explorer', 'hand_id': 'explorer', 'street': state.street, 'board': list(state.board),
            'pot': state.pot, 'big_blind': state.metadata['big_blind'], 'button': order.index(button),
            'actor': 0, 'seats': seats, 'events': [], 'result': None}


def table_from_game(game: HeadsUpGame, human: int, hand_id: str) -> dict:
    """Play view of a HeadsUpGame (seat 1 is the button/SB); the bot's cards show only at showdown."""
    # This is the browser payload. Hide the bot's actual cards until showdown,
    # including during folds, so the UI cannot reveal them ahead of play.
    s = game.state
    order = [human, 1 - human]
    result = game.result() if game.finished else None
    showdown = bool(result and result['showdown'])
    last = _last_actions([(a['player'], action_text(a['action'], a['chips_added'], a['raise_to']))
                          for a in game.actions], 2)
    seats = []
    for seat in order:
        folded = any(a['player'] == seat and a['action'] == 'f' for a in game.actions)
        if seat == human or showdown:
            cards = list(game.initial_cards[seat])
        else:
            cards = [] if folded else HIDDEN
        seats.append({'name': 'You' if seat == human else 'Bot', 'position': 'BTN/SB' if seat == 1 else 'BB',
                      'stack': s.stacks[seat], 'bet': s.bets[seat], 'active': not folded,
                      'cards': cards, 'last': last[seat]})
    board = game.board
    street = STREET_ORDER[s.street_index] if s.street_index is not None else (
        {0: 'preflop', 3: 'flop', 4: 'turn', 5: 'river'}[len(board)])
    events = [{'seq': i, 'seat': order.index(a['player']), 'action': a['action'], 'street': a['street'],
               'amount': a['chips_added'], 'text': action_text(a['action'], a['chips_added'], a['raise_to'])}
              for i, a in enumerate(game.actions)]
    summary = None
    if result:
        payoffs = [result['payoffs'][seat] for seat in order]
        summary = {'payoffs': payoffs, 'showdown': showdown,
                   'winners': [i for i, p in enumerate(payoffs) if p == max(payoffs)]}
    return {'mode': 'play', 'hand_id': hand_id, 'street': street, 'board': board, 'pot': s.total_pot_amount,
            'big_blind': game.big_blind, 'button': order.index(1),
            'actor': None if game.finished else order.index(s.actor_index),
            'seats': seats, 'events': events, 'result': summary}
