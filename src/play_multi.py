"""Standalone multiplayer CLI: one human against copies of a saved policy.

From the repository root:
    .venv/bin/python src/play_multi.py \
        data/training/human-full-20261202-120412/best.pt --players 6

This entry point does not modify the existing heads-up CLI or web app. Each
hand resets stacks, rotates positions, and uses the same checkpoint for every
bot. Bot observations contain only that bot's cards and public information.
"""

import argparse
from pathlib import Path
import random

from pokerkit import Automation, NoLimitTexasHoldem

from pokerbot.learning.trainer import load_policy
from pokerbot.play.environment import HeadsUpGame, policy_action
from pokerbot.play.terminal import human_action


class MultiPlayerGame(HeadsUpGame):
    """Reuse dealer/actions; supply multiplayer setup, positions and results.

    PokerKit seats are clockwise: SB at 0, BB at 1, button at N-1. The
    runner rotates participant identities through these engine seats each hand.
    """

    def __init__(self, *, seed=42, starting_stacks=(200,) * 6,
                 small_blind=1, big_blind=2):
        if (type(small_blind) is not int or type(big_blind) is not int
                or not 0 < small_blind <= big_blind
                or not 3 <= len(starting_stacks) <= 10
                or any(type(s) is not int or s < big_blind for s in starting_stacks)):
            raise ValueError('Use 3 to 10 integer stacks of at least one big blind and positive integer blinds')
        self.player_count = len(starting_stacks)
        self.button = self.player_count - 1
        self.big_blind = big_blind
        self.initial_stacks = list(starting_stacks)
        self.seed = seed
        self.history = []
        self.actions = []
        self.deck = [rank + suit for rank in '23456789TJQKA' for suit in 'cdhs']
        random.Random(seed).shuffle(self.deck)
        self.state = NoLimitTexasHoldem.create_state(
            (Automation.ANTE_POSTING, Automation.BET_COLLECTION,
             Automation.BLIND_OR_STRADDLE_POSTING, Automation.RUNOUT_COUNT_SELECTION,
             Automation.HOLE_CARDS_SHOWING_OR_MUCKING, Automation.HAND_KILLING,
             Automation.CHIPS_PUSHING, Automation.CHIPS_PULLING),
            True, 0, (small_blind, big_blind) + (0,) * (self.player_count - 2),
            big_blind, starting_stacks, self.player_count,
        )
        self._advance_dealer()
        self.initial_cards = [[repr(c) for c in cards] for cards in self.state.hole_cards]

    def position(self, player):
        offset = (player - self.button) % self.player_count
        if offset < 3:
            return ('BTN', 'SB', 'BB')[offset]
        if offset == self.player_count - 1:
            return 'CO'
        if offset == self.player_count - 2:
            return 'HJ'
        return 'UTG' if offset == 3 else f'UTG+{offset - 3}'

    def observation(self):
        # The base observation's arrays and legal actions come from PokerKit.
        # Replace all three heads-up position fields before encoding the state.
        state = super().observation()
        if state is not None:
            state.offset_from_button = (state.player - self.button) % self.player_count
            state.position = self.position(state.player)
            state.metadata['button'] = self.button
        return state

    def result(self):
        result = super().result()
        folded = {action['player'] for action in self.actions if action['action'] == 'f'}
        remaining = [seat for seat in range(self.player_count) if seat not in folded]
        # A final fold can still lead to a multiway all-in showdown. Settlement
        # may muck losing hands, so use recorded folds rather than final statuses.
        result['showdown'] = len(remaining) > 1
        result['showdown_players'] = remaining if result['showdown'] else []
        return result


def participant(seat, human, players):
    """Keep bot identities clockwise from the human as the button rotates."""
    identity = (seat - human) % players
    return 'You' if identity == 0 else f'Bot {identity}'


def show_table(game, state, human):
    print(f'\n{state.street.upper()} | Board: {" ".join(state.board) or "(none)"}'
          f' | Pot: {state.pot} chips')
    print(f'Your cards: {" ".join(game.initial_cards[human])}')
    print(f'{"Player":<9} {"Position":<9} {"Stack":>8} {"Bet":>8}  Status')
    for seat in range(game.player_count):
        status = ('folded' if not state.active_players[seat] else
                  'all-in' if state.stacks[seat] == 0 else
                  'to act' if seat == state.player else 'in hand')
        print(f'{participant(seat, human, game.player_count):<9} '
              f'{game.position(seat):<9} {state.stacks[seat]:>8} '
              f'{state.bets[seat]:>8}  {status}')
    print(f'To call: {min(state.to_call, state.stacks[human])} chips')


def play(policy, *, players=6, hands=20, stack_bb=100, seed=42, input_fn=input):
    if type(players) is not int or not 3 <= players <= 10:
        raise ValueError('Choose 3 to 10 total players, including yourself')
    if players > policy.config.max_players:
        raise ValueError(f'This checkpoint supports at most {policy.config.max_players} players; '
                         f'choose a model that supports {players} players (such as the human model)')
    if type(hands) is not int or hands <= 0 or type(stack_bb) is not int or stack_bb <= 0:
        raise ValueError('Hands and stack size must be positive integers')
    rng = random.Random(seed + 1)
    totals = [0] * players
    completed = 0
    print(f'{players}-player No-Limit Hold\'em: you vs {players - 1} bots. No rake.')
    print(f'Blinds 1/2 chips; {stack_bb} BB per player; stacks reset each hand; positions rotate.')
    print('All bots use the same model, sample actions separately, and use fixed bet sizing.')
    print('Amounts are chips. f = fold; c = check/call; r TOTAL = raise to; a = all-in; q = quit.')
    for hand in range(hands):
        human = (players - 1 - hand) % players
        game = MultiPlayerGame(seed=seed + hand, starting_stacks=(stack_bb * 2,) * players)
        print(f'\n--- Hand {hand + 1}/{hands}: you are {game.position(human)} ---')
        print(f'Your cards: {" ".join(game.initial_cards[human])}')
        print(' | '.join(f'{participant(seat, human, players)}: {game.position(seat)}'
                         for seat in range(players)))
        last_street = None
        while not game.finished:
            state = game.observation()
            if state.street != last_street:
                print(f'\n{state.street.upper()} | Board: {" ".join(state.board) or "(none)"}')
                last_street = state.street
            if state.player == human:
                show_table(game, state, human)
                selected = human_action(state, input_fn)
                if selected is None:
                    print(f'\nSession ended: {completed} completed hands, {totals[0] / 2:+.1f} BB. '
                          'Current hand excluded.')
                    return
            else:
                selected = policy_action(policy, state, rng)
            action, amount = selected
            description = ('folds' if action == 'f' else
                           f'raises to {amount}' if action == 'cbr' else
                           'checks' if state.to_call == 0 else
                           f'calls {min(state.to_call, state.stacks[state.player])}')
            print(f'{participant(state.player, human, players)} ({state.position}) {description}')
            game.step(*selected)
        result = game.result()
        completed += 1
        print(f'\nFinal board: {" ".join(result["board"]) or "(none)"}')
        if result['showdown']:
            print('Showdown:')
            for seat in result['showdown_players']:
                print(f'  {participant(seat, human, players)}: {" ".join(result["hole_cards"][seat])}')
        else:
            print('Hand ended without a showdown.')
        print('Hand results (net BB):')
        for identity in range(players):
            seat = (human + identity) % players
            payoff = result['payoffs'][seat]
            totals[identity] += payoff
            print(f'  {participant(seat, human, players)}: {payoff / 2:+.1f}')
        print(f'Your session: {totals[0] / 2:+.1f} BB over {completed} hands.')
        if hand + 1 < hands:
            try:
                answer = input_fn('Enter for next hand, or q to quit: ').strip().lower()
            except (EOFError, KeyboardInterrupt):
                answer = 'q'
            if answer == 'q':
                break
    print(f'\nSession ended: {completed} completed hands, {totals[0] / 2:+.1f} BB.')


def main(argv=None):
    parser = argparse.ArgumentParser(description='Play multiplayer poker against a saved model (6 players by default)')
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--players', type=int, choices=range(3, 11), default=6,
                        help='total players including you (default: 6)')
    parser.add_argument('--hands', type=int, default=20)
    parser.add_argument('--stack-bb', type=int, default=100)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    args = parser.parse_args(argv)
    try:
        if args.hands <= 0 or args.stack_bb <= 0:
            raise ValueError('Hands and stack size must be positive')
        policy = load_policy(args.checkpoint, device=args.device)
        play(policy, players=args.players, hands=args.hands, stack_bb=args.stack_bb, seed=args.seed)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
