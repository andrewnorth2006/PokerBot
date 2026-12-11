"""Complete heads-up no-limit hands backed by PokerKit's rules and settlement."""

import math
import random

from pokerkit import Automation, NoLimitTexasHoldem

from pokerbot.encoding.encoder import STREET_ORDER
from pokerbot.game.state import ActionRecord, PokerState


class HeadsUpGame:
    """Seat 0 is BB; seat 1 is button/SB, matching the PHH training convention.

    Each game is one independent cash-game-style hand, with no rake and one
    board. The runner alternates user/model seats and resets stacks each hand.
    No hidden opponent cards enter observation().
    """

    def __init__(self, *, seed=42, starting_stacks=(200, 200), small_blind=1, big_blind=2):
        if (len(starting_stacks) != 2 or any(type(s) is not int or s < big_blind for s in starting_stacks)
                or type(small_blind) is not int or type(big_blind) is not int
                or not 0 < small_blind <= big_blind):
            raise ValueError('Use two integer stacks at least one big blind and positive integer blinds')
        self.big_blind = big_blind
        self.initial_stacks = list(starting_stacks)
        self.seed = seed
        self.history = []
        self.actions = []
        self.deck = [rank + suit for rank in '23456789TJQKA' for suit in 'cdhs']
        random.Random(seed).shuffle(self.deck)
        self.state = NoLimitTexasHoldem.create_state(
            (Automation.ANTE_POSTING, Automation.BET_COLLECTION, Automation.BLIND_OR_STRADDLE_POSTING,
             Automation.RUNOUT_COUNT_SELECTION, Automation.HOLE_CARDS_SHOWING_OR_MUCKING,
             Automation.HAND_KILLING, Automation.CHIPS_PUSHING, Automation.CHIPS_PULLING),
            True, 0, (small_blind, big_blind), big_blind, starting_stacks, 2,
        )
        self._advance_dealer()
        self.initial_cards = [[repr(c) for c in cards] for cards in self.state.hole_cards]

    def _draw(self, count):
        return ''.join(self.deck.pop() for _ in range(count))

    def _advance_dealer(self):
        while self.state.status and self.state.actor_index is None:
            if self.state.can_deal_hole():
                self.state.deal_hole(self._draw(1))
            elif self.state.can_burn_card():
                self.state.burn_card(self._draw(1))
            elif self.state.can_deal_board():
                self.state.deal_board(self._draw(self.state.board_dealing_count))
            else:
                raise RuntimeError('Poker engine is waiting for an unsupported operation')

    @property
    def finished(self):
        return not self.state.status

    @property
    def board(self):
        return [repr(cards[0]) for cards in self.state.board_cards]

    def observation(self):
        # Construct a new view for the actor only. The other player's hole
        # cards remain in PokerKit's state and never enter the policy input.
        if self.finished:
            return None
        s = self.state
        player = s.actor_index
        actions = []
        if s.can_fold():
            actions.append('f')
        if s.can_check_or_call():
            actions.append('cc')
        if s.can_complete_bet_or_raise_to():
            actions.append('cbr')
        return PokerState(
            decision_index=len(self.history), player=player, offset_from_button=(player - 1) % 2,
            position='BTN/SB' if player == 1 else 'BB',
            hole_cards=[repr(c) for c in s.hole_cards[player]], board=self.board,
            street=STREET_ORDER[s.street_index], pot=s.total_pot_amount,
            stacks=list(s.stacks), bets=list(s.bets), to_call=max(s.bets) - s.bets[player],
            active_players=list(s.statuses), action_history=list(self.history), legal_actions=actions,
            target=None, metadata={'big_blind': self.big_blind, 'button': 1, 'schema_version': 2},
            min_raise_to=s.min_completion_betting_or_raising_to_amount if 'cbr' in actions else None,
            max_raise_to=s.max_completion_betting_or_raising_to_amount if 'cbr' in actions else None,
        )

    def step(self, action, amount=None):
        if self.finished:
            raise ValueError('The hand has already ended')
        observation = self.observation()
        if action not in observation.legal_actions:
            raise ValueError(f'Illegal action: {action}; available: {observation.legal_actions}')
        if action != 'cbr' and amount is not None:
            raise ValueError('Only raises accept an amount')
        # Raises use a raise-to total. Bot turns get that amount from the
        # sizing rule; human turns provide it through the play controls.
        if action == 'cbr':
            if type(amount) is not int or not observation.min_raise_to <= amount <= observation.max_raise_to:
                raise ValueError(f'Raise to an integer from {observation.min_raise_to} to {observation.max_raise_to}')
            self.state.complete_bet_or_raise_to(amount)
            added = amount - observation.bets[observation.player]
        elif action == 'cc':
            added = self.state.check_or_call().amount
        else:
            self.state.fold()
            added = 0
        self.history.append(ActionRecord(observation.player, action, added, street=observation.street))
        self.actions.append({'player': observation.player, 'action': action, 'raise_to': amount,
                             'chips_added': added, 'street': observation.street})
        self._advance_dealer()
        if self.finished and sum(self.state.stacks) != sum(self.initial_stacks):
            raise RuntimeError('Game settlement did not conserve chips')

    def result(self):
        if not self.finished:
            raise ValueError('The hand has not ended')
        return {'seed': self.seed, 'board': self.board, 'hole_cards': self.initial_cards,
                'starting_stacks': self.initial_stacks, 'stacks': list(self.state.stacks),
                'payoffs': [s - initial for s, initial in zip(self.state.stacks, self.initial_stacks)],
                'showdown': bool(self.actions and self.actions[-1]['action'] != 'f'),
                'actions': self.actions}


def raise_size(state, *, pot_fraction=.5):
    """Fixed initial sizing policy: open to 3 BB, otherwise raise half the pot.

    A raise adds half of the pot after calling to the current highest bet.
    All sizes are integer chips and clamped to the engine's legal bounds.
    """
    if 'cbr' not in state.legal_actions:
        raise ValueError('Raising is unavailable')
    if not math.isfinite(pot_fraction) or pot_fraction <= 0:
        raise ValueError('Pot fraction must be finite and positive')
    if state.street == 'preflop' and max(state.bets) <= state.metadata['big_blind']:
        amount = 3 * state.metadata['big_blind']
    else:
        amount = max(state.bets) + round(pot_fraction * (state.pot + state.to_call))
    return int(max(state.min_raise_to, min(state.max_raise_to, amount)))


def policy_action(policy, state, rng):
    probabilities = policy.predict(state)
    if probabilities is None:
        raise ValueError('Model returned no action for an active decision')
    action = rng.choices(list(probabilities), weights=list(probabilities.values()), k=1)[0]
    if action not in state.legal_actions:
        raise ValueError('Model selected an illegal action')
    return action, raise_size(state) if action == 'cbr' else None


def baseline_action(name, state, rng):
    if name == 'calling':
        action = 'cc'
    elif name == 'random':
        action = rng.choice(state.legal_actions)
    else:
        raise ValueError(f'Unknown baseline: {name}')
    return action, raise_size(state) if action == 'cbr' else None
