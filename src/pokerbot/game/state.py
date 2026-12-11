# Typed containers for decision snapshots, prior actions, and training targets.
# @dataclass generates initializers and other standard record methods.
from dataclasses import dataclass, field
from math import isfinite
from decimal import Decimal
from typing import Any


def _chip_sum(*amounts: int | float) -> int | float:
    """Calculate with decimal chip values, then expose ordinary encoder numbers.

    Float subtraction can leave an all-in player with a phantom positive stack
    or put a recorded all-in fractionally above its legal maximum.
    """
    total = sum((Decimal(str(amount)) for amount in amounts), Decimal(0))
    return int(total) if total == total.to_integral_value() else float(total)


@dataclass(frozen=True)
class ActionRecord:
    # One historical player action; player identifies the acting seat.
    player: int
    action: str
    # Chips added by this historical action; zero for checks and folds.
    amount: int | float = 0
    # Street at the time of this action, required by the history encoder.
    street: str = field(kw_only=True)


@dataclass
class TargetAction:
    # The observed action to predict from the corresponding decision snapshot.
    action: str
    # PHH raise-to total for cbr, zero for cc/f; differs from history amounts.
    amount: int | float = 0


@dataclass
class PokerState:
    # Snapshot immediately before one player acts. Per-player arrays should use
    # the same seat ordering so stacks, bets, and status refer to the same players.
    # Source hand details and the decision's index within that hand.
    decision_index: int

    # Acting player identifier and table position (for example, button or blind).
    player: int
    # Numeric button offset for the model and a readable position for reports.
    offset_from_button: int
    position: str

    # The acting player's private cards, shared board cards, and betting street
    # (preflop, flop, turn, or river).
    hole_cards: list[str]
    board: list[str]
    street: str

    # Pot size and each player's remaining chips BEFORE the target action.
    pot: int | float
    stacks: list[int | float]

    # Each player's contribution this betting round and the additional chips
    # the acting player must put in to call.
    bets: list[int | float]
    to_call: int | float

    # Per-player flags indicating who is still active in the hand.
    active_players: list[bool]

    # Prior actions provide context for this decision. default_factory creates
    # a fresh list for each state, avoiding shared mutable defaults.
    action_history: list[ActionRecord] = field(default_factory=list)

    # Action names available to the acting player at this decision.
    legal_actions: list[str] = field(default_factory=list)

    # Observed action used as the training label; None when no label is attached.
    target: TargetAction | None = None
    # Source details and normalization values; these are not model features.
    metadata: dict[str, Any] = field(default_factory=dict)
    # Raw raise-to bounds; None when raising is unavailable. These are not
    # additional encoder features. A short all-in may make both bounds equal.
    min_raise_to: int | float | None = None
    max_raise_to: int | float | None = None

@dataclass
class GameState:
    stacks: list[int | float]
    bets: list[int | float]
    pot: int | float
    board: list[str]
    street: str
    active_players: list[bool]
    action_history: list[ActionRecord]
    hole_cards: dict
    big_blind: int | float
    button: int
    last_full_raise: int | float
    # Wager faced after a player's last action, for individual reopening rights.
    acted_at: dict[int, int | float] = field(default_factory=dict)
    pending_players: set[int] = field(default_factory=set)
    next_player: int | None = None

    # Main driver for updating the game state from chronological actions.
    def apply_action(self, action: dict) -> None:
        self.validate_action(action)
        if action["type"] == "d":
            if action["action"] == "db":
                self._apply_deal_board(action["cards"])
                self.reset_betting_round()

            else:
                self._apply_deal_hole(action["player"], action["cards"])

        else:
            if action["action"] == "cbr":
                self._apply_cbr(action["player"], action["amount"])

            elif action["action"] == "cc":
                self._apply_cc(action["player"])

            elif action["action"] == "f":
                self._apply_fold(action["player"])
            # Show/muck adds no betting history. generate_states reconstructs
            # a player's own revealed cards separately at their initial deal.
            elif action["action"] == "sm":
                return

            self.pending_players.discard(action["player"])
            self._refresh_pending()
            self._advance_turn(action['player'])


    @classmethod
    def from_hand(cls, hand: dict):
        from pokerbot.data.phh import validate_hand
        validate_hand(hand)

        stacks = hand["starting_stacks"].copy()
        blinds = hand["blinds_or_straddles"].copy()
        antes = hand["antes"].copy()

        bets = [0] * len(stacks)

        pot = 0

        street = "preflop"

        for player in range(len(stacks)):
            ante = min(stacks[player], antes[player])
            blind = min(_chip_sum(stacks[player], -ante), blinds[player])
            bets[player] = blind
            forced_chips = _chip_sum(blind, ante)

            stacks[player] = _chip_sum(stacks[player], -forced_chips)
            pot = _chip_sum(pot, forced_chips)

        metadata = hand.get("metadata") or {}
        big_blind = metadata.get("big_blind", blinds[0] if len(stacks) == 2 else blinds[1])
        state = cls(
            stacks=stacks,
            bets=bets,
            pot=pot,
            board=[],
            street=street,
            active_players=[True] * len(stacks),
            action_history=[],
            hole_cards={},
            big_blind=big_blind,
            button=metadata.get("button", len(stacks) - 1),
            last_full_raise=big_blind,
            pending_players={p for p, stack in enumerate(stacks) if stack > 0},
        )
        state._refresh_pending()
        # PHH player order: BB is seat 0 heads-up, seat 1 otherwise.
        state._advance_turn(0 if len(stacks) == 2 else 1)
        return state

    # Current street wager, including the opening blind when it was short.
    def current_bet(self) -> int | float:
        # A short big blind does not lower the opening wager when two players
        # still have chips available to contest further betting.
        floor = self.big_blind if self.street == "preflop" and len(self._can_act()) > 1 else 0
        return max(max(self.bets), floor)

    # Amount owed by this player before limiting a call to their remaining stack.
    def to_call(self, player: int) -> int | float:
        # The raw amount owed, before the remaining-stack cap is applied.
        return max(0, _chip_sum(self.current_bet(), -self.bets[player]))

    def _can_act(self) -> list[int]:
        return [p for p, active in enumerate(self.active_players) if active and self.stacks[p] > 0]

    def _refresh_pending(self) -> None:
        # Once nobody can contest another wager, no more betting turns are due.
        available = self._can_act()
        self.pending_players.intersection_update(available)
        if sum(self.active_players) <= 1:
            self.pending_players.clear()
        elif len(available) == 1 and self.to_call(available[0]) == 0:
            self.pending_players.clear()

    def _advance_turn(self, after: int) -> None:
        """Find the next pending player clockwise, skipping folded/all-in seats."""
        self.next_player = next((
            (after + offset) % len(self.stacks)
            for offset in range(1, len(self.stacks) + 1)
            if (after + offset) % len(self.stacks) in self.pending_players
        ), None)

    def validate_round_complete(self) -> None:
        """A hand log must not stop while a betting decision is still owed."""
        if self.pending_players:
            raise ValueError(f'Incomplete betting round: expected p{self.next_player + 1}')

    def legal_actions(self, player: int) -> list[str]:
        if player not in self.pending_players or player != self.next_player:
            return []
        # Human records include voluntary folds even when checking is free.
        actions = ['f', 'cc']
        # Another non-all-in opponent must be able to contest additional chips.
        reopened = player not in self.acted_at or (
            _chip_sum(self.current_bet(), -self.acted_at[player]) >= self.last_full_raise
        )
        if (reopened and self.stacks[player] > self.to_call(player)
                and any(p != player and _chip_sum(self.bets[p], self.stacks[p]) > self.current_bet()
                        for p in self._can_act())):
            actions.append('cbr')
        return actions

    def min_raise_to(self, player: int) -> int | float | None:
        if 'cbr' not in self.legal_actions(player):
            return None
        return min(_chip_sum(self.current_bet(), self.last_full_raise),
                   _chip_sum(self.bets[player], self.stacks[player]))

    def max_raise_to(self, player: int) -> int | float | None:
        if 'cbr' not in self.legal_actions(player):
            return None
        return _chip_sum(self.bets[player], self.stacks[player])

    def validate_action(self, action: dict) -> None:
        """Reject invalid state transitions before capturing a training label."""
        kind, code, player = action['type'], action['action'], action['player']
        if kind not in ('d', 'p'):
            raise ValueError('Unsupported event type')
        if code != 'db' and (type(player) is not int or not 0 <= player < len(self.stacks)):
            raise ValueError('Player is outside the table')
        if kind == 'd':
            cards = action['cards']
            if code == 'db':
                expected = 3 if not self.board else 1
                if len(self.board) >= 5 or len(cards) != expected or '??' in cards:
                    raise ValueError('Expected a known three-card flop or one-card turn/river')
                if self.pending_players:
                    raise ValueError('Board dealt before betting finished')
                if sum(self.active_players) <= 1:
                    raise ValueError('Board dealt after the hand ended by folds')
                known = self.board + [c for hand in self.hole_cards.values() for c in hand if c != '??']
            elif code == 'dh':
                if len(cards) != 2 or player in self.hole_cards or self.action_history:
                    raise ValueError('Expected one two-card initial deal per player')
                known = self.board + [c for hand in self.hole_cards.values() for c in hand if c != '??']
            else:
                raise ValueError('Unsupported dealer event')
            known += [card for card in cards if card != '??']
            if len(known) != len(set(known)):
                raise ValueError('Duplicate card in the hand')
            return
        if code == 'sm':
            return
        if self.next_player is not None and player != self.next_player:
            raise ValueError(f'Out-of-turn action by p{player + 1}; expected p{self.next_player + 1}')
        if code not in self.legal_actions(player):
            raise ValueError(f'Illegal betting action {code!r} for player {player}')
        if code == 'cbr':
            amount = action['amount']
            if (not isinstance(amount, (int, float)) or isinstance(amount, bool)
                    or not isfinite(amount)
                    or not self.min_raise_to(player) <= amount <= self.max_raise_to(player)):
                raise ValueError('Raise-to amount is outside the legal bounds')

    def _apply_deal_board(self, cards: list[str]) -> None:
        self._return_uncalled_bet()
        self.board.extend(cards)
        match len(self.board):
            case 3:
                self.street = "flop"
            case 4:
                self.street = "turn"
            case 5:
                self.street = "river"

    def _apply_deal_hole(self, player: int, cards: list[str]) -> None:
        self.hole_cards[player] = cards

    def _apply_cbr(self, player: int, bet: int | float):
        # PHH records a raise-to total. History stores only chips added now.
        previous_bet = self.current_bet()
        chips_bet = _chip_sum(bet, -self.bets[player])

        self.stacks[player] = _chip_sum(self.stacks[player], -chips_bet)
        self.pot = _chip_sum(self.pot, chips_bet)
        
        self.bets[player] = bet
        increment = _chip_sum(bet, -previous_bet)
        # A short all-in can increase the wager without resetting the minimum
        # full-raise size for players who have already acted.
        if increment >= self.last_full_raise:
            self.last_full_raise = increment
        self.acted_at[player] = bet
        self.pending_players = set(self._can_act()) - {player}
        self.action_history.append(
            ActionRecord(
                player=player,
                action="cbr",
                amount=chips_bet,
                street=self.street,
            )
        )  

    def _apply_cc(self, player: int):
        if self.bets[player] == self.current_bet():
            self.action_history.append(
                ActionRecord(
                    player=player,
                    action="cc",
                    street=self.street,
                )
            )
        else:
            chips_bet = min(self.to_call(player), self.stacks[player])
            
            self.stacks[player] = _chip_sum(self.stacks[player], -chips_bet)
            self.pot = _chip_sum(self.pot, chips_bet)
                
            self.bets[player] = _chip_sum(self.bets[player], chips_bet)
            self.action_history.append(
                    ActionRecord(
                        player=player,
                        action="cc",
                        amount= chips_bet,
                        street=self.street,
                    )
            )

        self.acted_at[player] = self.current_bet()

    def _apply_fold(self, player: int):
        self.active_players[player] = False
        self.action_history.append(
            ActionRecord(
                player=player,
                action="f",
                street=self.street,
            )
        )

    def reset_betting_round(self):
        self.bets[:] = [0] * len(self.bets)
        self.last_full_raise = self.big_blind
        self.acted_at.clear()
        self.pending_players = set(self._can_act())
        self._refresh_pending()
        self._advance_turn(self.button)

    def _return_uncalled_bet(self) -> None:
        """Return excess contribution before the next board street is captured."""
        ordered = sorted(self.bets)
        excess = _chip_sum(ordered[-1], -ordered[-2])
        if excess > 0:
            player = self.bets.index(ordered[-1])
            self.bets[player] = _chip_sum(self.bets[player], -excess)
            self.stacks[player] = _chip_sum(self.stacks[player], excess)
            self.pot = _chip_sum(self.pot, -excess)
