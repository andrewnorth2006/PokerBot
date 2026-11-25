# Typed containers for decision snapshots, prior actions, and training targets.
# @dataclass generates initializers and other standard record methods.
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ActionRecord:
    # One historical player action; player identifies the acting seat.
    player: int
    action: str
    # Chip amount associated with the action; defaults to zero when omitted.
    amount: int = 0


@dataclass
class TargetAction:
    # The observed action to predict from the corresponding decision snapshot.
    action: str
    # Chip amount associated with the action; defaults to zero when omitted.
    amount: int = 0


@dataclass
class PokerState:
    # Snapshot immediately before one player acts. Per-player arrays should use
    # the same seat ordering so stacks, bets, and status refer to the same players.
    # Source hand details and the decision's index within that hand.
    decision_index: int

    # Acting player identifier and table position (for example, button or blind).
    player: int
    #Int and String representation of position
    offset_from_button: int
    position: str

    # The acting player's private cards, shared board cards, and betting street
    # (preflop, flop, turn, or river).
    hole_cards: list[str]
    board: list[str]
    street: str

    # Pot size and each player's remaining chips BEFORE the target action.
    pot: int
    stacks: list[int]

    # Each player's contribution this betting round and the additional chips
    # the acting player must put in to call.
    bets: list[int]
    to_call: int

    # Per-player flags indicating who is still active in the hand.
    active_players: list[bool]

    # Prior actions provide context for this decision. default_factory creates
    # a fresh list for each state, avoiding shared mutable defaults.
    action_history: list[ActionRecord] = field(default_factory=list)

    # Action names available to the acting player at this decision.
    legal_actions: list[str] = field(default_factory=list)

    # Observed action used as the training label; None when no label is attached.
    target: TargetAction | None = None
    #Metadata on the hand
    metadata: dict[str, Any] = None

@dataclass
class GameState:
    stacks: list[int]
    bets: list[int]
    pot: int
    board: list[str]
    street: str
    active_players: list[bool]
    action_history: list[ActionRecord]
    hole_cards: dict

    def __post_init__(self) -> None:
        # Tracks whether a player has acted in the current betting round. Stud
        # hands deal extra hole cards to begin a new street, which is only a
        # new street once the previous round has seen betting.
        self._round_has_actions = False

    # this is our main driver for updating the gamestate depending on actions taken
    def apply_action(self, action: dict) -> None:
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


    @classmethod
    def from_hand(cls, hand: dict):

        stacks = hand["starting_stacks"].copy()
        blinds = hand["blinds_or_straddles"].copy()
        antes = hand["antes"].copy()

        bets = blinds.copy()

        pot = 0

        street = "preflop"

        for player in range(len(stacks)):
            forced_chips = blinds[player] + antes[player]

            stacks[player] -= forced_chips
            pot += forced_chips

        return cls(
            stacks=stacks,
            bets=bets,
            pot=pot,
            board=[],
            street=street,
            active_players=[True] * len(stacks),
            action_history=[],
            hole_cards={}
        )

    # checks to see what the current largest bet on the board is
    def current_bet(self) -> int:
        return max(self.bets)

    # checks to see much much a player needs to bet to call the largest bet
    def to_call(self, player: int) -> int:
        return self.current_bet() - self.bets[player]

    def _apply_deal_board(self, cards: list[str]) -> None:
        self.board.extend(cards)
        match len(self.board):
            case 3:
                self.street = "flop"
            case 4:
                self.street = "turn"
            case 5:
                self.street = "river"

    def _apply_deal_hole(self, player: int, cards: list[str]) -> None:
        # Stud hands deal another card to each player at the start of every
        # street, so later deals extend a player's cards instead of replacing
        # them. Seeing a deal to a player who already has cards after betting
        # has occurred marks the start of a new street.
        if player in self.hole_cards and self._round_has_actions:
            self.reset_betting_round()

        self.hole_cards.setdefault(player, []).extend(cards)

    def _apply_cbr(self, player: int, bet: int):
        chips_bet = bet - self.bets[player]

        self.stacks[player] -= chips_bet
        self.pot += chips_bet
        
        self.bets[player] = bet
        self.action_history.append(
            ActionRecord(
                player=player,
                action="cbr",
                amount=chips_bet
            )
        )
        self._round_has_actions = True

    def _apply_cc(self, player: int):
        if self.bets[player] == self.current_bet():
            self.action_history.append(
                ActionRecord(
                    player=player,
                    action="cc"
                )
            )
        else:
            chips_bet = self.current_bet() - self.bets[player]
            
            self.stacks[player] -= chips_bet
            self.pot += chips_bet
                
            self.bets[player] = self.current_bet()
            self.action_history.append(
                    ActionRecord(
                        player=player,
                        action="cc",
                        amount= chips_bet
                    )
            )
        self._round_has_actions = True

    def _apply_fold(self, player: int):
        self.active_players[player] = False
        self.action_history.append(
            ActionRecord(
                player=player,
                action="f"
            )
        )
        self._round_has_actions = True

    def reset_betting_round(self):
        self.bets[:] = [0] * len(self.bets)
        self._round_has_actions = False
