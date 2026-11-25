import copy
import math

from state_dataclasses import PokerState, TargetAction, GameState


_RANKS = "23456789TJQKA"
_SUITS = "cdhs"


def generate_states(hand: dict) -> list[PokerState]:
    states = []

    hand = _normalize_hand(hand)
    game_state = GameState.from_hand(hand)

    decision_index = 0

    for raw_action in hand["actions"]:

        action = parse_action(raw_action)
        
        if _is_training_decision(game_state, action):

            poker_state = create_poker_state(
                hand=hand,
                game_state=game_state,
                action=action,
                decision_index=decision_index
            )

            states.append(poker_state)

            decision_index += 1

        game_state.apply_action(_action_for_replay(hand, action))

    return states


def _action_for_replay(hand: dict, action: dict) -> dict:
    """Translate actions GameState does not model into equivalent bets.

    A stud bring-in (``pb``) is a forced wager with the amount stored at the
    hand level, so it is replayed as a bet. It is intentionally not treated as
    a strategic training decision.
    """
    if action["action"] != "pb":
        return action

    return {
        **action,
        "action": "cbr",
        "amount": hand.get("bring_in", 0),
    }


def _normalize_hand(hand: dict) -> dict:
    """Return a hand dictionary with the keys GameState expects.

    The PHH parser calls the blind list ``blinds`` while PHH files and the
    GameState dataclass use ``blinds_or_straddles``. Accept either spelling so
    parser output and raw PHH dictionaries can both be replayed. Stud hands
    have no blinds at all; their antes and bring-in are handled separately.
    """
    normalized = dict(hand)

    if "blinds_or_straddles" not in normalized:
        if "blinds" in normalized:
            normalized["blinds_or_straddles"] = normalized["blinds"]
        else:
            normalized["blinds_or_straddles"] = [0] * len(normalized["starting_stacks"])

    if "antes" not in normalized:
        normalized["antes"] = [0] * len(normalized["starting_stacks"])

    return normalized

def _parse_amount(raw_amount: str) -> int | float:
    """Parse a chip amount, keeping whole numbers as ints.

    PHH files from some sources (for example HandHQ) record chips as decimal
    values such as ``0.25`` or ``600.5``, so the amount cannot be read with
    ``int`` alone.
    """
    amount = float(raw_amount)
    if not math.isfinite(amount):
        raise ValueError(f"invalid chip amount: {raw_amount!r}")
    return int(amount) if amount.is_integer() else amount


def _is_known_card(card: str) -> bool:
    """Return True for a real two-character card such as ``As`` or ``7d``.

    PHH uses ``????`` (and similar placeholders) for hidden hole cards. Those
    placeholders must never be treated as observed cards.
    """
    return len(card) == 2 and card[0] in _RANKS and card[1] in _SUITS


def parse_action(raw_action: str) -> dict:
    a = {
        "type": None,
        "player": None,
        "action": None,
        "amount": 0,
        "cards": []
    }

    action_list = raw_action.split()
    if action_list[0] == "d":
        a["type"] = "d"
        card_string = action_list[-1]
        a["cards"] = [card_string[i:i+2] for i in range(0, len(card_string), 2)]
        if action_list[1] == "db": 
            a["action"] = "db"
        else: 
            a["action"] = "dh"
            a["player"] = int(action_list[2][1:]) - 1
    else:
        a["type"] = "p"
        a["player"] = int(action_list[0][1:]) - 1
        a["action"] = action_list[1]
        if action_list[1] == "cbr":
            a["amount"] = _parse_amount(action_list[2])
        elif action_list[1] in ("sm", "sd") and len(action_list) > 2:
            card_string = action_list[2]
            a["cards"] = [card_string[i:i+2] for i in range(0, len(card_string), 2)]

    return a


"""
    Return True if this decision should become
    a training example.
"""
def _is_training_decision(game_state: GameState, action: dict) -> bool:
    action_type = action['type']
    action_player = action['player']
    # Deals and showdowns are not strategic player decisions.
    if action_type != 'p':
        return False
    if action['action'] not in ('f', 'cc', 'cbr'):
        return False
    # If this player's hole cards aren't revealed, don't use it as a training
    # example. A placeholder deal such as ``d dh p1 ????`` does not count as
    # revealed.
    hole_cards = game_state.hole_cards.get(action_player)
    if not hole_cards or not all(_is_known_card(card) for card in hole_cards):
        return False
    return True


# Documentation refers to the helper without the leading underscore; keep both
# names available.
is_training_decision = _is_training_decision

def is_training_player(hand: dict, player: int) -> bool:
    """
    Return True if this player's decision should become
    a training example.

    A player is trainable when their hole cards are revealed somewhere in the
    hand. Actions from players whose cards were never dealt are still replayed,
    but they do not produce training states.
    """
    for raw_action in hand.get("actions", []):
        action = parse_action(raw_action)
        if (
            action["type"] == "d"
            and action["action"] == "dh"
            and action["player"] == player
            and action["cards"]
            and all(_is_known_card(card) for card in action["cards"])
        ):
            return True
    return False


def _get_legal_actions(game_state: GameState, player: int) -> list[str]:
    legal_actions = ['cc']
    if game_state.to_call(player= player) > 0:
        legal_actions.append('f')
    if game_state.stacks[player] > game_state.to_call(player= player):
        legal_actions.append('cbr')
    return legal_actions

def _derive_offset_from_position(game_state: GameState, hand: dict,  player: int) -> int:
    num_players = len(hand['blinds_or_straddles'])
    button =  num_players - 1
    offset = (player - button) % num_players
    return offset

def _derive_player_position(game_state: GameState, hand: dict,  player: int) -> str:
    num_players = len(hand['blinds_or_straddles'])
    offset = _derive_offset_from_position(game_state= game_state, hand= hand, player= player)
    if num_players == 2:
        if offset == 0:
            return 'BTN/SB'
        elif offset == 1:
            return 'BB'
    else:
        k = f" + {offset - 3}" if offset > 3 else ""
        match offset:
            case 0:
                return 'BTN'
            case 1: 
                return 'SB'
            case 2:
                return 'BB'
            case _:
                return f'UTG{k}'
            
                

def create_poker_state(hand: dict, game_state: GameState, action: dict, decision_index: int) -> PokerState:
    ta = TargetAction(action = action['action'], amount = action['amount'])
    action_player = action['player']
    
    ps = PokerState(
        decision_index = decision_index,
        player = action_player,
        position = _derive_player_position(game_state= game_state, hand= hand, player= action_player),
        offset_from_button = _derive_offset_from_position(game_state= game_state, hand= hand, player= action_player),
        hole_cards = copy.deepcopy(game_state.hole_cards),
        
        board = game_state.board.copy(),
        street = game_state.street,
        
        stacks = game_state.stacks.copy(),
        pot = game_state.pot,
        bets = game_state.bets.copy(),
        to_call = game_state.to_call(player= action_player),
        
        active_players = game_state.active_players.copy(),
        action_history = copy.deepcopy(game_state.action_history),
        legal_actions = _get_legal_actions(game_state= game_state, player= action_player),
        
        target = ta,
        metadata = copy.deepcopy(hand.get("metadata"))
    )
    return ps
