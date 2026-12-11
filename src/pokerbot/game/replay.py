from copy import deepcopy
from pokerbot.game.state import PokerState, TargetAction, GameState
from pokerbot.data.phh import _parse_chip_amount
from pokerbot.data.cards import recover_hole_cards


def generate_states(hand: dict) -> list[PokerState]:
    """Capture only known-card players, including cards recovered at showdown.

    All players' actions are still replayed. Recovered cards enter the replay at
    their initial deal, and each snapshot exposes only its acting player's pair.
    One complete known holding is sufficient. No saving or preparation pass is
    required; hands without any complete known holding return an empty list.
    """
    states = []
    # Card recovery looks ahead in the log, but snapshots below are taken from
    # the state at each action, before any future board or betting event.
    known_cards = recover_hole_cards(hand)
    if not any(known_cards):
        return states

    game_state = GameState.from_hand(hand)

    decision_index = 0

    for action_index, raw_action in enumerate(hand["actions"]):

        try:
            action = parse_action(raw_action)
            if action['type'] == 'd' and action['action'] == 'dh':
                player = action['player']
                if 0 <= player < len(known_cards) and known_cards[player] is not None:
                    action['cards'] = known_cards[player].copy()
            game_state.validate_action(action)
        except ValueError as exc:
            hand_id = (hand.get("metadata") or {}).get("hand_id", "<unknown>")
            raise ValueError(f"Hand {hand_id}, action {action_index} ({raw_action!r}): {exc}") from exc
        
        # Capture the input before applying the observed action. Applying it
        # first would leak the answer into the pot, bets, and action history.
        if _is_training_decision(game_state, action):

            poker_state = create_poker_state(
                hand=hand,
                game_state=game_state,
                action=action,
                decision_index=decision_index
            )
            poker_state.metadata["action_index"] = action_index

            states.append(poker_state)

            decision_index += 1

        game_state.apply_action(action)

    try:
        game_state.validate_round_complete()
    except ValueError as exc:
        hand_id = (hand.get('metadata') or {}).get('hand_id', '<unknown>')
        raise ValueError(f'Hand {hand_id}, end of action log: {exc}') from exc
    return states

def parse_action(raw_action: str) -> dict:
    a = {
        "type": None,
        "player": None,
        "action": None,
        "amount": 0,
        "cards": []
    }

    action_list = raw_action.split("#", 1)[0].split()
    if len(action_list) < 2:
        raise ValueError(f"Invalid action: {raw_action!r}")
    if action_list[0] == "d":
        a["type"] = "d"
        if action_list[1] == "db" and len(action_list) == 3:
            a["action"] = "db"
            a["cards"] = _parse_cards(action_list[-1])
        elif action_list[1] == "dh" and len(action_list) == 4:
            a["action"] = "dh"
            a["player"] = _parse_player(action_list[2])
            a["cards"] = _parse_cards(action_list[-1])
        else:
            raise ValueError(f"Unsupported dealer action: {raw_action!r}")
    else:
        a["type"] = "p"
        a["player"] = _parse_player(action_list[0])
        if action_list[1] == "cbr" and len(action_list) == 3:
            a["action"] = action_list[1]
            a["amount"] = _parse_chip_amount(action_list[2])
        elif action_list[1] in ("cc", "f") and len(action_list) == 2:
            a["action"] = action_list[1]
        elif action_list[1] == "sm" and len(action_list) in (2, 3):
            a["action"] = "sm"
            if len(action_list) == 3:
                a["cards"] = _parse_cards(action_list[2])
        else:
            raise ValueError(f"Unsupported player action: {raw_action!r}")

    return a


def _parse_player(token: str) -> int:
    if not token.startswith("p") or not token[1:].isdigit() or int(token[1:]) < 1:
        raise ValueError(f"Invalid player token: {token!r}")
    return int(token[1:]) - 1


def _parse_cards(token: str) -> list[str]:
    if not token or len(token) % 2:
        raise ValueError(f"Invalid card string: {token!r}")
    cards = [token[i:i+2] for i in range(0, len(token), 2)]
    for card in cards:
        if card != "??" and (card[0] not in "23456789TJQKA" or card[1] not in "cdhs"):
            raise ValueError(f"Invalid card: {card!r}")
    return cards

"""
    Return True if this decision should become
    a training example.
"""
def _is_training_decision(game_state: GameState, action: dict) -> bool:
    action_type = action['type']
    action_player = action['player']
    #if its a deal action, not a training decision
    if action_type != 'p' or action['action'] not in ('f', 'cc', 'cbr'):
        return False
    #if this player's hole cards aren't revealed, don't use it as a training example
    cards = game_state.hole_cards.get(action_player, [])
    return len(cards) == 2 and '??' not in cards

def is_training_player(hand: dict, player: int) -> bool:
    """
    Return True if this player's decision should become
    a training example.
    """
    # All players are eligible; selecting a human corpus is a dataset concern.
    return 0 <= player < len(hand['starting_stacks'])


def _get_legal_actions(game_state: GameState, player: int) -> list[str]:
    return game_state.legal_actions(player)

def _derive_offset_from_position(game_state: GameState, hand: dict,  player: int) -> int:
    num_players = len(hand['blinds_or_straddles'])
    button = game_state.button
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
        k = f"+{offset - 3}" if offset > 3 else ""
        match offset:
            case 0:
                return 'BTN'
            case 1: 
                return 'SB'
            case 2:
                return 'BB'
            case _:
                if offset == num_players - 1:
                    return 'CO'
                if offset == num_players - 2:
                    return 'HJ'
                return f'UTG{k}'
            
                

# Copy the pre-action table state and attach the action as a separate label.
def create_poker_state(hand: dict, game_state: GameState, action: dict, decision_index: int) -> PokerState:
    ta = TargetAction(action = action['action'], amount = action['amount'])
    action_player = action['player']
    metadata = deepcopy(hand.get('metadata') or {})
    metadata.update(player=action_player, big_blind=game_state.big_blind,
                    button=game_state.button, schema_version=2)
    
    ps = PokerState(
        decision_index = decision_index,
        player = action_player,
        position = _derive_player_position(game_state= game_state, hand= hand, player= action_player),
        offset_from_button = _derive_offset_from_position(game_state= game_state, hand= hand, player= action_player),
        hole_cards = game_state.hole_cards[action_player].copy(),
        
        board = game_state.board.copy(),
        street = game_state.street,
        
        stacks = game_state.stacks.copy(),
        pot = game_state.pot,
        bets = game_state.bets.copy(),
        to_call = game_state.to_call(player= action_player),
        
        active_players = game_state.active_players.copy(),
        action_history = game_state.action_history.copy(),
        legal_actions = _get_legal_actions(game_state= game_state, player= action_player),
        
        target = ta,
        metadata = metadata,
        min_raise_to = game_state.min_raise_to(action_player),
        max_raise_to = game_state.max_raise_to(action_player),
    )
    return ps
