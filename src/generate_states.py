from pathlib import Path
from state_dataclasses import PokerState, TargetAction, ActionRecord, GameState
import json


def generate_states(hand: dict) -> list[PokerState]:
    states = []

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

        game_state.apply_action(action)

    return states

def parse_action(raw_action: str) -> dict:
    a = {
        "type": str,
        "player": int,
        "action": str,
        "amount": int,
        "cards": [str]
    }

    action_list = raw_action.split()
    if action_list[0] == "d":
        a["type"] = "d"
        if action_list[1] == "db": 
            a["action"] = "db"
            a["cards"] = [action_list[-1][i:i+2] for i in range(0, len(action_list), 2)]
        else: 
            a["action"] = "dh"
            a["player"] = int(action_list[2][-1]) - 1
            a["cards"] = [action_list[-1][:2], action_list[-1][2:]]
    else:
        a["type"] = "p"
        a["player"] = int(action_list[0][-1]) - 1
        if action_list[1] == "cbr":
            a["action"] = action_list[1]
            a["amount"] = int(action_list[2])
        elif action_list[1] == "cc":
            a["action"] == "cc"
        elif action_list[1] == "f":
            a["action"] = "f"

    return a

"""
    Return True if this decision should become
    a training example.
"""
def _is_training_decision(game_state: GameState, action: dict) -> bool:
    action_type = action['type']
    action_player = action['player']
    #if its a deal action, not a training decision
    if action_type == 'd':
        return False
    #if this player's hole cards aren't revealed, don't use it as a training example
    if action_player not in game_state.hole_cards:
        return False
    return True

def is_training_player(hand: dict, player: int) -> bool:
    """
    Return True if this player's decision should become
    a training example.
    """
    pass


def _get_legal_actions(game_state: GameState, player: int) -> list[str]:
    legal_actions = ['cc']
    if game_state.to_call(player= player) > 0:
        legal_actions.append('f')
    if game_state.stacks[player] > game_state.to_call(player= player):
        legal_actions.append('cbr')
    return legal_actions

def _derive_offset_from_position(game_state: GameState, hand: dict,  player: int) -> str:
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
        k = f"+ {offset - 3}" if offset > 3 else ""
        match offset:
            case 0:
                return 'BTN'
            case 1: 
                return 'SB'
            case 2:
                return 'BB'
            case _:
                return f'UTG {k}'
            
                

def create_poker_state(hand: dict, game_state: GameState, action: dict, decision_index: int) -> PokerState:
    ta = TargetAction(action = action['action'], amount = action['amount'])
    action_player = action['player']
    
    ps = PokerState(
        decision_index = decision_index,
        player = action_player,
        position = _derive_player_position(game_state= game_state, hand= hand, player= action_player),
        offset_from_button = _derive_offset_from_position(game_state= game_state, hand= hand, player= action_player),
        hole_cards = game_state.hole_cards.copy(),
        
        board = game_state.board.copy(),
        street = game_state.street,
        
        stacks = game_state.stacks.copy(),
        pot = game_state.pot,
        bets = game_state.bets.copy(),
        to_call = game_state.to_call(player= action_player),
        
        active_players = game_state.active_players.copy(),
        action_history = game_state.action_history.copy(),
        legal_actions = _get_legal_actions(game_state= game_state, player= action_player),
        
        target = ta
    )
    return ps
