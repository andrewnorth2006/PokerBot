from pathlib import Path
from state_dataclasses import PokerState, TargetAction, ActionRecord, GameState
import json


def generate_state(hand: dict) -> list[PokerState]:
    states = []

    game_state = GameState.from_hand(hand)

    decision_index = 0

    for raw_action in hand["actions"]:

        action = parse_action(raw_action)

        if is_training_decision(game_state, action):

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


def is_training_decision(hand: dict, player: int) -> bool:
    """
    Return True if this player's decision should become
    a training example.
    """
    pass

def create_poker_state(hand: dict, game_state: GameState, action: dict, decision_index: int) -> PokerState:
    pass
