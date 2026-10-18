from pathlib import Path
from state_dataclasses import PokerState, TargetAction, ActionRecord, GameState
import json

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


def is_training_player(hand: dict, player: int) -> bool:
    """
    Return True if this player's decision should become
    a training example.
    """
    pass