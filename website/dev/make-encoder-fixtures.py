"""Generate encoder v2 fixtures for website/dev/encoder-check.mjs from the REPO's Python encoder.

Run from the repository root (standard library only; PyTorch is not needed):

    PYTHONPATH=src python3 website/dev/make-encoder-fixtures.py > website/dev/fixtures/encoder-v2-fixtures.json

Cases:
- Every decision state that pokerbot.game.replay.generate_states produces for the
  test hand FULL_HAND in tests/test_state_pipeline.py (11 states, including the
  first p3 preflop decision and the first p1 flop decision), encoded with
  max_players=10, history_length=20 (644 features).
- One synthetic 10-seat state built directly as a PokerState with 25 history
  actions, to exercise full seat padding and history truncation.
- Card-index cases from pokerbot.encoding.encoder.encode_cards for all 52 cards.

For each state the script also writes the hero-first, big-blind-normalized
inputs that the JavaScript encodeFeatures expects. That conversion mirrors
get_seat_order / normalize_chips from the repo encoder.
"""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from pokerbot.encoding.config import EncodingConfig  # noqa: E402
from pokerbot.encoding.encoder import (  # noqa: E402
    encode_cards, encode_training_example, get_seat_order, state_to_numeric,
)
from pokerbot.game.replay import generate_states  # noqa: E402
from pokerbot.game.state import ActionRecord, PokerState  # noqa: E402

CONFIG = EncodingConfig(max_players=10, history_length=20)


def load_test_module():
    path = ROOT / "tests" / "test_state_pipeline.py"
    spec = importlib.util.spec_from_file_location("test_state_pipeline", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def js_inputs(state, big_blind):
    n = len(state.stacks)
    order = get_seat_order(state.player, n)
    relative = {orig: rel for rel, orig in enumerate(order)}
    bb = lambda v: float(v / big_blind)  # same arithmetic as normalize_chips
    return {
        "hole": list(state.hole_cards),
        "flop": list(state.board[:3]),
        "turn": list(state.board[3:4]),
        "river": list(state.board[4:5]),
        "street": state.street,
        "position": state.offset_from_button,
        "nSeats": n,
        "stacks": [bb(state.stacks[s]) for s in order],
        "contributions": [bb(state.bets[s]) for s in order],
        "active": [bool(state.active_players[s]) for s in order],
        "present": [True] * n,
        "pot": bb(state.pot),
        "toCall": bb(state.to_call),
        "history": [
            {"actorOffset": relative[r.player], "action": r.action, "street": r.street, "chips": bb(r.amount)}
            for r in state.action_history
        ],
    }


def state_case(name, state, big_blind):
    numeric = state_to_numeric(
        state, big_blind=big_blind,
        max_players=CONFIG.max_players, history_length=CONFIG.history_length,
    )
    case = {
        "name": name,
        "input": js_inputs(state, big_blind),
        "expected": {
            "features": numeric.features,
            "legal_action_mask": numeric.legal_action_mask,
        },
    }
    if state.target is not None:
        example = encode_training_example(
            state, big_blind=big_blind,
            max_players=CONFIG.max_players, history_length=CONFIG.history_length,
        )
        case["expected"]["label"] = {"action": example.target.action, "amount": example.target.amount}
    return case


def synthetic_ten_seat():
    streets = ["preflop"] * 12 + ["flop"] * 8 + ["turn"] * 5
    actions = ["cc", "cbr", "f", "cc", "cc", "cbr", "cc", "f", "cc", "cc",
               "cc", "cc", "cbr", "cc", "cc", "f", "cc", "cc", "cc", "cbr",
               "cc", "cc", "cbr", "cc", "cc"]
    history = [
        ActionRecord(player=i % 10, action=a, amount=0 if a == "f" else 25 * (i % 4), street=s)
        for i, (a, s) in enumerate(zip(actions, streets))
    ]
    return PokerState(
        decision_index=25, player=7, offset_from_button=4, position="synthetic",
        hole_cards=["As", "2c"], board=["Kh", "Td", "3s", "7c"], street="turn",
        pot=1250, stacks=[1000, 975, 0, 640, 2000, 330, 50, 1210, 880, 400],
        bets=[0, 25, 0, 50, 0, 75, 0, 25, 0, 100], to_call=75,
        active_players=[True, False, True, True, False, True, True, True, False, True],
        action_history=history, legal_actions=["f", "cc", "cbr"],
        metadata={"big_blind": 50},
    )


def main():
    tests = load_test_module()
    states = generate_states(tests.hand(tests.FULL_HAND))
    cases = []
    for i, state in enumerate(states):
        label = f"FULL_HAND decision {i}: p{state.player + 1} {state.street}"
        if i == 0:
            label += " (first decision, documented worked example)"
        if i == 3:
            label += " (first flop decision)"
        cases.append(state_case(label, state, state.metadata["big_blind"]))
    cases.append(state_case("synthetic 10-seat turn state, 25 history actions (truncated to 20)", synthetic_ten_seat(), 50))

    ranks, suits = "23456789TJQKA", "cdhs"
    cards = []
    for r in ranks:
        for s in suits:
            vec = encode_cards([r + s])
            cards.append({"card": r + s, "index": vec.index(1.0)})
    hole_cases = [
        {"cards": c, "indices": [i for i, v in enumerate(encode_cards(c)) if v == 1.0]}
        for c in (["9d", "9h"], ["As"], ["2c"], ["2s"], ["Kh"], ["As", "Kh"])
    ]

    commit = subprocess.run(["git", "log", "-1", "--format=%H", "--", "src", "tests"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    out = {
        "_comment": (
            "Generated by the repository's Python encoder, not written by hand. "
            "Command (from repo root): PYTHONPATH=src python3 website/dev/make-encoder-fixtures.py "
            "> website/dev/fixtures/encoder-v2-fixtures.json"
        ),
        "encoder_source_commit": commit,  # last commit touching src/ or tests/
        "config": CONFIG.to_dict() | {"feature_count": CONFIG.feature_count},
        "states": cases,
        "card_indices": cards,
        "card_sets": hole_cases,
    }
    json.dump(out, sys.stdout, separators=(",", ":"))
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
