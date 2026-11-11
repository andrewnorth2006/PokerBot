"""Encode readable poker states as fixed-length MLP inputs.

Import as encoder.state_to_numeric with src on the Python import path.
The helpers below are intentionally unfinished; fill them in one at a time.
Do not modify the original PokerState or include its target in the features.
"""

from math import isfinite

from state_dataclasses import ActionRecord, PokerState, TargetAction

from .numeric_dataclasses import (
    NumericPokerState,
    NumericTargetAction,
    NumericTrainingExample,
)


# Shared class ordering for historical actions, targets, and legal-action masks.
ACTION_ORDER = ("f", "cc", "cbr")
STREET_ORDER = ("preflop", "flop", "turn", "river")

# Starting choices; inspect training-hand history lengths before settling on K.
MAX_PLAYERS = 6
HISTORY_LENGTH = 20
ENCODING_VERSION = 2


def state_to_numeric(
    state: PokerState,
    *,
    big_blind: float,
    max_players: int = MAX_PLAYERS,
    history_length: int = HISTORY_LENGTH,
) -> NumericPokerState:
    """Encode one decision without requiring or reading its training target.

    Feature order: hero cards, flop cards, turn card, river card, street,
    button offset, player blocks, pot, to-call amount, and padded action history.

    big_blind is the hand's original big blind, not its current largest bet.
    """
    # TODO: Validate positive big_blind/max_players, nonnegative history_length,
    # matching player-array lengths, a valid hero seat, and known hero cards.
    seat_order = get_seat_order(state.player, len(state.stacks))

    features = [
        *encode_cards(state.hole_cards),
        *encode_board(state.board),
        *encode_street(state.street),
        *encode_position(state.offset_from_button, max_players=max_players),
        *encode_players(
            state,
            seat_order=seat_order,
            big_blind=big_blind,
            max_players=max_players,
        ),
        normalize_chips(state.pot, big_blind=big_blind),
        normalize_chips(state.to_call, big_blind=big_blind),
        *encode_history(
            state.action_history,
            seat_order=seat_order,
            big_blind=big_blind,
            max_players=max_players,
            history_length=history_length,
        ),
    ]

    # Each player contributes four values across the player blocks. A history
    # slot contains actor, action, street, amount, and a presence indicator.
    history_slot_length = max_players + len(ACTION_ORDER) + len(STREET_ORDER) + 2
    expected_length = (
        4 * 52  # Hero cards plus separate flop, turn, and river blocks.
        + len(STREET_ORDER)
        + max_players
        + 4 * max_players
        + 2
        + history_length * history_slot_length
    )
    if len(features) != expected_length:
        raise ValueError(
            f"Expected {expected_length} features, received {len(features)}"
        )

    return NumericPokerState(
        decision_index=state.decision_index,
        features=features,
        legal_action_mask=encode_legal_actions(state.legal_actions),
        encoding_version=ENCODING_VERSION,
        metadata=dict(state.metadata or {}),
    )


def encode_cards(cards: list[str]) -> list[float]:
    """Return a 52-element multi-hot vector using one fixed card mapping.

    Rank order: 2, 3, 4, 5, 6, 7, 8, 9, T, J, Q, K, A.
    Suit order within each rank: clubs, diamonds, hearts, spades.
    Thus 2c maps to index 0, 2s to 3, and As to 51.
    Unknown, invalid, or duplicate cards raise ValueError.
    An empty card list returns 52 zeros.
    """
    ranks = "23456789TJQKA"
    suits = "cdhs"
    encoded = [0.0] * 52

    for card in cards:
        if (
            not isinstance(card, str)
            or len(card) != 2
            or card[0] not in ranks
            or card[1] not in suits
        ):
            raise ValueError(f"Invalid or unknown card: {card!r}")

        card_index = ranks.index(card[0]) * 4 + suits.index(card[1])
        if encoded[card_index] == 1.0:
            raise ValueError(f"Duplicate card: {card!r}")

        encoded[card_index] = 1.0

    return encoded


def encode_board(board: list[str]) -> list[float]:
    """Return 156 values: flop (52), turn (52), then river (52).

    The generator must preserve chronological board order: the first three
    cards are the flop, the fourth is the turn, and the fifth is the river.
    Unreached streets use all-zero blocks through encode_cards([]).
    Cards within the flop form an unordered set; their street is preserved.

    Invalid card counts, unknown/invalid cards, and duplicates anywhere on the
    board raise ValueError. This assumes one standard hold'em board/runout.
    """
    if len(board) not in (0, 3, 4, 5):
        raise ValueError("A hold'em board must contain 0, 3, 4, or 5 cards")

    # Validate the whole board first, including duplicates across streets.
    encode_cards(board)

    return [
        *encode_cards(board[:3]),
        *encode_cards(board[3:4]),
        *encode_cards(board[4:5]),
    ]


def encode_street(street: str) -> list[float]:
    """Return a one-hot vector in STREET_ORDER; reject unknown street names."""
    encode = [0.0]  * 4

    match street:
        case "preflop":
            encode[0] = 1.0
        case "flop":
            encode[1] = 1.0
        case "turn":
            encode[2] = 1.0
        case "river":
            encode[3] = 1.0
        case _:
            raise ValueError(f"Unknown street: {street!r}")

    return encode


def get_seat_order(hero: int, num_players: int) -> list[int]:
    """
    Return original seat indices starting at hero and continuing clockwise.
    """
    order = [0] * num_players

    for i in range(num_players):
        order[i] = (i + hero) % num_players

    return order


def encode_position(offset: int, *, max_players: int) -> list[float]:
    """
    Return max_players one-hot values for hero's offset from the button.
    """

    if max_players <= 0 or not 0 <= offset < max_players:
        raise ValueError("Offset must identify a valid seat")

    position = [0.0] * max_players
    position[offset] = 1.0
    return position


def encode_players(
    state: PokerState,
    *,
    seat_order: list[int],
    big_blind: float,
    max_players: int,
) -> list[float]:
    """Return four blocks, each with max_players entries, in this order:

    1. Stacks in big blinds.
    2. Current street contributions in big blinds.
    3. Active-player flags as 0.0/1.0.
    4. Seat-presence flags as 0.0/1.0.

    Reorder each block using the complete clockwise order starting at hero,
    then pad absent seats with zeros. A folded seat is present but inactive;
    an all-in player can remain active with a zero stack.

    Invalid sizes, seat orders, player-array lengths, chip amounts, or active
    flags raise ValueError. The original state and seat_order are not modified.
    """
    num_players = len(state.stacks)
    if type(max_players) is not int or max_players <= 0:
        raise ValueError("max_players must be a positive integer")
    if not 0 < num_players <= max_players:
        raise ValueError("The table must contain 1 through max_players seats")
    if len(state.bets) != num_players or len(state.active_players) != num_players:
        raise ValueError("Stacks, bets, and active-player flags must have matching lengths")
    if not isfinite(big_blind) or big_blind <= 0:
        raise ValueError("big_blind must be finite and positive")
    if type(state.player) is not int or not 0 <= state.player < num_players:
        raise ValueError("Hero must identify a valid original seat")
    if (
        any(type(seat) is not int for seat in seat_order)
        or seat_order != get_seat_order(state.player, num_players)
    ):
        raise ValueError("seat_order must include every seat clockwise starting at hero")

    for name, amounts in (("Stacks", state.stacks), ("Bets", state.bets)):
        if any(not isfinite(amount) or amount < 0 for amount in amounts):
            raise ValueError(f"{name} must contain finite, nonnegative chip amounts")
    if any(not isinstance(flag, bool) for flag in state.active_players):
        raise ValueError("Active-player flags must be booleans")

    stacks = [0.0] * max_players
    contributions = [0.0] * max_players
    active = [0.0] * max_players
    presence = [0.0] * max_players

    for encoded_seat, original_seat in enumerate(seat_order):
        stacks[encoded_seat] = normalize_chips(state.stacks[original_seat], big_blind=big_blind)
        contributions[encoded_seat] = normalize_chips(state.bets[original_seat], big_blind=big_blind)
        active[encoded_seat] = float(state.active_players[original_seat])
        presence[encoded_seat] = 1.0

    return [*stacks, *contributions, *active, *presence]


def encode_history(
    history: list[ActionRecord],
    *,
    seat_order: list[int],
    big_blind: float,
    max_players: int,
    history_length: int,
) -> list[float]:
    """Flatten the latest history_length actions, ordered oldest to newest.

    Each slot: actor one-hot (max_players), action one-hot (ACTION_ORDER),
    street one-hot (STREET_ORDER), chips added / big_blind, presence (1.0).
    Left-pad short histories with all-zero slots; zero slots when K is zero.

    The input history must already be chronological. Only retained actions are
    encoded and validated; K=0 returns an empty list. Each retained record must
    have a valid actor, action, street, and finite nonnegative chips-added amount.
    Missing streets are rejected rather than inferred from the current state.
    Upstream records must supply street; the current ActionRecord definition
    does not declare that field yet.
    Fold amounts must be zero. Map original actors through the complete
    clockwise seat_order, including folded/all-in seats. Inputs are not modified.
    """
    if type(max_players) is not int or max_players <= 0:
        raise ValueError("max_players must be a positive integer")
    if type(history_length) is not int or history_length < 0:
        raise ValueError("history_length must be a nonnegative integer")
    if not isfinite(big_blind) or big_blind <= 0:
        raise ValueError("big_blind must be finite and positive")

    num_players = len(seat_order)
    if not 0 < num_players <= max_players:
        raise ValueError("seat_order must contain 1 through max_players seats")
    if (
        any(type(seat) is not int for seat in seat_order)
        or sorted(seat_order) != list(range(num_players))
        or seat_order != get_seat_order(seat_order[0], num_players)
    ):
        raise ValueError("seat_order must include every seat clockwise starting at hero")

    if history_length == 0:
        return []

    recent_actions = history[-history_length:]
    slot_length = max_players + len(ACTION_ORDER) + len(STREET_ORDER) + 2
    encoded = [0.0] * ((history_length - len(recent_actions)) * slot_length)
    actor_indices = {original: relative for relative, original in enumerate(seat_order)}

    for record in recent_actions:
        if type(record.player) is not int or record.player not in actor_indices:
            raise ValueError(f"Unknown historical actor: {record.player!r}")
        if record.action not in ACTION_ORDER:
            raise ValueError(f"Unsupported historical action: {record.action!r}")
        recorded_street = getattr(record, "street", None)
        if recorded_street is None:
            raise ValueError("Historical actions require a recorded street")
        street = encode_street(recorded_street)

        if (
            not isinstance(record.amount, (int, float))
            or isinstance(record.amount, bool)
            or not isfinite(record.amount)
            or record.amount < 0
        ):
            raise ValueError("Historical chip amounts must be finite and nonnegative")
        if record.action == "f" and record.amount != 0:
            raise ValueError("A historical fold must contribute zero chips")
        amount = normalize_chips(record.amount, big_blind=big_blind)

        actor = [0.0] * max_players
        actor[actor_indices[record.player]] = 1.0
        action = [0.0] * len(ACTION_ORDER)
        action[ACTION_ORDER.index(record.action)] = 1.0
        encoded.extend([*actor, *action, *street, amount, 1.0])

    return encoded


def normalize_chips(amount: float, *, big_blind: float) -> float:
    """Return a finite, nonnegative chip amount expressed in big blinds.

    Amounts must be finite and nonnegative; the big blind must be finite and
    strictly positive. Invalid inputs or a nonfinite result raise ValueError.
    Zero amounts are valid for checks, folds, empty pots, and all-in stacks.
    """
    if (
        not isinstance(amount, (int, float))
        or isinstance(amount, bool)
        or not isfinite(amount)
        or amount < 0
    ):
        raise ValueError("Chip amounts must be finite and nonnegative")
    if (
        not isinstance(big_blind, (int, float))
        or isinstance(big_blind, bool)
        or not isfinite(big_blind)
        or big_blind <= 0
    ):
        raise ValueError("big_blind must be finite and positive")

    normalized = float(amount / big_blind)
    if not isfinite(normalized):
        raise ValueError("Normalized chip amounts must be finite")

    return normalized


def encode_legal_actions(legal_actions: list[str]) -> list[bool]:
    """Return a boolean mask in ACTION_ORDER: fold, check/call, bet/raise.

    Input order does not matter; repeated actions set the same flag. An empty
    list returns an all-False mask. Unsupported action names raise ValueError.
    This encodes the supplied legal actions; it does not calculate legality.
    """
    mask = [False] * len(ACTION_ORDER)
    for action in legal_actions:
        if action not in ACTION_ORDER:
            raise ValueError(f"Unsupported legal action: {action!r}")
        mask[ACTION_ORDER.index(action)] = True

    return mask


def encode_target(target: TargetAction, *, big_blind: float) -> NumericTargetAction:
    """Return a discrete action class and an optional continuous size target.

    Class indices follow ACTION_ORDER. Only cbr has a size target: its PHH
    raise-to total divided by the big blind. Fold/check/call amounts are ignored
    and encoded as None; they should not contribute to a size-prediction loss.

    History amounts represent chips added, so their amount convention differs.
    Future discrete size buckets can be introduced here once their boundaries
    and numeric target representation are defined. This version does not bucket
    or round sizes. The original target is not modified.
    """
    if target.action not in ACTION_ORDER:
        raise ValueError(f"Unsupported target action: {target.action!r}")
    if (
        not isinstance(big_blind, (int, float))
        or isinstance(big_blind, bool)
        or not isfinite(big_blind)
        or big_blind <= 0
    ):
        raise ValueError("big_blind must be finite and positive")

    action_index = ACTION_ORDER.index(target.action)
    if target.action != "cbr":
        return NumericTargetAction(action=action_index, amount=None)

    if (
        not isinstance(target.amount, (int, float))
        or isinstance(target.amount, bool)
        or not isfinite(target.amount)
        or target.amount <= 0
    ):
        raise ValueError("A bet/raise target requires a finite, positive raise-to amount")

    amount = float(normalize_chips(target.amount, big_blind=big_blind))
    if not isfinite(amount):
        raise ValueError("Normalized target amounts must be finite")

    return NumericTargetAction(action=action_index, amount=amount)


def encode_training_example(
    state: PokerState,
    *,
    big_blind: float,
    max_players: int = MAX_PLAYERS,
    history_length: int = HISTORY_LENGTH,
) -> NumericTrainingExample:
    """Pair separately encoded inputs and labels for a supervised example."""
    if state.target is None:
        raise ValueError("A training example requires an observed target action")

    return NumericTrainingExample(
        state=state_to_numeric(
            state,
            big_blind=big_blind,
            max_players=max_players,
            history_length=history_length,
        ),
        target=encode_target(state.target, big_blind=big_blind),
    )
