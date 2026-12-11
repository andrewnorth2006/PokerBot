# Read PHH hand histories into dictionaries that can be saved as JSON.
from pathlib import Path
import json
from math import isfinite
from datetime import date, datetime, time
import tomllib


def _parse_chip_amount(value: str) -> int | float:
    """Preserve integer chips while accepting PHH decimal amounts."""
    try:
        amount = int(value.strip())
    except ValueError:
        amount = float(value.strip())
    if not isfinite(amount) or amount < 0:
        raise ValueError(f"Invalid chip amount: {value!r}")
    return amount


def load_phh(file_path: str | Path) -> str:
    # Return the complete file text; parse_hand handles interpreting its contents.
    """Read a PHH file and return its contents without parsing them.

    Args:
        file_path: Path to the hand-history file to open in text mode.

    Returns:
        The complete file contents, including line breaks, as a string.

    Raises:
        OSError: If the file cannot be opened or read.
        UnicodeDecodeError: If the text cannot be decoded using the system's
            default encoding.
    """
    with open(file_path, "r", encoding="utf-8-sig") as f:
        return f.read()


def parse_hand(raw_hand: str, file_path: str | Path) -> dict:
    """Parse exactly one hand, preserving the existing single-hand API.

    Accepts a standalone PHH document or a PHHS document with one section.
    Use parse_hands for files containing multiple hands; no records are silently
    discarded. Format detection uses content, not the filename extension.
    """
    hands = parse_hands(raw_hand, file_path)
    if len(hands) != 1:
        raise ValueError(
            f"{file_path}: contains {len(hands)} hands; use parse_hands()"
        )
    return hands[0]


def parse_hands(raw_data: str, file_path: str | Path) -> list[dict]:
    """Parse a single PHH hand or numbered PHHS TOML tables in source order.

    Named fields, comments, quoting, multiline arrays, decimal numbers, and
    optional fields are handled by Python's TOML parser. Requires Python 3.11+.
    Parsing checks the data schema; validate_hand separately checks the narrower
    setup supported by GameState replay.
    """
    try:
        document = tomllib.loads(raw_data)
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"{file_path}: invalid PHH/PHHS TOML: {exc}") from exc
    if not document:
        raise ValueError(f"{file_path}: no hands found")

    # Standalone hands have fields at the top level; PHHS files put each hand
    # under a numbered TOML table. The extension alone does not distinguish them.
    core_fields = {"variant", "starting_stacks", "actions", "blinds_or_straddles"}
    records = [(None, document)] if core_fields.intersection(document) else document.items()
    hands = []
    for section, record in records:
        context = str(file_path) if section is None else f"{file_path} [{section}]"
        try:
            if not isinstance(record, dict):
                raise ValueError("Expected a hand table")
            hands.append(_normalize_hand(record, file_path, section))
        except ValueError as exc:
            raise ValueError(f"{context}: {exc}") from exc
    return hands


def load_hands(file_path: str | Path) -> list[dict]:
    """Read and parse all hands from a PHH or PHHS file."""
    return parse_hands(load_phh(file_path), file_path)


def _numeric_array(
    data: dict, name: str, count: int, *, signed: bool = False, unknown_stacks: bool = False
) -> list:
    values = data[name]
    if not isinstance(values, list) or len(values) != count:
        raise ValueError(f"{name} must contain one amount per player")
    # iPoker records contain positive infinity where no finite stack is known.
    # Preserve that uncertainty as JSON null, never as a fabricated chip amount.
    values = [None if unknown_stacks and value == float('inf') else value for value in values]
    if any(
        isinstance(value, bool) or not isinstance(value, (int, float))
        or not isfinite(value) or (value < 0 and not signed)
        for value in values if not (unknown_stacks and value is None)
    ):
        raise ValueError(f"{name} contains an invalid chip amount")
    return values.copy()


def _json_value(value):
    """Keep optional TOML date/time metadata serializable by save_hand."""
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_value(item) for item in value]
    if isinstance(value, float) and not isfinite(value):
        raise ValueError("Metadata contains a nonfinite number")
    return value


def validate_variant(variant: object) -> None:
    """Require an explicit NT variant at every hand input boundary."""
    if variant != "NT":
        raise ValueError(f"Only no-limit Texas hold'em (NT) is supported; received {variant!r}")


def _normalize_hand(data: dict, file_path: str | Path, section: str | None) -> dict:
    validate_variant(data.get("variant"))
    required = {"variant", "antes", "blinds_or_straddles", "min_bet", "starting_stacks", "actions"}
    missing = required.difference(data)
    if missing:
        raise ValueError(f"Missing required fields: {', '.join(sorted(missing))}")
    if not isinstance(data["starting_stacks"], list) or len(data["starting_stacks"]) < 2:
        raise ValueError("starting_stacks must describe at least two players")
    count = len(data["starting_stacks"])
    stacks = _numeric_array(data, "starting_stacks", count, unknown_stacks=True)
    if any(stack is not None and stack <= 0 for stack in stacks):
        raise ValueError("Starting stacks must be positive")
    antes = _numeric_array(data, "antes", count)
    # Some human records use signed blind entries. Preserve them for a later
    # replay policy; taking absolute values here would silently alter the hand.
    blinds = _numeric_array(data, "blinds_or_straddles", count, signed=True)
    min_bet = data["min_bet"]
    if (isinstance(min_bet, bool) or not isinstance(min_bet, (int, float))
            or not isfinite(min_bet) or min_bet <= 0):
        raise ValueError("min_bet must be finite and positive")
    actions = data["actions"]
    if not isinstance(actions, list) or any(not isinstance(action, str) for action in actions):
        raise ValueError("actions must be a list of PHH strings")
    players = data.get("players", [f"p{i + 1}" for i in range(count)])
    if (not isinstance(players, list) or len(players) != count
            or any(not isinstance(player, str) for player in players)):
        raise ValueError("players must contain one name per player")
    if "seats" in data:
        seats = data["seats"]
        if (not isinstance(seats, list) or len(seats) != count
                or any(type(seat) is not int or seat < 1 for seat in seats)
                or len(set(seats)) != count):
            raise ValueError("seats must contain one distinct positive seat number per player")
    if "ante_trimming_status" in data and type(data["ante_trimming_status"]) is not bool:
        raise ValueError("ante_trimming_status must be a boolean")

    # PHH heads-up forced contributions are reverse-assigned. Names, physical
    # seats, stacks, results, and pN action identifiers retain their source order.
    if count == 2:
        blinds.reverse()
        antes.reverse()

    # Payouts remain separate from input metadata. Missing outcomes stay absent
    # as empty arrays; winnings must never be substituted for finishing stacks.
    results = {
        name: _numeric_array(data, name, count) if name in data else []
        for name in ("finishing_stacks", "winnings")
    }
    extra_fields = set(data) - required - {"players", "hand", *results}
    metadata = {key: _json_value(data[key]) for key in data if key in extra_fields}
    source_id = file_location_id(file_path)
    metadata.update(
        variant=data["variant"],
        hand_id=source_id if section is None else f"{source_id}#{section}",
        source_path=str(file_path),
        source_record=section,
        source_hand_id=_json_value(data.get("hand")),
        num_players=count,
        unknown_stack_players=[player for player, stack in enumerate(stacks) if stack is None],
        min_bet=min_bet,
        big_blind=min_bet,
        button=count - 1,
        schema_version=2,
    )
    # These summaries preserve the old parser shape. They are descriptive only:
    # replay must not preload a future board or opponents' revealed cards.
    board, hole_cards = [], []
    for action in actions:
        tokens = action.split("#", 1)[0].split()
        if tokens[:2] == ["d", "db"] and len(tokens) == 3:
            board.append(tokens[2])
        elif tokens[:2] == ["d", "dh"] and len(tokens) == 4:
            hole_cards.append(tokens[3])

    return {
        "metadata": metadata,
        "players": players.copy(),
        "starting_stacks": stacks,
        "antes": antes,
        "blinds_or_straddles": blinds,
        "actions": actions.copy(),
        "board": board,
        "hole_cards": hole_cards,
        **results,
    }


def validate_hand(hand: dict) -> bool:
    """Validate the supported no-limit hold'em setup; raise ValueError on failure.

    Direct callers must supply arrays in player order, with the PHH button in
    the last seat. Straddles/dead blinds are rejected until their positional
    and betting rules are implemented. Replay validates individual actions.
    """
    metadata = hand.get("metadata") or {}
    validate_variant(metadata.get("variant"))
    count = len(hand.get("starting_stacks", []))
    if count < 2:
        raise ValueError("A hand requires at least two players")
    for name in ("starting_stacks", "blinds_or_straddles", "antes"):
        values = hand.get(name, [])
        if len(values) != count or any(
            not isinstance(value, (int, float)) or isinstance(value, bool)
            or not isfinite(value) or value < 0 for value in values
        ):
            raise ValueError(f"{name} must contain one finite nonnegative amount per player")
    if any(stack <= 0 for stack in hand['starting_stacks']):
        raise ValueError("Starting stacks must be positive")
    if "players" in hand and len(hand["players"]) != count:
        raise ValueError("Player names must match the stack array")
    if not isinstance(hand.get("actions"), list) or any(
        not isinstance(action, str) for action in hand["actions"]
    ):
        raise ValueError("Actions must be a list of PHH strings")
    button = metadata.get("button", count - 1)
    if type(button) is not int or button != count - 1:
        raise ValueError("Expected PHH seating with the button in the last seat")
    blinds = hand["blinds_or_straddles"]
    small, big = (blinds[1], blinds[0]) if count == 2 else blinds[:2]
    if not 0 < small <= big or any(blinds[2:]):
        raise ValueError("Only standard small/big blinds without straddles are supported")
    for key in ("big_blind", "min_bet"):
        value = metadata.get(key, big)
        if (not isinstance(value, (int, float)) or isinstance(value, bool)
                or not isfinite(value) or value != big):
            raise ValueError(f"{key} must equal the original big blind")
    # Unequal/short antes require PHH ante-trimming and side-pot semantics.
    antes = hand['antes']
    if len(set(antes)) > 1 or any(ante >= stack for ante, stack in zip(antes, hand['starting_stacks'])):
        raise ValueError("Nonuniform or all-in antes are not yet supported")
    return True


def save_hand(hand: dict, output_path: str) -> None:
    # Accept a string path and use Path to manage its parent directories.
    """Save a hand dictionary as an indented UTF-8 JSON file.

    Args:
        hand: Dictionary containing JSON-serializable hand data.
        output_path: Destination filename. Missing parent directories are
            created automatically, and an existing file is overwritten.

    Returns:
        None. The result is written to disk rather than returned.

    Raises:
        OSError: If directories cannot be created or the file cannot be written.
        TypeError: If hand contains a value that JSON cannot serialize.
        ValueError: If JSON encoding encounters a circular reference.

    Notes:
        Writing is not atomic; an error can leave an empty or partial file.
    """
    output_path = Path(output_path)

    # Create parent folders if they don't exist
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Write readable JSON, replacing an existing file at the same path.
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(hand, f, indent=4)

def file_location_id(path: str) -> str:
    # Use the last two directories plus filename as a compact source identifier.
    # Shorter paths contribute all their available components.
    """Build a compact hand identifier from the end of a source path.

    Args:
        path: Source file path, interpreted using the host's path conventions.

    Returns:
        The last three path components joined with forward slashes, normally
        two directory names and a filename. Paths with fewer components use
        all available components. For example, "data/event/table/hand.phh"
        becomes "event/table/hand.phh".

    Notes:
        The path is not opened or resolved. Different paths with the same
        final three components produce the same identifier.
    """
    path = Path(path)
    path_sections = path.parts
    return "/".join(path_sections[-3:])
