# Read PHH hand histories into dictionaries that can be saved as JSON.
from pathlib import Path
import json


def load_phh(file_path: str) -> str:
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
    with open(file_path, "r") as f:
        return f.read()


def parse_hand(raw_hand: str, file_path: str) -> dict:
    # This parser expects one field per line in the dataset's fixed field order.
    # Stripping whitespace keeps indentation out of the extracted values.
    """Convert one hand in the expected PHH layout into a dictionary.

    Args:
        raw_hand: Complete hand-history text, usually returned by load_phh.
        file_path: Source path used to derive metadata["hand_id"]. This
            function does not open the path.

    Returns:
        A dictionary containing metadata, player names, starting and finishing
        stacks, raw action strings, board deals, and hole-card deals. Blinds
        and straddles are stored under "blinds_or_straddles", the PHH field
        name that GameState.from_hand reads. Player
        names and stacks retain their source order. Each card deal remains
        a single string, even when it contains multiple cards.

    Notes:
        Fields are read by line position, not by their PHH field names:
        variant (0), antes (2), blinds (3), minimum bet (4), starting stacks
        (5), actions (6), players (8), and finishing stacks (9).
        Lists must use the brackets, single quotes, and comma separators
        expected by the string-splitting code. Antes and blinds retain all
        entries, including zeros, in source seat order. No hand validation
        or betting-state replay is performed.

    Raises:
        IndexError: If expected lines or field values are missing.
        ValueError: If a numeric field cannot be converted to an integer.
    """
    split_data = [line.strip() for line in raw_hand.split("\n")]
        
    # Separate hand-level settings from player data and the chronological action log.
    hand = {
        "metadata": {
            "variant": None,          # e.g. No-Limit Texas Hold'em
            "hand_id": None,          # identifier if PHH provides one
            "num_players": None,
            "min_bet": None,
        },
        "antes": [],
        "players": [],
        "starting_stacks": [],
        "actions": [],
        "blinds_or_straddles": [],
        "board": [],
        "hole_cards": [],
        "finishing_stacks": [],
    }

    # Extract the two-character variant code and derive an ID from the source path.
    variant = split_data[0].strip("'")[-2:]
    hand_id = file_location_id(file_path)
    # The player list is comma-separated, so its separators determine the count.
    num_players = split_data[8].count(",") + 1

    # Preserve all blind entries, including zeros, to retain seat positions.
    blinds = [
        int(x.strip())
        for x in split_data[3].split("=", 1)[1].strip().strip("[]").split(",")
    ]

    # Preserve all ante entries, including zeros, to retain seat positions.
    antes = [
            int(x.strip())
            for x in split_data[2].split("=", 1)[1].strip().strip("[]").split(",")
        ]

    # Read the minimum bet separately from the forced blind contributions.
    min_bet = int(split_data[4].split("= ", 1)[1])

    # Remove the list brackets and quotes while preserving the source player order.
    players = (
        split_data[8].split("=", 1)[1]
        .strip()
        .strip("[]")
        .replace("'", "")
        .split(", ")
    )

    # Stack entries follow the same player order as the source player list.
    starting_stacks = [
        int(x.strip())
        for x in split_data[5].split("=", 1)[1].strip().strip("[]").split(",")
    ]

    # Keep each PHH action as a string, in its original chronological order.
    actions = (
        split_data[6].split("=", 1)[1]
        .strip()
        .strip("[]")
        .replace("'", "")
        .split(", ")
    )

    # Dealer actions expose cards: "d db" deals the board, and "d dh" deals
    # hole cards. Keep each deal's final token intact (e.g. a whole flop string),
    # rather than splitting it into individual two-character card codes.
    board = []
    hole_cards = []
    for action in actions:
        if action[0:4] == "d db":
            board.append(action.split()[-1])

        if action[0:4] == "d dh":
            hole_cards.append(action.split()[-1])

    # End-of-hand stacks use the same player ordering as starting_stacks.
    finishing_stacks = [
            int(x.strip())
            for x in split_data[9].split("=", 1)[1].strip().strip("[]").split(",")
        ]


    # Populate the output schema after extracting all fields.
    hand["metadata"]["variant"] = variant
    hand["metadata"]["hand_id"] = hand_id
    hand["metadata"]["num_players"] = num_players
    hand["metadata"]["min_bet"] = min_bet
    hand["antes"] = antes
    hand["players"] = players
    hand["starting_stacks"] = starting_stacks
    hand["actions"] = actions
    hand["blinds_or_straddles"] = blinds
    hand["board"] = board
    hand["hole_cards"] = hole_cards
    hand["finishing_stacks"] = finishing_stacks

    return hand


def validate_hand(hand: dict) -> bool:
    """Placeholder for checking the consistency of a parsed hand.

    Args:
        hand: Parsed hand dictionary intended to be checked.

    Returns:
        Currently None: the function is unimplemented, despite its bool
        return annotation. It does not inspect or modify hand yet.
    """
    # Placeholder: no validation is performed yet, so this currently returns None.
    pass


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