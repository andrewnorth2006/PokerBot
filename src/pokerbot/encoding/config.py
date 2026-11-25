"""Shared, immutable feature configuration for preprocessing and future training."""

from dataclasses import asdict, dataclass

from pokerbot.encoding.encoder import (
    ACTION_ORDER, STREET_ORDER, ENCODING_VERSION, HISTORY_LENGTH, MAX_PLAYERS,
)


@dataclass(frozen=True)
class EncodingConfig:
    max_players: int = MAX_PLAYERS
    history_length: int = HISTORY_LENGTH
    encoding_version: int = ENCODING_VERSION

    def __post_init__(self):
        if type(self.max_players) is not int or self.max_players < 2:
            raise ValueError('max_players must be an integer of at least 2')
        if type(self.history_length) is not int or self.history_length < 0:
            raise ValueError('history_length must be a nonnegative integer')
        if type(self.encoding_version) is not int or self.encoding_version != ENCODING_VERSION:
            raise ValueError(f'Only encoding_version={ENCODING_VERSION} is supported')

    @property
    def feature_count(self) -> int:
        slot = self.max_players + len(ACTION_ORDER) + len(STREET_ORDER) + 2
        return 4 * 52 + len(STREET_ORDER) + 5 * self.max_players + 2 + self.history_length * slot

    def to_dict(self) -> dict:
        """Store this with future datasets/checkpoints and reload via EncodingConfig(**data)."""
        return asdict(self)


DEFAULT_ENCODING_CONFIG = EncodingConfig()
