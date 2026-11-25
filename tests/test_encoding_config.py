"""Shared feature configuration and detection of incompatible examples."""

from copy import deepcopy
from dataclasses import FrozenInstanceError
import unittest

from test_state_pipeline import hand, FULL_HAND, generate_states
from pokerbot.encoding.config import DEFAULT_ENCODING_CONFIG, EncodingConfig
from pokerbot.data.pipeline import encode_states, validate_encoded_examples


class EncodingConfigTests(unittest.TestCase):
    def test_config_roundtrip_and_immutability(self):
        config = EncodingConfig(max_players=10)
        self.assertEqual(config.feature_count, 644)
        self.assertEqual(EncodingConfig(**config.to_dict()), config)
        self.assertEqual(DEFAULT_ENCODING_CONFIG.feature_count, 544)
        with self.assertRaises(FrozenInstanceError):
            config.max_players = 6

    def test_stamp_and_validation_do_not_change_readable_states(self):
        states = generate_states(hand(FULL_HAND))
        original = deepcopy(states)
        config = EncodingConfig(max_players=10, history_length=7)
        examples = encode_states(states, config=config)
        validate_encoded_examples(examples, config=config)
        self.assertEqual(states, original)
        self.assertEqual(examples[0].state.metadata['encoding_config'], config.to_dict())
        self.assertEqual(len(examples[0].state.features), config.feature_count)
        with self.assertRaisesRegex(ValueError, 'EncodingConfig'):
            validate_encoded_examples(examples)

    def test_mixed_configs_are_rejected_even_with_equal_vector_lengths(self):
        states = generate_states(hand(FULL_HAND))
        a, b = EncodingConfig(3, 13), EncodingConfig(9, 7)
        self.assertEqual(a.feature_count, b.feature_count)
        first, second = encode_states(states, config=a), encode_states(states, config=b)
        with self.assertRaisesRegex(ValueError, 'EncodingConfig'):
            validate_encoded_examples([first[0], second[0]], config=a)

    def test_unknown_version_and_ambiguous_overrides_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'encoding_version'):
            EncodingConfig(encoding_version=999)
        with self.assertRaisesRegex(ValueError, 'not both'):
            encode_states([], config=DEFAULT_ENCODING_CONFIG, max_players=10)

    def test_stale_version_missing_stamp_and_wrong_vector_length_are_rejected(self):
        examples = encode_states(generate_states(hand(FULL_HAND)))
        for mutate in (
            lambda x: setattr(x.state, 'encoding_version', 999),
            lambda x: x.state.metadata.pop('encoding_config'),
            lambda x: x.state.features.pop(),
        ):
            changed = deepcopy(examples[0])
            mutate(changed)
            with self.assertRaisesRegex(ValueError, 'EncodingConfig'):
                validate_encoded_examples([changed])


if __name__ == '__main__':
    unittest.main()
