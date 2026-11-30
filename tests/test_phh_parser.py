"""Single-hand PHH and multi-hand PHHS parsing, independent of betting replay."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from pokerbot.data.phh import load_hands, parse_hand, parse_hands, save_hand, validate_hand


# Deliberately reordered fields, multiline actions, comments, mixed quotes,
# unknown private cards, optional results, and a TOML time value.
HUMAN = '''
players = ["O'Brien, Jr.", 'Other']
actions = [
    'd dh p1 ????',
    'd dh p2 ????', # initial cards are obfuscated
    'p2 cc',
    'p1 cc',
    'p2 sm AsKh',
]
time = 12:33:21
variant = 'NT'
starting_stacks = [21.50, 121.15]
hand = 3018433986
seats = [6, 1]
antes = [0, 0]
min_bet = 0.50
blinds_or_straddles = [0.25, 0.50]
ante_trimming_status = false
venue = 'Absolute Poker'
currency_symbol = '$'
'''


class PhhParserTests(unittest.TestCase):
    def test_named_fields_preserve_names_unknowns_and_reveals(self):
        hand = parse_hand(HUMAN, 'data/human/one.phh')
        self.assertEqual(hand['players'], ["O'Brien, Jr.", 'Other'])
        self.assertEqual(hand['hole_cards'], ['????', '????'])
        self.assertEqual(hand['actions'][-1], 'p2 sm AsKh')
        self.assertEqual(hand['starting_stacks'], [21.5, 121.15])
        self.assertEqual(hand['finishing_stacks'], [])
        self.assertEqual(hand['winnings'], [])
        self.assertEqual(hand['metadata']['source_hand_id'], 3018433986)
        self.assertEqual(hand['metadata']['time'], '12:33:21')
        self.assertEqual(hand['metadata']['seats'], [6, 1])
        self.assertFalse(hand['metadata']['ante_trimming_status'])
        self.assertEqual(hand['metadata']['big_blind'], .5)
        self.assertTrue(validate_hand(hand))

    def test_multi_hand_source_order_and_distinct_ids(self):
        # Source order must be retained, rather than lexical/numeric sorting.
        raw = '[10]\n' + HUMAN + '\n[2]\n' + HUMAN
        hands = parse_hands(raw, 'data/human/batch.phhs')
        self.assertEqual([h['metadata']['source_record'] for h in hands], ['10', '2'])
        self.assertEqual([h['metadata']['hand_id'] for h in hands],
                         ['data/human/batch.phhs#10', 'data/human/batch.phhs#2'])
        hands[0]['actions'].clear()
        hands[0]['metadata']['seats'][0] = 9
        self.assertEqual(len(hands[1]['actions']), 5)
        self.assertEqual(hands[1]['metadata']['seats'], [6, 1])
        with self.assertRaisesRegex(ValueError, r'use parse_hands\(\)'):
            parse_hand(raw, 'data/human/batch.phhs')

    def test_content_detection_and_single_hand_api(self):
        self.assertEqual(len(parse_hands(HUMAN, 'single.phhs')), 1)
        wrapped = parse_hand('[1]\n' + HUMAN, 'single.phh')
        self.assertEqual(wrapped['metadata']['source_record'], '1')
        plain = parse_hand(HUMAN, 'single.phh')
        self.assertEqual(plain['metadata']['hand_id'], 'single.phh')
        self.assertIsNone(plain['metadata']['source_record'])

    def test_heads_up_reverses_only_forced_contributions(self):
        hand = parse_hand(HUMAN.replace('antes = [0, 0]', 'antes = [0, 0.10]'), 'hu.phh')
        self.assertEqual(hand['blinds_or_straddles'], [.5, .25])
        self.assertEqual(hand['antes'], [.1, 0])
        self.assertEqual(hand['starting_stacks'], [21.5, 121.15])
        self.assertEqual(hand['metadata']['seats'], [6, 1])
        # Parsing preserves a valid input that the current replay cannot handle.
        with self.assertRaisesRegex(ValueError, 'Nonuniform'):
            validate_hand(hand)

    def test_outcomes_are_optional_and_distinct(self):
        hand = parse_hand(HUMAN + 'winnings = [0, 1.25]\n', 'winnings.phh')
        self.assertEqual(hand['winnings'], [0, 1.25])
        self.assertEqual(hand['finishing_stacks'], [])
        hand = parse_hand(HUMAN + 'finishing_stacks = [21.25, 121.40]\n', 'final.phh')
        self.assertEqual(hand['finishing_stacks'], [21.25, 121.4])
        self.assertEqual(hand['winnings'], [])
        self.assertNotIn('finishing_stacks', hand['metadata'])
        self.assertNotIn('winnings', hand['metadata'])

    def test_optional_names_and_metadata(self):
        raw = '\n'.join(line for line in HUMAN.splitlines()
                        if not line.startswith(('players', 'hand =', 'time =', 'seats =')))
        hand = parse_hand(raw, 'minimal.phh')
        self.assertEqual(hand['players'], ['p1', 'p2'])
        self.assertEqual(hand['metadata']['num_players'], 2)
        self.assertIsNone(hand['metadata']['source_hand_id'])

    def test_json_roundtrip_for_toml_time_and_file_loading(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / 'batch.phhs'
            source.write_text('\ufeff[1]\n' + HUMAN + '\n[2]\n' + HUMAN, encoding='utf-8')
            hands = load_hands(source)
            self.assertEqual(len(hands), 2)
            target = Path(directory) / 'parsed.json'
            save_hand(hands[0], target)
            self.assertEqual(json.loads(target.read_text()), hands[0])

    def test_bad_input_has_file_and_record_context(self):
        with self.assertRaisesRegex(ValueError, r'bad.phhs \[2\].*Missing required fields: actions'):
            parse_hands('[1]\n' + HUMAN + '\n[2]\nvariant="NT"\n', 'bad.phhs')
        for raw in ('', '# empty', 'variant = "NT"\nvariant = "NT"', 'a = 2'):
            with self.subTest(raw=raw), self.assertRaisesRegex(ValueError, 'bad.phhs'):
                parse_hands(raw, 'bad.phhs')

    def test_only_explicit_nt_variant_is_accepted(self):
        for variant in ('FT', 'PO', 'nt', '', None):
            with self.subTest(variant=variant):
                replacement = '' if variant is None else f'variant = {variant!r}'
                raw = HUMAN.replace("variant = 'NT'", replacement)
                with self.assertRaisesRegex(ValueError, r'variant.phh.*Only no-limit'):
                    parse_hand(raw, 'variant.phh')
                parsed = parse_hand(HUMAN, 'valid.phh')
                if variant is None:
                    del parsed['metadata']['variant']
                else:
                    parsed['metadata']['variant'] = variant
                with self.assertRaisesRegex(ValueError, 'Only no-limit'):
                    validate_hand(parsed)

    def test_variant_is_checked_before_nt_specific_fields(self):
        with self.assertRaisesRegex(ValueError, 'Only no-limit'):
            parse_hand("variant = 'FT'\n", 'fixed-limit.phh')

    def test_bad_field_types_and_lengths_are_rejected(self):
        cases = [
            HUMAN.replace('[21.50, 121.15]', '[true, 121.15]'),
            HUMAN.replace('[21.50, 121.15]', '[nan, 121.15]'),
            HUMAN.replace('[21.50, 121.15]', '[-inf, 121.15]'),
            HUMAN.replace('[0.25, 0.50]', '[0.25]'),
            HUMAN.replace('min_bet = 0.50', 'min_bet = -0.50'),
            HUMAN.replace('[6, 1]', '[6, 6]'),
            HUMAN + 'winnings = [1]\n',
        ]
        for raw in cases:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                parse_hand(raw, 'invalid.phh')

    def test_unknown_ipoker_stacks_are_explicit_and_json_safe(self):
        raw = HUMAN.replace('[21.50, 121.15]', '[inf, 121.15]')
        hand = parse_hand(raw, 'ipoker.phhs')
        self.assertEqual(hand['starting_stacks'], [None, 121.15])
        self.assertEqual(hand['metadata']['unknown_stack_players'], [0])
        self.assertEqual(json.loads(json.dumps(hand, allow_nan=False)), hand)
        with self.assertRaisesRegex(ValueError, 'starting_stacks'):
            validate_hand(hand)

    def test_signed_blinds_are_preserved_for_separate_replay_validation(self):
        hand = parse_hand(HUMAN.replace('[0.25, 0.50]', '[-0.25, 0.50]'), 'signed.phh')
        self.assertEqual(hand['blinds_or_straddles'], [.5, -.25])
        with self.assertRaisesRegex(ValueError, 'blinds_or_straddles'):
            validate_hand(hand)


if __name__ == '__main__':
    unittest.main()
