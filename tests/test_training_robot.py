"""Heads-up robot eligibility, independent training, and reusable checkpoints."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from test_training import torch, record as multiway_record
from pokerbot.encoding.config import EncodingConfig
from pokerbot.game.replay import generate_states
from pokerbot.data.phh import load_hands
from pokerbot.learning.trainer import load_policy, main as human_main
from pokerbot.learning.dataset import load_training_data
from pokerbot.learning.robot import main, run_robot_training


CONFIG = EncodingConfig(max_players=2)
ACTIONS = ['d dh p1 AdTd', 'd dh p2 7c2d', 'p2 cbr 300', 'p1 cc',
           'd db 2c3h4s', 'p1 cc', 'p2 cbr 200', 'p1 f']


def robot_record(number, actions=None):
    return (f'variant = "NT"\nvenue = "Robot fixture"\nhand = {number}\n'
            'antes = [0, 0]\nblinds_or_straddles = [50, 100]\n'
            'min_bet = 100\nstarting_stacks = [20000, 20000]\n'
            'players = ["robot-a", "robot-b"]\n'
            f'actions = {json.dumps(ACTIONS if actions is None else actions)}\n')


def write_robots(path, extras=()):
    records = [robot_record(i) for i in range(60)] + list(extras)
    path.write_text('\n'.join(f'[{i}]\n{record}' for i, record in enumerate(records)))


class RobotTrainingTests(unittest.TestCase):
    def test_both_players_supply_all_action_classes_with_hand_isolation(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / 'robots.phhs'
            write_robots(source, extras=[robot_record(0)])
            data = load_training_data(source, config=CONFIG, dataset_profile='robot-headsup')
        self.assertEqual(data.report['profile'], 'robot-headsup')
        self.assertEqual(data.report['feature_count'], 444)
        self.assertEqual(data.report['deduplication']['unique_hands'], 60)
        self.assertEqual(data.report['missing_training_actions'], [])
        self.assertEqual(sum(map(len, data.examples.values())), 300)
        seen = set()
        for split, examples in data.examples.items():
            keys = set(data.report['splits'][split]['source_hand_keys'])
            self.assertTrue(keys)
            self.assertFalse(keys & seen)
            seen.update(keys)
            self.assertEqual({e.state.metadata['player'] for e in examples}, {0, 1})
            self.assertEqual({e.target.action for e in examples}, {0, 1, 2})

    def test_incomplete_cards_and_multiway_hands_are_rejected_or_reported(self):
        hidden = ACTIONS.copy()
        hidden[0] = 'd dh p1 ????'
        with TemporaryDirectory() as directory:
            source = Path(directory) / 'robots.phhs'
            write_robots(source, extras=[robot_record(100, hidden), multiway_record(101)])
            with self.assertRaisesRegex(ValueError, 'known hole cards for both'):
                load_training_data(source, config=CONFIG, dataset_profile='robot-headsup')
            data = load_training_data(source, config=CONFIG, dataset_profile='robot-headsup',
                                      skip_invalid=True)
            self.assertEqual(sum(map(len, data.examples.values())), 300)
            failures = data.report['skipped_hands']
            self.assertEqual(len(failures), 2)
            self.assertIn('exactly two players', failures[1]['reason'])
            # Standard training still accepts known-card decisions from one player.
            standard = load_training_data(source, config=EncodingConfig(max_players=10))
            self.assertEqual(standard.report['profile'], 'standard')
            self.assertGreater(sum(map(len, standard.examples.values())), 300)

    def test_invalid_profile_configuration_and_fixed_limit_fail(self):
        with self.assertRaisesRegex(ValueError, 'max_players=2'):
            load_training_data('unused', config=EncodingConfig(), dataset_profile='robot-headsup')
        with self.assertRaisesRegex(ValueError, 'Unknown dataset profile'):
            load_training_data('unused', config=CONFIG, dataset_profile='typo')
        with TemporaryDirectory() as directory:
            source = Path(directory) / 'limit.phh'
            source.write_text(robot_record(0).replace('"NT"', '"FT"'))
            with self.assertRaisesRegex(ValueError, 'Only no-limit'):
                load_training_data(source, config=CONFIG, dataset_profile='robot-headsup',
                                   skip_invalid=True)

    def test_cli_models_save_separately_and_load_for_unlabelled_inference(self):
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            root = Path(directory)
            source = root / 'robots.phhs'
            write_robots(source)
            options = [str(source), '--epochs', '1', '--hidden-dims', '8',
                       '--device', 'cpu', '--num-threads', '1']
            human_main(options + ['--output-dir', str(root / 'human')])
            human_bytes = (root / 'human/best.pt').read_bytes()
            main(options + ['--output-dir', str(root / 'robot')])
            self.assertEqual((root / 'human/best.pt').read_bytes(), human_bytes)
            self.assertEqual(load_policy(root / 'human/best.pt').config.max_players, 10)
            policy = load_policy(root / 'robot/best.pt')
            self.assertEqual(policy.config, CONFIG)
            checkpoint = torch.load(root / 'robot/best.pt', weights_only=True)
            self.assertEqual(checkpoint['training_options']['dataset_profile'], 'robot-headsup')
            report = json.loads((root / 'robot/report.json').read_text())
            self.assertEqual(report['dataset']['profile'], 'robot-headsup')
            state = generate_states(load_hands(source)[0])[0]
            state.target = None
            state.legal_actions = ['f', 'cc']
            probabilities = policy.predict(state)
            self.assertEqual(probabilities['cbr'], 0.0)
            self.assertAlmostEqual(sum(probabilities.values()), 1.0, places=6)
            with self.assertRaisesRegex(ValueError, 'Refusing to overwrite'):
                run_robot_training(source, root / 'robot')

    def test_python_entry_point_keeps_two_seats_with_custom_history(self):
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            source = Path(directory) / 'robots.phhs'
            write_robots(source)
            report = run_robot_training(source, Path(directory) / 'run', history_length=2,
                                        epochs=1, hidden_dims=(8,), device='cpu', num_threads=1)
            policy = load_policy(report['checkpoint'])
            self.assertEqual(policy.config, EncodingConfig(max_players=2, history_length=2))


if __name__ == '__main__':
    unittest.main()
