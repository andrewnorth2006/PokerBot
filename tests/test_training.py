"""Learning, source-hand isolation, checkpoint selection, and legal inference."""

from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from itertools import count
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from test_state_pipeline import FULL_HAND, generate_states, hand

try:
    import torch
except ModuleNotFoundError:
    raise unittest.SkipTest('Install requirements-training.txt to run training tests')

from pokerbot.encoding.numeric import NumericPokerState, NumericTargetAction, NumericTrainingExample
from pokerbot.encoding.config import EncodingConfig
from pokerbot.learning.trainer import (ActionPolicy, MLP, evaluate, load_policy, make_loader,
                      masked_logits, run_training, save_checkpoint, train_epoch, _phase_clock)
from pokerbot.learning.dataset import SPLITS, hand_split, load_training_data


CONFIG = EncodingConfig(max_players=3, history_length=2)


def record(number, actions=FULL_HAND):
    return (f'variant = "NT"\nvenue = "Training fixture"\nhand = {number}\n'
            'antes = [0, 0, 0]\nblinds_or_straddles = [50, 100, 0]\n'
            'min_bet = 100\nstarting_stacks = [1000, 1000, 1000]\n'
            f'actions = {json.dumps(actions)}\n')


def write_corpus(path, numbers=range(60), extras=()):
    records = [record(i) for i in numbers] + list(extras)
    path.write_text('\n'.join(f'[{i}]\n{text}' for i, text in enumerate(records)))


def example(action=0, logits=(1.0, 0.0, 0.0), mask=(True, True, True)):
    features = list(logits) + [0.0] * (CONFIG.feature_count - 3)
    state = NumericPokerState(0, features, list(mask), encoding_version=CONFIG.encoding_version,
                              metadata={'encoding_config': CONFIG.to_dict()})
    return NumericTrainingExample(state, NumericTargetAction(action))


class TrainingDataTests(unittest.TestCase):
    def test_deduplication_keeps_every_decision_of_a_hand_in_one_split(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'hands.phhs'
            write_corpus(path, extras=[record(0)])
            data = load_training_data(path, config=CONFIG)
        self.assertEqual(data.report['deduplication']['input_hands'], 61)
        self.assertEqual(data.report['deduplication']['unique_hands'], 60)
        memberships = {}
        for split in SPLITS:
            keys = data.report['splits'][split]['source_hand_keys']
            self.assertTrue(keys)
            for key in keys:
                self.assertNotIn(key, memberships)
                memberships[key] = split
            self.assertEqual(len(data.examples[split]), 11 * len(keys))
            for decision in data.examples[split]:
                key = decision.state.metadata['source_hand_key']
                self.assertEqual(memberships[key], split)
        self.assertEqual(sum(map(len, data.examples.values())), 660)

    def test_assignments_survive_file_moves_reordering_and_extra_hands(self):
        with TemporaryDirectory() as directory:
            a, b = Path(directory) / 'a.phhs', Path(directory) / 'b.phhs'
            write_corpus(a)
            write_corpus(b, numbers=reversed(range(61)))
            first = load_training_data(a, config=CONFIG)
            second = load_training_data(b, config=CONFIG)
        for split in SPLITS:
            self.assertTrue(set(first.report['splits'][split]['source_hand_keys']).issubset(
                second.report['splits'][split]['source_hand_keys']))
        self.assertNotEqual([hand_split(str(i), seed=1) for i in range(60)],
                            [hand_split(str(i), seed=2) for i in range(60)])

    def test_rejected_hands_contribute_no_early_decisions_and_are_reported(self):
        incomplete = record(999, FULL_HAND[:5])
        unknown = record(1000, ['d dh p1 ????', 'd dh p2 ????', 'd dh p3 ????', 'p3 f', 'p1 f'])
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'hands.phhs'
            write_corpus(path, extras=[incomplete, unknown])
            with self.assertRaisesRegex(ValueError, 'Incomplete betting round'):
                load_training_data(path, config=CONFIG)
            data = load_training_data(path, config=CONFIG, skip_invalid=True)
        self.assertEqual(sum(map(len, data.examples.values())), 660)
        self.assertEqual(data.report['hands_without_examples'], 1)
        self.assertEqual(len(data.report['skipped_hands']), 1)
        self.assertIn('Incomplete betting round', data.report['skipped_hands'][0]['reason'])

    def test_skip_invalid_cannot_suppress_conflicting_duplicate_identity(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'hands.phhs'
            write_corpus(path, extras=[record(0, FULL_HAND[:5])])
            with self.assertRaisesRegex(ValueError, 'Conflicting copies'):
                load_training_data(path, config=CONFIG, skip_invalid=True)

    def test_small_corpus_and_invalid_fractions_fail_explicitly(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'hands.phhs'
            write_corpus(path, numbers=[0])
            with self.assertRaisesRegex(ValueError, 'No eligible decisions in split'):
                load_training_data(path, config=CONFIG)
        for validation, test in [(0, .1), (.1, 0), (.5, .5), (-.1, .1), (float('nan'), .1)]:
            with self.subTest(validation=validation, test=test), self.assertRaises(ValueError):
                hand_split('key', validation_fraction=validation, test_fraction=test)

    def test_missing_training_action_classes_are_reported(self):
        actions = FULL_HAND[:3] + ['p3 f', 'p1 f']
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'hands.phhs'
            write_corpus(path, numbers=[], extras=[record(i, actions) for i in range(60)])
            data = load_training_data(path, config=CONFIG)
        self.assertEqual(data.report['missing_training_actions'], ['cc', 'cbr'])
        self.assertGreater(data.report['splits']['train']['action_counts']['f'], 0)


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_phase_clock_waits_for_gpu_before_reading_time(self):
        events = []
        with patch('pokerbot.learning.trainer.torch.cuda.synchronize',
                   side_effect=lambda device: events.append(str(device))), \
                patch('pokerbot.learning.trainer.perf_counter',
                      side_effect=lambda: events.append('clock') or 12.0):
            self.assertEqual(_phase_clock(torch.device('cuda:0')), 12.0)
            self.assertEqual(events, ['cuda:0', 'clock'])
            events.clear()
            self.assertEqual(_phase_clock(torch.device('cpu')), 12.0)
            self.assertEqual(events, ['clock'])

    def test_mask_removes_illegal_probability_and_illegal_gradient(self):
        logits = torch.tensor([[2.0, 1.0, 100.0]], requires_grad=True)
        masked = masked_logits(logits, torch.tensor([[True, True, False]]))
        probabilities = masked.softmax(dim=1)
        self.assertEqual(float(probabilities[0, 2].detach()), 0.0)
        self.assertAlmostEqual(float(probabilities.sum().detach()), 1.0)
        torch.nn.functional.cross_entropy(masked, torch.tensor([1])).backward()
        self.assertEqual(float(logits.grad[0, 2]), 0.0)
        with self.assertRaisesRegex(ValueError, 'at least one legal'):
            masked_logits(logits, torch.zeros((1, 3), dtype=torch.bool))

    def test_training_rejects_invalid_masks_labels_and_nonfinite_features(self):
        changes = [
            lambda e: setattr(e.target, 'action', -1),
            lambda e: setattr(e.target, 'action', 3),
            lambda e: setattr(e.target, 'action', True),
            lambda e: setattr(e.state, 'legal_action_mask', [False, True, True]),
            lambda e: setattr(e.state, 'legal_action_mask', [False] * 3),
            lambda e: setattr(e.state, 'legal_action_mask', [1, 1, 1]),
            lambda e: e.state.features.__setitem__(0, float('nan')),
        ]
        for change in changes:
            changed = example()
            change(changed)
            with self.subTest(change=change), self.assertRaises(ValueError):
                make_loader([changed], CONFIG)
        too_large = example(logits=(1e100, 0, 0))
        with self.assertRaisesRegex(ValueError, 'float32'):
            make_loader([too_large], CONFIG)

    def test_sizes_never_enter_training_batches(self):
        first = example(action=2)
        second = deepcopy(first)
        first.target.amount, second.target.amount = 2.0, 200.0
        a = next(iter(make_loader([first], CONFIG, shuffle=False)))
        b = next(iter(make_loader([second], CONFIG, shuffle=False)))
        self.assertEqual(len(a), 3)
        self.assertTrue(all(torch.equal(x, y) for x, y in zip(a, b)))

    def test_model_learns_separable_action_labels(self):
        torch.manual_seed(7)
        examples = [example(0, (1, 0, 0)), example(1, (0, 1, 0)), example(2, (0, 0, 1))]
        loader = make_loader(examples, CONFIG, shuffle=False)
        model = MLP(CONFIG.feature_count, (16,))
        optimizer = torch.optim.Adam(model.parameters(), lr=.05)
        initial = evaluate(model, loader, torch.device('cpu'))['loss']
        for _ in range(25):
            train_epoch(model, loader, optimizer, torch.device('cpu'))
        final = evaluate(model, loader, torch.device('cpu'))
        self.assertLess(final['loss'], initial * .1)
        self.assertEqual(final['accuracy'], 1.0)

    def test_metrics_use_observed_rows_and_predicted_columns_with_masks(self):
        class GivenLogits(torch.nn.Module):
            def forward(self, features):
                return features[:, :3]
        examples = [example(0, (5, 0, 0)), example(0, (0, 5, 0)),
                    example(1, (0, 5, 100), (True, True, False)), example(2, (0, 0, 5))]
        metrics = evaluate(GivenLogits(), make_loader(examples, CONFIG, shuffle=False), torch.device('cpu'))
        self.assertEqual(metrics['confusion_matrix'], [[1, 1, 0], [0, 1, 0], [0, 0, 1]])
        self.assertEqual(metrics['accuracy'], .75)
        self.assertEqual(metrics['per_action']['f']['recall'], .5)
        self.assertEqual(metrics['per_action']['cc']['precision'], .5)

    def test_training_accuracy_masks_illegal_actions_and_weights_partial_batches(self):
        examples = [example(0, (5, 0, 0)), example(0, (0, 5, 0)),
                    example(1, (0, 5, 100), (True, True, False)),
                    example(2, (0, 0, 5)), example(2, (5, 0, 0))]
        loader = make_loader(examples, CONFIG, batch_size=2, shuffle=False)
        model = torch.nn.Linear(CONFIG.feature_count, 3, bias=False)
        with torch.no_grad():
            model.weight.zero_()
            model.weight[:, :3].copy_(torch.eye(3))
        device = torch.device('cpu')
        expected = evaluate(model, loader, device)
        optimizer = torch.optim.SGD(model.parameters(), lr=0)
        with patch.object(model, 'forward', wraps=model.forward) as forward:
            loss, accuracy = train_epoch(model, loader, optimizer, device)
        self.assertEqual(forward.call_count, 3)  # No extra prediction pass.
        self.assertAlmostEqual(loss, expected['loss'])
        self.assertEqual(accuracy, 3 / 5)

    def test_checkpoint_roundtrip_masks_and_unlabelled_inference(self):
        state = generate_states(hand(FULL_HAND))[0]
        state.target = None
        state.legal_actions = ['cc']
        model = MLP(CONFIG.feature_count, (8,))
        original = ActionPolicy(model, CONFIG).predict(state)
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'model.pt'
            save_checkpoint(path, model, CONFIG, epoch=1, validation={'loss': .5}, training_options={})
            loaded = load_policy(path)
            self.assertEqual(loaded.predict(state), original)
            self.assertEqual(original, {'f': 0.0, 'cc': 1.0, 'cbr': 0.0})
            self.assertEqual(loaded.config, CONFIG)
            state.legal_actions = []
            state.hole_cards = []  # A player with no decision need not supply cards.
            self.assertIsNone(loaded.predict(state))
            numeric = example(mask=(False, False, False)).state
            self.assertIsNone(loaded.predict_numeric(numeric))
            numeric.metadata['encoding_config'] = EncodingConfig().to_dict()
            with self.assertRaisesRegex(ValueError, 'EncodingConfig'):
                loaded.predict_numeric(numeric)
            checkpoint = torch.load(path, weights_only=True)
            checkpoint['action_order'] = ['cc', 'f', 'cbr']
            torch.save(checkpoint, path)
            with self.assertRaisesRegex(ValueError, 'action order'):
                load_policy(path)

    def test_end_to_end_training_report_checkpoint_and_seed_reproducibility(self):
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()) as output, \
                patch('pokerbot.learning.trainer._phase_clock', side_effect=count(0, 2)):
            source = Path(directory) / 'hands.phhs'
            write_corpus(source)
            reports = [run_training(source, Path(directory) / str(i), config=CONFIG, epochs=2,
                                    hidden_dims=(8,), device='cpu', num_threads=1) for i in range(2)]
            first, second = reports
            log = output.getvalue()
            self.assertIn('Run configuration:', log)
            self.assertIn(f'"source": {json.dumps(str(source.resolve()))}', log)
            for key in ('output_dir', 'batch_size', 'num_workers', 'num_threads', 'learning_rate',
                        'hidden_dims', 'seed', 'gpu', 'encoding_config'):
                self.assertIn(f'"{key}":', log)
            decisions = first['dataset']['splits']['train']['decision_count']
            self.assertIn(f'Training finished: 2.00s, {decisions / 2:,.0f} decisions/s', log)
            self.assertIn('Validation finished: 2.00s', log)
            self.assertIn('total=8.00s (includes checkpoint saves)', log)
            self.assertIn('Test finished: 2.00s', log)
            self.assertIn('Run completed: elapsed this invocation=', log)
            self.assertEqual(list((Path(directory) / '0').glob('epoch-*.pt')), [])
            self.assertEqual(first['history'], second['history'])
            for epoch in first['history']:
                self.assertGreaterEqual(epoch['train_accuracy'], 0)
                self.assertLessEqual(epoch['train_accuracy'], 1)
                self.assertIn(f'train_accuracy={epoch["train_accuracy"]:.3f}', output.getvalue())
            self.assertEqual(first['test'], second['test'])
            self.assertEqual(first['best_epoch'], min(first['history'], key=lambda e: e['validation']['loss'])['epoch'])
            self.assertEqual(first['test']['decision_count'], first['dataset']['splits']['test']['decision_count'])
            self.assertEqual(json.loads((Path(directory) / '0' / 'report.json').read_text()), first)
            policy = load_policy(first['checkpoint'])
            self.assertEqual(len(policy.predict(generate_states(hand(FULL_HAND))[0])), 3)
            with self.assertRaisesRegex(ValueError, 'Refusing to overwrite'):
                run_training(source, Path(directory) / '0')

    def test_early_stopping_saves_best_validation_and_tests_only_after_selection(self):
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()) as output:
            source = Path(directory) / 'hands.phhs'
            write_corpus(source)
            validation = [{'loss': loss, 'accuracy': .5} for loss in (.3, .4, .5)]
            test_result = {'loss': .6, 'accuracy': .4}
            with patch('pokerbot.learning.trainer.evaluate', side_effect=validation + [test_result]) as evaluation:
                report = run_training(source, Path(directory) / 'run', config=CONFIG, epochs=10,
                                      hidden_dims=(8,), patience=2, device='cpu', num_threads=1,
                                      save_every=1)
            self.assertEqual(evaluation.call_count, 4)
            log = output.getvalue()
            self.assertEqual(log.count('Best checkpoint saved:'), 1)
            self.assertEqual(log.count('Best checkpoint unchanged:'), 2)
            self.assertEqual(log.count('Epoch checkpoint:'), 3)
            self.assertIn('Early-stopping status: 0/2', log)
            self.assertIn('Early-stopping status: 2/2', log)
            self.assertEqual(report['best_epoch'], 1)
            self.assertEqual(report['epochs_trained'], 3)
            self.assertEqual(report['validation'], validation[0])
            self.assertEqual(report['test'], test_result)
            checkpoint = torch.load(report['checkpoint'], weights_only=True)
            self.assertEqual(checkpoint['epoch'], 1)
            self.assertEqual(checkpoint['validation'], validation[0])
            for epoch in (1, 2, 3):
                snapshot = Path(directory) / 'run' / f'epoch-{epoch:04d}.pt'
                saved = torch.load(snapshot, weights_only=True)
                self.assertEqual(saved['epoch'], epoch)
                self.assertEqual(saved['validation'], validation[epoch - 1])
                self.assertEqual(load_policy(snapshot).config, CONFIG)
            self.assertFalse((Path(directory) / 'run/epoch-0004.pt').exists())

    def test_epoch_snapshot_is_playable_while_next_epoch_trains(self):
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            root = Path(directory)
            source = root / 'hands.phhs'
            write_corpus(source)
            observations = []
            def inspect_then_train(*args, **kwargs):
                snapshot = root / 'run/epoch-0002.pt'
                if snapshot.exists():
                    policy = load_policy(snapshot)
                    probabilities = policy.predict(generate_states(hand(FULL_HAND))[0])
                    self.assertAlmostEqual(sum(probabilities.values()), 1, places=6)
                    self.assertFalse((root / 'run/report.json').exists())
                    observations.append(snapshot.read_bytes())
                return train_epoch(*args, **kwargs)
            with patch('pokerbot.learning.trainer.train_epoch', side_effect=inspect_then_train):
                run_training(source, root / 'run', config=CONFIG, epochs=3,
                             hidden_dims=(8,), device='cpu', num_threads=1, save_every=2)
            self.assertEqual(len(observations), 1)
            self.assertEqual(observations[0], (root / 'run/epoch-0002.pt').read_bytes())
            self.assertEqual([p.name for p in (root / 'run').glob('epoch-*.pt')], ['epoch-0002.pt'])
            self.assertEqual(list((root / 'run').glob('*.tmp')), [])

    def test_invalid_snapshot_interval_and_existing_snapshots_are_rejected(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for interval in (-1, 1.5, True):
                with self.subTest(interval=interval), self.assertRaisesRegex(ValueError, 'save_every'):
                    run_training(root / 'unused', root / 'run', save_every=interval)
            (root / 'epoch-0001.pt').write_bytes(b'keep this checkpoint')
            with self.assertRaisesRegex(ValueError, 'Refusing to overwrite epoch snapshots'):
                run_training(root / 'unused', root, save_every=1)
            self.assertEqual((root / 'epoch-0001.pt').read_bytes(), b'keep this checkpoint')


if __name__ == '__main__':
    unittest.main()
