"""Disk-backed preparation, duplicate safety, worker coverage, and training resume."""

from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from test_training_robot import CONFIG, robot_record, write_robots
import torch
from pokerbot.learning.cache import build_cache, cache_loaders, read_cache, split_group
from pokerbot.learning.dataset import load_training_data
from pokerbot.learning.trainer import load_policy, run_training, train_epoch
from pokerbot.learning.robot import main as robot_main
from pokerbot.encoding.config import EncodingConfig


def prepared(source, output, **options):
    return build_cache(source, output, config=CONFIG, dataset_profile='robot-headsup',
                       shard_size=16, num_threads=1, **options)


class CacheTests(unittest.TestCase):
    def test_cache_matches_in_memory_examples_and_workers_do_not_duplicate(self):
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            root = Path(directory)
            source = root / 'hands.phhs'
            write_robots(source, extras=[robot_record(0)])
            manifest = prepared(source, root / 'cache')
            expected = load_training_data(source, config=CONFIG, dataset_profile='robot-headsup')
            self.assertEqual(manifest['dataset']['deduplication']['duplicate_count'], 1)
            for workers in (0, 2):
                loaders = cache_loaders(root / 'cache', manifest, batch_size=7, num_workers=workers)
                for split, loader in loaders.items():
                    actual = Counter()
                    for features, actions, masks in loader:
                        for feature, action, mask in zip(features, actions, masks):
                            actual[(tuple(feature.tolist()), int(action), tuple(mask.tolist()))] += 1
                    wanted = Counter((tuple(e.state.features), e.target.action, tuple(e.state.legal_action_mask))
                                     for e in expected.examples[split])
                    # Fixture amounts are exactly representable as float32.
                    self.assertEqual(actual, wanted)
            with self.assertRaisesRegex(ValueError, 'EncodingConfig'):
                read_cache(root / 'cache', config=EncodingConfig())
            with self.assertRaisesRegex(ValueError, 'profile'):
                read_cache(root / 'cache', dataset_profile='standard')

    def test_late_conflict_never_publishes_and_resume_keeps_committed_files(self):
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            root = Path(directory)
            source = root / 'raw'
            source.mkdir()
            write_robots(source / 'a.phhs')
            conflict = source / 'z.phh'
            conflict.write_text(robot_record(0, ['d dh p1 AdTd', 'd dh p2 7c2d', 'p2 f']))
            cache = root / 'cache'
            with self.assertRaisesRegex(ValueError, 'Conflicting copies'):
                prepared(source, cache)
            self.assertFalse((cache / 'manifest.json').exists())
            with self.assertRaisesRegex(ValueError, 'completed manifest'):
                read_cache(cache)
            committed = set(cache.glob('*.pt.gz'))
            self.assertTrue(committed)
            conflict.write_text(robot_record(0))
            manifest = prepared(source, cache, resume=True)
            self.assertEqual(set(cache.glob('*.pt.gz')), committed)
            self.assertEqual(manifest['dataset']['deduplication']['unique_hands'], 60)
            self.assertEqual(manifest['dataset']['deduplication']['duplicate_count'], 1)
            with sqlite3.connect(cache / 'index.sqlite') as db:
                self.assertEqual(db.execute('SELECT COUNT(*) FROM files').fetchone()[0], 2)
            with self.assertRaisesRegex(ValueError, 'already complete'):
                prepared(source, cache, resume=True)

    def test_acpc_grouping_unites_permutations_and_opponents_with_same_run(self):
        root = Path('/raw')
        first = root / '2012-2p-nolimit.a.b.run-37.perm-0.phhs'
        second = root / '2012-2p-nolimit.c.d.run-37.perm-1.phhs'
        self.assertEqual(split_group(first, root, 'one', 'acpc-run'),
                         split_group(second, root, 'two', 'acpc-run'))
        third = root / '2013-2p-nolimit.a.b.run-37.perm-0.phhs'
        self.assertNotEqual(split_group(first, root, 'one', 'acpc-run'),
                            split_group(third, root, 'two', 'acpc-run'))

    def test_file_limit_does_not_read_later_inputs(self):
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            root = Path(directory)
            source = root / 'raw'
            source.mkdir()
            write_robots(source / 'a.phhs')
            (source / 'z.phh').write_text('invalid input should not be read')
            manifest = prepared(source, root / 'cache', max_files=1)
            self.assertEqual(manifest['dataset']['source_file_count'], 1)

    def test_resume_rejects_changed_source_and_options(self):
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            root = Path(directory)
            source = root / 'raw'
            source.mkdir()
            write_robots(source / 'a.phhs')
            (source / 'z.phh').write_text('bad TOML')
            cache = root / 'cache'
            with self.assertRaises(ValueError):
                prepared(source, cache)
            with self.assertRaisesRegex(ValueError, 'Resume options differ'):
                prepared(source, cache, resume=True, seed=123)
            with (source / 'a.phhs').open('a') as stream:
                stream.write('\n# changed\n')
            with self.assertRaisesRegex(ValueError, 'source changed'):
                prepared(source, cache, resume=True)

    def test_skip_file_errors_records_bad_sources_and_continues(self):
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()) as output:
            root = Path(directory)
            source = root / 'raw'
            source.mkdir()
            (source / 'a.phh').write_text('bad TOML')
            (source / 'b.phh').write_bytes(b'\xff')
            (source / 'c.phh').write_text(robot_record(100).replace('"NT"', '"FT"'))
            (source / 'd.phh').write_bytes(b' ' * (1024 * 1024 + 1))
            write_robots(source / 'z.phhs')
            cache = root / 'cache'
            manifest = prepared(source, cache, skip_file_errors=True, max_file_mib=1)
            self.assertEqual(manifest['dataset']['source_file_count'], 1)
            self.assertEqual(manifest['dataset']['skipped_file_count'], 4)
            self.assertEqual(manifest['dataset']['deduplication']['unique_hands'], 60)
            self.assertEqual(read_cache(cache), manifest)
            with sqlite3.connect(cache / 'index.sqlite') as db:
                reasons = dict(db.execute('SELECT path, reason FROM skipped_files'))
            self.assertIn('invalid PHH/PHHS TOML', reasons[str(source / 'a.phh')])
            self.assertIn('UnicodeDecodeError', reasons[str(source / 'b.phh')])
            self.assertIn('Only no-limit', reasons[str(source / 'c.phh')])
            self.assertIn('exceeds --max-file-mib', reasons[str(source / 'd.phh')])
            self.assertEqual(output.getvalue().count('Skipped source'), 4)

    def test_skip_conflicting_file_rolls_back_hands_duplicates_and_shards(self):
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            root = Path(directory)
            source = root / 'raw'
            source.mkdir()
            write_robots(source / 'a.phhs')
            records = [robot_record(i) for i in range(60, 80)]
            records += [robot_record(1), robot_record(0, ['d dh p1 AdTd', 'd dh p2 7c2d', 'p2 f'])]
            (source / 'b.phhs').write_text('\n'.join(f'[{i}]\n{record}' for i, record in enumerate(records)))
            write_robots(source / 'z.phhs', extras=[robot_record(100)])
            cache = root / 'cache'
            manifest = prepared(source, cache, skip_file_errors=True)
            self.assertEqual(manifest['dataset']['deduplication']['unique_hands'], 61)
            self.assertEqual(manifest['dataset']['deduplication']['duplicate_count'], 60)
            self.assertEqual(manifest['dataset']['skipped_file_count'], 1)
            self.assertEqual({p.name for p in cache.glob('*.pt.gz')},
                             {s['file'] for s in manifest['shards']})
            with sqlite3.connect(cache / 'index.sqlite') as db:
                self.assertEqual(db.execute('SELECT COUNT(*) FROM hands WHERE source=?',
                                            (str(source / 'b.phhs'),)).fetchone()[0], 0)
                self.assertIn('Conflicting copies', db.execute('SELECT reason FROM skipped_files').fetchone()[0])

    def test_resume_retries_failed_files_and_still_rejects_changed_committed_sources(self):
        from pokerbot.learning.cache import source_files
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            root = Path(directory)
            source = root / 'raw'
            source.mkdir()
            write_robots(source / 'a.phhs')
            bad = source / 'b.phh'
            bad.write_text('bad TOML')
            cache = root / 'cache'

            def interrupted(path):
                yield from source_files(path)
                raise KeyboardInterrupt()

            with patch('pokerbot.learning.cache.source_files', interrupted):
                with self.assertRaises(KeyboardInterrupt):
                    prepared(source, cache, skip_file_errors=True)
            committed = set(cache.glob('*.pt.gz'))
            self.assertFalse((cache / 'manifest.json').exists())
            bad.write_text(robot_record(100))
            original = (source / 'a.phhs').read_text()
            (source / 'a.phhs').write_text(original + '\n# changed')
            with self.assertRaisesRegex(ValueError, 'source changed'):
                prepared(source, cache, skip_file_errors=True, resume=True)
            (source / 'a.phhs').write_text(original)
            manifest = prepared(source, cache, skip_file_errors=True, resume=True)
            self.assertEqual(manifest['dataset']['skipped_file_count'], 0)
            self.assertEqual(manifest['dataset']['deduplication']['unique_hands'], 61)
            self.assertTrue(committed.issubset(set(cache.glob('*.pt.gz'))))

    def test_skip_source_read_errors_but_not_cache_write_errors(self):
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            root = Path(directory)
            source = root / 'raw'
            source.mkdir()
            unreadable = source / 'a.phh'
            unreadable.write_text(robot_record(100))
            write_robots(source / 'z.phhs')
            original_open = Path.open

            def fail_source_read(path, *args, **kwargs):
                if path == unreadable:
                    raise PermissionError('source unreadable')
                return original_open(path, *args, **kwargs)

            with patch.object(Path, 'open', fail_source_read):
                manifest = prepared(source, root / 'cache', skip_file_errors=True)
            self.assertEqual(manifest['dataset']['skipped_file_count'], 1)
            with patch('pokerbot.learning.cache.write_shard', side_effect=OSError('disk full')):
                with self.assertRaisesRegex(OSError, 'disk full'):
                    prepared(source, root / 'failed', skip_file_errors=True)
            self.assertFalse((root / 'failed/manifest.json').exists())

    def test_interrupted_training_resumes_identically_to_uninterrupted_cpu_run(self):
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()) as output:
            root = Path(directory)
            source = root / 'raw.phhs'
            write_robots(source)
            prepared(source, root / 'cache')
            options = dict(config=CONFIG, dataset_profile='robot-headsup', cache=True,
                           epochs=3, hidden_dims=(8,), batch_size=16, device='cpu', num_threads=1,
                           save_every=1)
            reference = run_training(root / 'cache', root / 'reference', **options)
            calls = 0
            def interrupt_after_one(*args, **kwargs):
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise RuntimeError('simulated interruption')
                return train_epoch(*args, **kwargs)
            with patch('pokerbot.learning.trainer.train_epoch', side_effect=interrupt_after_one):
                with self.assertRaisesRegex(RuntimeError, 'simulated interruption'):
                    run_training(root / 'cache', root / 'resumed', **options)
            self.assertTrue((root / 'resumed/last.pt').exists())
            saved = torch.load(root / 'resumed/last.pt', weights_only=True)
            self.assertEqual(saved['history'][0]['train_accuracy'],
                             reference['history'][0]['train_accuracy'])
            resumed = run_training(root / 'cache', root / 'resumed', resume=True, **options)
            self.assertIn(f'Resumed {root / "resumed/last.pt"}: completed epoch 1; next epoch 2',
                          output.getvalue())
            self.assertIn(f'Recovery checkpoint saved: {root / "resumed/last.pt"} (epoch 3)',
                          output.getvalue())
            self.assertEqual(reference['history'], resumed['history'])
            self.assertEqual(reference['test'], resumed['test'])
            self.assertEqual(load_policy(resumed['checkpoint']).config, CONFIG)
            for epoch in (1, 2, 3):
                name = f'epoch-{epoch:04d}.pt'
                original = load_policy(root / 'reference' / name)
                recovered = load_policy(root / 'resumed' / name)
                for key, tensor in original.model.state_dict().items():
                    self.assertTrue(tensor.equal(recovered.model.state_dict()[key]))
            with self.assertRaisesRegex(ValueError, 'interrupted cached run'):
                run_training(root / 'cache', root / 'resumed', resume=True, **options)

    def test_cli_restores_cache_layout_and_missing_shards_fail(self):
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            root = Path(directory)
            source = root / 'raw.phhs'
            write_robots(source)
            config = EncodingConfig(max_players=2, history_length=2)
            manifest = build_cache(source, root / 'cache', config=config, dataset_profile='robot-headsup', num_threads=1)
            robot_main([str(root / 'cache'), '--cache', '--output-dir', str(root / 'run'),
                        '--epochs', '1', '--hidden-dims', '8', '--device', 'cpu', '--num-threads', '1',
                        '--save-every', '1'])
            self.assertEqual(load_policy(root / 'run/best.pt').config, config)
            self.assertEqual(load_policy(root / 'run/epoch-0001.pt').config, config)
            (root / 'cache' / manifest['shards'][0]['file']).unlink()
            with self.assertRaisesRegex(ValueError, 'missing cache shard'):
                read_cache(root / 'cache')


if __name__ == '__main__':
    unittest.main()
