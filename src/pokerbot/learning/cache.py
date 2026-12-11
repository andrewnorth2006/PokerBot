"""Resumable, disk-backed preprocessing and bounded-memory training batches.

SQLite holds global duplicate identities and diagnostics. Gzipped tensor shards
hold examples; manifest.json is published only after the complete input passes.
A failed build resumes at source-file boundaries without exposing partial data.
"""

import argparse
from contextlib import contextmanager
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sqlite3
import uuid

import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from pokerbot.data.deduplication import hand_identity
from pokerbot.data.phh import parse_hands
from pokerbot.encoding.config import EncodingConfig
from pokerbot.encoding.encoder import ACTION_ORDER
from pokerbot.learning.dataset import DATASET_PROFILES, SPLITS, encode_hand, hand_split, validate_split_fractions

CACHE_VERSION = 1


def source_files(source):
    """Walk one directory at a time, without building a corpus-wide path list."""
    source = Path(source)
    if source.is_file():
        if source.suffix.lower() not in ('.phh', '.phhs'):
            raise ValueError('Cache preparation expects PHH/PHHS input')
        yield source
        return
    if not source.is_dir():
        raise ValueError(f'Input does not exist: {source}')
    found = False
    for directory, folders, files in os.walk(source):
        folders.sort()
        for name in sorted(files):
            if Path(name).suffix.lower() in ('.phh', '.phhs'):
                found = True
                yield Path(directory) / name
    if not found:
        raise ValueError(f'No PHH/PHHS files found in {source}')


def split_group(path: Path, source: Path, hand_key: str, split_by: str) -> str:
    if split_by == 'hand':
        return hand_key
    if split_by == 'acpc-run':
        # Conservatively group all opponents/permutations sharing a year/run.
        year = re.match(r'(20\d{2})-', path.name)
        run = re.search(r'\.run-(\d+)(?:\.|$)', path.name)
        if year and run:
            return f'acpc:{year[1]}:run:{int(run[1])}'
    relative = path.relative_to(source) if source.is_dir() else Path(path.name)
    return 'file:' + relative.as_posix()


@contextmanager
def build_lock(directory):
    with (directory / '.build.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError('Another process is building this cache') from exc
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def write_shard(directory, split, examples, config):
    features = torch.tensor([e.state.features for e in examples], dtype=torch.float32)
    if not torch.isfinite(features).all():
        raise ValueError('Features must remain finite in float32')
    payload = {
        'features': features,
        'actions': torch.tensor([e.target.action for e in examples], dtype=torch.long),
        'masks': torch.tensor([e.state.legal_action_mask for e in examples], dtype=torch.bool),
    }
    name = f'{split}-{uuid.uuid4().hex}.pt.gz'
    path = directory / name
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as raw:
        with gzip.GzipFile(fileobj=raw, mode='wb', compresslevel=1, mtime=0) as stream:
            torch.save(payload, stream)
    temporary.replace(path)
    return name


def build_cache(source, output_dir, *, config, dataset_profile='standard', split_by='hand',
                seed=42, validation_fraction=.1, test_fraction=.1, shard_size=4096,
                max_file_mib=64, max_files=None, skip_invalid=False, skip_file_errors=False,
                resume=False, num_threads=4):
    """Process bounded source files; commit deduplication and shards per file.

    max_file_mib bounds the raw TOML file size, not total Python memory. A file is
    parsed with tomllib as a whole to preserve full TOML syntax. Select a subset
    of source files first. skip_file_errors excludes failed source files in full
    and records their reasons; storage errors and interrupts still stop the build.
    """
    validate_split_fractions(validation_fraction, test_fraction)
    if dataset_profile not in DATASET_PROFILES or split_by not in ('hand', 'file', 'acpc-run'):
        raise ValueError('Unknown dataset profile or split grouping')
    if dataset_profile == 'robot-headsup' and config.max_players != 2:
        raise ValueError('Robot heads-up training requires max_players=2')
    if min(shard_size, max_file_mib, num_threads) <= 0:
        raise ValueError('Shard size, file limit, and thread count must be positive')
    if max_files is not None and (type(max_files) is not int or max_files <= 0):
        raise ValueError('max_files must be a positive integer')
    torch.set_num_threads(num_threads)
    source, output_dir = Path(source).resolve(), Path(output_dir).resolve()
    if output_dir == source or (source.is_dir() and source in output_dir.parents):
        raise ValueError('Keep the cache outside the raw source directory')
    output_dir.mkdir(parents=True, exist_ok=True)
    options = {'version': CACHE_VERSION, 'source': str(source), 'encoding_config': config.to_dict(),
               'profile': dataset_profile, 'split_by': split_by, 'seed': seed,
               'validation_fraction': validation_fraction, 'test_fraction': test_fraction,
               'shard_size': shard_size, 'max_file_mib': max_file_mib, 'max_files': max_files,
               'skip_invalid': skip_invalid}
    # Preserve compatibility with existing strict-mode caches.
    if skip_file_errors:
        options['skip_file_errors'] = True
    with build_lock(output_dir):
        if (output_dir / 'manifest.json').exists():
            raise ValueError('Cache is already complete; use it for training or choose a new directory')
        db_path = output_dir / 'index.sqlite'
        existing = db_path.exists()
        if existing and not resume:
            raise ValueError('Partial cache exists; pass --resume with the original options')
        if not existing and resume:
            raise ValueError('No partial cache to resume')
        with sqlite3.connect(db_path) as db:
            db.executescript('''
                CREATE TABLE IF NOT EXISTS settings (value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS files (path TEXT PRIMARY KEY, digest TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS hands (
                    key TEXT PRIMARY KEY, fingerprint TEXT, source TEXT, record TEXT,
                    split TEXT, status TEXT, reason TEXT, n0 INTEGER, n1 INTEGER, n2 INTEGER);
                CREATE TABLE IF NOT EXISTS duplicates (key TEXT, source TEXT, record TEXT);
                CREATE TABLE IF NOT EXISTS shards (name TEXT PRIMARY KEY, split TEXT, count INTEGER);
                CREATE TABLE IF NOT EXISTS skipped_files (path TEXT PRIMARY KEY, reason TEXT NOT NULL);
            ''')
            if existing:
                saved = db.execute('SELECT value FROM settings').fetchone()
                if saved is None or json.loads(saved[0]) != options:
                    raise ValueError('Resume options differ from the original cache build')
            else:
                db.execute('INSERT INTO settings VALUES (?)', (json.dumps(options),))
                db.commit()
            # A crash can leave shard files behind before SQLite commits their
            # names. Remove those files before continuing a resumed build.
            for path in output_dir.glob('*.pt.gz'):
                if db.execute('SELECT 1 FROM shards WHERE name=?', (path.name,)).fetchone() is None:
                    path.unlink()
            for path in output_dir.glob('*.tmp'):
                path.unlink()
            def record_file_failure(path, exc):
                reason = f'{type(exc).__name__}: {exc}'
                with db:
                    db.execute('INSERT OR REPLACE INTO skipped_files VALUES (?, ?)', (str(path), reason))
                print(f'Skipped source {file_count}: {path}: {reason}', flush=True)

            file_count = 0
            for path in source_files(source):
                if max_files is not None and file_count >= max_files:
                    break
                file_count += 1
                previous = db.execute('SELECT digest FROM files WHERE path=?', (str(path),)).fetchone()
                try:
                    with path.open('rb') as stream:
                        raw = stream.read(max_file_mib * 1024 * 1024 + 1)
                    if len(raw) > max_file_mib * 1024 * 1024:
                        raise ValueError(f'{path}: exceeds --max-file-mib={max_file_mib}; split the input or raise the limit')
                except (ValueError, OSError) as exc:
                    if not skip_file_errors or previous:
                        raise
                    record_file_failure(path, exc)
                    continue
                digest = hashlib.sha256(raw).hexdigest()
                if previous:
                    if previous[0] != digest:
                        raise ValueError(f'Previously processed source changed: {path}')
                    continue
                # Keep the whole source file in one transaction. If a later hand
                # fails, none of that file's duplicate or split rows survive.
                buffers = {split: [] for split in SPLITS}
                written = []
                try:
                    hands = parse_hands(raw.decode('utf-8-sig'), path)
                    del raw
                    with db:
                        for hand in hands:
                            key, fingerprint = hand_identity(hand)
                            record = json.dumps(hand['metadata'].get('source_record'))
                            prior = db.execute('SELECT fingerprint, source, record FROM hands WHERE key=?', (key,)).fetchone()
                            if prior:
                                if prior[0] != fingerprint:
                                    raise ValueError(f'Conflicting copies of source hand: {prior[1]} [{prior[2]}] versus {path} [{record}]')
                                db.execute('INSERT INTO duplicates VALUES (?, ?, ?)', (key, str(path), record))
                                continue
                            hand['metadata']['source_hand_key'] = key
                            group = split_group(path, source, key, split_by)
                            split = hand_split(group, seed=seed, validation_fraction=validation_fraction,
                                               test_fraction=test_fraction)
                            status, reason, counts = 'eligible', None, [0, 0, 0]
                            try:
                                encoded = encode_hand(hand, config, dataset_profile)
                            except ValueError as exc:
                                if not skip_invalid:
                                    raise
                                encoded, status, reason = [], 'skipped', str(exc)
                            if not encoded and status == 'eligible':
                                status = 'empty'
                            for example in encoded:
                                counts[example.target.action] += 1
                                buffers[split].append(example)
                                if len(buffers[split]) == shard_size:
                                    name = write_shard(output_dir, split, buffers[split], config)
                                    written.append(name)
                                    db.execute('INSERT INTO shards VALUES (?, ?, ?)', (name, split, len(buffers[split])))
                                    buffers[split].clear()
                            db.execute('INSERT INTO hands VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
                                       (key, fingerprint, str(path), record, split, status, reason, *counts))
                        for split, buffer in buffers.items():
                            if buffer:
                                name = write_shard(output_dir, split, buffer, config)
                                written.append(name)
                                db.execute('INSERT INTO shards VALUES (?, ?, ?)', (name, split, len(buffer)))
                        db.execute('INSERT INTO files VALUES (?, ?)', (str(path), digest))
                        db.execute('DELETE FROM skipped_files WHERE path=?', (str(path),))
                except BaseException as exc:
                    # SQLite rolls back the rows; shards are separate files and
                    # need their own cleanup before a retry or error return.
                    for name in written:
                        (output_dir / name).unlink(missing_ok=True)
                    if skip_file_errors and isinstance(exc, ValueError):
                        record_file_failure(path, exc)
                        continue
                    raise
                print(f'Prepared source {file_count}: {path.name} ({len(hands)} records)', flush=True)
            processed = db.execute('SELECT COUNT(*) FROM files').fetchone()[0]
            skipped = db.execute('SELECT COUNT(*) FROM skipped_files').fetchone()[0]
            if processed + skipped != file_count:
                raise ValueError('Previously processed source files are missing; restore them before resuming')
            report = {'source': str(source), 'profile': dataset_profile,
                      'encoding_config': config.to_dict(), 'feature_count': config.feature_count,
                      'split': {'algorithm': 'sha256-group-v1', 'group_by': split_by, 'seed': seed,
                                'validation_fraction': validation_fraction, 'test_fraction': test_fraction},
                      'source_file_count': processed, 'splits': {}}
            if skip_file_errors:
                report['skipped_file_count'] = skipped
            statuses = dict(db.execute('SELECT status, COUNT(*) FROM hands GROUP BY status'))
            unique = sum(statuses.values())
            duplicates = db.execute('SELECT COUNT(*) FROM duplicates').fetchone()[0]
            report.update(hands_without_examples=statuses.get('empty', 0),
                          skipped_hand_count=statuses.get('skipped', 0),
                          deduplication={'input_hands': unique + duplicates, 'unique_hands': unique,
                                         'duplicate_count': duplicates}, diagnostics='index.sqlite')
            for split in SPLITS:
                row = db.execute('SELECT COUNT(*), COALESCE(SUM(n0),0), COALESCE(SUM(n1),0), COALESCE(SUM(n2),0) FROM hands WHERE split=? AND status=?',
                                 (split, 'eligible')).fetchone()
                report['splits'][split] = {'hand_count': row[0], 'decision_count': sum(row[1:]),
                                          'action_counts': dict(zip(ACTION_ORDER, row[1:]))}
            empty = [s for s in SPLITS if not report['splits'][s]['decision_count']]
            if empty:
                raise ValueError(f'No eligible decisions in splits: {empty}. Use more source groups; never reuse training data for evaluation.')
            report['missing_training_actions'] = [a for a, n in report['splits']['train']['action_counts'].items() if not n]
            shards = [{'file': name, 'split': split, 'count': count}
                      for name, split, count in db.execute('SELECT name, split, count FROM shards ORDER BY rowid')]
            # Training sees a cache only after every selected source file and
            # split has passed these checks.
            manifest = {'cache_version': CACHE_VERSION, 'options': options, 'dataset': report, 'shards': shards}
            atomic_json(output_dir / 'manifest.json', manifest)
            return manifest


def read_cache(directory, *, config=None, dataset_profile=None):
    directory = Path(directory)
    path = directory / 'manifest.json'
    if not path.is_file():
        raise ValueError('Cache has no completed manifest.json; finish/resume preparation first')
    manifest = json.loads(path.read_text())
    if manifest.get('cache_version') != CACHE_VERSION:
        raise ValueError('Unsupported cache version')
    saved_config = EncodingConfig(**manifest['dataset']['encoding_config'])
    if config is not None and saved_config != config:
        raise ValueError('Cache does not match the requested EncodingConfig')
    if dataset_profile is not None and manifest['dataset']['profile'] != dataset_profile:
        raise ValueError('Cache does not match the requested dataset profile')
    for shard in manifest['shards']:
        if Path(shard['file']).name != shard['file'] or not (directory / shard['file']).is_file():
            raise ValueError(f'Invalid or missing cache shard: {shard["file"]}')
    for split in SPLITS:
        count = sum(s['count'] for s in manifest['shards'] if s['split'] == split)
        if count <= 0 or count != manifest['dataset']['splits'][split]['decision_count']:
            raise ValueError(f'Invalid shard counts for {split}')
    return manifest


class ShardBatches(IterableDataset):
    """One shard per worker, shuffled shards/rows for training, no full-corpus tensor."""

    def __init__(self, directory, manifest, split, batch_size, seed=42):
        self.directory = Path(directory)
        self.shards = [s for s in manifest['shards'] if s['split'] == split]
        self.feature_count = manifest['dataset']['feature_count']
        self.split, self.batch_size, self.seed, self.epoch = split, batch_size, seed, 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        # Assign whole shards to workers so no batch is yielded twice.
        shards = list(enumerate(self.shards))
        if self.split == 'train':
            random.Random(f'{self.seed}:{self.epoch}').shuffle(shards)
        worker = get_worker_info()
        if worker is not None:
            shards = shards[worker.id::worker.num_workers]
            torch.set_num_threads(1)
        for index, shard in shards:
            with gzip.open(self.directory / shard['file'], 'rb') as stream:
                payload = torch.load(stream, map_location='cpu', weights_only=True)
            features, actions, masks = (payload[k] for k in ('features', 'actions', 'masks'))
            n = shard['count']
            if (features.shape != (n, self.feature_count) or features.dtype != torch.float32
                    or actions.shape != (n,) or actions.dtype != torch.long
                    or masks.shape != (n, 3) or masks.dtype != torch.bool):
                raise ValueError('Invalid cached tensor shapes or dtypes')
            if not torch.isfinite(features).all() or (actions < 0).any() or (actions > 2).any():
                raise ValueError('Invalid cached features or targets')
            if not masks.gather(1, actions[:, None]).all():
                raise ValueError('Cached targets must be legal')
            if self.split == 'train':
                generator = torch.Generator().manual_seed(self.seed + self.epoch * 1000003 + index)
                order = torch.randperm(n, generator=generator)
            else:
                order = torch.arange(n)
            for start in range(0, n, self.batch_size):
                selected = order[start:start + self.batch_size]
                yield features[selected], actions[selected], masks[selected]


def cache_loaders(directory, manifest, *, batch_size=64, seed=42, num_workers=0):
    if batch_size <= 0 or num_workers < 0:
        raise ValueError('Batch size must be positive and worker count nonnegative')
    return {split: DataLoader(ShardBatches(directory, manifest, split, batch_size, seed),
                              batch_size=None, num_workers=num_workers)
            for split in SPLITS}


def main(argv=None):
    parser = argparse.ArgumentParser(description='Prepare a resumable, disk-backed training cache')
    parser.add_argument('source', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--profile', choices=DATASET_PROFILES, default='robot-headsup')
    parser.add_argument('--max-players', type=int)
    parser.add_argument('--history-length', type=int, default=20)
    parser.add_argument('--split-by', choices=('hand', 'file', 'acpc-run'))
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--validation-fraction', type=float, default=.1)
    parser.add_argument('--test-fraction', type=float, default=.1)
    parser.add_argument('--shard-size', type=int, default=4096)
    parser.add_argument('--max-file-mib', type=int, default=64)
    parser.add_argument('--max-files', type=int, help='Prepare only the first N files in deterministic traversal order')
    parser.add_argument('--num-threads', type=int, default=4)
    parser.add_argument('--skip-invalid', action='store_true')
    parser.add_argument('--skip-file-errors', action='store_true',
                        help='Skip unreadable/oversized/invalid source files and duplicate conflicts; log reasons in index.sqlite')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args(argv)
    try:
        players = args.max_players if args.max_players is not None else (2 if args.profile == 'robot-headsup' else 10)
        config = EncodingConfig(max_players=players, history_length=args.history_length)
        manifest = build_cache(args.source, args.output_dir, config=config, dataset_profile=args.profile,
                               split_by=args.split_by or ('acpc-run' if args.profile == 'robot-headsup' else 'hand'),
                               seed=args.seed, validation_fraction=args.validation_fraction,
                               test_fraction=args.test_fraction, shard_size=args.shard_size,
                               max_file_mib=args.max_file_mib, max_files=args.max_files, skip_invalid=args.skip_invalid,
                               skip_file_errors=args.skip_file_errors,
                               resume=args.resume, num_threads=args.num_threads)
        print(json.dumps(manifest['dataset'], indent=2))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
