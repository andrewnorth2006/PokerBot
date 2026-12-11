"""Train discrete poker actions: PYTHONPATH=src .venv/bin/python src/train_human.py --help."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from pokerbot.encoding.numeric import NumericPokerState, NumericTrainingExample
from pokerbot.encoding.encoder import ACTION_ORDER, state_to_numeric
from pokerbot.encoding.config import DEFAULT_ENCODING_CONFIG, EncodingConfig
from pokerbot.data.pipeline import validate_encoded_examples, validate_encoded_states
from pokerbot.game.state import PokerState
from pokerbot.learning.dataset import DATASET_PROFILES, SPLITS, load_training_data, validate_split_fractions
from pokerbot.learning.cache import atomic_json, cache_loaders, read_cache


CHECKPOINT_VERSION = 1


def _phase_clock(device: torch.device) -> float:
    """Include queued GPU work in wall-clock phase timings."""
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    return perf_counter()


def _timing_summary(label: str, seconds: float, decisions: int) -> str:
    rate = decisions / seconds if seconds > 0 else 0.0
    return f'{label}: {seconds:.2f}s, {rate:,.0f} decisions/s'


def make_loader(
    examples: list[NumericTrainingExample], config: EncodingConfig,
    batch_size: int = 64, shuffle: bool = True, *, seed: int = 42,
) -> DataLoader:
    """Batch features, discrete actions, and masks; target amounts are unused."""
    if not examples:
        raise ValueError('No encoded training examples supplied')
    if batch_size <= 0:
        raise ValueError('batch_size must be positive')
    validate_encoded_examples(examples, config=config)
    features = torch.tensor([e.state.features for e in examples], dtype=torch.float32)
    if not torch.isfinite(features).all():
        raise ValueError('Features must remain finite when converted to float32')
    actions = torch.tensor([e.target.action for e in examples], dtype=torch.long)
    legal_masks = torch.tensor([e.state.legal_action_mask for e in examples], dtype=torch.bool)
    return DataLoader(TensorDataset(features, actions, legal_masks), batch_size=batch_size,
                      shuffle=shuffle, generator=torch.Generator().manual_seed(seed))


class MLP(nn.Module):
    """Three logits in ACTION_ORDER, with no bet-size output."""

    def __init__(self, input_dim: int, hidden_dims: tuple[int, ...] = (256, 128)):
        super().__init__()
        if input_dim <= 0 or not hidden_dims or any(type(n) is not int or n <= 0 for n in hidden_dims):
            raise ValueError('Input and hidden dimensions must be positive')
        self.hidden_dims = tuple(hidden_dims)
        layers = []
        for hidden_dim in hidden_dims:
            layers.extend([nn.Linear(input_dim, hidden_dim), nn.ReLU()])
            input_dim = hidden_dim
        layers.append(nn.Linear(input_dim, len(ACTION_ORDER)))
        self.network = nn.Sequential(*layers)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features)


def masked_logits(logits: torch.Tensor, legal_masks: torch.Tensor) -> torch.Tensor:
    """Apply identical hard constraints for training, evaluation, and inference."""
    if (logits.ndim != 2 or logits.shape[1] != len(ACTION_ORDER)
            or logits.shape != legal_masks.shape or legal_masks.dtype != torch.bool):
        raise ValueError('Expected matching [batch, 3] logits and boolean masks')
    if not legal_masks.any(dim=1).all():
        raise ValueError('A decision must have at least one legal action')
    if not torch.isfinite(logits).all():
        raise ValueError('Model produced nonfinite logits')
    # A zero probability is enforced by the mask, not left for the network to
    # learn from examples of each possible table situation.
    return logits.masked_fill(~legal_masks, float('-inf'))


def train_epoch(model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer,
                device: torch.device) -> tuple[float, float]:
    """Return mean loss and accuracy from predictions before each batch's update."""
    model.train()
    total_loss = 0.0
    total_correct = torch.zeros((), dtype=torch.long, device=device)
    num_examples = 0
    for features, actions, legal_masks in loader:
        features, actions, legal_masks = (x.to(device) for x in (features, actions, legal_masks))
        optimizer.zero_grad(set_to_none=True)
        logits = masked_logits(model(features), legal_masks)
        loss = nn.functional.cross_entropy(logits, actions)
        if not torch.isfinite(loss):
            raise ValueError('Training loss is nonfinite; check labels and learning rate')
        total_correct += (logits.detach().argmax(dim=1) == actions).sum()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * features.size(0)
        num_examples += features.size(0)
    if not num_examples:
        raise ValueError('Training loader contains no examples')
    return total_loss / num_examples, total_correct.item() / num_examples


@torch.inference_mode()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> dict:
    """Confusion rows are observed actions; columns are predicted actions."""
    model.eval()
    confusion = torch.zeros((len(ACTION_ORDER), len(ACTION_ORDER)), dtype=torch.long)
    total_loss = 0.0
    for features, actions, legal_masks in loader:
        features, actions, legal_masks = (x.to(device) for x in (features, actions, legal_masks))
        logits = masked_logits(model(features), legal_masks)
        loss = nn.functional.cross_entropy(logits, actions, reduction='sum')
        if not torch.isfinite(loss):
            raise ValueError('Evaluation loss is nonfinite; check labels and model weights')
        total_loss += loss.item()
        bins = actions * len(ACTION_ORDER) + logits.argmax(dim=1)
        confusion += torch.bincount(bins.cpu(), minlength=len(ACTION_ORDER) ** 2).reshape_as(confusion)
    count = int(confusion.sum())
    if not count:
        raise ValueError('Evaluation loader contains no examples')
    per_action = {}
    for i, action in enumerate(ACTION_ORDER):
        correct, observed, predicted = int(confusion[i, i]), int(confusion[i].sum()), int(confusion[:, i].sum())
        precision = correct / predicted if predicted else 0.0
        recall = correct / observed if observed else 0.0
        per_action[action] = {'precision': precision, 'recall': recall, 'support': observed,
                              'f1': 2 * precision * recall / (precision + recall) if precision + recall else 0.0}
    return {'loss': total_loss / count, 'accuracy': int(confusion.diag().sum()) / count,
            'decision_count': count, 'action_order': list(ACTION_ORDER),
            'confusion_matrix': confusion.tolist(), 'per_action': per_action}


def save_checkpoint(path: str | Path, model: MLP, config: EncodingConfig, *,
                    epoch: int, validation: dict, training_options: dict) -> None:
    path = Path(path)
    checkpoint = {'checkpoint_version': CHECKPOINT_VERSION, 'encoding_config': config.to_dict(),
                  'action_order': list(ACTION_ORDER), 'hidden_dims': list(model.hidden_dims),
                  'model_state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                  'epoch': epoch, 'validation': validation, 'training_options': training_options}
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(checkpoint, temporary)
    temporary.replace(path)


class ActionPolicy:
    """A loaded model with its encoder configuration and legal-action handling."""

    def __init__(self, model: MLP, config: EncodingConfig):
        self.model = model.eval()
        self.config = config

    @torch.inference_mode()
    def predict_numeric(self, state: NumericPokerState) -> dict[str, float] | None:
        validate_encoded_states([state], config=self.config, allow_no_action=True)
        if not any(state.legal_action_mask):
            return None
        device = next(self.model.parameters()).device
        features = torch.tensor([state.features], dtype=torch.float32, device=device)
        if not torch.isfinite(features).all():
            raise ValueError('Features must remain finite when converted to float32')
        mask = torch.tensor([state.legal_action_mask], dtype=torch.bool, device=device)
        self.model.eval()
        probabilities = masked_logits(self.model(features), mask).softmax(dim=1)[0].cpu().tolist()
        return dict(zip(ACTION_ORDER, probabilities))

    def predict(self, state: PokerState) -> dict[str, float] | None:
        # No softmax or card encoding for a folded/all-in/out-of-turn player.
        # The caller must supply legal_actions from the current rules engine.
        if not state.legal_actions:
            return None
        numeric = state_to_numeric(state, big_blind=state.metadata['big_blind'],
                                   max_players=self.config.max_players,
                                   history_length=self.config.history_length)
        numeric.metadata['encoding_config'] = self.config.to_dict()
        return self.predict_numeric(numeric)


def load_policy(path: str | Path, *, device: str | torch.device = 'cpu') -> ActionPolicy:
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint.get('checkpoint_version') != CHECKPOINT_VERSION:
        raise ValueError('Unsupported checkpoint version')
    if checkpoint.get('action_order') != list(ACTION_ORDER):
        raise ValueError('Checkpoint action order does not match the encoder')
    config = EncodingConfig(**checkpoint['encoding_config'])
    model = MLP(config.feature_count, tuple(checkpoint['hidden_dims']))
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    return ActionPolicy(model.to(device), config)


def run_training(
    source: str | Path, output_dir: str | Path, *,
    config: EncodingConfig = DEFAULT_ENCODING_CONFIG, epochs: int = 20, batch_size: int = 64,
    learning_rate: float = 1e-3, hidden_dims: tuple[int, ...] = (256, 128),
    seed: int = 42, validation_fraction: float = 0.1, test_fraction: float = 0.1,
    patience: int = 5, skip_invalid: bool = False, device: str = 'auto', num_threads: int = 4,
    dataset_profile: str = 'standard',
    cache: bool = False, resume: bool = False, num_workers: int = 0, save_every: int = 0,
) -> dict:
    """Select by validation loss, then evaluate the best model on test once."""
    run_started = perf_counter()
    if epochs <= 0 or batch_size <= 0 or patience <= 0 or num_threads <= 0:
        raise ValueError('Epochs, batch size, patience, and thread count must be positive')
    if type(save_every) is not int or save_every < 0:
        raise ValueError('save_every must be a nonnegative integer (0 disables epoch snapshots)')
    if num_workers < 0 or (resume and not cache):
        raise ValueError('Workers must be nonnegative; resume requires a prepared cache')
    if not cache and num_workers:
        raise ValueError('--num-workers requires a prepared cache')
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError('Learning rate must be finite and positive')
    if not hidden_dims or any(type(n) is not int or n <= 0 for n in hidden_dims):
        raise ValueError('Hidden dimensions must be positive integers')
    validate_split_fractions(validation_fraction, test_fraction)
    if dataset_profile not in DATASET_PROFILES:
        raise ValueError(f'Unknown dataset profile: {dataset_profile}')
    if dataset_profile == 'robot-headsup' and config.max_players != 2:
        raise ValueError('Robot heads-up training requires max_players=2')
    output_dir = Path(output_dir)
    checkpoint_path, report_path = output_dir / 'best.pt', output_dir / 'report.json'
    resume_path = output_dir / 'last.pt'
    if resume and (not resume_path.is_file() or report_path.exists()):
        raise ValueError('Resume requires an interrupted cached run with last.pt and no completed report.json')
    for path in (checkpoint_path, report_path, resume_path):
        if (path.exists() and not resume) or path.resolve() == Path(source).resolve():
            raise ValueError(f'Refusing to overwrite {path}; choose a new output directory')
    if not resume and any(output_dir.glob('epoch-*.pt')):
        raise ValueError('Refusing to overwrite epoch snapshots; choose a new output directory')
    selected_device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') if device == 'auto' else torch.device(device)
    if selected_device.type == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA is unavailable; use --device cpu')
    torch.set_num_threads(num_threads)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    manifest_digest = None
    if cache:
        # Cached runs stream shards. Smaller raw runs keep their split tensors
        # in memory; both routes use the same trainer and action masking.
        manifest = read_cache(source, config=config, dataset_profile=dataset_profile)
        manifest_digest = hashlib.sha256((Path(source) / 'manifest.json').read_bytes()).hexdigest()
        dataset_report = manifest['dataset']
        loaders = cache_loaders(source, manifest, batch_size=batch_size, seed=seed, num_workers=num_workers)
    else:
        data = load_training_data(source, config=config, seed=seed, validation_fraction=validation_fraction,
                                  test_fraction=test_fraction, skip_invalid=skip_invalid,
                                  dataset_profile=dataset_profile)
        dataset_report = data.report
        loaders = {split: make_loader(data.examples[split], config, batch_size,
                                      shuffle=split == 'train', seed=seed) for split in SPLITS}
        data.examples.clear()
    for split in SPLITS:
        stats = dataset_report['splits'][split]
        print(f'{split}: {stats["hand_count"]} hands, {stats["decision_count"]} decisions; '
              f'actions={stats["action_counts"]}', flush=True)
    rejected = dataset_report.get('skipped_hand_count', len(dataset_report.get('skipped_hands', [])))
    print(f'Rejected hands: {rejected}; '
          f'without examples: {dataset_report["hands_without_examples"]}; device: {selected_device}', flush=True)
    if dataset_report['missing_training_actions']:
        missing = ', '.join(dataset_report['missing_training_actions'])
        print(f'Warning: no training examples for {missing}; '
              'these actions have no positive examples to learn from.', flush=True)
    model = MLP(config.feature_count, hidden_dims).to(selected_device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    output_dir.mkdir(parents=True, exist_ok=True)
    training_options = {'dataset_profile': dataset_profile,
                        'cache_manifest_sha256': manifest_digest, 'num_workers': num_workers,
                        'epochs': epochs, 'batch_size': batch_size, 'learning_rate': learning_rate,
                        'save_every': save_every,
                        'hidden_dims': list(hidden_dims), 'seed': seed, 'patience': patience,
                        'device': str(selected_device), 'num_threads': num_threads,
                        'split': dataset_report['split'], 'torch_version': str(torch.__version__)}
    run_config = {**training_options, 'source': str(Path(source).resolve()),
                  'output_dir': str(output_dir.resolve()), 'cache': cache, 'resume': resume,
                  'encoding_config': config.to_dict(), 'feature_count': config.feature_count,
                  'gpu': torch.cuda.get_device_name(selected_device) if selected_device.type == 'cuda' else None}
    print('Run configuration:\n' + json.dumps(run_config, indent=2), flush=True)
    history = []
    best_loss, best_epoch, best_validation = math.inf, 0, None
    start_epoch = 1
    if resume:
        # Restore optimizer and random states as well as weights so the next
        # completed epoch starts from the saved training state.
        saved = torch.load(resume_path, map_location='cpu', weights_only=True)
        saved_options = dict(saved['training_options'])
        saved_options.setdefault('save_every', 0)  # Older runs did not save epoch snapshots.
        if (saved.get('resume_version') != 1 or saved_options != training_options
                or saved['encoding_config'] != config.to_dict()):
            raise ValueError('Resume requires the original cache, encoding, and training options')
        model.load_state_dict(saved['model_state_dict'])
        optimizer.load_state_dict(saved['optimizer_state_dict'])
        torch.set_rng_state(saved['torch_rng'])
        if saved['cuda_rng'] is not None:
            torch.cuda.set_rng_state_all(saved['cuda_rng'])
        history = saved['history']
        best_epoch, best_validation = saved['best_checkpoint']['epoch'], saved['best_checkpoint']['validation']
        best_loss = best_validation['loss']
        # Repair a best.pt that was updated just before an interrupted epoch commit.
        temporary = checkpoint_path.with_suffix('.tmp')
        torch.save(saved['best_checkpoint'], temporary)
        temporary.replace(checkpoint_path)
        start_epoch = saved['epoch'] + 1
        print(f'Resumed {resume_path}: completed epoch {saved["epoch"]}; '
              f'next epoch {start_epoch}; best epoch {best_epoch} '
              f'(validation_loss={best_loss:.6f}).', flush=True)
    for epoch in range(start_epoch, epochs + 1):
        if history and history[-1]['epoch'] - best_epoch >= patience:
            break
        if cache:
            loaders['train'].dataset.set_epoch(epoch)
        epoch_started = _phase_clock(selected_device)
        print(f'Epoch {epoch}/{epochs}: training started.', flush=True)
        loss, accuracy = train_epoch(model, loaders['train'], optimizer, selected_device)
        train_finished = _phase_clock(selected_device)
        train_seconds = train_finished - epoch_started
        print(_timing_summary('Training finished', train_seconds,
                              dataset_report['splits']['train']['decision_count']) +
              '; validation started.', flush=True)
        validation_started = _phase_clock(selected_device)
        validation = evaluate(model, loaders['validation'], selected_device)
        validation_seconds = _phase_clock(selected_device) - validation_started
        print(_timing_summary('Validation finished', validation_seconds,
                              dataset_report['splits']['validation']['decision_count']), flush=True)
        history.append({'epoch': epoch, 'train_loss': loss, 'train_accuracy': accuracy,
                        'validation': validation})
        print(f'Epoch {epoch}/{epochs}: train_loss={loss:.4f}, '
              f'train_accuracy={accuracy:.3f}, '
              f'validation_loss={validation["loss"]:.4f}, '
              f'validation_accuracy={validation["accuracy"]:.3f}', flush=True)
        # Model selection uses validation loss. The test split is read only
        # after training has ended and the selected checkpoint is reloaded.
        if validation['loss'] < best_loss:
            previous_best = f'{best_loss:.6f}' if math.isfinite(best_loss) else 'none'
            best_loss, best_epoch, best_validation = validation['loss'], epoch, validation
            save_checkpoint(checkpoint_path, model, config, epoch=epoch,
                            validation=validation, training_options=training_options)
            print(f'Best checkpoint saved: {checkpoint_path}; validation_loss '
                  f'{previous_best} -> {best_loss:.6f}.', flush=True)
        else:
            print(f'Best checkpoint unchanged: epoch {best_epoch}, '
                  f'validation_loss={best_loss:.6f}.', flush=True)
        if save_every and epoch % save_every == 0:
            snapshot_path = output_dir / f'epoch-{epoch:04d}.pt'
            save_checkpoint(snapshot_path, model, config, epoch=epoch,
                            validation=validation, training_options=training_options)
            print(f'Epoch checkpoint: {snapshot_path}', flush=True)
        if cache:
            # last.pt is for resuming; best.pt and numbered snapshots contain
            # inference weights without optimizer state.
            saved = {'resume_version': 1, 'epoch': epoch, 'training_options': training_options,
                     'encoding_config': config.to_dict(), 'model_state_dict': model.state_dict(),
                     'optimizer_state_dict': optimizer.state_dict(), 'history': history,
                     'torch_rng': torch.get_rng_state(),
                     'cuda_rng': torch.cuda.get_rng_state_all() if selected_device.type == 'cuda' else None,
                     'best_checkpoint': torch.load(checkpoint_path, map_location='cpu', weights_only=True)}
            temporary = resume_path.with_suffix('.tmp')
            torch.save(saved, temporary)
            temporary.replace(resume_path)
            print(f'Recovery checkpoint saved: {resume_path} (epoch {epoch}).', flush=True)
        epoch_seconds = _phase_clock(selected_device) - epoch_started
        print(f'Epoch {epoch} timing: train={train_seconds:.2f}s, '
              f'validation={validation_seconds:.2f}s, total={epoch_seconds:.2f}s '
              f'(includes checkpoint saves); elapsed this invocation={perf_counter() - run_started:.2f}s.',
              flush=True)
        print(f'Early-stopping status: {epoch - best_epoch}/{patience} epochs without '
              f'validation improvement; best epoch={best_epoch}.', flush=True)
        if epoch - best_epoch >= patience:
            print(f'Early stopping after {patience} epochs without validation improvement.', flush=True)
            break

    policy = load_policy(checkpoint_path, device=selected_device)
    print(f'Final test evaluation started using best epoch {best_epoch}.', flush=True)
    test_started = _phase_clock(selected_device)
    test = evaluate(policy.model, loaders['test'], selected_device)
    test_seconds = _phase_clock(selected_device) - test_started
    print(_timing_summary('Test finished', test_seconds,
                          dataset_report['splits']['test']['decision_count']), flush=True)
    report = {'dataset': dataset_report, 'training': training_options, 'history': history,
              'best_epoch': best_epoch, 'epochs_trained': len(history), 'validation': best_validation,
              'test': test, 'checkpoint': str(checkpoint_path.resolve())}
    atomic_json(report_path, report)
    print(f'Best epoch: {best_epoch}; test_loss={test["loss"]:.4f}, '
          f'test_accuracy={test["accuracy"]:.3f}\nCheckpoint: {checkpoint_path}\nReport: {report_path}', flush=True)
    print(f'Run completed: elapsed this invocation={perf_counter() - run_started:.2f}s.', flush=True)
    return report


def main(argv: list[str] | None = None, *, dataset_profile: str = 'standard') -> None:
    if dataset_profile not in DATASET_PROFILES:
        raise ValueError(f'Unknown dataset profile: {dataset_profile}')
    robot = dataset_profile == 'robot-headsup'
    parser = argparse.ArgumentParser(description=(
        'Train a separate heads-up robot policy from known-card no-limit PHH/PHHS hands'
        if robot else 'Train fold/check-call/bet-raise imitation from PHH/PHHS hands'))
    parser.add_argument('source', type=Path, help='PHH/PHHS file or folder (or existing prepared JSONL)')
    parser.add_argument('--output-dir', type=Path, required=True, help='Directory without existing best.pt/report.json')
    if robot:
        parser.set_defaults(max_players=2)
    else:
        parser.add_argument('--max-players', type=int, help='Default: 10 for raw human data; saved layout for caches')
    parser.add_argument('--history-length', type=int, help='Default: 20 for raw data; saved layout for caches')
    parser.add_argument('--cache', action='store_true', help='Read source as a prepared disk-backed cache')
    parser.add_argument('--resume', action='store_true', help='Resume an interrupted cached run at the last completed epoch')
    parser.add_argument('--num-workers', type=int, default=0, help='Cache loading workers; each holds at most one shard')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--save-every', type=int, default=0, metavar='N',
                        help='Keep a playable checkpoint every N completed epochs (0 disables)')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--learning-rate', type=float, default=1e-3)
    parser.add_argument('--hidden-dims', type=int, nargs='+', default=[256, 128])
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--validation-fraction', type=float, default=0.1)
    parser.add_argument('--test-fraction', type=float, default=0.1)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--skip-invalid', action='store_true', help='Report unsupported hands and continue')
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--num-threads', type=int, default=4)
    args = parser.parse_args(argv)
    try:
        if args.cache:
            manifest = read_cache(args.source, dataset_profile=dataset_profile)
            config = EncodingConfig(**manifest['dataset']['encoding_config'])
            if ((args.max_players is not None and args.max_players != config.max_players)
                    or (args.history_length is not None and args.history_length != config.history_length)):
                raise ValueError('Explicit encoder options conflict with the prepared cache')
            if args.skip_invalid or args.validation_fraction != .1 or args.test_fraction != .1:
                raise ValueError('Cache eligibility and split fractions are fixed during preparation')
        else:
            config = EncodingConfig(max_players=10 if args.max_players is None else args.max_players,
                                    history_length=20 if args.history_length is None else args.history_length)
        run_training(args.source, args.output_dir, config=config, epochs=args.epochs,
                     batch_size=args.batch_size, learning_rate=args.learning_rate,
                     hidden_dims=tuple(args.hidden_dims), seed=args.seed,
                     validation_fraction=args.validation_fraction, test_fraction=args.test_fraction,
                     patience=args.patience, skip_invalid=args.skip_invalid, device=args.device,
                     num_threads=args.num_threads, dataset_profile=dataset_profile,
                     cache=args.cache, resume=args.resume, num_workers=args.num_workers,
                     save_every=args.save_every)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
