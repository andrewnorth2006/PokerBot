"""Train discrete poker actions: PYTHONPATH=src .venv/bin/python src/train_human.py --help."""

import argparse
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from pokerbot.encoding.numeric import NumericPokerState, NumericTrainingExample
from pokerbot.encoding.encoder import ACTION_ORDER, state_to_numeric
from pokerbot.encoding.config import DEFAULT_ENCODING_CONFIG, EncodingConfig
from pokerbot.data.pipeline import validate_encoded_examples, validate_encoded_states
from pokerbot.game.state import PokerState
from pokerbot.learning.dataset import DATASET_PROFILES, SPLITS, load_training_data, validate_split_fractions


CHECKPOINT_VERSION = 1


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
    return logits.masked_fill(~legal_masks, float('-inf'))


def train_epoch(model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer,
                device: torch.device) -> float:
    model.train()
    total_loss = 0.0
    num_examples = 0
    for features, actions, legal_masks in loader:
        features, actions, legal_masks = (x.to(device) for x in (features, actions, legal_masks))
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(masked_logits(model(features), legal_masks), actions)
        if not torch.isfinite(loss):
            raise ValueError('Training loss is nonfinite; check labels and learning rate')
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * features.size(0)
        num_examples += features.size(0)
    if not num_examples:
        raise ValueError('Training loader contains no examples')
    return total_loss / num_examples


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
) -> dict:
    """Select by validation loss, then evaluate the best model on test once."""
    if epochs <= 0 or batch_size <= 0 or patience <= 0 or num_threads <= 0:
        raise ValueError('Epochs, batch size, patience, and thread count must be positive')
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
    for path in (checkpoint_path, report_path):
        if path.exists() or path.resolve() == Path(source).resolve():
            raise ValueError(f'Refusing to overwrite {path}; choose a new output directory')
    selected_device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') if device == 'auto' else torch.device(device)
    if selected_device.type == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA is unavailable; use --device cpu')
    torch.set_num_threads(num_threads)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    data = load_training_data(source, config=config, seed=seed, validation_fraction=validation_fraction,
                              test_fraction=test_fraction, skip_invalid=skip_invalid,
                              dataset_profile=dataset_profile)
    for split in SPLITS:
        stats = data.report['splits'][split]
        print(f'{split}: {stats["hand_count"]} hands, {stats["decision_count"]} decisions; '
              f'actions={stats["action_counts"]}', flush=True)
    print(f'Rejected hands: {len(data.report["skipped_hands"])}; '
          f'without examples: {data.report["hands_without_examples"]}; device: {selected_device}', flush=True)
    if data.report['missing_training_actions']:
        missing = ', '.join(data.report['missing_training_actions'])
        print(f'Warning: no training examples for {missing}; '
              'these actions have no positive examples to learn from.', flush=True)
    loaders = {split: make_loader(data.examples[split], config, batch_size,
                                  shuffle=split == 'train', seed=seed) for split in SPLITS}
    # TensorDataset owns the data now; release the larger Python feature lists.
    data.examples.clear()
    model = MLP(config.feature_count, hidden_dims).to(selected_device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    output_dir.mkdir(parents=True, exist_ok=True)
    training_options = {'dataset_profile': dataset_profile,
                        'epochs': epochs, 'batch_size': batch_size, 'learning_rate': learning_rate,
                        'hidden_dims': list(hidden_dims), 'seed': seed, 'patience': patience,
                        'device': str(selected_device), 'num_threads': num_threads,
                        'split': data.report['split'], 'torch_version': str(torch.__version__)}
    history = []
    best_loss, best_epoch, best_validation = math.inf, 0, None
    for epoch in range(1, epochs + 1):
        loss = train_epoch(model, loaders['train'], optimizer, selected_device)
        validation = evaluate(model, loaders['validation'], selected_device)
        history.append({'epoch': epoch, 'train_loss': loss, 'validation': validation})
        print(f'Epoch {epoch}/{epochs}: train_loss={loss:.4f}, '
              f'validation_loss={validation["loss"]:.4f}, '
              f'validation_accuracy={validation["accuracy"]:.3f}', flush=True)
        if validation['loss'] < best_loss:
            best_loss, best_epoch, best_validation = validation['loss'], epoch, validation
            save_checkpoint(checkpoint_path, model, config, epoch=epoch,
                            validation=validation, training_options=training_options)
        if epoch - best_epoch >= patience:
            print(f'Early stopping after {patience} epochs without validation improvement.', flush=True)
            break

    policy = load_policy(checkpoint_path, device=selected_device)
    test = evaluate(policy.model, loaders['test'], selected_device)
    report = {'dataset': data.report, 'training': training_options, 'history': history,
              'best_epoch': best_epoch, 'epochs_trained': len(history), 'validation': best_validation,
              'test': test, 'checkpoint': str(checkpoint_path.resolve())}
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(f'Best epoch: {best_epoch}; test_loss={test["loss"]:.4f}, '
          f'test_accuracy={test["accuracy"]:.3f}\nCheckpoint: {checkpoint_path}\nReport: {report_path}', flush=True)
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
        parser.add_argument('--max-players', type=int, default=10, help='Default: 10 for the human corpus')
    parser.add_argument('--history-length', type=int, default=DEFAULT_ENCODING_CONFIG.history_length)
    parser.add_argument('--epochs', type=int, default=20)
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
        config = EncodingConfig(max_players=args.max_players, history_length=args.history_length)
        run_training(args.source, args.output_dir, config=config, epochs=args.epochs,
                     batch_size=args.batch_size, learning_rate=args.learning_rate,
                     hidden_dims=tuple(args.hidden_dims), seed=args.seed,
                     validation_fraction=args.validation_fraction, test_fraction=args.test_fraction,
                     patience=args.patience, skip_invalid=args.skip_invalid, device=args.device,
                     num_threads=args.num_threads, dataset_profile=dataset_profile)
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
