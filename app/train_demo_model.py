"""Train a TOY demo checkpoint from the repo's synthetic test fixtures (CPU, seconds).

The fixtures are a few scripted hands repeated with different hand numbers, so
the model only memorises them. It exists to exercise the app; it is not the
project's reported model. Usage (from the repo root):

    PYTHONPATH=src python app/train_demo_model.py ~/.cache/pokerbot-demo
"""

import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tests'))
from test_training import record  # 3-handed scripted fixture hand  # noqa: E402
from test_training_robot import robot_record  # heads-up scripted fixture hand  # noqa: E402

from pokerbot.encoding.config import EncodingConfig  # noqa: E402
from pokerbot.learning.trainer import run_training  # noqa: E402

DEMO_NOTE = 'Toy demo model trained on synthetic test fixtures; not the project model.'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('output_dir', type=Path, help='New directory outside git for best.pt')
    args = parser.parse_args(argv)
    with TemporaryDirectory() as directory:
        source = Path(directory) / 'fixtures.phhs'
        hands = [record(i) for i in range(60)] + [robot_record(i) for i in range(60, 120)]
        source.write_text('\n'.join(f'[{i}]\n{text}' for i, text in enumerate(hands)))
        run_training(source, args.output_dir, config=EncodingConfig(max_players=10, history_length=20),
                     epochs=10, hidden_dims=(64, 32), device='cpu', num_threads=2)
    path = args.output_dir / 'best.pt'
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    checkpoint['demo_note'] = DEMO_NOTE  # load_policy ignores extra keys
    torch.save(checkpoint, path)
    print(f'{DEMO_NOTE}\nPOKERBOT_CHECKPOINT={path.resolve()}')


if __name__ == '__main__':
    main()
