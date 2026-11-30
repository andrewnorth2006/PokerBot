"""Train a separate heads-up robot model using the shared learning pipeline.

Example (from the repository root):
    .venv/bin/python src/train_robot.py path/to/robot.phhs \
        --output-dir data/training/robot-run1

Supply only heads-up no-limit files from the desired bots. Both players must
have complete recoverable hole cards; both contribute labels, including folds.
The source determines robot identity: names are not automatically classified.
"""

from pathlib import Path

from pokerbot.encoding.config import EncodingConfig
from pokerbot.encoding.encoder import HISTORY_LENGTH
from pokerbot.learning.trainer import main as training_main, run_training


def run_robot_training(
    source: str | Path, output_dir: str | Path, *,
    history_length: int = HISTORY_LENGTH, **training_options,
) -> dict:
    """Train fresh weights and save best.pt/report.json in a new output directory.

    Other options match pokerbot.learning.trainer.run_training (epochs, batch size, seed, etc.).
    The dataset profile and two-seat encoder are fixed for this entry point.
    Load its checkpoint with pokerbot.learning.trainer.load_policy, just like a human model.
    """
    return run_training(
        source, output_dir,
        config=EncodingConfig(max_players=2, history_length=history_length),
        dataset_profile='robot-headsup', **training_options,
    )


def main(argv: list[str] | None = None) -> None:
    training_main(argv, dataset_profile='robot-headsup')


if __name__ == '__main__':
    main()
