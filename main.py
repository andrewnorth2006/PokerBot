import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from parse_PHH import load_phh, parse_hand  # noqa: E402

# Needs the dataset submodule: git submodule update --init
DEFAULT_PHH = REPO_ROOT / "real_data/phh-dataset/data/pluribus/30/0.phh"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Parse one PHH file and print the hand dict.")
    parser.add_argument("phh_path", nargs="?", type=Path, default=DEFAULT_PHH,
                        help=f"path to a .phh file (default: {DEFAULT_PHH.relative_to(REPO_ROOT)})")
    args = parser.parse_args(argv)

    # Load raw PHH data
    raw_data = load_phh(args.phh_path)

    # Parse into a hand dict
    hand = parse_hand(raw_data, args.phh_path)

    # Temporary sanity check
    print(hand)


if __name__ == "__main__":
    main()
