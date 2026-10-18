from pathlib import Path

from parse_PHH import load_phh, parse_hand


def main():
    # Input file
    phh_path = Path("/home/anorth/.hermes/sandboxes/docker/default/workspace/PokerBot/real_data/phh-dataset/data/pluribus/30/0.phh")

    # Load raw PHH data
    raw_data = load_phh(phh_path)

    # Parse into structured hands
    hands = parse_hand(raw_data, phh_path)

    # Temporary sanity checks
    print(hands)
    
    '''if hands:
        print(hands[0])'''


if __name__ == "__main__":
    main()