from pathlib import Path
import argparse
import json
from dataclasses import asdict

from pokerbot.game.replay import generate_states
from pokerbot.data.pipeline import encode_states, iter_hands
from pokerbot.encoding.config import DEFAULT_ENCODING_CONFIG, EncodingConfig
from pokerbot.data.deduplication import DeduplicationReport


def main():
    # Run with src on the import path; default to the bundled smoke-test hand.
    parser = argparse.ArgumentParser(description="Parse PHH/PHHS files, optionally replaying and encoding their hands")
    parser.add_argument("hand", nargs="?", type=Path, help="PHH/PHHS file or folder to process in memory", default=(
        Path(__file__).resolve().parent / "real_data/phh-dataset/data/pluribus/30/0.phh"
    ))
    parser.add_argument("--max-players", type=int, default=DEFAULT_ENCODING_CONFIG.max_players)
    parser.add_argument("--history-length", type=int, default=DEFAULT_ENCODING_CONFIG.history_length)
    parser.add_argument("--parse-only", action="store_true",
                        help="Validate parsing and report counts without replay or encoding")
    parser.add_argument("--skip-invalid", action="store_true",
                        help="Skip unsupported replay hands and report each failure")
    parser.add_argument("--report", type=Path, help="Save counts and skipped-hand reasons as JSON")
    args = parser.parse_args()
    try:
        config = EncodingConfig(max_players=args.max_players, history_length=args.history_length)
    except ValueError as exc:
        parser.error(str(exc))
    phh_path = args.hand
    if args.report and args.report.resolve() == phh_path.resolve():
        parser.error('--report must not overwrite the input')

    dedup_report = DeduplicationReport()
    hands = iter_hands(phh_path, deduplicate=not args.parse_only,
                       report=None if args.parse_only else dedup_report)
    if args.parse_only:
        parsed = actions = 0
        player_counts = set()
        for hand in hands:
            parsed += 1
            actions += len(hand['actions'])
            player_counts.add(len(hand['starting_stacks']))
        print(f"Parsed hands: {parsed}")
        print(f"Player counts: {sorted(player_counts)}")
        print(f"Recorded actions: {actions}")
        return

    parsed = 0
    count = 0
    first = None
    generated_hands = 0
    no_examples = 0
    skipped = []
    for hand in hands:
        parsed += 1
        try:
            # Finish a whole hand before counting examples so an error cannot
            # accidentally keep only the early portion of an invalid hand.
            states = generate_states(hand)
            examples = encode_states(states, config=config)
        except ValueError as exc:
            if not args.skip_invalid:
                raise
            skipped.append({'hand_id': hand['metadata']['hand_id'], 'reason': str(exc)})
            continue
        generated_hands += bool(examples)
        no_examples += not examples
        for example in examples:
            if first is None:
                first = example
            count += 1
    print(f"Parsed hands: {dedup_report.input_hands}")
    print(f"Unique hands: {parsed}; duplicate copies removed: {len(dedup_report.duplicates)}")
    print(f"Encoded decisions: {count}")
    print(f"Hands with examples: {generated_hands}; without examples: {no_examples}; skipped: {len(skipped)}")
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps({
            'input_hands': dedup_report.input_hands, 'unique_hands': parsed,
            'generated_hands': generated_hands,
            'no_examples': no_examples, 'encoded_decisions': count, 'max_players': args.max_players,
            'history_length': args.history_length,
            'encoding_config': config.to_dict(), 'feature_count': config.feature_count,
            'deduplication': asdict(dedup_report),
            'skipped': skipped,
        }, indent=2), encoding='utf-8')
        print(f'Report: {args.report}')
    else:
        for failure in skipped:
            print(f"Skipped {failure['hand_id']}: {failure['reason']}")
    if first is not None:
        print(f"Features per decision: {len(first.state.features)}")
        print(f"First target: {first.target}")


if __name__ == "__main__":
    main()
