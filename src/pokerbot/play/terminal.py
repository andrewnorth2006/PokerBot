"""Play a chosen checkpoint or benchmark it against fixed baseline opponents."""

import argparse
import json
import math
from pathlib import Path
import random
import statistics

from pokerbot.learning.trainer import load_policy
from pokerbot.play.environment import HeadsUpGame, baseline_action, policy_action


def human_action(state, input_fn=input):
    choices = ['c = check/call', 'q = quit']
    if 'f' in state.legal_actions:
        choices.insert(0, 'f = fold')
    if 'cbr' in state.legal_actions:
        choices.append(f'r TOTAL = raise to {state.min_raise_to}..{state.max_raise_to}; a = all-in')
    print(' | '.join(choices))
    while True:
        try:
            tokens = input_fn('Your action: ').strip().lower().split()
        except (EOFError, KeyboardInterrupt):
            return None
        try:
            if tokens == ['q']:
                return None
            if tokens == ['c']:
                action, amount = 'cc', None
            elif tokens == ['f']:
                action, amount = 'f', None
            elif tokens == ['a']:
                action, amount = 'cbr', state.max_raise_to
            elif len(tokens) == 2 and tokens[0] == 'r':
                action, amount = 'cbr', int(tokens[1])
            else:
                raise ValueError('Enter one of the listed commands')
            if action not in state.legal_actions:
                raise ValueError('That action is unavailable')
            if action == 'cbr' and not state.min_raise_to <= amount <= state.max_raise_to:
                raise ValueError('Raise total is outside the displayed range')
            return action, amount
        except ValueError as exc:
            print(exc)


def play(policy, *, hands=20, stack_bb=100, seed=42, log=None, input_fn=input):
    rng = random.Random(seed + 1)
    total = 0
    completed = 0
    print('Heads-up, no rake. Blinds 1/2; stacks reset each hand; positions alternate.')
    print('The model samples legal actions and uses fixed bet sizing. q quits.')
    for hand in range(hands):
        human = 1 - hand % 2
        game = HeadsUpGame(seed=seed + hand, starting_stacks=(stack_bb * 2,) * 2)
        print(f'\nHand {hand + 1}: you are {"BTN/SB" if human == 1 else "BB"}. '
              f'Your cards: {" ".join(game.initial_cards[human])}')
        while not game.finished:
            state = game.observation()
            if state.player == human:
                print(f'\n{state.street}: {" ".join(state.board) or "(no board)"}; pot {state.pot}; '
                      f'your stack {state.stacks[human]}; bot stack {state.stacks[1-human]}; '
                      f'call {min(state.to_call, state.stacks[human])}')
                selected = human_action(state, input_fn)
                if selected is None:
                    print(f'\nSession ended: {completed} completed hands, {total / 2:+.1f} BB. Current hand excluded.')
                    return
            else:
                selected = policy_action(policy, state, rng)
                action, amount = selected
                print('Bot ' + ('folds' if action == 'f' else
                               ('checks' if state.to_call == 0 else f'calls {min(state.to_call, state.stacks[state.player])}')
                               if action == 'cc' else f'raises to {amount}'))
            game.step(*selected)
        result = game.result()
        payoff = result['payoffs'][human]
        total += payoff
        completed += 1
        if result['showdown']:
            print(f'Board: {" ".join(result["board"])}; bot cards: {" ".join(result["hole_cards"][1-human])}')
        print(f'Hand result: {payoff / 2:+.1f} BB. Session: {total / 2:+.1f} BB over {completed} hands.')
        if log is not None:
            log.write(json.dumps({'human_seat': human, **result}) + '\n')
            log.flush()


def benchmark(policy, *, hands=1000, opponent='calling', stack_bb=100, seed=42):
    if hands < 2 or hands % 2:
        raise ValueError('Benchmark hands must be a positive even number (paired seat swaps)')
    payoffs, pair_means = [], []
    # Replay each deck with the model in both seats to reduce position and
    # deal noise in the reported big-blinds-per-100 estimate.
    for pair in range(hands // 2):
        pair_values = []
        for seat in (0, 1):
            game = HeadsUpGame(seed=seed + pair, starting_stacks=(stack_bb * 2,) * 2)
            rng = random.Random(seed + pair * 2 + seat + 1000000)
            while not game.finished:
                state = game.observation()
                action = (policy_action(policy, state, rng) if state.player == seat
                          else baseline_action(opponent, state, rng))
                game.step(*action)
            pair_values.append(game.result()['payoffs'][seat] / 2)
        payoffs.extend(pair_values)
        pair_means.append(statistics.mean(pair_values))
    mean = statistics.mean(pair_means) * 100
    stderr = statistics.stdev(pair_means) / math.sqrt(len(pair_means)) * 100 if len(pair_means) > 1 else None
    return {'hands': hands, 'opponent': opponent, 'seed': seed, 'stack_bb': stack_bb,
            'total_bb': sum(payoffs), 'bb_per_100': mean, 'pair_count': len(pair_means),
            'standard_error_bb_per_100': stderr,
            'approximate_95_percent_interval': [mean - 1.96 * stderr, mean + 1.96 * stderr] if stderr is not None else None,
            'bet_sizing': '3bb-open-half-pot-raise-v1', 'action_selection': 'sample',
            'note': 'Paired seat swaps; interval is approximate. Baseline results do not establish general playing strength.'}


def main(argv=None):
    parser = argparse.ArgumentParser(description='Play heads-up against a saved model in the terminal')
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--hands', type=int, default=20)
    parser.add_argument('--stack-bb', type=int, default=100)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--log', type=Path, help='New JSONL file for completed hands (includes private cards after the hand)')
    parser.add_argument('--benchmark', type=int, metavar='HANDS', help='Run automated paired hands instead of interactive play')
    parser.add_argument('--opponent', choices=('calling', 'random'), default='calling')
    parser.add_argument('--report', type=Path, help='New JSON benchmark report')
    args = parser.parse_args(argv)
    try:
        if args.hands <= 0 or args.stack_bb <= 0:
            raise ValueError('Hands and stack size must be positive')
        if args.report and args.benchmark is None:
            raise ValueError('--report is for --benchmark; use --log for interactive hands')
        if args.log and args.benchmark is not None:
            raise ValueError('--log is for interactive play; use --report for benchmarks')
        for output in (args.log, args.report):
            if output and output.exists():
                raise ValueError(f'Refusing to overwrite {output}')
        policy = load_policy(args.checkpoint, device=args.device)
        if args.benchmark is not None:
            report = benchmark(policy, hands=args.benchmark, opponent=args.opponent,
                               stack_bb=args.stack_bb, seed=args.seed)
            report['checkpoint'] = str(args.checkpoint.resolve())
            print(json.dumps(report, indent=2))
            if args.report:
                args.report.parent.mkdir(parents=True, exist_ok=True)
                with args.report.open('x') as stream:
                    json.dump(report, stream, indent=2)
                    stream.write('\n')
        elif args.log:
            args.log.parent.mkdir(parents=True, exist_ok=True)
            with args.log.open('x') as stream:
                play(policy, hands=args.hands, stack_bb=args.stack_bb, seed=args.seed, log=stream)
        else:
            play(policy, hands=args.hands, stack_bb=args.stack_bb, seed=args.seed)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
