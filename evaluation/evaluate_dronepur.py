"""Evaluate the reported five-task Drone-PUR choice subset (6,498 questions)."""
import argparse
import sys
from pathlib import Path

from dronepur_common import CHOICE_SUBSET_COUNTS, TASKS
from .dronepur import metrics
from .dronepur.data import load_annotations


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--data-root', required=True, type=Path)
    parser.add_argument('--predictions', required=True, type=Path, help='Official-format predictions for the five selected tasks')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--mode', choices=('choice',), default='choice')
    parser.add_argument('--tasks', nargs='+', default=TASKS, help='Fixed leaf tasks (default): ' + ' '.join(TASKS))
    args = parser.parse_args(argv)
    if len(args.tasks) != len(TASKS) or set(args.tasks) != set(TASKS):
        parser.error('This evaluation requires exactly: ' + ' '.join(TASKS))
    for task, expected in CHOICE_SUBSET_COUNTS.items():
        actual = len(load_annotations(args.data_root, task))
        if actual != expected:
            parser.error(f'Unexpected annotation count for {task}: {actual}; expected {expected}')
    forwarded = ['--data-root', str(args.data_root), '--predictions', str(args.predictions),
                 '--mode', 'choice', '--tasks', *TASKS]
    if args.output is not None:
        forwarded.extend(['--output', str(args.output)])
    original_argv = sys.argv
    try:
        sys.argv = [original_argv[0], *forwarded]
        return metrics.main()
    finally:
        sys.argv = original_argv


if __name__ == "__main__":
    raise SystemExit(main())
