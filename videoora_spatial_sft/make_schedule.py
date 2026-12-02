"""Generate deterministic full-epoch shuffled schedules for both arms.

The trainer truncates to --steps * --batch, so any step count is a prefix of
the same deterministic order.
"""
from pathlib import Path
import argparse, json, random


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=20261023)
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    for arm in ('a', 'b'):
        source = args.data_root / f'train_{arm}.json'
        if not source.exists():
            continue
        output = args.data_root / f'schedule_{arm}.json'
        assert args.force or not output.exists(), f'Use --force to replace {output}'
        rows = json.loads(source.read_text())
        ids = [r['id'] for r in rows]
        rng = random.Random(f'{args.seed}:schedule:{arm}')
        rng.shuffle(ids)
        output.write_text(json.dumps(ids))
        print(arm, 'schedule', len(ids))


if __name__ == '__main__':
    main()
