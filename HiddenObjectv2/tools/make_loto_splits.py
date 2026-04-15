"""
Generate Leave-One-Tree-Out (LOTO) cross-validation splits for KFuji.

KFuji has 3 trees: BD04, BD11, BD12.  This script creates 3 folds where
each fold holds out one tree for testing and trains on the other two.

For each fold, writes:
    datasets/<dataset>/splits_loto/fold_<tree>/train.txt
    datasets/<dataset>/splits_loto/fold_<tree>/test.txt

Usage (from Code/HiddenObjectv2/):
    python tools/make_loto_splits.py --data-dir datasets/KFuji_HiddenFruits
"""

import os
import argparse
from collections import defaultdict


def get_tree(name):
    """Extract tree ID (e.g., 'BD04') from sample name."""
    return name.split('_')[0]


def main():
    parser = argparse.ArgumentParser(description='Generate LOTO splits')
    parser.add_argument('--data-dir', required=True,
                        help='Dataset root (e.g., datasets/KFuji_HiddenFruits)')
    args = parser.parse_args()

    # Load ALL samples from both train and test
    all_names = []
    for split in ['train', 'test']:
        split_file = os.path.join(args.data_dir, f'{split}.txt')
        with open(split_file) as f:
            names = [line.strip() for line in f if line.strip()]
        all_names.extend(names)

    # Group by tree
    by_tree = defaultdict(list)
    for name in all_names:
        tree = get_tree(name)
        by_tree[tree].append(name)

    trees = sorted(by_tree.keys())
    print(f'Dataset: {args.data_dir}')
    print(f'Total samples: {len(all_names)}')
    print(f'Trees: {trees}')
    for t in trees:
        print(f'  {t}: {len(by_tree[t])} samples')
    print()

    # Create folds
    out_base = os.path.join(args.data_dir, 'splits_loto')
    for held_out in trees:
        fold_dir = os.path.join(out_base, f'fold_{held_out}')
        os.makedirs(fold_dir, exist_ok=True)

        test_names = sorted(by_tree[held_out])
        train_names = sorted(
            name for t in trees if t != held_out
            for name in by_tree[t]
        )

        train_path = os.path.join(fold_dir, 'train.txt')
        test_path = os.path.join(fold_dir, 'test.txt')

        with open(train_path, 'w') as f:
            f.write('\n'.join(train_names) + '\n')
        with open(test_path, 'w') as f:
            f.write('\n'.join(test_names) + '\n')

        print(f'Fold {held_out} (held-out):')
        print(f'  Train: {len(train_names)} samples  ({", ".join(t for t in trees if t != held_out)})')
        print(f'  Test:  {len(test_names)} samples  ({held_out})')
        print(f'  Written to: {fold_dir}/')

    print()
    print('Done. Use --train-file / --test-file args or symlink splits_loto/fold_*/{{train,test}}.txt')


if __name__ == '__main__':
    main()
