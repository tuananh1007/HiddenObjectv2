"""
Generate Leave-One-Tree-Out (LOTO) cross-validation splits for KFuji.

KFuji has 3 trees: BD04, BD11, BD12.  This script creates 3 folds where
each fold holds out one tree for testing and trains on the other two.

The samples of train.txt, val.txt (if the folder has one) and test.txt are pooled first, so
every sample is in every fold.

For each fold, writes:
    datasets/<dataset>/splits_loto/fold_<tree>/train.txt
    datasets/<dataset>/splits_loto/fold_<tree>/test.txt
    datasets/<dataset>/splits_loto/fold_<tree>/val.txt      only with --n-val-trees N (N > 0)

With --n-val-trees N, N of the fold's training trees are taken out of train.txt and
listed in val.txt, for the --val-file option of tools/train_synthetic.py. They are the N
trees that follow the held-out one in sorted order, starting again after the last, so
over all folds every tree is used for validation equally often.

Usage (from Code/HiddenObjectv2/):
    python tools/make_loto_splits.py --data-dir datasets/KFuji_HiddenFruits
    python tools/make_loto_splits.py --data-dir datasets/KFuji_HiddenFruits --n-val-trees 1
"""

import os
import argparse
from collections import defaultdict


def get_tree(name):
    """Extract tree ID (e.g., 'BD04') from sample name."""
    return name.split('_')[0]


def choose_val_trees(trees, held_out, n_val_trees):
    """The n_val_trees trees that follow held_out in the sorted list, cyclically."""
    trees = sorted(trees)
    start = trees.index(held_out) + 1
    return (trees[start:] + trees[:start - 1])[:n_val_trees]


def main():
    parser = argparse.ArgumentParser(description='Generate LOTO splits')
    parser.add_argument('--data-dir', required=True,
                        help='Dataset root (e.g., datasets/KFuji_HiddenFruits)')
    parser.add_argument('--n-val-trees', type=int, default=0, metavar='N',
                        help="Number of each fold's training trees that go to val.txt instead "
                             'of train.txt (default 0: no validation list)')
    args = parser.parse_args()
    if args.n_val_trees < 0:
        parser.error(f'--n-val-trees must not be negative, got {args.n_val_trees}')

    # Load ALL samples: train, test and, below, the validation list if there is one
    all_names = []
    for split in ['train', 'test']:
        split_file = os.path.join(args.data_dir, f'{split}.txt')
        with open(split_file) as f:
            names = [line.strip() for line in f if line.strip()]
        all_names.extend(names)

    dataset_val = os.path.join(args.data_dir, 'val.txt')
    has_dataset_val = os.path.exists(dataset_val)
    if has_dataset_val:
        with open(dataset_val) as f:
            names = [line.strip() for line in f if line.strip()]
        # A sample must not be in a fold twice: leave out names that another list already
        # holds, and names that val.txt itself repeats
        listed = set(all_names)
        added = [name for name in dict.fromkeys(names) if name not in listed]
        all_names.extend(added)
        print(f'Pooled {dataset_val} with train.txt and test.txt: {len(added)} samples added'
              + (f' ({len(names) - len(added)} are repeated or in the other lists already)'
                 if len(added) < len(names) else ''))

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
    if args.n_val_trees and args.n_val_trees > len(trees) - 2:
        parser.error(f'--n-val-trees {args.n_val_trees} leaves no training tree: each fold has '
                     f'{len(trees) - 1} of the {len(trees)} trees for training and validation')

    # Create folds
    out_base = os.path.join(args.data_dir, 'splits_loto')
    for held_out in trees:
        fold_dir = os.path.join(out_base, f'fold_{held_out}')
        os.makedirs(fold_dir, exist_ok=True)

        test_names = sorted(by_tree[held_out])
        val_trees = choose_val_trees(trees, held_out, args.n_val_trees)
        train_trees = [t for t in trees if t != held_out and t not in val_trees]
        train_names = sorted(name for t in train_trees for name in by_tree[t])

        train_path = os.path.join(fold_dir, 'train.txt')
        test_path = os.path.join(fold_dir, 'test.txt')

        with open(train_path, 'w') as f:
            f.write('\n'.join(train_names) + '\n')
        with open(test_path, 'w') as f:
            f.write('\n'.join(test_names) + '\n')

        val_path = os.path.join(fold_dir, 'val.txt')
        if val_trees:
            val_names = sorted(name for t in val_trees for name in by_tree[t])
            with open(val_path, 'w') as f:
                f.write('\n'.join(val_names) + '\n')
        elif os.path.exists(val_path):
            # Its trees are back in the training list written above
            os.remove(val_path)
            print(f'Removed {val_path}, written by an earlier run with --n-val-trees')

        print(f'Fold {held_out} (held-out):')
        print(f'  Train: {len(train_names)} samples  ({", ".join(train_trees)})')
        if val_trees:
            print(f'  Val:   {len(val_names)} samples  ({", ".join(val_trees)})')
        print(f'  Test:  {len(test_names)} samples  ({held_out})')
        print(f'  Written to: {fold_dir}/')

    print()
    if args.n_val_trees:
        print('Pass --val-file splits_loto/fold_*/val.txt as well: the trainer does not look for '
              'it beside --train-file.')
    elif has_dataset_val:
        print(f'Pass --val-file none as well: the trainer would otherwise select its checkpoint on '
              f'{dataset_val},\nwhose samples are now in the folds, held-out tree included.')
    print('Done. Use --train-file / --test-file args or symlink splits_loto/fold_*/{train,test}.txt')


if __name__ == '__main__':
    main()
