"""Check of the validation list that selects the best checkpoint of a run."""


def read_names(path):
    """Sample names in a split file: one per line, empty lines left out."""
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]


def check_val_list(val_file, other_files, remedy):
    """
    Raise ValueError if the validation list val_file is empty or shares samples with one of
    other_files (the training and the test list). Selecting on training samples rewards
    memorising them, and selecting on test samples biases the test score.

    remedy: how to train without this list; ends the message about shared samples.
    """
    val = set(read_names(val_file))
    if not val:
        raise ValueError(f'The validation list {val_file} is empty.')
    for path in other_files:
        shared = sorted(val & set(read_names(path)))
        if shared:
            raise ValueError(
                f'{len(shared)} of {len(val)} samples of the validation list {val_file} are also '
                f'in {path} (for example {", ".join(shared[:3])}). Remove them from one of the two '
                f'lists. {remedy}')
