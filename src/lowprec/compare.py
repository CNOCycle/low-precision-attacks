"""Paired comparison of two attack runs on the same images: missed and gained successes, net change, sign test.

Only images that the FP32 model classifies correctly count. Against a reference run (usually the FP32 attack), an image is
*missed* when the reference breaks it and the run does not, and *gained* in the reverse case. The net change ``missed -
gained`` is the change in robust images; a positive value means the run overstates robustness. The exact two-sided sign
test asks whether missed and gained are equally likely.
"""

import math
from pathlib import Path

import numpy as np

OUTCOME_FILE = 'per_example.npz'


def sign_test(missed, gained):
    """Exact two-sided binomial p-value of ``missed`` against ``gained`` under p = 1/2 (1.0 for no discordant image)."""
    n = missed + gained
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(missed, gained) + 1))
    return min(1.0, 2 * tail / 2 ** n)


def load_outcomes(path):
    """The per-image arrays of a run, from its ``per_example.npz`` or the folder that holds it."""
    path = Path(path)
    if path.is_dir():
        path = path / OUTCOME_FILE
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def compare(run, reference):
    """Missed, gained, net change and sign-test p of ``run`` against ``reference`` (outcome dicts or paths)."""
    run = load_outcomes(run) if not isinstance(run, dict) else run
    reference = load_outcomes(reference) if not isinstance(reference, dict) else reference
    y = reference['y']
    if not np.array_equal(y, run['y']):
        raise ValueError('the two runs attacked different images (their labels differ)')
    counted = reference['pred_clean_fp32'] == y
    broken_reference = reference['pred_adv_fp32'] != y
    broken_run = run['pred_adv_fp32'] != y
    missed = int((counted & broken_reference & ~broken_run).sum())
    gained = int((counted & ~broken_reference & broken_run).sum())
    return {'images': int(len(y)), 'counted': int(counted.sum()), 'missed': missed, 'gained': gained,
            'net': missed - gained, 'p': sign_test(missed, gained)}
