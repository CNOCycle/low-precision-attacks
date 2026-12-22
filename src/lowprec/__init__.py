"""Low-precision adversarial attacks and their corrections.

- ``lowprec.st``: ST, ST-K and ST-FK, true-FP32 logit values with a low-precision gradient.
- ``lowprec.depthwise``: DW, depthwise convolutions in FP32.
- ``lowprec.approaches``: the approach names and ``register_approach`` for further methods.
- ``lowprec.attack``: ``run_attack``, an AutoAttack evaluation in a chosen precision and approach.
- ``lowprec.compare``: missed and gained successes against a reference run, with the exact sign test.
- ``lowprec.loss_scale``: the fp16 gradient-scale window.
"""

import os

# NGC containers force TF32 through this variable, which would make 'fp32' run in TF32. It has to be removed before
# torch is imported.
os.environ.pop('TORCH_ALLOW_TF32_CUBLAS_OVERRIDE', None)

__version__ = '0.1.0'

from .approaches import Approach, parse_approach, register_approach  # noqa: E402
from .compare import compare, sign_test  # noqa: E402
from .depthwise import depthwise_in_fp32, restore_depthwise  # noqa: E402
from .precision import PRECISIONS, wrap_precision  # noqa: E402
from .st import StraightThroughModel  # noqa: E402


def __getattr__(name):
    # run_attack imports AutoAttack only when it is first used.
    if name == 'run_attack':
        from .attack import run_attack
        return run_attack
    raise AttributeError('module {!r} has no attribute {!r}'.format(__name__, name))


__all__ = ['Approach', 'PRECISIONS', 'StraightThroughModel', 'compare', 'depthwise_in_fp32', 'parse_approach',
           'register_approach', 'restore_depthwise', 'run_attack', 'sign_test', 'wrap_precision']
