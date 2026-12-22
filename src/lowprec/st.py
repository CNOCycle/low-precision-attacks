"""ST: the attack sees true-FP32 logit values while its gradient comes from the low-precision graph.

A low-precision attack rounds the logits from which APGD takes every decision: whether a step raised the loss, which
point is the best so far, and whether an image is already broken. ST replaces those values by their true-FP32 values
and keeps the low-precision gradient (straight-through):

    logits = low(x) + (fp32(x) - low(x)).detach()

The extra cost is one FP32 forward pass without a backward pass per call. Two schedules apply the correction to part of
each APGD run only:

- ST-K: FP32 values in the last K of the run's updates;
- ST-FK: FP32 values in the first K updates (a placement control).

Call 1 of an APGD run computes the initial gradient; calls 2 to n_iter + 1 are its updates.
"""

import inspect

import torch
import torch.nn as nn

from .precision import true_fp32


class StraightThroughModel(nn.Module):
    """Logit values from true FP32, gradients from the low-precision graph.

    ``low`` is the model the attack would see without the correction (the autocast wrapper for fp16 and bf16, the model
    itself for fp32 and tf32) and ``model`` the unwrapped FP32 model. A gradient scale in ``low`` is preserved in the
    backward pass; the detached FP32 correction does not change it. With ``exact_after`` set, only calls after that many
    (per APGD run) use the FP32 values; with ``exact_until`` set, only calls up to that number do.
    """

    def __init__(self, low, model, exact_after=0, exact_until=None):
        super().__init__()
        self.low = low
        self.model = model
        self.exact_after = exact_after
        self.exact_until = exact_until
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        logits = self.low(x).float()
        if self.calls <= self.exact_after or (self.exact_until is not None and self.calls > self.exact_until):
            return logits
        with true_fp32():
            with torch.no_grad():
                exact = self.model(x).float()
        return logits + (exact - logits).detach()


def exact_after(last, n_iter):
    """The number of leading calls of an APGD run that keep the low-precision values, for FP32 values in the last
    ``last`` updates. None, or a K that covers every update, keeps no call."""
    if last is None or last >= n_iter:
        return 0
    return 1 + n_iter - last


def exact_until(first):
    """The last call of an APGD run with FP32 values, for FP32 values in the first ``first`` updates (calls 2 to
    first + 1); None for no limit."""
    return None if first is None else 1 + first


def reset_calls_per_run(attack, straight_through, last=None, first=None):
    """Restart the call count of ``straight_through`` at every run of an APGD attack (APGD-CE or APGD-T), so that the
    last (or first) K calls cover the same updates of each run, placed from the attack's own ``n_iter``.

    The attack's run method must take (x, y, x_init).
    """
    run = attack.attack_single_run
    parameters = list(inspect.signature(run).parameters)
    if parameters != ['x', 'y', 'x_init']:
        raise RuntimeError('{}.attack_single_run takes {}, not (x, y, x_init): the call count cannot be reset per run'.format(
            type(attack).__name__, parameters))

    def counted(*args, **kwargs):
        straight_through.calls = 0
        if first is not None:
            straight_through.exact_after, straight_through.exact_until = 1, exact_until(first)
        else:
            straight_through.exact_after = exact_after(last, attack.n_iter)
        return run(*args, **kwargs)
    attack.attack_single_run = counted
