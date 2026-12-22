"""The FP16 loss-scale window of a model: the gradient factors that lift small input gradients above FP16's smallest
subnormal without overflowing it.

FP16 attacks lose input-gradient entries that underflow to zero. A constant factor applied to the gradient entering the
FP16 graph (``wrap_precision(model, 'fp16', grad_scale)``) shifts them into range; ``scale_window`` estimates the
factor from one true-FP32 backward pass per attack loss and image, and ``CountGrad`` lets a scaled run count the
zero and non-finite gradient entries it actually meets.
"""

import math

import torch
import torch.nn.functional as F

from .precision import CountGrad  # noqa: F401  (part of this module's interface)

FP16_TINY = 2.0 ** -24   # smallest FP16 subnormal; smaller magnitudes underflow to zero
FP16_MAX = 65504.0       # largest FP16 value; larger magnitudes overflow to inf
WINDOW_QUANTILE = 0.001  # the factor lifts all but this share of the non-zero input-gradient entries above FP16_TINY
WINDOW_HEADROOM = 2 ** 4  # room for the gradients to grow during the attack


def dlr_loss_targeted(logits, labels, targets):
    """The targeted DLR loss of APGD-T per image (autoattack/autopgd_base.py, dlr_loss_targeted)."""
    ordered = logits.sort(dim=1)[0]
    rows = torch.arange(logits.shape[0])
    return -(logits[rows, labels] - logits[rows, targets]) / (ordered[:, -1] - .5 * (ordered[:, -3] + ordered[:, -4]) + 1e-12)


def scale_window(model, images, labels, device, n_targets=9):
    """The gradient-scale window of ``model`` from one true-FP32 backward pass per attack loss, image by image.

    The losses are those of the attacks: the summed cross-entropy (APGD-CE) and the targeted DLR loss of APGD-T for each of its
    target classes (the 2nd to the 10th largest logit). The non-zero |input gradient| entries of all passes are counted per
    power of two: s_low is the smallest power of two that leaves at most WINDOW_QUANTILE of them below FP16_TINY, and q the lower
    edge of the power-of-two bin holding that quantile. M is the largest |gradient| of any module output or of the input, and s_high
    the largest power of two that keeps M times WINDOW_HEADROOM below FP16_MAX. s_high is an estimate, not a bound: tensors created by
    functional operations inside a module are not observed, and the attack moves away from the clean images, so a scaled run checks
    its gradients (``CountGrad``). The caller turns TF32 off first, so the pass is true FP32. grad_scale is s_low when s_low <= s_high,
    else None (the window is empty); fp16_grad_scale, the factor runs use, is s_low when the window fits and s_high, the largest
    factor estimated not to overflow, when it is empty.
    Every image has its own passes, so the result cannot depend on a batch. An image is degenerate when any of its passes has a
    non-finite entry in an input gradient or a module-output gradient: in FP32 such a gradient is NaN, inf or garbage that changes
    with the kernels (a maximum that skips NaN but keeps inf depends on which of them occurs), and no factor can repair it. A degenerate
    image is left out of every statistic and counted (degenerate); the window comes from the other images. It is undefined (defined
    False) when no image is left or when even a factor of 1 would overflow (s_high < 1): no factor is then estimated safe, and
    fp16_grad_scale is 1, no scaling.
    Per loss ('ce', 'dlr') the result also gives M and the share of non-zero input-gradient entries still below FP16_TINY with
    no factor and with s_high, so an empty window shows what the largest safe factor would recover.
    """
    largest = 0.0
    # One histogram bin per binade of the non-zero |input gradient|, 2^-150 to 2^50: bin b holds [2^(b-150), 2^(b-149)).
    per_loss = {name: dict(max_grad=0.0, nonzero=0, binades=torch.zeros(200)) for name in ('ce', 'dlr')}
    degenerate = 0
    seen = dict(layer_max=0.0, nonfinite=False)  # of the pass in progress

    def record(grad):
        magnitude = grad.detach().abs()
        finite = torch.isfinite(magnitude)
        if not bool(finite.all()):
            seen['nonfinite'] = True
        if bool(finite.any()):
            seen['layer_max'] = max(seen['layer_max'], float(magnitude[finite].max()))

    def hook(module, inputs, output):
        if isinstance(output, torch.Tensor) and output.requires_grad:
            output.register_hook(record)

    handles = [module.register_forward_hook(hook) for module in model.modules()]
    try:
        for index in range(len(images)):
            x, y = images[index:index + 1].to(device), labels[index:index + 1].to(device)
            with torch.no_grad():
                order = model(x).sort(dim=1)[1]
            losses = [('ce', lambda logits: F.cross_entropy(logits, y, reduction='sum'))]
            for target_class in range(2, min(n_targets, order.shape[1] - 1) + 2):
                losses.append(('dlr', lambda logits, targets=order[:, -target_class]: dlr_loss_targeted(logits, y, targets).sum()))
            mine = {name: dict(max_grad=0.0, nonzero=0, binades=torch.zeros(200)) for name in per_loss}
            top, bad = 0.0, False
            for name, loss in losses:
                seen.update(layer_max=0.0, nonfinite=False)
                inputs = x.detach().clone().requires_grad_(True)
                grad, = torch.autograd.grad(loss(model(inputs)), [inputs])
                magnitude = grad.abs()
                finite = torch.isfinite(magnitude)
                bad = bad or seen['nonfinite'] or not bool(finite.all())
                magnitude = magnitude[finite]
                value = float(magnitude.max()) if magnitude.numel() else 0.0
                top = max(top, value, seen['layer_max'])
                nonzero = magnitude[magnitude > 0]
                stats = mine[name]
                stats['max_grad'] = max(stats['max_grad'], seen['layer_max'], value)
                stats['nonzero'] += nonzero.numel()
                stats['binades'] += torch.histc(torch.log2(nonzero.float()), bins=200, min=-150, max=50).cpu()
            if bad:
                degenerate += 1
                continue
            largest = max(largest, top)
            for name, stats in mine.items():
                total = per_loss[name]
                total['max_grad'] = max(total['max_grad'], stats['max_grad'])
                total['nonzero'] += stats['nonzero']
                total['binades'] += stats['binades']
    finally:
        for handle in handles:
            handle.remove()
    s_high = 2.0 ** math.floor(math.log2(FP16_MAX / (largest * WINDOW_HEADROOM))) if largest > 0 else math.inf
    defined = degenerate < len(labels) and s_high >= 1

    def below(binades, factor):
        # Entries v with v * factor < 2^-24 for a power-of-two factor 2^k: the bins below 2^(-24-k), that is b < 126 - k.
        return float(binades[:max(0, 126 - int(math.log2(factor)))].sum())

    binades = per_loss['ce']['binades'] + per_loss['dlr']['binades']
    total = max(float(binades.sum()), 1.0)
    k = 0
    while below(binades, 2.0 ** k) / total > WINDOW_QUANTILE:
        k += 1
    s_low = 2.0 ** k
    quantile_bin = int((binades.cumsum(0) / total >= WINDOW_QUANTILE).nonzero()[0]) if binades.sum() > 0 else 200
    smallest = 2.0 ** (quantile_bin - 150)

    losses_out = {name: dict(max_grad=stats['max_grad'],
                             below_tiny=below(stats['binades'], 1) / max(stats['nonzero'], 1),
                             below_tiny_at_s_high=below(stats['binades'], min(s_high, 2.0 ** 126) if defined else 1.0) / max(stats['nonzero'], 1))
                  for name, stats in per_loss.items()}
    return dict(images=len(labels), degenerate=degenerate, losses=len(losses), quantile=WINDOW_QUANTILE, headroom=WINDOW_HEADROOM, q=smallest,
                max_grad=largest, s_low=s_low, s_high=s_high, defined=defined,
                grad_scale=s_low if defined and s_low <= s_high else None, fp16_grad_scale=min(s_low, s_high) if defined else 1.0,
                per_loss=losses_out)
