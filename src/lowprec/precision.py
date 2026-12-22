"""The numerical precision of the model that the attack sees.

The attack sees the model in one of four formats: ``fp32`` (true FP32, TF32 off), ``tf32`` (TF32 matrix products),
``fp16`` and ``bf16`` (CUDA autocast; on the CPU the model stays in FP32). The unwrapped model always stays the FP32
reference.
"""

import contextlib

import torch
import torch.nn as nn

PRECISIONS = ('fp32', 'tf32', 'fp16', 'bf16')
AUTOCAST_DTYPES = {'fp16': torch.float16, 'bf16': torch.bfloat16}


def set_tf32(enabled):
    """Turn TF32 on or off for cuBLAS and cuDNN."""
    torch.backends.cuda.matmul.allow_tf32 = enabled
    torch.backends.cudnn.allow_tf32 = enabled


@contextlib.contextmanager
def true_fp32():
    """TF32 off for cuBLAS and cuDNN inside the block, the previous flags afterwards."""
    flags = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    set_tf32(False)
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = flags


def fp32_logits(model):
    """A logits function that evaluates ``model`` in true FP32 (the success bookkeeping of Verify)."""
    def logits(inputs):
        with true_fp32():
            return model(inputs)
    return logits


class CountGrad(torch.autograd.Function):
    """Identity in the forward pass; adds the zero, non-finite and total entries of the gradient to ``counts``."""

    @staticmethod
    def forward(ctx, x, counts):
        ctx.counts = counts
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        ctx.counts['zero'] += (grad == 0).sum()
        ctx.counts['nonfinite'] += (~torch.isfinite(grad)).sum()
        ctx.counts['total'] += grad.numel()
        return grad, None


class ScaleGrad(torch.autograd.Function):
    """Identity in the forward pass; multiplies the gradient by ``scale`` in the backward pass."""

    @staticmethod
    def forward(ctx, x, scale):
        ctx.scale = scale
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return grad * ctx.scale, None


class AutocastModel(nn.Module):
    """Evaluate a model under CUDA autocast while returning FP32 logits.

    With ``grad_scale`` other than 1, the gradient entering the autocast graph is multiplied by it: the logits and every
    loss value stay the same, and fp16 gradients too small to represent no longer underflow to zero. When ``grad_counts``
    is a dict, every input gradient computed through the model adds to its zero, non-finite and total counts.
    """

    def __init__(self, model, dtype, grad_scale=1.0):
        super().__init__()
        self.model = model
        self.dtype = dtype
        self.grad_scale = grad_scale
        self.grad_counts = None

    def forward(self, x):
        if self.grad_counts is not None:
            x = CountGrad.apply(x, self.grad_counts)
        with torch.autocast('cuda', dtype=self.dtype):
            logits = self.model(x).float()
        return ScaleGrad.apply(logits, self.grad_scale) if self.grad_scale != 1 else logits


def wrap_precision(model, precision, grad_scale=1.0):
    """Return the model the attack sees at ``precision``; ``model`` itself stays the FP32 reference.

    Sets deterministic cuDNN and the TF32 flags (on only for ``tf32``). ``grad_scale`` applies to ``fp16`` only.
    """
    if precision not in PRECISIONS:
        raise ValueError('unknown precision {!r} (accepted: {})'.format(precision, ', '.join(PRECISIONS)))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    set_tf32(precision == 'tf32')
    if precision == 'fp16':
        return AutocastModel(model, torch.float16, grad_scale)
    if precision == 'bf16':
        return AutocastModel(model, torch.bfloat16)
    return model
