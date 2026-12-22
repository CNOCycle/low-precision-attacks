"""DW: depthwise convolutions in FP32 inside the autocast region.

BF16 depthwise convolutions corrupt the input gradient of models that have them (XCiT's local patch interaction, for
example). They are memory-bound, so running them in FP32 costs little. A model without grouped convolutions is not
changed.
"""

import functools

import torch
import torch.nn as nn


def depthwise_convolutions(model):
    """The depthwise convolutions of a model: every nn.Conv2d with groups > 1."""
    return [module for module in model.modules() if isinstance(module, nn.Conv2d) and module.groups > 1]


def _fp32_forward(forward, x):
    with torch.autocast(device_type=x.device.type, enabled=False):
        return forward(x.float())


def depthwise_in_fp32(model):
    """Run every depthwise convolution in FP32 inside autocast; outside autocast nothing changes. Returns the number of
    layers changed, which is zero for a model without grouped convolutions."""
    layers = depthwise_convolutions(model)
    for module in layers:
        module.forward = functools.partial(_fp32_forward, module.forward)
    return len(layers)


def restore_depthwise(model):
    """Undo depthwise_in_fp32: every depthwise convolution uses the forward of its class again."""
    for module in depthwise_convolutions(model):
        module.__dict__.pop('forward', None)
