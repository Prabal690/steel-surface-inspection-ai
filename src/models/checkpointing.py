"""Memory-saving checkpoint helpers for models with batch normalization."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext

import torch.nn as nn


@contextmanager
def batch_norm_recompute_context(module: nn.Module):
    batch_norms = [layer for layer in module.modules()
                   if isinstance(layer, nn.modules.batchnorm._BatchNorm)]
    momenta = [layer.momentum for layer in batch_norms]
    counters = [layer.num_batches_tracked.clone()
                if layer.num_batches_tracked is not None else None
                for layer in batch_norms]
    try:
        for layer in batch_norms:
            layer.momentum = 0.0
        yield
    finally:
        for layer, momentum, counter in zip(batch_norms, momenta, counters):
            layer.momentum = momentum
            if counter is not None:
                layer.num_batches_tracked.copy_(counter)


def checkpoint_context(module: nn.Module):
    return nullcontext(), batch_norm_recompute_context(module)
