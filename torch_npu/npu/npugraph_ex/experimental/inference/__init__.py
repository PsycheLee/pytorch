__all__ = ["use_internal_format_weight"]

import torch
import torchair


def use_internal_format_weight(model: torch.nn.Module):
    return torchair.experimental.inference.use_internal_format_weight(model)