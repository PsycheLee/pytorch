__all__ = ["use_internal_format_weight"]

import torch


def use_internal_format_weight(model: torch.nn.Module):
    import torchair
    return torchair.experimental.inference.use_internal_format_weight(model)