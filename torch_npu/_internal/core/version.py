__all__ = ["get_cann_version"]


def get_cann_version(module="CANN"):
    r"""
    Args:
        module: can be selected from [
            "CANN", "RUNTIME", "COMPILER", "HCCL",
            "TOOLKIT", "OPP", "OPP_KERNEL", "DRIVER"
        ]


    Returns: current version.

    """
    import torch_npu._C

    return torch_npu._C._get_cann_version(module)
