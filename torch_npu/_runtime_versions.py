"""
Runtime version injection for torch_npu.

This module is responsible for injecting runtime environment version information
into torch_npu.version namespace (e.g., CANN version).
"""


def _inject_runtime_versions():
    """
    Inject runtime version information into torch_npu.version namespace.

    This function sets torch_npu.version.cann with the CANN version detected
    at runtime. It's designed to fail gracefully - if version detection fails,
    it won't block torch_npu import.
    """
    import warnings
    try:
        import torch_npu
        import torch_npu.version as npu_version

        # Try to get CANN version from pybind interface (authoritative source)
        try:
            cann = torch_npu.npu.utils.get_cann_version("CANN")
        except Exception as e:
            # If _C interface fails, set to None (consistent with torch.version.cuda/hip)
            warnings.warn(
                f"torch_npu: failed to detect CANN version via pybind interface, "
                f"torch_npu.version.cann will be None. Reason: {e}",
                RuntimeWarning,
                stacklevel=2,
            )
            cann = None

        # Inject into torch_npu.version namespace (not torch.version)
        setattr(npu_version, "cann", cann)
    except Exception as e:
        warnings.warn(
            f"torch_npu: runtime version injection failed, "
            f"torch_npu.version.cann will be unavailable. Reason: {e}",
            RuntimeWarning,
            stacklevel=2,
        )
