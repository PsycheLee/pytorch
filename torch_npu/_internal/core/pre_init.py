import os
import torch


def check_device_conflict():
    acc = torch._C._get_accelerator()
    if acc.type not in ("cpu", "npu"):
        import time

        # torch_npu.utils._error_code.ErrCode.NOT_SUPPORT
        error_code = "ERR00007"
        error_code_msg = "feature not supported"
        submodule_name = "PTA"
        raise RuntimeError(
            f"Two accelerators cannot be used at the same time "
            f"in PyTorch: npu and {acc.type}. You can install "
            f"the cpu version of PyTorch to use your npu device, "
            f"or use the {acc.type} device with "
            f"'export TORCH_DEVICE_BACKEND_AUTOLOAD=0'.\n"
            f"[ERROR] {time.strftime('%Y-%m-%d-%H:%M:%S', time.localtime())} "
            f"(PID:{os.getpid()}, Device:-1, RankID:-1) "
            f"{error_code} {submodule_name} {error_code_msg}"
        )


def check_npu_import():
    """
    Probe-import torch_npu.npu to convert environment issues (e.g. missing
    libhccl.so / libascendcl.so) into friendlier errors.
    Must be called only after _C / required child submodules / torch.npu are ready.
    """
    try:
        import torch_npu.npu  # noqa: F401
    except ImportError as e:
        from torch_npu.utils._error_code import ErrCode, pta_error

        if "libhccl.so" in str(e):
            if "ASCEND_OPP_PATH" in os.environ:
                # Warning: key logs in the fault mode library!!! Don't make arbitrary modifications!!!
                e.msg += (
                    ". Please check that the compiler package is installed. "
                    "Please run 'source set_env.sh' in the CANN installation path."
                    + pta_error(ErrCode.NOT_FOUND)
                )
            else:
                # Warning: key logs in the fault mode library!!! Don't make arbitrary modifications!!!
                e.msg += (
                    ". Please check that the cann package is installed. "
                    "Please run 'source set_env.sh' in the CANN installation path."
                    + pta_error(ErrCode.NOT_FOUND)
                )
        elif "libascendcl.so" in str(e):
            # Warning: key logs in the fault mode library!!! Don't make arbitrary modifications!!!
            e.msg += (
                ". Please check that the runtime package is installed. "
                "Please run 'source set_env.sh' in the CANN installation path."
                + pta_error(ErrCode.NOT_FOUND)
            )
        raise


class PreInitChecker:
    @staticmethod
    def pre_check():
        check_device_conflict()

    @staticmethod
    def check_npu_import():
        check_npu_import()
