import gc
import os
import tempfile

import torch
import torch.distributed as dist
import torch_npu


def trigger_destructor_shutdown_error():
    os.environ["HCCL_WHITELIST_DISABLE"] = "1"
    os.environ["TORCH_HCCL_TEST_SHUTDOWN_THROW"] = "1"
    torch.npu.set_device(0)

    fd, file_name = tempfile.mkstemp(prefix="pg_hccl_destructor_", suffix=".store")
    os.close(fd)

    try:
        store = dist.FileStore(file_name, 1)
        options = torch_npu._C._distributed_c10d.ProcessGroupHCCL.Options()
        pg = torch_npu._C._distributed_c10d.ProcessGroupHCCL(store, 0, 1, options)
        del pg
        gc.collect()
    finally:
        os.environ.pop("TORCH_HCCL_TEST_SHUTDOWN_THROW", None)
        try:
            os.remove(file_name)
        except OSError:
            pass


if __name__ == "__main__":
    trigger_destructor_shutdown_error()
