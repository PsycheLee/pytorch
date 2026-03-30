import torch
import torch.distributed as dist
import torch.distributed.distributed_c10d as c10d
import torch.distributed._symmetric_memory
import socket
import uuid
from torch._C._distributed_c10d import _SymmetricMemory
import torch_npu


_symm_mem_lib = torch.library.Library("symm_mem", "FRAGMENT")
if not hasattr(torch.ops.symm_mem, "nvshmem_put"):
    _symm_mem_lib.define("nvshmem_put(Tensor(a!) tensor, int peer) -> ()")
if not hasattr(torch.ops.symm_mem, "nvshmem_get"):
    _symm_mem_lib.define("nvshmem_get(Tensor(a!) tensor, int peer) -> ()")
if not hasattr(torch.ops.symm_mem, "nvshmem_broadcast"):
    _symm_mem_lib.define(
        "nvshmem_broadcast(Tensor(a!) input, int root, str group_name) -> Tensor(a!)"
    )
if not hasattr(torch.ops.symm_mem, "nvshmem_all_to_all"):
    _symm_mem_lib.define(
        "nvshmem_all_to_all(Tensor input, Tensor(a!) out, str group_name) -> Tensor(a!)"
    )


def _enable_symm_mem_for_group(group_name: str) -> None:
    """
    Enables symmetric memory for a process group.

    Args:
        group_name (str): the name of the process group.
    """
    if group_name in torch.distributed._symmetric_memory._group_name_to_store:
        return

    group = c10d._resolve_process_group(group_name)
    global_ranks = sorted(c10d._world.pg_group_ranks[group].keys())
    # Different subgroups with the same name should use different stores
    global_ranks_str = "_".join(map(str, global_ranks))
    bootstrap_store = c10d.PrefixStore(
        f"symmetric_memory-{global_ranks_str}",
        c10d._get_process_group_store(group),
    )
    hostname = socket.gethostname()
    if group.rank() == 0:
        uid = str(uuid.uuid4())
        msg = f"{hostname}/{uid}"
        bootstrap_store.set("init", msg)
    else:
        msg = bootstrap_store.get("init").decode("utf-8")
        tokens = msg.split("/")
        assert len(tokens) == 2, tokens
        rank_0_hostname, uid = tokens
        if hostname != rank_0_hostname:
            raise RuntimeError(
                "init_symmetric_memory_for_process_group() failed for "
                f'group "{group_name}". Rank 0 and rank {group.rank()} '
                f"are on different hosts ({rank_0_hostname} and {hostname})"
            )
    store = dist.FileStore(f"/tmp/{uid}", group.size())
    torch.distributed._symmetric_memory._group_name_to_store[group_name] = store
    _SymmetricMemory.set_group_info(
        group_name,
        group.rank(),
        group.size(),
        store,
    )
    if group is dist.group.WORLD and "0" not in torch.distributed._symmetric_memory._group_name_to_store:
        torch.distributed._symmetric_memory._group_name_to_store["0"] = store
        _SymmetricMemory.set_group_info(
            "0",
            group.rank(),
            group.size(),
            store,
        )
