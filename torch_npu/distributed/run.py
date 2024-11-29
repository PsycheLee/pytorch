from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import torch

from torch.distributed import run as torch_run
from torch.distributed.elastic.multiprocessing.errors import record
from torch.distributed.elastic.rendezvous import RendezvousParameters
from torch.distributed.elastic.rendezvous.utils import parse_rendezvous_endpoint
import torch_npu
__all__ = []


def _get_rdzv_endpoint(args):
    return f"{args.master_addr}:{args.master_port}"


def _get_addr_and_port_new(
    rdzv_parameters: RendezvousParameters,
) -> Tuple[Optional[str], Optional[int]]:
    endpoint = rdzv_parameters.endpoint
    endpoint = endpoint.strip()
    if not endpoint:
        raise ValueError(
            "Endpoint is missing in endpoint. Try to add --master-addr and --master-port"
        )
    master_addr, master_port = parse_rendezvous_endpoint(endpoint, default_port=-1)
    if master_port == -1:
        raise ValueError(
            f"port is missing in endpoint: {endpoint}. Try to specify --master-port"
        )
    return (master_addr, master_port)


def _apply_torch_npu_run_patch():
    torch.distributed.run.get_rdzv_endpoint = _get_rdzv_endpoint
    torch.distributed.launcher.api._get_addr_and_port = _get_addr_and_port_new


@record
def _main(args=None):
    _apply_torch_npu_run_patch()
    args = torch_run.parse_args(args)
    args.rdzv_backend = 'parallel'
    torch_run.run(args)


if __name__ == "__main__":
    _main()
