"""
Add validation cases for torch.distributed.elastic.rendezvous APIs:
1. PyTorch community test suite does not provide direct validation cases for
   `torch.distributed.elastic.rendezvous.api.RendezvousClosedError`,
   `torch.distributed.elastic.rendezvous.api.RendezvousConnectionError`,
   `torch.distributed.elastic.rendezvous.api.RendezvousError`,
   `torch.distributed.elastic.rendezvous.api.RendezvousGracefulExitError`,
   `torch.distributed.elastic.rendezvous.api.RendezvousStateError`,
   `torch.distributed.elastic.rendezvous.api.RendezvousStoreInfo`,
   `torch.distributed.elastic.rendezvous.api.RendezvousStoreInfo.build`, and
   `torch.distributed.elastic.rendezvous.api.RendezvousTimeoutError`.
2. `test/distributed/test_rendezvous.py` is a torch-npu custom test file, but
   it also did not directly validate the APIs above before this change.
3. The added cases are organized as focused direct API validations and remain
   extendable for later rendezvous API coverage expansion.
"""

import os
import logging
from datetime import timedelta
from unittest.mock import patch

from torch.distributed.rendezvous import register_rendezvous_handler as register_rendezvous_handler
from torch._C._distributed_c10d import _DEFAULT_PG_TIMEOUT
from torch.distributed import HashStore, Store, PrefixStore
from torch.distributed.elastic.rendezvous.api import (
    RendezvousClosedError,
    RendezvousConnectionError,
    RendezvousError,
    RendezvousGracefulExitError,
    RendezvousHandler,
    RendezvousInfo,
    RendezvousParameters,
    RendezvousStateError,
    RendezvousStoreInfo,
    RendezvousTimeoutError,
)
from torch.distributed.elastic.rendezvous.api import rendezvous_handler_registry as handler_registry
from torch.distributed.elastic.rendezvous.utils import parse_rendezvous_endpoint
from torch_npu.distributed.run import parse_args as torch_parse_cmd_args
from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.distributed import ParallelStore
from torch_npu.distributed.rendezvous import _create_c10d_store
from torch_npu.distributed.rendezvous import _rendezvous_error
from torch_npu.distributed.rendezvous import _torchelastic_use_agent_store
from torch_npu.distributed.rendezvous import _parallel_rendezvous_handler
from torch_npu.distributed.rendezvous import _create_parallel_handler
from torch_npu.distributed.rendezvous import _rendezvous_init


class TestRendezvous(TestCase):
    def test_rendezvous_error_types(self):
        error_types = [
            RendezvousError,
            RendezvousClosedError,
            RendezvousTimeoutError,
            RendezvousConnectionError,
            RendezvousStateError,
            RendezvousGracefulExitError,
        ]

        for error_type in error_types:
            with self.subTest(error_type=error_type.__name__):
                error = error_type("boom")
                self.assertIsInstance(error, Exception)
                self.assertEqual("boom", str(error))
                if error_type is not RendezvousError:
                    self.assertIsInstance(error, RendezvousError)

    def test_rendezvous_store_info_init(self):
        info = RendezvousStoreInfo("127.0.0.1", 29500)
        self.assertEqual("127.0.0.1", info.master_addr)
        self.assertEqual(29500, info.master_port)

    def test_rendezvous_store_info_build_on_rank0(self):
        store = HashStore()

        info = RendezvousStoreInfo.build(0, store, "127.0.0.1", 29500)

        self.assertEqual(RendezvousStoreInfo("127.0.0.1", 29500), info)
        self.assertEqual(b"127.0.0.1", store.get(RendezvousStoreInfo.MASTER_ADDR_KEY))
        self.assertEqual(b"29500", store.get(RendezvousStoreInfo.MASTER_PORT_KEY))

    def test_rendezvous_store_info_build_uses_fallbacks(self):
        store = HashStore()

        with (
            patch("torch.distributed.elastic.rendezvous.api.socket.getfqdn", return_value="resolved-host"),
            patch("torch.distributed.elastic.rendezvous.api.get_free_port", return_value=29600),
        ):
            info = RendezvousStoreInfo.build(0, store, None)

        self.assertEqual(RendezvousStoreInfo("resolved-host", 29600), info)

    def test_rendezvous_store_info_build_reads_existing_values_for_nonzero_rank(self):
        store = HashStore()
        store.set(RendezvousStoreInfo.MASTER_ADDR_KEY, b"leader-host")
        store.set(RendezvousStoreInfo.MASTER_PORT_KEY, b"29700")

        with (
            patch("torch.distributed.elastic.rendezvous.api.socket.getfqdn") as mock_getfqdn,
            patch("torch.distributed.elastic.rendezvous.api.get_free_port") as mock_get_free_port,
        ):
            info = RendezvousStoreInfo.build(1, store, "127.0.0.2", 29800)

        mock_getfqdn.assert_not_called()
        mock_get_free_port.assert_not_called()
        self.assertEqual(RendezvousStoreInfo("leader-host", 29700), info)

    def test_create_c10d_store_without_agent_store(self):
        with patch.dict(os.environ, {
            "TORCH_NPU_ELASTIC_USE_AGENT_STORE": "False",
            "PROXY_AGENT_PID_USE_LOCAL_SOCKET_PATH": "12345"}):
            store = _create_c10d_store("localhost", 12345, 0, 2, timedelta(seconds=600))
            self.assertIsInstance(store, ParallelStore)

    def test_create_c10d_store_invalid_port(self):
        with self.assertRaises(ValueError) as context:
            _create_c10d_store("localhost", 70000, 0, 2, timedelta(seconds=600))
        self.assertIn("port must have value from 0 to 65535", str(context.exception))

    def test_parallel_rendezvous_handler_missing_rank(self):
        with self.assertRaises(ValueError) as context:
            list(_parallel_rendezvous_handler("parallel://localhost:12345?world_size=2"))
        self.assertIn("rank parameter missing", str(context.exception))

    def test_torchelastic_use_agent_store_true(self):
        with patch.dict(os.environ, {"TORCH_NPU_ELASTIC_USE_AGENT_STORE": "True"}):
            self.assertTrue(_torchelastic_use_agent_store())


if __name__ == '__main__':
    run_tests()
