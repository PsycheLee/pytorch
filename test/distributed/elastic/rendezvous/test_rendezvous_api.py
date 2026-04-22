"""
Add validation cases for torch.distributed.elastic.rendezvous APIs:
1. test/distributed/elastic/rendezvous/api_test.py from PyTorch community lacks sufficient API validations, so this file is added.
2. This file validates
   torch.distributed.elastic.rendezvous.RendezvousHandler
   torch.distributed.elastic.rendezvous.RendezvousHandler.get_backend
   torch.distributed.elastic.rendezvous.RendezvousHandler.get_run_id
   torch.distributed.elastic.rendezvous.RendezvousHandler.is_closed
   torch.distributed.elastic.rendezvous.RendezvousHandler.next_rendezvous
   torch.distributed.elastic.rendezvous.RendezvousHandler.num_nodes_waiting
   torch.distributed.elastic.rendezvous.RendezvousHandler.set_closed
   torch.distributed.elastic.rendezvous.RendezvousHandler.shutdown
   torch.distributed.elastic.rendezvous.RendezvousHandler.use_agent_store (as @property)
   torch.distributed.elastic.rendezvous.RendezvousInfo
   (extendable).
"""

import torch
from torch.distributed import HashStore
from torch.distributed.elastic.rendezvous import RendezvousHandler, RendezvousInfo
from torch.distributed.elastic.rendezvous.api import RendezvousStoreInfo
from torch.testing._internal.common_utils import TestCase, run_tests


class MockRendezvousHandler(RendezvousHandler):
    """
    Mock implementation of RendezvousHandler strictly for testing API contracts.
    Supports dynamic state transitions and behavior validation.
    """
    def __init__(self, run_id, info):
        self._run_id = run_id
        self._info = info
        self._closed = False
        self._waiting_nodes = 0
        self._shutdown_called = False
        self._rendezvous_count = 0

    def get_backend(self) -> str:
        return "static"

    def get_run_id(self) -> str:
        return self._run_id

    def is_closed(self) -> bool:
        return self._closed

    def set_closed(self) -> None:
        self._closed = True

    def num_nodes_waiting(self) -> int:
        return self._waiting_nodes

    def next_rendezvous(self) -> RendezvousInfo:
        if self._closed:
            raise RuntimeError("Rendezvous is closed")
        self._rendezvous_count += 1
        return self._info

    def shutdown(self) -> bool:
        self._shutdown_called = True
        self._closed = True
        return True

    @property
    def use_agent_store(self) -> bool:
        return True

    # --- Test control helpers (not part of the public API contract) ---
    def add_waiting_nodes(self, count: int = 1) -> None:
        self._waiting_nodes += count

    def remove_waiting_nodes(self, count: int = 1) -> None:
        self._waiting_nodes -= count

    @property
    def shutdown_called(self) -> bool:
        return self._shutdown_called

    @property
    def rendezvous_count(self) -> int:
        return self._rendezvous_count


class TestRendezvousAPI(TestCase):
    def setUp(self) -> None:
        self.run_id = "test_run_123"
        self.store = HashStore()
        self.backend = "c10d"

        self.bootstrap_info = RendezvousStoreInfo(
            master_addr="127.0.0.1", master_port=29500
        )
        self.rendezvous_info = RendezvousInfo(
            store=self.store,
            rank=0,
            world_size=2,
            bootstrap_store_info=self.bootstrap_info,
        )

        self.handler = MockRendezvousHandler(self.run_id, self.rendezvous_info)

    def test_rendezvous_info_fields(self):
        """Verify the fields of RendezvousInfo match the expected contract and store is functional."""
        info = self.rendezvous_info
        self.assertEqual(info.rank, 0)
        self.assertEqual(info.world_size, 2)
        self.assertIsInstance(info.store, torch.distributed.Store)
        self.assertEqual(info.bootstrap_store_info.master_addr, "127.0.0.1")
        self.assertEqual(info.bootstrap_store_info.master_port, 29500)

        # Validate store connectivity: the store must be able to set/get KV pairs
        test_key = "rdzv_test_key"
        test_value = b"rdzv_test_value"
        info.store.set(test_key, test_value)
        self.assertEqual(info.store.get(test_key), test_value)

    def test_get_backend(self):
        self.assertEqual(self.handler.get_backend(), "static")

    def test_get_run_id(self):
        self.assertEqual(self.handler.get_run_id(), self.run_id)

    def test_get_run_id_empty_string(self):
        """Boundary case: run_id should gracefully handle empty string without crashing."""
        handler = MockRendezvousHandler("", self.rendezvous_info)
        self.assertEqual(handler.get_run_id(), "")

    def test_close_semantics(self):
        """Verify the state machine logic for closing the rendezvous."""
        self.assertFalse(self.handler.is_closed(), "Initial state should be open")
        self.handler.set_closed()
        self.assertTrue(self.handler.is_closed(), "State should be closed after set_closed")
        # Idempotency: multiple calls should remain closed without error
        self.handler.set_closed()
        self.assertTrue(self.handler.is_closed())

    def test_next_rendezvous_logic(self):
        """Deep validation: fields, store connectivity, and multi-call consistency."""
        # First call
        rdzv_info = self.handler.next_rendezvous()
        self.assertIsInstance(rdzv_info, RendezvousInfo)
        self.assertEqual(rdzv_info.rank, 0)
        self.assertEqual(rdzv_info.world_size, 2)
        self.assertIsInstance(rdzv_info.store, torch.distributed.Store)

        # Validate store is shared and functional across calls
        rdzv_info.store.set("call_1", b"data_1")
        self.assertEqual(rdzv_info.store.get("call_1"), b"data_1")

        # Second call should return consistent info and increment internal counter
        rdzv_info_2 = self.handler.next_rendezvous()
        self.assertEqual(rdzv_info_2.rank, rdzv_info.rank)
        self.assertEqual(rdzv_info_2.world_size, rdzv_info.world_size)
        self.assertEqual(self.handler.rendezvous_count, 2)

    def test_next_rendezvous_when_closed(self):
        """Exception boundary: next_rendezvous should raise when rendezvous is closed."""
        self.handler.set_closed()
        with self.assertRaises(RuntimeError):
            self.handler.next_rendezvous()

    def test_num_nodes_waiting(self):
        """Dynamic behavior: waiting count should reflect simulated node arrivals/departures."""
        self.assertEqual(self.handler.num_nodes_waiting(), 0)

        self.handler.add_waiting_nodes(1)
        self.assertEqual(self.handler.num_nodes_waiting(), 1)

        self.handler.add_waiting_nodes(2)
        self.assertEqual(self.handler.num_nodes_waiting(), 3)

        self.handler.remove_waiting_nodes(3)
        self.assertEqual(self.handler.num_nodes_waiting(), 0)

        # Invariant: the public API contract expects a non-negative integer
        waiting = self.handler.num_nodes_waiting()
        self.assertIsInstance(waiting, int)
        self.assertGreaterEqual(waiting, 0)

    def test_shutdown(self):
        """Validate shutdown returns True and triggers resource cleanup / state transition."""
        self.assertFalse(self.handler.shutdown_called)
        self.assertFalse(self.handler.is_closed())

        result = self.handler.shutdown()
        self.assertIsInstance(result, bool)
        self.assertTrue(result)
        self.assertTrue(self.handler.shutdown_called)
        self.assertTrue(
            self.handler.is_closed(),
            "Shutdown should transition the handler to a closed state",
        )

    def test_use_agent_store(self):
        """Assert the property value. Note: use_agent_store is defined as @property in PyTorch source."""
        self.assertIsInstance(self.handler.use_agent_store, bool)
        self.assertTrue(self.handler.use_agent_store)


if __name__ == "__main__":
    run_tests()