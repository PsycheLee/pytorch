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
torch.distributed.elastic.rendezvous.RendezvousHandler.use_agent_store  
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
    """
    def __init__(self, run_id, info):
        self._run_id = run_id
        self._info = info
        self._closed = False

    def get_backend(self) -> str: 
        return "static"
    
    def get_run_id(self) -> str: 
        return self._run_id
    
    def is_closed(self) -> bool: 
        return self._closed
    
    def set_closed(self) -> None: 
        self._closed = True
    
    def num_nodes_waiting(self) -> int: 
        return 0
    
    def next_rendezvous(self) -> RendezvousInfo: 
        return self._info
    
    def shutdown(self) -> bool: 
        return True
    
    @property
    def use_agent_store(self) -> bool: 
        return True


class TestRendezvousAPI(TestCase):
    def setUp(self) -> None:
        self.run_id = "test_run_123"
        self.store = HashStore()
        self.backend = "c10d"

        self.bootstrap_info = RendezvousStoreInfo(master_addr="127.0.0.1", master_port=29500)
        self.rendezvous_info = RendezvousInfo(
            store=self.store,
            rank=0,
            world_size=2,
            bootstrap_store_info=self.bootstrap_info
        )

        self.handler = MockRendezvousHandler(self.run_id, self.rendezvous_info)

    def test_rendezvous_info_fields(self):
        """Verify the fields of RendezvousInfo match the expected contract."""
        info = self.rendezvous_info
        self.assertEqual(info.rank, 0)
        self.assertEqual(info.world_size, 2)
        self.assertIsInstance(info.store, torch.distributed.Store)
        self.assertEqual(info.bootstrap_store_info.master_addr, "127.0.0.1")

    def test_get_backend(self):
        self.assertEqual(self.handler.get_backend(), "static")

    def test_get_run_id(self):
        self.assertEqual(self.handler.get_run_id(), self.run_id)

    def test_close_semantics(self):
        """Verify the state machine logic for closing the rendezvous."""
        self.assertFalse(self.handler.is_closed(), "Initial state should be open")
        self.handler.set_closed()
        self.assertTrue(self.handler.is_closed(), "State should be closed after set_closed")

    def test_next_rendezvous_logic(self):
        rdzv_info = self.handler.next_rendezvous()
        self.assertIsInstance(rdzv_info, RendezvousInfo)
        self.assertEqual(rdzv_info.rank, 0)

    def test_num_nodes_waiting(self):
        waiting = self.handler.num_nodes_waiting()
        self.assertIsInstance(waiting, int)
        self.assertGreaterEqual(waiting, 0)

    def test_shutdown(self):
        result = self.handler.shutdown()
        self.assertIsInstance(result, bool)

    def test_use_agent_store(self):
        """Directly assert the property value without hasattr check."""
        self.assertIsInstance(self.handler.use_agent_store, bool)
        self.assertTrue(self.handler.use_agent_store)


if __name__ == "__main__":
    run_tests()