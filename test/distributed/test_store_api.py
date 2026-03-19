"""
    Add validation cases for torch.distributed APIs on NPU:
 	1. test/distributed/test_store.py from PyTorch community lacks sufficient API validations, so this file is added.
 	2. This file validates 
        torch.distributed.FileStore.path
        torch.distributed.Store
        torch.distributed.Store.__init__
        torch.distributed.Store.add
        torch.distributed.Store.timeout
        torch.distributed.TCPStore.__init__
        torch.distributed.TCPStore.host
        torch.distributed.TCPStore.libuvBackend
        torch.distributed.TCPStore.port (extendable).
"""

import os
import unittest
import socket
import tempfile
from datetime import timedelta

import torch
import torch.distributed as dist
from torch.testing._internal.common_utils import TestCase, run_tests

import torch_npu


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(('', 0))
        return s.getsockname()[1]


class TestStoreAPIs(TestCase):
    """Test cases for specific undocumented or untested Store APIs."""

    def test_filestore_path(self):
        """Test if FileStore.path correctly returns the file path."""
        with tempfile.NamedTemporaryFile(delete=False) as f:
            filename = f.name
        
        try:
            store = dist.FileStore(filename, 1)
            self.assertEqual(store.path, filename)
        finally:
            if os.path.exists(filename):
                os.remove(filename)

    def test_store_base_and_init(self):
        """Test the initialization of the base Store class."""
        class MyCustomStore(dist.Store):
            def __init__(self):
                super().__init__()
                self.is_initialized = True

        custom_store = MyCustomStore()
        self.assertTrue(custom_store.is_initialized)
        self.assertIsInstance(custom_store, dist.Store)

    def test_store_add(self):
        """Test the add operation on a HashStore."""
        store = dist.HashStore()
        key = "test_add_key"
        
        res1 = store.add(key, 5)
        self.assertEqual(res1, 5)
        
        res2 = store.add(key, 10)
        self.assertEqual(res2, 15)
        
        self.assertEqual(store.get(key), b"15")
        
        res3 = store.add(key, -3)
        self.assertEqual(res3, 12)

    def test_store_timeout_property(self):
        """Test setting and getting the timeout property of a Store."""
        store = dist.HashStore()
        test_timeout = timedelta(seconds=42)
        
        store.set_timeout(test_timeout)
        self.assertEqual(store.timeout, test_timeout)

    def test_tcpstore_init_and_properties(self):
        """Test TCPStore initialization and property access."""
        host = "127.0.0.1"
        port = find_free_port()
        timeout_val = timedelta(seconds=15)
        
        store = dist.TCPStore(
            host_name=host,
            port=port,
            world_size=1,
            is_master=True,
            timeout=timeout_val
        )
        
        self.assertEqual(store.host, host)
        self.assertEqual(store.port, port)
        self.assertEqual(store.timeout, timeout_val)
        
        self.assertTrue(hasattr(store, "libuvBackend"))
        self.assertIsInstance(store.libuvBackend, bool)


if __name__ == "__main__":
    run_tests()
