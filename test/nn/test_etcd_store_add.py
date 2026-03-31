import torch
from torch.testing._internal.common_utils import TestCase, run_tests
import threading
import etcd

from torch.distributed.elastic.rendezvous.etcd_store import EtcdStore


class TestEtcdStoreAdd(TestCase):

    def setUp(self):
        client = etcd.Client(host='127.0.0.1', port=2379)
        self.store = EtcdStore(client, "/test_prefix/")
        
        # 正确清理：忽略 KeyNotFound
        try:
            client.delete(key="/test_prefix/", recursive=True)
        except etcd.EtcdKeyNotFound:
            pass
        except Exception as e:
            print(f"清理时非关键错误: {e}")

    def test_add_basic(self):
        key = "counter"
        result = self.store.add(key, 5)     
        self.assertEqual(result, 5)
        self.assertEqual(self.store.get(key), b"5")

    def test_add_existing_key(self):
        key = "k1"
        self.store.add(key, 10)
        new_val = self.store.add(key, 7)     
        self.assertEqual(new_val, 17)
        self.assertEqual(self.store.get(key), b"17")

    def test_add_concurrent(self):
        key = "concurrent_counter"
        success_count = [0]

        def worker(i):
            try:
                self.store.add(key, 1)   # 每次原子 +1
                success_count[0] += 1
            except Exception as e:
                print(f"Thread {i} error: {e}")

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        # 最终值应该正好是 20
        final_value = int(self.store.get(key))
        self.assertEqual(final_value, 20)
        self.assertEqual(success_count[0], 20)

if __name__ == "__main__":
    run_tests()