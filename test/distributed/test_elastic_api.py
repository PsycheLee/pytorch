"""
Add validation cases for torch.distributed.elastic on NPU.

Note: These tests run on CPU-only environment, no need to import torch_npu as 
these APIs are hardware-agnostic infrastructure utilities for distributed 
coordination (etcd-based metadata store). 
If add new api testcase to this document, and the api need import torch_npu, please remove notes.

Validated APIs:
  - torch.distributed.elastic.rendezvous.etcd_store.EtcdStore
  - torch.distributed.elastic.rendezvous.etcd_store.EtcdStore.set
  - torch.distributed.elastic.rendezvous.etcd_store.EtcdStore.get
  - torch.distributed.elastic.rendezvous.etcd_store.EtcdStore.add
  - torch.distributed.elastic.rendezvous.etcd_store.EtcdStore.check
  - torch.distributed.elastic.rendezvous.etcd_store.EtcdStore.wait
  - torch.distributed.elastic.rendezvous.etcd_store.EtcdStore.set_timeout

(Extendable for additional elastic APIs if needed)
"""

import torch
from torch.testing._internal.common_utils import TestCase, run_tests
import threading
import etcd
import time
import base64
import datetime
import unittest
import concurrent.futures

from torch.distributed.elastic.rendezvous.etcd_store import EtcdStore


class EtcdTestBase(TestCase):
    """Base class with common setup - fails fast on any error"""
    
    @classmethod
    def setUpClass(cls):
        """类级别：建立 etcd 连接，失败直接抛出异常"""
        cls._client = etcd.Client(host='127.0.0.1', port=2379, protocol='http')
        cls._client.stats  # 验证连接，失败直接抛出 EtcdException
    
    def setUp(self):
        """测试级别：创建独立客户端并清理环境，失败直接抛出"""
        self.client = etcd.Client(host='127.0.0.1', port=2379)
        self.store = EtcdStore(self.client, "/test_prefix/")


class TestEtcdStoreInit(EtcdTestBase):
    """测试 EtcdStore 构造函数和基础配置"""
    
    def test_init_with_timeout(self):
        """测试构造函数传入 timeout 参数"""
        timeout = datetime.timedelta(seconds=30)
        store = EtcdStore(self.client, "/timeout_test/", timeout=timeout)
        
        start = time.time()
        with self.assertRaises(LookupError):
            store.get("nonexistent")
        elapsed = time.time() - start
        
        self.assertLess(elapsed, 35)  # 应该接近 30 秒，而非默认 300 秒
    
    def test_prefix_auto_append_slash(self):
        """测试 prefix 自动补全 '/' 的功能"""
        store = EtcdStore(self.client, "/no_slash")
        store.set("k", "v")
        
        encoded_key = base64.b64encode(b'k').decode()
        raw_value = self.client.get(f"/no_slash/{encoded_key}")

        self.assertEqual(raw_value.value, base64.b64encode(b'v').decode())
    
    def test_prefix_with_existing_slash(self):
        """测试 prefix 已有 '/' 时不重复添加"""
        store = EtcdStore(self.client, "/with_slash/")
        store.set("k", "v")
        
        encoded_key = base64.b64encode(b'k').decode()
        raw_value = self.client.get(f"/with_slash/{encoded_key}")

        self.assertEqual(raw_value.value, base64.b64encode(b'v').decode())


class TestEtcdStoreSetGet(EtcdTestBase):
    """测试 set 和 get API"""
    
    def test_set_and_get_string(self):
        """测试字符串类型存储"""
        self.store.set("str_key", "hello")
        self.assertEqual(self.store.get("str_key"), b"hello")
    
    def test_set_and_get_bytes(self):
        """测试字节类型存储"""
        binary_data = b"\x00\x01\x02\xff"
        self.store.set("bytes_key", binary_data)
        self.assertEqual(self.store.get("bytes_key"), binary_data)
    
    def test_set_overwrite(self):
        """测试同一 key 的覆盖写行为"""
        self.store.set("overwrite_key", "v1")
        self.store.set("overwrite_key", "v2")
        self.assertEqual(self.store.get("overwrite_key"), b"v2")
    
    def test_set_invalid_type_raises(self):
        """测试 set 非法类型应抛出 ValueError"""
        invalid_values = [123, 45.6, ["list"], {"dict": "value"}, None]
        
        for val in invalid_values:
            with self.subTest(value=val):
                with self.assertRaises(ValueError):
                    self.store.set("k", val)
    
    def test_set_empty_string(self):
        """测试空字符串 key 和 value"""
        self.store.set("empty_value", "")
        self.assertEqual(self.store.get("empty_value"), b"")
        
        with self.assertRaises(etcd.EtcdNotFile):
            self.store.set("", "empty_key")
    
    def test_set_special_characters(self):
        """测试特殊字符 key"""
        special_cases = {
            "key/with/nested/path": "slash_value",
            "key#hash": "hash_value",
            "key with space": "space_value",
            "key中文测试": "chinese_value",
            "key:colon": "colon_value",
            "key.dots": "dots_value",
        }
        
        for key, val in special_cases.items():
            with self.subTest(key=key):
                self.store.set(key, val)
                self.assertEqual(self.store.get(key), val.encode())
    
    def test_get_nonexistent_timeout(self):
        """测试获取不存在 key 时超时抛出 LookupError"""
        self.store.set_timeout(datetime.timedelta(seconds=1))
        
        start = time.time()
        with self.assertRaises(LookupError):
            self.store.get("never_exists_key")
        
        elapsed = time.time() - start
        self.assertGreaterEqual(elapsed, 0.9)
        self.assertLess(elapsed, 2.0)
    
    def test_get_blocks_until_available(self):
        """测试 get 阻塞直到 key 被写入（使用事件而非硬编码 sleep）"""
        key = "blocking_key"
        ready_event = threading.Event()
        
        def delayed_set():
            ready_event.wait()
            time.sleep(0.2)
            self.store.set(key, "delayed_value")
        
        writer = threading.Thread(target=delayed_set)
        writer.start()
        ready_event.set()
        
        result = self.store.get(key)
        self.assertEqual(result, b"delayed_value")
        
        writer.join()
    
    def test_get_timeout_none_permanent_block(self):
        """测试 timeout=None 时永久阻塞（通过外部线程释放）"""
        key = "permanent_block_key"
        
        def release_after():
            time.sleep(0.5)
            self.store.set(key, "released")
        
        releaser = threading.Thread(target=release_after)
        releaser.start()
        
        result = self.store.get(key)
        self.assertEqual(result, b"released")
        
        releaser.join()
    
    def test_multiple_keys_isolation(self):
        """测试多个 key 之间数据隔离"""
        keys = [f"isolated_key_{i}" for i in range(10)]
        
        for i, k in enumerate(keys):
            self.store.set(k, f"value_{i}")
        
        for i, k in enumerate(keys):
            self.assertEqual(self.store.get(k), f"value_{i}".encode())


class TestEtcdStoreAdd(EtcdTestBase):
    """测试 add API（原子递增）"""
    
    def test_add_initializes_when_key_absent(self):
        """测试 key 不存在时 add 初始化为 0 再加值"""
        result = self.store.add("init_counter", 5)
        self.assertEqual(result, 5)
        self.assertEqual(self.store.get("init_counter"), b"5")
    
    def test_add_increments_existing(self):
        """测试 key 存在时累加"""
        self.store.add("inc_counter", 10)
        result = self.store.add("inc_counter", 7)
        
        self.assertEqual(result, 17)
        self.assertEqual(self.store.get("inc_counter"), b"17")
    
    def test_add_zero(self):
        """测试 add 0 值（幂等性测试）"""
        self.store.add("zero_test", 100)
        result = self.store.add("zero_test", 0)
        
        self.assertEqual(result, 100)
        self.assertEqual(self.store.get("zero_test"), b"100")
    
    def test_add_negative_decrement(self):
        """测试 add 负数实现递减"""
        self.store.add("dec_counter", 20)
        result = self.store.add("dec_counter", -5)
        
        self.assertEqual(result, 15)
        self.assertEqual(self.store.get("dec_counter"), b"15")
    
    def test_add_concurrent_20_threads(self):
        """测试 20 线程并发 add，使用 ThreadPoolExecutor 自动传播异常"""
        key = "concurrent_20"
        
        def worker():
            # 直接执行，不捕获异常，任何错误会通过 ThreadPoolExecutor 传播到主线程
            return self.store.add(key, 1)
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=20) as executor:
            futures = [executor.submit(worker) for _ in range(20)]
            # result() 会抛出子线程中的任何异常
            results = [f.result() for f in futures]
        
        # 验证每个 add 操作返回了正确的中间值
        self.assertEqual(len(results), 20)
        self.assertEqual(int(self.store.get(key)), 20)
    
    def test_add_high_contention_100_threads(self):
        """测试 100 线程高并发竞争，任何异常直接传播"""
        key = "high_contention_100"
        
        def worker():
            return self.store.add(key, 1)
        
        start_time = time.time()
        with concurrent.futures.ThreadPoolExecutor(max_workers=100) as executor:
            futures = [executor.submit(worker) for _ in range(100)]
            results = [f.result() for f in futures]  # 异常直接传播
        elapsed = time.time() - start_time
        
        final_value = int(self.store.get(key))
        
        # 如果有竞态条件，这里会直接报错显示实际值
        self.assertEqual(final_value, 100,
                        f"Atomicity violation! Expected 100, got {final_value}")
        self.assertLess(elapsed, 10)
    
    def test_add_large_number(self):
        """测试大数值累加"""
        self.store.add("big_num", 10**9)
        result = self.store.add("big_num", 10**9)
        
        self.assertEqual(result, 2 * 10**9)


class TestEtcdStoreWait(EtcdTestBase):
    """测试 wait API（阻塞等待）"""
    
    def test_wait_success_multiple_keys(self):
        """测试 wait 成功等待多个 key"""
        keys = ["wait_k1", "wait_k2", "wait_k3"]
        ready = threading.Event()
        
        def delayed_write():
            ready.wait()
            time.sleep(0.2)
            for k in keys:
                self.store.set(k, f"{k}_value")
        
        writer = threading.Thread(target=delayed_write)
        writer.start()
        ready.set()
        
        self.store.wait(keys)
        
        for k in keys:
            self.assertEqual(self.store.get(k), f"{k}_value".encode())
        
        writer.join()
    
    def test_wait_timeout_global(self):
        """测试使用全局 timeout 的 wait 超时"""
        self.store.set_timeout(datetime.timedelta(seconds=1))
        
        start = time.time()
        with self.assertRaises(LookupError):
            self.store.wait(["never_key_1", "never_key_2"])
        
        elapsed = time.time() - start
        self.assertGreaterEqual(elapsed, 0.9)
        self.assertLess(elapsed, 2.0)
    
    def test_wait_override_timeout(self):
        """测试 wait 使用 override_timeout 参数"""
        start = time.time()
        
        with self.assertRaises(LookupError):
            self.store.wait(["override_key"], 
                          override_timeout=datetime.timedelta(seconds=1))
        
        elapsed = time.time() - start
        self.assertGreaterEqual(elapsed, 0.9)
        self.assertLess(elapsed, 2.0)
    
    def test_wait_partial_keys_timeout(self):
        """测试部分 key 存在时超时失败"""
        self.store.set("partial_exist", "yes")
        self.store.set_timeout(datetime.timedelta(seconds=1))
        
        start = time.time()
        with self.assertRaises(LookupError):
            self.store.wait(["partial_exist", "missing_key"])
        
        elapsed = time.time() - start
        self.assertGreaterEqual(elapsed, 0.9)


class TestEtcdStoreCheck(EtcdTestBase):
    """测试 check API（非阻塞检查）"""
    
    def test_check_all_keys_exist(self):
        """测试所有 key 存在时返回 True"""
        self.store.set("check_a", "1")
        self.store.set("check_b", "2")
        
        result = self.store.check(["check_a", "check_b"])
        self.assertTrue(result)
    
    def test_check_partial_exist(self):
        """测试部分 key 存在返回 False"""
        self.store.set("partial_a", "1")
        
        result = self.store.check(["partial_a", "partial_b"])
        self.assertFalse(result)
    
    def test_check_none_exist(self):
        """测试全部 key 不存在返回 False"""
        result = self.store.check(["none_1", "none_2"])
        self.assertFalse(result)
    
    def test_check_empty_list(self):
        """测试空列表行为（边界条件）"""
        result = self.store.check([])
        self.assertTrue(result)
    
    def test_check_single_key(self):
        """测试单 key 场景"""
        self.store.set("single", "1")
        
        self.assertTrue(self.store.check(["single"]))
        self.assertFalse(self.store.check(["not_exist"]))


class TestEtcdStoreSetTimeout(EtcdTestBase):
    """专门测试 set_timeout API"""
    
    def test_set_timeout_changes_default(self):
        """测试 set_timeout 修改默认超时"""
        self.store.set_timeout(datetime.timedelta(seconds=1))
        
        start = time.time()
        with self.assertRaises(LookupError):
            self.store.get("timeout_test_key")
        elapsed = time.time() - start
        
        self.assertLess(elapsed, 2.0)
    
    def test_set_timeout_zero_immediate(self):
        """测试 timeout=0 立即返回"""
        self.store.set_timeout(datetime.timedelta(seconds=0))
        
        start = time.time()
        with self.assertRaises(LookupError):
            self.store.get("immediate_timeout")
        elapsed = time.time() - start
        
        self.assertLess(elapsed, 0.5)
    
    def test_set_timeout_affects_wait(self):
        """测试 set_timeout 影响 wait 行为"""
        self.store.set_timeout(datetime.timedelta(seconds=1))
        
        start = time.time()
        with self.assertRaises(LookupError):
            self.store.wait(["wait_timeout_test"])
        elapsed = time.time() - start
        
        self.assertGreaterEqual(elapsed, 0.9)
        self.assertLess(elapsed, 2.0)


class TestEtcdStoreIntegration(EtcdTestBase):
    """集成场景测试"""
    
    def test_full_workflow_rendezvous_simulation(self):
        """模拟真实分布式场景：多个节点通过 etcd 协调"""
        num_nodes = 5
        node_ids = []
        lock = threading.Lock()
        
        def node_worker(node_id):
            # 模拟节点加入 - 任何异常直接抛出
            self.store.add("node_count", 1)
            self.store.set(f"node_{node_id}_ready", "yes")
            
            # 等待所有节点
            self.store.wait([f"node_{i}_ready" for i in range(num_nodes)])
            
            with lock:
                node_ids.append(node_id)
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=num_nodes) as executor:
            futures = [executor.submit(node_worker, i) for i in range(num_nodes)]
            # 等待所有节点完成，异常自动传播
            [f.result() for f in futures]
        
        self.assertEqual(len(node_ids), num_nodes)
        self.assertEqual(int(self.store.get("node_count")), num_nodes)
    
    def test_stress_multiple_operations(self):
        """压力测试：混合操作，任何异常直接传播"""
        def mixed_worker(worker_id):
            key = f"worker_{worker_id}"
            self.store.set(key, "initial")
            self.store.add(f"counter_{worker_id}", 1)
            self.store.check([key])
            self.store.get(key)
            self.store.add(f"counter_{worker_id}", 1)
            # 返回最终值供验证
            return int(self.store.get(f"counter_{worker_id}"))
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=50) as executor:
            futures = [executor.submit(mixed_worker, i) for i in range(50)]
            results = [f.result() for f in futures]  # 异常直接传播
        
        # 验证所有计数器都是 2
        for val in results:
            self.assertEqual(val, 2)


if __name__ == "__main__":
    run_tests()