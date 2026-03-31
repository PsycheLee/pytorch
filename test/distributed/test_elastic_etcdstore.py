"""
Add validation cases for EtcdStore APIs:

1. The default test coverage for EtcdStore-related behaviors is limited, so this file
   provides additional validation cases.

2. This file validates core EtcdStore functionalities, including:
   - set / get (string and bytes handling)
   - add (atomic increment and concurrency correctness)
   - wait (blocking, timeout, and partial key scenarios)
   - check (non-blocking existence checks)

3. These tests aim to ensure correctness, atomicity, and robustness of EtcdStore
   under both normal and concurrent conditions.
"""

import torch
from torch.testing._internal.common_utils import TestCase, run_tests
import threading
import etcd
import time
import datetime

from torch.distributed.elastic.rendezvous.etcd_store import EtcdStore


class TestEtcdStoreBasic(TestCase):

    def setUp(self):
        """初始化 etcd client 和 EtcdStore，并清理测试前缀下的所有数据"""
        # 创建 etcd 客户端
        client = etcd.Client(host='127.0.0.1', port=2379)
        self.client = client

        # 初始化 store（用于后续测试）
        self.store = EtcdStore(client, "/test_prefix/")

        # 清理测试路径，确保每个测试都是干净环境
        try:
            client.delete(key="/test_prefix/", recursive=True)
        except etcd.EtcdKeyNotFound:
            pass
    
    def test_prefix_auto_append(self):
        """测试 prefix 自动补全 '/' 的功能，确保不带 '/' 也能正常工作"""
        # 创建不带 '/' 的 prefix
        client = etcd.Client(host='127.0.0.1', port=2379)
        store = EtcdStore(client, "/no_slash")

        # 写入并读取数据
        store.set("k", "v")
        val = store.get("k")

        # 验证读取结果正确
        self.assertEqual(val, b"v")

    def test_set_invalid_type(self):
        """测试 set 方法对非法类型（非 str/bytes）的处理，应抛出 ValueError"""
        # 传入非法类型 int，应报错
        with self.assertRaises(ValueError):
            self.store.set("k", 123)

    def test_multiple_keys_isolated(self):
        """测试不同 key 之间互不干扰（数据隔离）"""
        # 设置多个 key
        self.store.set("k1", "v1")
        self.store.set("k2", "v2")

        # 验证各自值正确
        self.assertEqual(self.store.get("k1"), b"v1")
        self.assertEqual(self.store.get("k2"), b"v2")
    
    def test_set_overwrite(self):
        """测试 set 对同一 key 的覆盖写行为"""
        # 初次写入
        self.store.set("k", "v1")
        # 再次写入覆盖
        self.store.set("k", "v2")

        # 验证最终值为覆盖后的值
        self.assertEqual(self.store.get("k"), b"v2")

    def test_set_and_get_string(self):
        """测试 set/get 对字符串类型的支持"""
        key = "k1"
        val = "hello"

        # 写入字符串
        self.store.set(key, val)
        # 读取结果
        result = self.store.get(key)

        # 验证返回 bytes 类型
        self.assertEqual(result, b"hello")

    def test_set_and_get_bytes(self):
        """测试 set/get 对 bytes 类型的支持"""
        key = "k_bytes"
        val = b"\x01\x02\x03"

        # 写入 bytes
        self.store.set(key, val)
        # 读取结果
        result = self.store.get(key)

        # 验证数据一致
        self.assertEqual(result, val)

    def test_get_nonexistent_key(self):
        """测试获取不存在的 key 时，应在 timeout 后抛出 LookupError"""
        # 设置超时时间，避免永久阻塞
        self.store.set_timeout(datetime.timedelta(seconds=1))

        # 获取不存在 key，应抛异常
        with self.assertRaises(LookupError):
            self.store.get("not_exist")
        
    def test_get_blocks_until_available(self):
        """测试 get 的阻塞行为：key 未立即存在时会等待直到被写入"""
        # 延迟写入 key 的线程
        def delayed_set():
            time.sleep(0.5)
            self.store.set("delayed_key", "ok")

        # 启动线程
        t = threading.Thread(target=delayed_set)
        t.start()

        # get 应阻塞直到 key 出现
        result = self.store.get("delayed_key")
        self.assertEqual(result, b"ok")

        t.join()

    def test_add_basic(self):
        """测试 add 在 key 不存在时初始化并加值"""
        key = "counter"

        # 执行 add，相当于 0 + 5
        result = self.store.add(key, 5)

        # 验证结果
        self.assertEqual(result, 5)
        self.assertEqual(self.store.get(key), b"5")

    def test_add_existing_key(self):
        """测试 add 在 key 已存在时进行累加"""
        key = "k1"

        # 初始值
        self.store.add(key, 10)
        # 再次累加
        new_val = self.store.add(key, 7)

        # 验证结果
        self.assertEqual(new_val, 17)
        self.assertEqual(self.store.get(key), b"17")

    def test_add_concurrent(self):
        """测试并发 add 操作的原子性（CAS 正确性）"""
        key = "concurrent_counter"
        success_count = [0]

        # 多线程 worker
        def worker(i):
            try:
                # 每个线程执行 +1
                self.store.add(key, 1)
                success_count[0] += 1
            except Exception as e:
                print(f"Thread {i} error: {e}")

        # 创建线程
        threads = [threading.Thread(target=worker, args=(i,)) for i in range(20)]

        # 启动线程
        for t in threads:
            t.start()
        # 等待全部完成
        for t in threads:
            t.join()

        # 验证最终值
        final_value = int(self.store.get(key))
        self.assertEqual(final_value, 20)
        self.assertEqual(success_count[0], 20)
    
    def test_wait_override_timeout(self):
        """测试 wait 使用 override_timeout 参数时的超时行为"""
        start = time.time()

        # 使用 override_timeout 等待不存在 key，应超时
        with self.assertRaises(LookupError):
            self.store.wait(["k"], override_timeout=datetime.timedelta(seconds=1))

        # 验证确实等待了一段时间
        self.assertTrue(time.time() - start >= 1)
    
    def test_wait_success(self):
        """测试 wait 正常等待多个 key 成功"""
        # 延迟写入线程
        def delayed_set():
            time.sleep(0.5)
            self.store.set("k1", "v1")
            self.store.set("k2", "v2")

        t = threading.Thread(target=delayed_set)
        t.start()

        # 等待两个 key 出现
        self.store.wait(["k1", "k2"])

        t.join()

        # 验证数据
        self.assertEqual(self.store.get("k1"), b"v1")
        self.assertEqual(self.store.get("k2"), b"v2")
    
    def test_wait_timeout(self):
        """测试 wait 在超时时间内未等到 key 时抛出异常"""
        # 设置全局 timeout
        self.store.set_timeout(datetime.timedelta(seconds=1))

        start = time.time()

        # 等待不存在 key，应超时
        with self.assertRaises(LookupError):
            self.store.wait(["never_exists"])

        elapsed = time.time() - start

        # 验证等待时间
        self.assertTrue(elapsed >= 1)

    def test_wait_partial_keys(self):
        """测试 wait 只等到部分 key 时仍然超时失败"""
        # 延迟写入部分 key
        def delayed_set():
            time.sleep(0.3)
            self.store.set("k1", "v1")

        t = threading.Thread(target=delayed_set)
        t.start()

        # 设置 timeout
        self.store.set_timeout(datetime.timedelta(seconds=1))

        # k2 不会被写入，应超时
        with self.assertRaises(LookupError):
            self.store.wait(["k1", "k2"]) 

        t.join()

    def test_check_all_exist(self):
        """测试 check 在所有 key 存在时返回 True"""
        # 设置 key
        self.store.set("a", "1")
        self.store.set("b", "2")

        # 检查
        result = self.store.check(["a", "b"])
        self.assertTrue(result)

    def test_check_partial_exist(self):
        """测试 check 在部分 key 存在时返回 False"""
        # 只设置一个 key
        self.store.set("a", "1")

        # 检查多个 key
        result = self.store.check(["a", "b"])
        self.assertFalse(result)

    def test_check_none_exist(self):
        """测试 check 在所有 key 都不存在时返回 False"""
        # 检查不存在的 key
        result = self.store.check(["x", "y"])
        self.assertFalse(result)


if __name__ == "__main__":
    run_tests()