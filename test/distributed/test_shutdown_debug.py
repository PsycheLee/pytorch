import os
import torch
import torch.distributed as dist
import torch_npu
from torch_npu.testing.testcase import TestCase, run_tests

os.environ["MASTER_ADDR"] = '127.0.0.1'
os.environ["MASTER_PORT"] = "29500"


class ShutdownDebugTestCase(TestCase):

    def setUp(self):
        self.rank = int(os.environ.get("RANK", default="0"))
        self.world_size = int(os.environ.get("WORLD_SIZE", default="1"))
        print(f"\n[Python] setUp: rank={self.rank}, world_size={self.world_size}")
        dist.init_process_group(backend='hccl', world_size=self.world_size, rank=self.rank)
        print(f"[Python] init_process_group done")

    def tearDown(self):
        print(f"\n[Python] tearDown: calling destroy_process_group...")
        dist.destroy_process_group()
        print(f"[Python] destroy_process_group done")

    def test_shutdown_call_chain(self):
        """测试 shutdown 调用链"""
        print(f"\n========== test_shutdown_call_chain ==========")
        
        # 获取默认进程组
        pg = dist.group.WORLD
        print(f"[Python] pg type: {type(pg)}")
        print(f"[Python] pg: {pg}")
        print(f"[Python] pg id: {id(pg)}")
        
        # 获取 backend
        backend = pg._get_backend(torch.device("npu"))
        print(f"[Python] backend type: {type(backend)}")
        print(f"[Python] backend: {backend}")
        print(f"[Python] backend id: {id(backend)}")
        
        # 直接调用 backend.shutdown()
        print(f"\n[Python] >>> Calling backend.shutdown() directly...")
        backend.shutdown()
        print(f"[Python] <<< backend.shutdown() returned")
        
        # 再次调用 backend.shutdown() 测试重复调用
        print(f"\n[Python] >>> Calling backend.shutdown() again...")
        backend.shutdown()
        print(f"[Python] <<< backend.shutdown() returned")
        
        print(f"========== test_shutdown_call_chain end ==========\n")

    def test_destroy_process_group(self):
        """测试 destroy_process_group 调用"""
        print(f"\n========== test_destroy_process_group ==========")
        
        # 获取默认进程组
        pg = dist.group.WORLD
        print(f"[Python] pg type: {type(pg)}")
        print(f"[Python] pg: {pg}")
        
        # 获取 backend
        backend = pg._get_backend(torch.device("npu"))
        print(f"[Python] backend type: {type(backend)}")
        print(f"[Python] backend: {backend}")
        
        # 调用 pg.shutdown()
        print(f"\n[Python] >>> Calling pg.shutdown()...")
        pg.shutdown()
        print(f"[Python] <<< pg.shutdown() returned")
        
        print(f"========== test_destroy_process_group end ==========\n")

    def test_new_group_shutdown(self):
        """测试 new_group 的 shutdown"""
        print(f"\n========== test_new_group_shutdown ==========")
        
        # 创建新组
        print(f"[Python] Creating new_group with ranks={list(range(self.world_size))}")
        new_group = dist.new_group(ranks=list(range(self.world_size)), backend="hccl")
        print(f"[Python] new_group type: {type(new_group)}")
        print(f"[Python] new_group: {new_group}")
        print(f"[Python] new_group id: {id(new_group)}")
        
        # 获取 backend
        if hasattr(new_group, '_get_backend'):
            backend = new_group._get_backend(torch.device("npu"))
            print(f"[Python] new_group backend type: {type(backend)}")
            print(f"[Python] new_group backend: {backend}")
            print(f"[Python] new_group backend id: {id(backend)}")
            
            # 直接调用 backend.shutdown()
            print(f"\n[Python] >>> Calling new_group backend.shutdown()...")
            backend.shutdown()
            print(f"[Python] <<< new_group backend.shutdown() returned")
        
        # 销毁新组
        print(f"\n[Python] >>> Calling destroy_process_group(new_group)...")
        dist.destroy_process_group(new_group)
        print(f"[Python] <<< destroy_process_group(new_group) returned")
        
        print(f"========== test_new_group_shutdown end ==========\n")


if __name__ == "__main__":
    run_tests()
