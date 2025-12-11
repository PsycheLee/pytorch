import logging
import unittest
from torch.testing._internal.common_utils import (TestCase, run_tests)


class EnvLoggingTest(TestCase):
    def test_lazy_init_env_logging(monkeypatch, caplog):
        monkeypatch.setenv("TORCH_NPU_LOGS", "env")
        monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0,1")
        monkeypatch.setenv("RANK", "3")
        monkeypatch.setenv("WORLD_SIZE", "16")

        import torch_npu
        from torch_npu import npu, options_manager as opt

        monkeypatch.setattr(torch_npu._C, "_npu_init", lambda: None)

        # 确保 env logger 打到 INFO
        caplog.set_level(logging.INFO, logger="torch_npu.env")

        # 调用 lazy init（内部应调用 options_manager.dump_env_once）
        npu._lazy_init()

        msgs = "\n".join(rec.getMessage() for rec in caplog.records)

        assert "Python-side NPU Env (initial snapshot)" in msgs
        assert "ASCEND_RT_VISIBLE_DEVICES=0,1" in msgs
        assert "RANK=3" in msgs
        assert "WORLD_SIZE=16" in msgs

        # 再调用一次 _lazy_init()，不应重复打印 snapshot
        caplog.clear()
        npu._lazy_init()
        msgs2 = "\n".join(rec.getMessage() for rec in caplog.records)
        assert msgs2 == ""


if __name__ == "__main__":
    run_tests()