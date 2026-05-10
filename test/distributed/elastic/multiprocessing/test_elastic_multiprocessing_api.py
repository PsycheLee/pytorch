"""
1. PyTorch community covers these APIs with CPU/Python worker processes.
   This file adds direct API-level validation for torch-npu.

2. This file validates the following APIs:
   torch.distributed.elastic.multiprocessing.api.RunProcsResult
   torch.distributed.elastic.multiprocessing.api.PContext
   torch.distributed.elastic.multiprocessing.api.MultiprocessContext
   torch.distributed.elastic.multiprocessing.api.SubprocessContext
   (extendable)
"""

import os
import shutil
import sys
import tempfile
import textwrap
import time

from torch_npu.testing.common_distributed import skipIfUnsupportMultiNPU
from torch_npu.testing.testcase import run_tests, TestCase

import torch
from torch.distributed.elastic.multiprocessing import ProcessFailure, start_processes
from torch.distributed.elastic.multiprocessing.api import (
    DefaultLogsSpecs,
    MultiprocessContext,
    RunProcsResult,
    Std,
    SubprocessContext,
)


device_type = acc.type if (acc := torch.accelerator.current_accelerator()) else "cpu"


def _npu_worker(local_rank: int, fail: bool = False) -> float:
    torch.npu.set_device(local_rank)
    tensor = torch.arange(4, dtype=torch.float32).to(device_type) + local_rank
    result = tensor.sum().cpu().item()
    print(f"npu worker {local_rank} result {result}")
    if fail:
        raise RuntimeError(f"intentional npu worker failure on rank {local_rank}")
    return result


def _sleep_after_npu_init(local_rank: int, wait_time: int = 30) -> None:
    torch.npu.set_device(local_rank)
    torch.ones(1).to(device_type)
    time.sleep(wait_time)


class ElasticMultiprocessingApiTest(TestCase):
    def setUp(self):
        super().setUp()
        self.test_dir = tempfile.mkdtemp(prefix=f"{self.__class__.__name__}_")

    def tearDown(self):
        shutil.rmtree(self.test_dir)
        super().tearDown()

    def log_dir(self):
        return tempfile.mkdtemp(dir=self.test_dir)

    def assert_pids_noexist(self, pids: dict[int, int]):
        for local_rank, pid in pids.items():
            with self.assertRaises(
                OSError, msg=f"local_rank: {local_rank} pid: {pid} should not exist"
            ):
                os.kill(pid, 0)

    def assert_in_file(self, expected: list[str], filename: str) -> None:
        expected = [f"{line.rstrip()}\n" for line in expected]
        with open(filename) as fp:
            actual = fp.readlines()
            for line in expected:
                self.assertIn(line, actual)

    def make_binary_script(self) -> str:
        script_path = os.path.join(self.test_dir, "npu_binary_worker.py")
        script = """
import argparse

import torch
import torch_npu

device_type = acc.type if (acc := torch.accelerator.current_accelerator()) else "cpu"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-rank", type=int, required=True)
    args = parser.parse_args()

    torch.npu.set_device(args.local_rank)
    value = (
        torch.arange(3, dtype=torch.float32).to(device_type) + args.local_rank
    ).sum()
    print(f"npu binary {args.local_rank} result {value.cpu().item()}")


if __name__ == "__main__":
    main()
"""
        with open(script_path, "w") as fp:
            fp.write(textwrap.dedent(script))
        return script_path

    def test_runprocs_result_is_failed(self):
        success = RunProcsResult(return_values={0: "ok", 1: "ok"})
        self.assertFalse(success.is_failed())

        failure = ProcessFailure(
            local_rank=0, pid=998, exitcode=1, error_file="ignored.json"
        )
        failed = RunProcsResult(failures={0: failure})
        self.assertTrue(failed.is_failed())

    @skipIfUnsupportMultiNPU(2)
    def test_multiprocess_context_runs_npu_worker(self):
        pc = start_processes(
            name="npu_worker",
            entrypoint=_npu_worker,
            args={0: (0,), 1: (1,)},
            envs={0: {"LOCAL_RANK": "0"}, 1: {"LOCAL_RANK": "1"}},
            logs_specs=DefaultLogsSpecs(log_dir=self.log_dir(), redirects=Std.OUT),
            start_method="spawn",
        )

        self.assertIsInstance(pc, MultiprocessContext)
        results = pc.wait(period=0.1)

        self.assertIsNotNone(results)
        self.assertFalse(results.is_failed())
        self.assertEqual({0: 6.0, 1: 10.0}, results.return_values)
        self.assert_pids_noexist(pc.pids())
        self.assert_in_file(["npu worker 0 result 6.0"], results.stdouts[0])
        self.assert_in_file(["npu worker 1 result 10.0"], results.stdouts[1])
        self.assertTrue(pc._stderr_tail.stopped())
        self.assertTrue(pc._stdout_tail.stopped())

    @skipIfUnsupportMultiNPU(2)
    def test_multiprocess_context_collects_npu_worker_failure(self):
        pc = start_processes(
            name="npu_worker_failure",
            entrypoint=_npu_worker,
            args={0: (0, True), 1: (1, False)},
            envs={
                0: {"LOCAL_RANK": "0", "TORCHELASTIC_RUN_ID": "run_id"},
                1: {"LOCAL_RANK": "1", "TORCHELASTIC_RUN_ID": "run_id"},
            },
            logs_specs=DefaultLogsSpecs(log_dir=self.log_dir(), redirects=Std.ALL),
            start_method="spawn",
        )

        results = pc.wait(period=0.1)

        self.assertIsNotNone(results)
        self.assertTrue(results.is_failed())
        self.assertEqual(1, len(results.failures))
        self.assertFalse(results.return_values)
        failure = results.failures[0]
        failure_data = failure.error_file_data["message"]
        self.assertEqual(1, failure.exitcode)
        self.assertEqual(pc.pids()[0], failure.pid)
        self.assertIn("intentional npu worker failure", failure_data["message"])
        self.assertEqual(
            int(failure_data["extraInfo"]["timestamp"]), int(failure.timestamp)
        )
        self.assert_pids_noexist(pc.pids())
        self.assertTrue(pc._stderr_tail.stopped())
        self.assertTrue(pc._stdout_tail.stopped())

    @skipIfUnsupportMultiNPU(2)
    def test_pcontext_wait_timeout_and_close_after_npu_init(self):
        pc = start_processes(
            name="npu_sleep",
            entrypoint=_sleep_after_npu_init,
            args={0: (0, 30)},
            envs={0: {"LOCAL_RANK": "0"}},
            logs_specs=DefaultLogsSpecs(log_dir=self.log_dir()),
            start_method="spawn",
        )

        pids = pc.pids()
        self.assertIsNone(pc.wait(timeout=0.1, period=0.01))
        pc.close()

        self.assert_pids_noexist(pids)
        self.assertTrue(pc._stderr_tail.stopped())
        self.assertTrue(pc._stdout_tail.stopped())

    @skipIfUnsupportMultiNPU(2)
    def test_subprocess_context_runs_torch_npu_binary(self):
        script_path = self.make_binary_script()
        pc = start_processes(
            name="npu_binary",
            entrypoint=sys.executable,
            args={
                0: (script_path, "--local-rank", 0),
                1: (script_path, "--local-rank", 1),
            },
            envs={0: {"LOCAL_RANK": "0"}, 1: {"LOCAL_RANK": "1"}},
            logs_specs=DefaultLogsSpecs(log_dir=self.log_dir(), redirects=Std.OUT),
        )

        self.assertIsInstance(pc, SubprocessContext)
        results = pc.wait(period=0.1)

        self.assertIsNotNone(results)
        self.assertFalse(results.is_failed())
        self.assertEqual({0: None, 1: None}, results.return_values)
        self.assert_pids_noexist(pc.pids())
        self.assert_in_file(["npu binary 0 result 3.0"], results.stdouts[0])
        self.assert_in_file(["npu binary 1 result 6.0"], results.stdouts[1])
        self.assertTrue(pc._stderr_tail.stopped())
        self.assertTrue(pc._stdout_tail.stopped())


if __name__ == "__main__":
    run_tests()
