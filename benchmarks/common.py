#!/usr/bin/env python3
from __future__ import annotations

import argparse
import collections
import contextlib
import copy
import csv
import dataclasses
import functools
import importlib
import itertools
import logging
import os
import pathlib
import random
import shutil
import signal
import subprocess
import sys
import time
import warnings
from contextlib import contextmanager

from typing import Any, Callable, Mapping, NamedTuple, Optional, Tuple, Type
from unittest.mock import MagicMock

import numpy as np
import torch
import torch._dynamo
import torch._dynamo.utils
import torch.distributed
import torch.fx._pytree as fx_pytree
import torch.multiprocessing as mp
from scipy.stats import gmean, ttest_ind
from torch._dynamo.profiler import fx_insert_profiling, Profiler
from torch._dynamo.testing import dummy_fx_compile, format_speedup, same
from torch._dynamo.utils import clone_inputs, graph_break_reasons
from torch._functorch.aot_autograd import set_model_name
from torch._inductor import config as inductor_config
from torch._inductor.utils import fresh_inductor_cache
from torch._subclasses.fake_tensor import FakeTensorMode

from torch.utils import _pytree as pytree
from torch.utils._pytree import tree_map, tree_map_only

from tqdm.auto import tqdm

try:
    import torch_npu
    is_npu_available = torch_npu.npu.is_available()
    from npu_support import patch_model
    from profiler import NPUProfiler
except ImportError:
    # ignore the error if torch_npu is not installed
    is_npu_available = False
    from profiler import CUDAProfiler

from benchmark.userbenchmark.dynamo.dynamobench.common import (
    load_model_from_path, Stats, DummyGradScaler, cast_to_bf16, cast_to_fp16,
    cast_to_fp64, cast_to_fp32, maybe_fresh_cache, maybe_init_distributed,
)
log = logging.getLogger(__name__)

# We are primarily interested in TF32
torch.backends.cuda.matmul.allow_tf32 = True

# Suppress torch.profiler spam
os.environ["KINETO_LOG_LEVEL"] = "5"

current_name = ""
current_device = ""
current_batch_size = None
output_filename = None

MAX_DOWNLOAD_ATTEMPTS = 5


class PathManager:
    MAX_PATH_LENGTH = 4096
    MAX_FILE_NAME_LENGTH = 255
    DATA_FILE_AUTHORITY = 0o640
    DATA_DIR_AUTHORITY = 0o750

    @classmethod
    def check_path_owner_consistent(cls, path: str):
        if not os.path.exists(path):
            msg = f"The path does not exist: {path}"
            raise RuntimeError(msg)
        if os.stat(path).st_uid != os.getuid():
            warnings.warn(f"Warning: The {path} owner does not match the current user.")

    @classmethod
    def create_file_safety(cls, path: str):
        msg = f"Failed to create file: {path}"
        if os.path.islink(path):
            raise RuntimeError(msg)
        if os.path.exists(path):
            return
        try:
            path = os.path.realpath(path)
            os.close(os.open(path, os.O_WRONLY | os.O_CREAT, cls.DATA_FILE_AUTHORITY))
        except Exception as err:
            raise RuntimeError(msg) from err
        
    @classmethod
    def check_directory_path_readable(cls, path):
        cls.check_path_owner_consistent(path)
        if os.path.islink(path):
            msg = f"Invalid path is a soft chain: {path}"
            raise RuntimeError(msg)
        if not os.access(path, os.R_OK):
            msg = f"The path permission check failed: {path}"
            raise RuntimeError(msg)

    @classmethod
    def check_directory_path_writeable(cls, path):
        cls.check_path_owner_consistent(path)
        if os.path.islink(path):
            msg = f"Invalid path is a soft chain: {path}"
            raise RuntimeError(msg)
        if not os.access(path, os.W_OK):
            msg = f"The path permission check failed: {path}"
            raise RuntimeError(msg)

callbacks = []


def register_callback(callback):
    callbacks.append(callback)


def model_specified_by_path(path_and_class_str):
    return ":" in path_and_class_str



def output_csv(filename, headers, row):
    abspath = os.path.abspath(filename)
    if os.path.exists(filename):
        PathManager.check_directory_path_readable(abspath)
        with open(filename) as fd:
            lines = list(csv.reader(fd)) or [[]]
            if headers and len(headers) > len(lines[0]):
                # if prior results failed the header might not be filled in yet
                lines[0] = headers
            else:
                headers = lines[0]
    else:
        lines = [headers]
    lines.append([(f"{x:.6f}" if isinstance(x, float) else x) for x in row])
    PathManager.create_file_safety(abspath)
    PathManager.check_directory_path_writeable(abspath)
    with open(filename, "w") as fd:
        writer = csv.writer(fd, lineterminator="\n")
        for line in lines:
            writer.writerow(list(line) + ["0"] * (len(headers) - len(line)))


@functools.lru_cache(None)
def patch_torch_manual_seed():
    """Make torch manual seed deterministic. Helps with accuracy testing."""

    def deterministic_torch_manual_seed(*args, **kwargs):
        from torch._C import default_generator

        seed = 1337

        if not torch.cuda._is_in_bad_fork():
            torch.cuda.manual_seed_all(seed)
        if is_npu_available:
            torch_npu.npu.manual_seed_all(seed)
        return default_generator.manual_seed(seed)

    torch.manual_seed = deterministic_torch_manual_seed


def synchronize():
    pass


def reset_rng_state():
    torch.manual_seed(1337)
    random.seed(1337)
    np.random.seed(1337)


def get_dynamo_stats():
    # adding a helper to do subtraction on it
    return collections.Counter(
        {
            "calls_captured": torch._dynamo.utils.counters["stats"]["calls_captured"],
            "unique_graphs": torch._dynamo.utils.counters["stats"]["unique_graphs"],
            "graph_breaks": sum(torch._dynamo.utils.counters["graph_break"].values()),
            # NB: The plus removes zero counts
            "unique_graph_breaks": len(+torch._dynamo.utils.counters["graph_break"]),
        }
    )


class BenchmarkRunner:
    def __init__(self):
        self.model_iter_fn = None
        self.grad_scaler = DummyGradScaler()
        self.autocast = contextlib.nullcontext
        self.optimizer = None
        self._args = None

    def setup_amp(self):
        if self.args.only in self.fp32_only_models:
            return

        if self.args.amp and self.args.devices == ["cuda"]:
            # AMP training can lead to small loss values which can undeflow
            # gradient values returning in zero gradients. To solve this
            # problem, PyTorch introduces GradScaler. GradScaler is a stateful
            # structure, that scales the loss values to prevent underflow. Loss
            # values are big at the beginning of training (therefore not
            # requiring scaling), while loss value tends to be small as network
            # starts getting better (requiring scaling). GradScaler manages all
            # of this fine tuning, checking the gradients are turning to inf,
            # discarding such batches.

            # Since we are not running a long iteration, default value of
            # init_scale 65536 is going to turn all gradients to inf. Therefore,
            # we just use a init_scale of 2.0 for benchmarking purpose.

            # Disabling Gradscaler because
            #  1) Benchmark setup runs 2 iterations of fwd-bwd. So, not useful.
            #  2) Current setup shares grad_scaler for eager and dynamo model,
            #  which is bad as Gradscaler has state and can adjust the scaling
            #  factor between eager and dynamo run, making accuracy check
            #  harder.
            self.autocast = torch.cuda.amp.autocast
        elif (self.args.bfloat16 or self.args.amp) and self.args.devices == ["cpu"]:
            self.autocast = torch.cpu.amp.autocast
        elif self.args.amp and self.args.devices == ["npu"]:
            self.autocast = torch_npu.npu.amp.autocast

    def init_optimizer(self, name, device, params, learning_rate=0.01):
        if device == "cuda" and self.args.training:
            self.optimizer = torch.optim.SGD(params, lr=learning_rate, foreach=True)
        elif device == "npu" and self.args.training:
            # Currently, npu dynamo doesn't support foreach=True.
            # There may be changes here in the future.
            self.optimizer = torch.optim.SGD(params, lr=learning_rate, foreach=False)
        else:
            self.optimizer = None

    @property
    def args(self):
        return self._args

    @args.setter
    def args(self, args):
        self._args = args

    @property
    def skip_models(self):
        return set()

    @property
    def skip_models_for_cuda(self):
        return set()

    @property
    def slow_models(self):
        return set()

    @property
    def very_slow_models(self):
        return set()

    @property
    def non_deterministic_models(self):
        return set()

    @property
    def fp32_only_models(self):
        return set()

    @property
    def force_amp_for_fp16_bf16_models(self):
        return set()

    @property
    def failing_torchinductor_models(self):
        return set()

    def get_tolerance_and_cosine_flag(self, is_training, curr_device, name):
        raise NotImplementedError()
    
    def get_learning_rate(self, is_training, curr_device, name):
        raise NotImplementedError()

    @property
    def equal_nan(self):
        equal_nan = True
        if self.args.float32:
            equal_nan = False
        return equal_nan

    def iter_models(self, args):
        for model_name in self.iter_model_names(args):
            for device in args.devices:
                try:
                    yield self.load_model(
                        device,
                        model_name,
                        batch_size=args.batch_size,
                    )
                except NotImplementedError:
                    continue  # bad benchmark implementation

    def deepcopy_model(self, model):
        return copy.deepcopy(model)

    def cast_based_on_args(self, model, example_inputs):
        if self.args.float32 or self.args.only in self.fp32_only_models:
            if not self.args.float32:
                log.warning("Model %s supports float32 only", self.args.only)
            model, example_inputs = cast_to_fp32(model, example_inputs)
        elif self.args.float16:
            if self.args.only in self.force_amp_for_fp16_bf16_models:
                log.warning(
                    "Model %s does not support float16, running with amp instead",
                    self.args.only,
                )
                self.args.amp = True
                self.setup_amp()
            else:
                model, example_inputs = cast_to_fp16(model, example_inputs)
        elif self.args.bfloat16:
            if self.args.only in self.force_amp_for_fp16_bf16_models:
                log.warning(
                    "Model %s does not support bfloat16, running with amp instead",
                    self.args.only,
                )
                self.args.amp = True
                self.setup_amp()
            else:
                model, example_inputs = cast_to_bf16(model, example_inputs)

        return model, example_inputs

    def validate_model(self, model, example_inputs):
        """
        Runs the eager model with example inputs to ensure that eager passes.
        """
        model = self.deepcopy_model(model)
        example_inputs = clone_inputs(example_inputs)
        model, example_inputs = self.cast_based_on_args(model, example_inputs)
        try:
            self.model_iter_fn(model, example_inputs)
        except Exception as e:
            raise NotImplementedError("Eager model failed to run") from e

    def maybe_cast(self, model, example_inputs):
        model = self.deepcopy_model(model)
        example_inputs = clone_inputs(example_inputs)
        model, example_inputs = self.cast_based_on_args(model, example_inputs)
        return model, example_inputs

    def run_n_iterations(self, mod, inputs, run_mode=None):
        """
        运行N次迭代，支持三种运行模式

        Args:
            mod: 模型
            inputs: 输入数据
            run_mode: 运行模式
                - None: 基本模式，不打印loss，不打印timing
                    用于：确定性检查的双eager运行、精度测试的FP64参考生成
                - "eager_acc" / "compile_acc": 精度测试模式
                    打印loss（仅在accuracy且training时），不打印timing
                - "eager_perf" / "compile_perf": 性能测试模式
                    打印timing，启用profiling，不打印loss

        Returns:
            模型输出
        """
        n = self.args.iterations

        # ========== 模式1：基本模式 (run_mode=None) ==========
        if run_mode is None:
            # 不打印loss，不打印timing，不使用profiling
            for _ in range(n - 1):
                self.model_iter_fn(mod, inputs, collect_outputs=False)
            return self.model_iter_fn(mod, inputs, collect_outputs=True)

        # ========== 模式2：精度测试模式 (eager_acc / compile_acc) ==========
        if run_mode in ("eager_acc", "compile_acc"):
            # 打印loss（仅在accuracy且training时），不打印timing，不使用profiling
            print_loss = self.args.accuracy and self.args.training

            for i in range(n):
                output = self.model_iter_fn(mod, inputs, collect_outputs=True)

                if print_loss:
                    # 训练模式：打印每一步的loss
                    loss_val = self._extract_loss_from_output(output)
                    if loss_val is not None:
                        print(f"[{run_mode}] step: {i+1}/{n} loss: {loss_val:.6f}")
                    else:
                        print(f"[{run_mode}] step: {i+1}/{n} (loss not available)")
                elif i == n - 1:
                    # 推理模式或非accuracy模式：最后一步打印完成信息
                    print(f"[{run_mode}] completed {n} iterations")

            return output

        # ========== 模式3：性能测试模式 (eager_perf / compile_perf) ==========
        if run_mode in ("eager_perf", "compile_perf"):
            # 不打印loss，打印timing，使用profiling
            start_step = int(n * 0.3)
            end_step = min(int(n * 0.8) - 1, n - 1)

            step_times = []
            prof_output_dir = os.path.join(self.args.prof_output_path, run_mode)
            if is_npu_available:
                prof = NPUProfiler(
                    enable=self.args.enable_profiler,
                    warmup=10,
                    active=n,
                    save_path=prof_output_dir
                )
            else:
                prof = CUDAProfiler(
                    enable=self.args.enable_profiler,
                    warmup=10,
                    active=n,
                    save_path=prof_output_dir
                )

            prof.start()
            for i in range(n):
                start = time.perf_counter()
                output = self.model_iter_fn(mod, inputs, collect_outputs=(i == n - 1))
                synchronize()
                end = time.perf_counter()
                elapsed_ms = (end - start) * 1000
                prof.step()
                step_times.append(elapsed_ms)
                print(f"[{run_mode}] step: {i+1} step_time: {elapsed_ms} ms")
            prof.stop()

            # 计算并打印统计信息
            steps = step_times[start_step:end_step + 1]
            if steps:
                total_ms = sum(steps)
                avg_ms = total_ms / len(steps)
                print(f"[{run_mode}] summary [{start_step+1}-{end_step+1}] "
                      f"total steps time: {total_ms:.2f} ms, "
                      f"avg step time: {avg_ms:.2f} ms")

                # 保存timing信息供run_performance_test使用
                self._last_run_total_ms = total_ms
                self._last_run_avg_ms = avg_ms

            return output

        # ========== 未知模式 ==========
        raise ValueError(f"Unknown run_mode: {run_mode}")

    def _extract_loss_from_output(self, output):
        """
        Extract loss value from model output in training mode.

        In training mode, forward_and_backward_pass returns:
            collect_results(mod, pred, loss, cloned_inputs)

        Args:
            output: Model output from model_iter_fn

        Returns:
            Loss value as float, or None if not available
        """
        if output is None:
            return None

        # In training mode, collect_results returns a tuple with loss as first element
        if isinstance(output, (tuple, list)) and len(output) > 0:
            first_item = output[0]
            if isinstance(first_item, torch.Tensor):
                # Check if it's a scalar tensor (the loss)
                if first_item.numel() == 1:
                    return first_item.item()

        return None

    def _get_total_time(self):
        """Get total time from the last run_n_iterations call"""
        return getattr(self, '_last_run_total_ms', 0.0)

    def _get_avg_time(self):
        """Get average time from the last run_n_iterations call"""
        return getattr(self, '_last_run_avg_ms', 0.0)

    def optimizer_zero_grad(self, mod):
        if self.optimizer is not None:
            self.optimizer.zero_grad(True)
        else:
            mod.zero_grad(True)

    def optimizer_step(self):
        if self.optimizer is not None:
            self.optimizer.step()

    def deepcopy_and_maybe_ddp(self, model):
        model = self.deepcopy_model(model)
        if self.args.ddp:
            if not torch.distributed.is_available():
                raise AssertionError("Can't use DDP without a distributed enabled build")
            from torch.nn.parallel import DistributedDataParallel as DDP

            model = DDP(model, find_unused_parameters=True)
        return model

    def check_accuracy(
        self, name, model, example_inputs, optimize_ctx, tag
    ):
        """
        Checks accuracy.
        1) Collect the outputs with fp64 datatype. This is useful for error checking.
        2) Checks if eager itself has variations.
        """
        start_stats = get_dynamo_stats()
        lr = self.get_learning_rate(self.args.training, current_device, name)
        
        def record_status(accuracy_status, dynamo_start_stats):
            """
            Records the status in the csv file
            """
            if current_name in self.non_deterministic_models:
                if accuracy_status in (
                    "pass_accuracy",
                    "eager_two_runs_differ",
                    "fail_accuracy",
                ):
                    accuracy_status = "pass_accuracy"

            headers = ["dev", "name", "batch_size", "accuracy"]
            fields = [current_device, current_name, current_batch_size, accuracy_status]

            if tag is not None:
                headers.insert(3, "tag")
                fields.insert(3, tag)

            dynamo_stats = get_dynamo_stats()
            dynamo_stats.subtract(dynamo_start_stats)
            for k, v in dynamo_stats.items():
                headers.append(k)
                fields.append(v)

            output_csv(output_filename, headers, fields)
            return accuracy_status

        # Collect the fp64 reference outputs to be used later for accuracy checking.
        fp64_outputs = None
        try:
            model_fp64, inputs_fp64 = cast_to_fp64(
                self.deepcopy_and_maybe_ddp(model),
                clone_inputs(example_inputs),
            )
            self.init_optimizer(name, current_device, model_fp64.parameters(), lr)
            fp64_outputs = self.run_n_iterations(model_fp64, inputs_fp64)
            fp64_outputs = tree_map(
                lambda x: x.to(torch.float64)
                if isinstance(x, torch.Tensor) and x.is_floating_point()
                else x,
                fp64_outputs,
            )
        except Exception:
            log.warning(
                "fp64 golden ref were not generated for %s. Setting accuracy check to cosine",
                name,
            )
            self.args.cosine = True
            fp64_outputs = None

        tolerance, cos_similarity = self.get_tolerance_and_cosine_flag(
            self.args.training, current_device, name
        )

        # Cast the model to float16/float32 as necessary
        model, example_inputs = self.maybe_cast(model, example_inputs)
        accuracy_status = "pass_accuracy"


        with self.pick_grad(name, self.args.training):
            # Get results of native pytorch
            reset_rng_state()
            try:
                model_copy = self.deepcopy_and_maybe_ddp(model)
                self.init_optimizer(name, current_device, model_copy.parameters(), lr)
                correct_result = self.run_n_iterations(
                    model_copy, clone_inputs(example_inputs), "eager_acc"
                )
            except Exception as e:
                accuracy_status = (
                    "eager_1st_run_OOM"
                    if isinstance(e, torch.cuda.OutOfMemoryError)
                    else "eager_1st_run_fail"
                )
                log.exception(e)
                return record_status(accuracy_status, dynamo_start_stats=start_stats)

            # Run with Dynamo
            reset_rng_state()
            torch._dynamo.reset()
            try:
                model_copy = self.deepcopy_and_maybe_ddp(model)
                self.init_optimizer(name, current_device, model_copy.parameters(), lr)
                optimized_model = optimize_ctx(model_copy)
                new_result = self.run_n_iterations(optimized_model, example_inputs, "compile_acc")
            except Exception as e:
                log.exception(e)
                print(
                    "TorchDynamo optimized model failed to run because of following error"
                )
                accuracy_status = (
                    "OOM"
                    if isinstance(e, torch.cuda.OutOfMemoryError)
                    else "fail_to_run"
                )
                return record_status(accuracy_status, dynamo_start_stats=start_stats)

            try:
                if not same(
                    correct_result,
                    new_result,
                    fp64_outputs,
                    equal_nan=self.equal_nan,
                    cos_similarity=cos_similarity,
                    tol=tolerance,
                ):
                    is_same = False
            except Exception as e:
                # Sometimes torch.allclose may throw RuntimeError
                is_same = False

            if not is_same:
                accuracy_status = "fail_accuracy"
                return record_status(accuracy_status, dynamo_start_stats=start_stats)

        return record_status(accuracy_status, dynamo_start_stats=start_stats)

    def check_determinism(self, name, model, example_inputs, optimize_ctx, tag=None):
        """
        Checks if the model produces deterministic results across multiple eager runs.

        This is separate from accuracy checking - it only verifies that running
        the same model twice with identical inputs produces the same outputs.
        """
        start_stats = get_dynamo_stats()
        lr = self.get_learning_rate(self.args.training, current_device, name)

        def record_status(determinism_status, dynamo_start_stats):
            """Records the status in the csv file"""
            headers = ["dev", "name", "batch_size", "determinism"]
            fields = [current_device, current_name, current_batch_size, determinism_status]

            if tag is not None:
                headers.insert(3, "tag")
                fields.insert(3, tag)

            dynamo_stats = get_dynamo_stats()
            dynamo_stats.subtract(dynamo_start_stats)
            for k, v in dynamo_stats.items():
                headers.append(k)
                fields.append(v)

            output_csv(output_filename, headers, fields)
            return determinism_status

        # Cast model to target precision
        model, example_inputs = self.maybe_cast(model, example_inputs)

        with self.pick_grad(name, self.args.training):
            # First eager run (run_mode=None: 基本模式，不打印loss)
            reset_rng_state()
            try:
                model_copy = self.deepcopy_and_maybe_ddp(model)
                self.init_optimizer(name, current_device, model_copy.parameters(), lr)
                result1 = self.run_n_iterations(
                    model_copy, clone_inputs(example_inputs), None  # run_mode=None
                )
            except Exception as e:
                determinism_status = (
                    "eager_1st_run_OOM"
                    if isinstance(e, torch.cuda.OutOfMemoryError)
                    else "eager_1st_run_fail"
                )
                log.exception(e)
                return record_status(determinism_status, dynamo_start_stats=start_stats)

            # Second eager run (run_mode=None: 基本模式，不打印loss)
            reset_rng_state()
            try:
                model_copy = self.deepcopy_and_maybe_ddp(model)
                self.init_optimizer(name, current_device, model_copy.parameters(), lr)
                result2 = self.run_n_iterations(
                    model_copy, clone_inputs(example_inputs), None  # run_mode=None
                )
            except Exception as e:
                determinism_status = (
                    "eager_2nd_run_OOM"
                    if isinstance(e, torch.cuda.OutOfMemoryError)
                    else "eager_2nd_run_fail"
                )
                return record_status(determinism_status, dynamo_start_stats=start_stats)

            try:
                if not same(
                    result1,
                    result2,
                    fp64_ref=None,
                    cos_similarity=False,
                    tol=0,
                    equal_nan=self.equal_nan,
                ):
                    determinism_status = "fail_determinism"
                else:
                    determinism_status = "pass_determinism"
            except Exception as e:
                determinism_status = "fail_determinism"
                log.exception(e)

        return record_status(determinism_status, dynamo_start_stats=start_stats)

    def run_performance_test(self, name, model, example_inputs, optimize_ctx, tag=None):
        """
        Measures performance with profiling support.

        This focuses on timing and profiling, not accuracy.
        Uses run_mode="eager_perf" and "compile_perf" for timing measurement.

        Args:
            name: Model name
            model: Model instance
            example_inputs: Example inputs for the model
            optimize_ctx: Compilation context (e.g., torch.compile)
            tag: Optional tag for CSV output

        Returns:
            Status string
        """
        start_stats = get_dynamo_stats()
        lr = self.get_learning_rate(self.args.training, current_device, name)

        def record_csv(results_dict, dynamo_start_stats):
            """Records performance metrics to CSV"""
            headers = ["dev", "name", "batch_size", "mode", "total_time_ms", "avg_time_ms"]

            fields = [current_device, current_name, current_batch_size]

            dynamo_stats = get_dynamo_stats()
            dynamo_stats.subtract(dynamo_start_stats)
            for k, v in dynamo_stats.items():
                headers.append(k)
                fields.append(v)

            # Add results for each mode
            rows = []
            for mode, metrics in results_dict.items():
                row = fields + [mode, f"{metrics['total_ms']:.2f}", f"{metrics['avg_ms']:.2f}"]
                rows.append(row)

            # Add tag if present
            if tag is not None:
                headers.insert(3, "tag")
                for i in range(len(rows)):
                    rows[i].insert(3, tag)

            for row in rows:
                output_csv(output_filename, headers, row)

            return "performance_complete"

        # Cast model to target precision
        model, example_inputs = self.maybe_cast(model, example_inputs)

        results = {}

        with self.pick_grad(name, self.args.training):
            # Eager mode performance
            reset_rng_state()
            try:
                model_copy = self.deepcopy_and_maybe_ddp(model)
                self.init_optimizer(name, current_device, model_copy.parameters(), lr)
                self.run_n_iterations(model_copy, clone_inputs(example_inputs), "eager_perf")
                results["eager"] = {
                    "total_ms": self._get_total_time(),
                    "avg_ms": self._get_avg_time(),
                }
            except Exception as e:
                log.exception(e)
                return record_csv({"eager": {"total_ms": -1, "avg_ms": -1}}, start_stats)

            # Compiled mode performance
            reset_rng_state()
            torch._dynamo.reset()
            try:
                model_copy = self.deepcopy_and_maybe_ddp(model)
                self.init_optimizer(name, current_device, model_copy.parameters(), lr)
                optimized_model = optimize_ctx(model_copy)
                self.run_n_iterations(optimized_model, example_inputs, "compile_perf")
                results["compile"] = {
                    "total_ms": self._get_total_time(),
                    "avg_ms": self._get_avg_time(),
                }
            except Exception as e:
                log.exception(e)
                results["compile"] = {"total_ms": -1, "avg_ms": -1}

        return record_csv(results, start_stats)

    def run_one_model(
        self,
        name,
        model,
        example_inputs,
        optimize_ctx,
        tag=None,
    ):
        mode = "train" if self.args.training else "eval"
        msg = f"{current_device:4} {mode:5} {current_name:34} "
        if tag:
            msg += f" {tag:26}"
        print(msg, flush=True)

        start_stats = get_dynamo_stats()

        if self.args.accuracy:
            status = self.check_accuracy(
                name, model, example_inputs, optimize_ctx, tag
            )
            print(status)
        elif self.args.determinism:
            status = self.check_determinism(
                name, model, example_inputs, optimize_ctx, tag
            )
            print(status)
        elif self.args.performance:
            status = self.run_performance_test(name, model, example_inputs, optimize_ctx, tag)
            print(status)
        stats = get_dynamo_stats()
        stats.subtract(start_stats)

        if self.args.log_graph_breaks or self.args.print_graph_breaks:
            filename = f"{output_filename.rstrip('.csv')}_graph_breaks.csv"

            def add_double_quotes(x):
                # Delimiter because reason could have comma
                return f'"{x}"'

            for graph_break in graph_break_reasons:
                reason = add_double_quotes(graph_break.reason)
                user_stack = add_double_quotes(
                    ", ".join([str(x) for x in graph_break.user_stack])
                )
                output_csv(
                    filename,
                    ["model", "reason", "user_stack"],
                    [current_name, reason, user_stack],
                )

        if self.args.stats:
            Stats.print_summary()


def parse_args(args=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--devices", "--device", "-d", action="append", help="cpu or cuda"
    )
    parser.add_argument("--device-index", help="CUDA device index")
    parser.add_argument(
        "--repeat", "-n", type=int, default=30, help="number of timing runs"
    )
    iterations_per_run_help = """
        Run this may iterations for each time measurement. This is mainly used for
        XLA training. We want to run multiple iterations per measurement so the
        tracing and computation for different iteartions can overlap with each
        other. This makes sure we have an accurate xla baseline.
    """
    parser.add_argument(
        "--iterations-per-run", type=int, default=1, help=iterations_per_run_help
    )
    parser.add_argument(
        "--randomize-input",
        action="store_true",
        help="Whether to randomize the input values. Dimensions will be kept the same.",
    )
    parser.add_argument(
        "--nopython", action="store_true", help="Turn graph breaks into errors"
    )
    parser.add_argument(
        "--no-skip",
        action="store_true",
        help="run models that are in the global SKIP list",
    )
    parser.add_argument(
        "--batch-size", "--batch_size", type=int, help="batch size for benchmarking"
    )
    parser.add_argument(
        "--iterations", type=int, default=2, help="how many iterations to run"
    )
    parser.add_argument("--cosine", action="store_true", help="use cosine similarity")
    parser.add_argument(
        "--cpp-wrapper", action="store_true", help="turn on cpp/cuda wrapper codegen"
    )
    parser.add_argument(
        "--freezing", action="store_true", help="turn on freezing", default=False
    )
    parser.add_argument(
        "--only",
        help="""Run just one model from torchbench. Or
        specify the path and class name of the model in format like:
        --only=path:<MODEL_FILE_PATH>,class:<CLASS_NAME>

        Due to the fact that dynamo changes current working directory,
        the path should be an absolute path.

        The class should have a method get_example_inputs to return the inputs
        for the model. An example looks like
        ```
        class LinearModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(10, 10)

            def forward(self, x):
                return self.linear(x)

            def get_example_inputs(self):
                return (torch.randn(2, 10),)
        ```
    """,
    )
    parser.add_argument(
        "--multiprocess",
        action="store_true",
        help="Create n processes based on the number of devices (distributed use case).",
    )
    parser.add_argument(
        "--ddp",
        action="store_true",
        help="Wraps model in DDP before running it, and uses dynamo DDPOptmizer (graph breaks) by default.",
    )
    parser.add_argument(
        "--distributed-master-port",
        default="6789",
        help="Port to bind for for torch.distributed.  Use the default unless it's conflicting with another user",
    )
    parser.add_argument(
        "--dynamic-shapes",
        action="store_true",
        help="Runs a dynamic shapes version of the benchmark, if available.",
    )
    parser.add_argument(
        "--output",
        help="Overrides the output filename",
    )
    parser.add_argument(
        "--output-directory",
        help="Overrides the directory to place output files.",
    )
    parser.add_argument(
        "--baseline",
        help="Compare with a prior --output",
    )
    parser.add_argument(
        "--part",
        default=None,
        help="Specify the part of the model to run.",
    )
    parser.add_argument(
        "--export-profiler-trace",
        action="store_true",
        help="exports trace of kineto profiler",
    )
    parser.add_argument(
        "--profiler-trace-name",
        "--profiler_trace_name",
        help="Overwrites exported trace name",
    )
    parser.add_argument(
        "--tag", default=None, help="Specify a tag to be included in csv files."
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="print graph counter stats",
    )
    parser.add_argument(
        "--cold-start-latency",
        "--cold_start_latency",
        action="store_true",
        help="Use a fresh triton cachedir when running each model, to force cold-start compile.",
    )
    parser.add_argument(
        "--disable-cudagraphs",
        action="store_true",
        help="Disables cudagraphs for Inductor",
    )
    parser.add_argument(
        "--disable-split-reductions",
        action="store_true",
        help="Disables split reductions for Inductor",
    )
    parser.add_argument(
        "--disable-persistent-reductions",
        action="store_true",
        help="Disables split reductions for Inductor",
    )
    parser.add_argument(
        "--inductor-compile-mode",
        default=None,
        help="torch.compile mode argument for inductor runs.",
    )
    parser.add_argument(
        "--print-graph-breaks",
        action="store_true",
        help="Show a warning whenever graph break",
    )
    parser.add_argument(
        "--log-graph-breaks",
        action="store_true",
        help="log graph breaks in a file",
    )
    parser.add_argument(
        "--collect-outputs",
        action="store_true",
        help="""Whether to collect outputs for training. Set this to true if we
        want to verify the numerical correctness of graidents. But that may
        cause time measurement not accurate""",
    )

    parser.add_argument(
        "--timeout",
        type=int,
        default=2000,
        help="timeout (second) for benchmarking.",
    )

    parser.add_argument(
        "--enable-profiler",
        action="store_true",
        help="Enable profile for NPU and GPU."
    )

    parser.add_argument(
        "--prof-output-path",
        help="Overrides the profile output path",
        default="./profile"
    )

    group_prec = parser.add_mutually_exclusive_group()
    group_prec.add_argument("--float16", action="store_true", help="cast model to fp16")
    group_prec.add_argument(
        "--bfloat16", action="store_true", help="cast model to bf16"
    )
    group_prec.add_argument("--float32", action="store_true", help="cast model to fp32")
    group_prec.add_argument(
        "--amp", action="store_true", help="use automatic mixed precision"
    )

    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--inductor",
        action="store_true",
        help="Measure speedup with TorchInductor",
    )
    group.add_argument(
        "--backend",
        choices=torch._dynamo.list_backends(exclude_tags=None),
        help="measure speedup with a given backend",
    )

    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument(
        "--accuracy",
        action="store_true",
        help="Checks accuracy with small batch size and eval mode",
    )
    mode_group.add_argument(
        "--determinism",
        action="store_true",
        help="Checks if model produces deterministic results across multiple eager runs",
    )
    mode_group.add_argument(
        "--performance",
        action="store_true",
        help="Measures performance speedup with profiling support",
    )
    run_mode_group = parser.add_mutually_exclusive_group(required=True)
    run_mode_group.add_argument(
        "--training",
        action="store_true",
        help="Performs training",
    )
    run_mode_group.add_argument(
        "--inference", action="store_true", help="Performs inference"
    )
    return parser.parse_args(args)


def process_entry(rank, runner, original_dir, args):
    args.rank = rank
    with maybe_init_distributed(
        args.use_distributed,
        rank=rank,
        world_size=args.world_size,
        port=args.distributed_master_port,
    ):
        return maybe_fresh_cache(
            run, (args.cold_start_latency and args.only)
        )(runner, args, original_dir)


def main(runner, original_dir=None):
    if original_dir:
        os.chdir(original_dir)
    args = parse_args()
    if args.baseline:
        args.baseline = os.path.abspath(args.baseline)

    if is_npu_available and args.only:
        patch_model(args.only)

    args.use_distributed = (args.ddp) and args.only
    if args.multiprocess:
        # NB: Do NOT query device count before CUDA initialization; we're
        # going to overwrite CUDA_VISIBLE_DEVICES and this will result in
        device_count = torch.cuda.device_count()
        if device_count <= 1:
            log.warning(
                "The use multiprocess flag is set but there are <= 1 devices available."
            )
        # multiprocess path
        args.world_size = device_count
        mp.spawn(process_entry, args=(runner, original_dir, args), nprocs=device_count)
    else:
        # single process path just uses the main process
        args.world_size = 1
        process_entry(0, runner, original_dir, args)


def run(runner, args, original_dir=None):
    # Pass the parsed args object to benchmark runner object
    runner.args = args

    if args.inductor:
        if args.backend is not None:
            raise AssertionError
        args.backend = "inductor"
    if args.ddp:
        # but just to measure impact on singlenode of performing graph-breaks.
        # Left it as a follow up to keep this PR isolated.
        if not args.accuracy:
            raise AssertionError("DDP benchmark is currently only hooked up to --accuracy bench")
        if not args.training:
            raise AssertionError("DDP benchmark requires --training mode")
    if args.accuracy:
        # Use small batch size. We use >1 batch size to ensure we test
        # batch_norm type of operators that work on batch dims.
        if args.batch_size is None:
            if runner.suite_name == "huggingface":
                args.batch_size = 1
            elif runner.suite_name == "torchbench":
                args.batch_size = 4
            else:
                # Larger batch size of TIMM models to have stable batch_norm
                if runner.suite_name != "timm_models":
                    raise AssertionError
                args.batch_size = 8

        # Remove sources of randomness
        inductor_config.fallback_random = True
        if args.only is not None and args.only not in {
            "alexnet",
            "Background_Matting",
            "pytorch_CycleGAN_and_pix2pix",
            "pytorch_unet",
            "Super_SloMo",
            "vgg16",
            "Wav2Vec2ForCTC",
            "Wav2Vec2ForPreTraining",
            "sam",
        }:
            # some of the models do not support use_deterministic_algorithms
            torch.use_deterministic_algorithms(True)
        else:
            log.warning("Currently, all models keep deterministic open on npu. "
                        "But on gpu, this model does not support use_deterministic_algorithms. "
                        "Please check it to prevent bugs.")
            torch.use_deterministic_algorithms(True)

        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False

        # Remove randomeness when torch manual seed is called
        patch_torch_manual_seed()

        # Some models e.g. yolov3 assert batch size on n_gpus
        if "CUDA_VISIBLE_DEVICES" not in os.environ:
            args.device_index = "0"

    if args.device_index is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.device_index

    def __check_if_transfer_to_npu():
        return torch.cuda.is_available == is_npu_available

    if not args.devices:
        if torch.cuda.is_available():
            if __check_if_transfer_to_npu():
                args.devices = ["npu"]
            else:
                args.devices = ["cuda"]
        elif is_npu_available:
            args.devices = ["npu"]
        else:
            log.warning("torch.cuda.is_available() == False, using CPU")
            args.devices = ["cpu"]

    if args.devices != ["cpu"] and torch.cuda.is_available():
        global synchronize
        synchronize = torch.cuda.synchronize
    elif is_npu_available:
        synchronize = torch_npu.npu.synchronize

    if (
        args.devices == ["cuda"]
        and torch.cuda.get_device_properties(0).total_memory < 25 * 2**30
    ):
        # OOM errors on an RTX 3090 with 24gb RAM
        runner.skip_models.update(
            {
                # torchbench
                "hf_Longformer",
                "timm_nfnet",
                "timm_efficientdet",
            }
        )
        if args.training:
            runner.skip_models.add("hf_T5")

    if args.print_graph_breaks:
        torch._dynamo.config.print_graph_breaks = True

    if args.training:
        runner.model_iter_fn = runner.forward_and_backward_pass
    else:
        runner.model_iter_fn = runner.forward_pass

    if args.devices == ["cpu"]:
        runner.skip_models.update(runner.very_slow_models)

    if args.no_skip:
        runner.skip_models.clear()

    global current_name, current_device, current_batch_size, output_filename
    optimize_ctx = contextlib.nullcontext()

    # 使用统一的配置函数
    optimize_ctx = configure_compile_options(args)
    # 设置output_filename
    if args.inductor:
        output_filename = "inductor.csv"
    elif args.backend:
        if args.accuracy:
            output_filename = f"accuracy_{args.backend}.csv"
        elif args.determinism:
            output_filename = f"determinism_{args.backend}.csv"
        elif args.performance:
            output_filename = f"performance_{args.backend}.csv"
        else:
            output_filename = None
    else:
        output_filename = None

    runner.setup_amp()

    if args.output:
        output_filename = args.output

    if output_filename:
        if args.output_directory:
            output_filename = os.path.join(args.output_directory, output_filename)
        else:
            output_filename = os.path.join(
                # pytorch use torch._dynamo.config.base_dir originally, 
                # but the generated file will be saved under directory where pytorch was installed,
                # change the default output saved directory.
                os.path.dirname(os.path.abspath(__file__)), output_filename
            )

    if args.export_profiler_trace:
        if args.profiler_trace_name is None:
            if args.backend:
                args.profiler_trace_name = args.backend
            elif args.inductor:
                args.profiler_trace_name = "inductor"
            else:
                args.profiler_trace_name = "profile"
        else:
            args.profiler_trace_name = args.profiler_trace_name

    if args.only:
        # use aclnn by default, otherwise compared with aclop
        if os.environ.get("USE_ACLOP", "0").upper() in ["1", "ON"]:
            torch_npu.npu.set_compile_mode(jit_compile=True)

        model_name = args.only
        for device in args.devices:
            batch_size = args.batch_size
            if model_specified_by_path(args.only):
                model, example_inputs = load_model_from_path(args.only)
                name = model.__class__.__name__
                model = model.to(device=device)
                example_inputs = tree_map_only(
                    torch.Tensor, lambda x: x.to(device=device), example_inputs
                )
            else:
                try:
                    with tqdm(desc="loading model"):
                        if args.part:
                            (
                                device,
                                name,
                                model,
                                example_inputs,
                                batch_size,
                            ) = runner.load_model(
                                device,
                                model_name,
                                batch_size=batch_size,
                                part=args.part,
                            )
                        else:
                            (
                                device,
                                name,
                                model,
                                example_inputs,
                                batch_size,
                            ) = runner.load_model(
                                device, model_name, batch_size=batch_size
                            )
                except NotImplementedError as e:
                    print(e)
                    import traceback

                    print(traceback.format_exc())
                    logging.warning("%s failed to load", args.only)
                    continue  # bad benchmark implementation

            current_name = name
            current_device = device
            current_batch_size = batch_size
            set_model_name(name)

            # Look for stuff that looks like batch size, and mark it dynamic.
            # Better integration would integrate directly with benchmark suite
            # but cannot conveniently do this
            # NB: This must be done late enough so that we don't do more
            # conversions on the inputs
            model, example_inputs = runner.cast_based_on_args(model, example_inputs)
            runner.run_one_model(
                name,
                model,
                example_inputs,
                optimize_ctx,
                tag=args.tag,
            )
        # exec callback functions registered in npu_support.py
        for fn in callbacks:
            fn()
    else:
        if output_filename and os.path.exists(output_filename):
            os.unlink(output_filename)
        if original_dir:
            os.chdir(original_dir)
        model_names = list(runner.iter_model_names(args))
        nmodels = len(model_names)
        for i, name in enumerate(model_names):
            current_name = name
            placeholder_batch_size = 0
            print(f"Running model {i+1}/{nmodels}", flush=True)

            def write_csv(status, name=name, placeholder_batch_size=placeholder_batch_size):
                if args.accuracy:
                    headers = ["dev", "name", "batch_size", "accuracy"]
                    rows = [
                        [device, name, placeholder_batch_size, status]
                        for device in args.devices
                    ]
                elif args.determinism:
                    headers = ["dev", "name", "batch_size", "determinism"]
                    rows = [
                        [device, name, placeholder_batch_size, status]
                        for device in args.devices
                    ]
                elif args.performance:
                    headers = ["dev", "name", "batch_size", "performance_status"]
                    rows = [
                        [device, name, placeholder_batch_size, status]
                        for device in args.devices
                    ]
                else:
                    # 不应该到达这里
                    headers = []
                    rows = []

                for row in rows:
                    output_csv(output_filename, headers, row)

            try:
                subprocess.check_call(
                    [sys.executable] + sys.argv + [f"--only={name}"], timeout=args.timeout
                )
            except subprocess.TimeoutExpired:
                print("TIMEOUT", file=sys.stderr)
                write_csv("timeout")
            except subprocess.SubprocessError:
                print("ERROR", file=sys.stderr)
                write_csv("infra_error")


def configure_compile_options(args):
    """
    统一配置Backend和Dynamic Shape编译选项

    Args:
        args: 命令行参数对象

    Returns:
        optimize_ctx: 编译上下文函数
    """
    # Backend配置
    backend = None
    mode = None
    if args.inductor:
        backend = "inductor"
        mode = args.inductor_compile_mode
    elif args.backend:
        backend = args.backend
    else:
        backend = None

    # Dynamic shape配置
    dynamic = None
    if args.dynamic_shapes:
        dynamic = True

    # 创建统一的编译上下文
    if backend:
        compile_kwargs = {
            "backend": backend,
            "fullgraph": args.nopython,
            "dynamic": dynamic,  # PyTorch官方API
        }
        if mode is not None:
            compile_kwargs["mode"] = mode
        optimize_ctx = functools.partial(torch.compile, **compile_kwargs)
    else:
        optimize_ctx = contextlib.nullcontext()

    return optimize_ctx


if __name__ == "__main__":
    raise RuntimeError(
        f"You shouldn't run {sys.argv[0]} directly, instead try torchbench.py"
    )
