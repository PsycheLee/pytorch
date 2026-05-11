import logging
import os
import re
from pathlib import Path
import torch_npu
from .strategy import (
    TestFileStrategy,
    CopyOptStrategy,
    OpStrategy,
    DirectoryMappingStrategy,
    CoreTestStrategy
)
from .constants import (
    BASE_DIR, TEST_DIR, SLOW_TEST_BLOCKLIST, INCLUDE_FILES
)
from .class_splitter import SLOW_FILE_THRESHOLD, split_slow_file_by_class

logger = logging.getLogger(__name__)


def get_test_torch_version_path():
    torch_npu_version = torch_npu.__version__
    version_list = torch_npu_version.split('.')
    if len(version_list) > 2:
        return f'test_v{version_list[0]}r{version_list[1]}_ops'
    else:
        raise RuntimeError("Invalid torch_npu version.")


class TestMgr:
    def __init__(self):
        self.modify_files = []
        self.test_files = {
            'ut_files': [],
            'op_ut_files': []
        }

    def load(self, modify_files, world_size):
        with open(modify_files) as f:
            for line in f:
                if world_size != 0 and ("test/_inductor/" in line):
                    continue
                line = line.strip()
                self.modify_files.append(line)

    def analyze(self):
        for modify_file in self.modify_files:
            self.test_files['ut_files'] += TestFileStrategy().identify(modify_file)
            self.test_files['ut_files'] += CopyOptStrategy().identify(modify_file)
            self.test_files['ut_files'] += OpStrategy().identify(modify_file)
            self.test_files['ut_files'] += DirectoryMappingStrategy().identify(modify_file)
            self.test_files['op_ut_files'] += OpStrategy().identify(modify_file)
            self.test_files['ut_files'] += CoreTestStrategy().identify(modify_file)
        unique_files = sorted(set(self.test_files['ut_files']))

        exist_ut_file = [
            changed_file
            for changed_file in unique_files
            if Path(changed_file).exists()
        ]
        self.test_files['ut_files'] = exist_ut_file
        self.exclude_test_files(slow_files=SLOW_TEST_BLOCKLIST)

    def load_core_ut(self):
        self.test_files['ut_files'] += [str(i) for i in (BASE_DIR / 'test/npu').rglob('test_*.py')]

    def load_distributed_ut(self):
        self.test_files['ut_files'] += [str(i) for i in (BASE_DIR / 'test/distributed').rglob('test_*.py')]

    def load_inductor_ut(self):
        self.test_files['ut_files'] += [str(i) for i in (BASE_DIR / 'test/_inductor').rglob('test_*.py')]

    def load_op_plugin_ut(self):
        if not os.path.exists(BASE_DIR / 'third_party/op-plugin/test'):
            raise Exception("The path of op-plugin did not exist, check whether it had been pulled.")
        version_path = get_test_torch_version_path()
        file_hash = {}
        for file_path in (BASE_DIR / 'third_party/op-plugin/test').rglob('test_*.py'):
            if str(file_path.parts[-2]) in [version_path, "test_custom_ops", "test_base_ops"]:
                file_name = str(file_path.name)
                if file_name in file_hash:
                    if str(file_path.parts[-2]) == version_path:
                        self.test_files['ut_files'].remove(file_hash[file_name])
                        file_hash[file_name] = str(file_path)
                        self.test_files['ut_files'].append(str(file_path))
                else:
                    file_hash[file_name] = str(file_path)
                    self.test_files['ut_files'].append(str(file_path))

    def load_all_ut(self, include_distributed_case=False, include_op_plugin_case=False):
        all_files = [str(i) for i in (BASE_DIR / 'test').rglob('test_*.py') if 'distributed' not in str(i)]
        self.test_files['ut_files'] = all_files
        if include_distributed_case:
            self.load_distributed_ut()
        if include_op_plugin_case:
            self.load_op_plugin_ut()

    def split_test_files(self, rank, world_size, timing_manager=None, enable_class_split=False):
        """
        将测试文件列表按容器数量分组，分配给指定 rank 的容器。

        Args:
            rank:              当前容器编号（从 1 开始）
            world_size:        容器总数
            timing_manager:    耗时数据库管理器，非 None 时启用 Bin-Packing 负载均衡（方案A/B）；
                               为 None 时退回原始 Round-Robin 分配（向后兼容）
            enable_class_split: 是否对慢文件启用类级拆分（方案B），需 timing_manager 同时非 None
        """
        if rank > world_size:
            raise Exception(f'rank {rank} is greater than world_size {world_size}')

        def ordered_split(files, start, step):
            # 原始 Round-Robin：按文件名字典序轮询（向后兼容路径）
            return sorted(files)[start::step] if files else []

        def timing_balanced_split(files, target_rank, n_workers, timing_mgr, do_class_split):
            """
            贪心 Bin-Packing 分配：按估算耗时降序，将每个调度单元分配到当前负载最轻的容器。

            当 do_class_split=True 时，预先对估算耗时超过 SLOW_FILE_THRESHOLD 的文件
            做类级拆分，将每个测试类作为独立调度单元参与装箱，打破单文件耗时瓶颈。

            Args:
                files:        待分配的测试文件路径列表
                target_rank:  当前容器编号（从 1 开始）
                n_workers:    容器总数
                timing_mgr:   耗时数据库管理器
                do_class_split: 是否启用慢文件类级拆分

            Returns:
                分配给 target_rank 容器的调度单元列表
            """
            if not files or n_workers <= 0:
                return []

            # 构建调度单元列表（文件级或类级）
            units = []
            for f in files:
                est = timing_mgr.get_estimated_time(f)
                if do_class_split:
                    # 对慢文件尝试类级拆分；解析失败自动降级为文件级
                    expanded = split_slow_file_by_class(f, est, SLOW_FILE_THRESHOLD)
                    if len(expanded) > 1:
                        # 类级单元：均分文件估算耗时（简单均分，足够 Bin-Packing 决策使用）
                        per_class_time = est / len(expanded)
                        for unit in expanded:
                            units.append((unit, per_class_time))
                    else:
                        units.append((f, est))
                else:
                    units.append((f, est))

            # 按估算耗时降序排列（先放大件，Bin-Packing 效果更好）
            units.sort(key=lambda x: x[1], reverse=True)

            buckets = [[] for _ in range(n_workers)]
            bucket_times = [0.0] * n_workers

            for unit, est_time in units:
                min_idx = bucket_times.index(min(bucket_times))
                buckets[min_idx].append(unit)
                bucket_times[min_idx] += est_time

            # 正确性断言：所有文件恰好分配一次，无遗漏无重复
            total_assigned = sum(len(b) for b in buckets)
            if total_assigned != len(units):
                raise RuntimeError(
                    "Bin-Packing 分配异常：输入 {} 个单元，分配后共 {} 个，"
                    "存在遗漏或重复".format(len(units), total_assigned)
                )

            result = buckets[target_rank - 1]
            logger.info(
                "Bin-Packing 分配: rank=%d/%d, 分配 %d 个单元, 预估总耗时 %.1f s "
                "（各容器负载: %s）",
                target_rank, n_workers, len(result), bucket_times[target_rank - 1],
                [round(t, 1) for t in bucket_times]
            )
            return result

        if timing_manager is not None:
            # 方案A/B：时间感知的 Bin-Packing 负载均衡
            try:
                self.test_files['ut_files'] = timing_balanced_split(
                    self.test_files['ut_files'], rank, world_size,
                    timing_manager, enable_class_split
                )
                # op_ut_files 数量少，保持 Round-Robin 即可
                self.test_files['op_ut_files'] = ordered_split(
                    self.test_files['op_ut_files'], rank - 1, world_size
                )
            except Exception as exc:
                # Bin-Packing 异常时降级为 Round-Robin，保证 CI 不中断
                logger.error(
                    "Bin-Packing 分配异常，降级为 Round-Robin（原因：%s）", exc
                )
                self.test_files['ut_files'] = ordered_split(
                    self.test_files['ut_files'], rank - 1, world_size
                )
                self.test_files['op_ut_files'] = ordered_split(
                    self.test_files['op_ut_files'], rank - 1, world_size
                )
        else:
            # 原始 Round-Robin 分配（向后兼容，无 timing_manager 时行为不变）
            # node rank starts from 1
            self.test_files['ut_files'] = ordered_split(self.test_files['ut_files'], rank - 1, world_size)
            self.test_files['op_ut_files'] = ordered_split(self.test_files['op_ut_files'], rank - 1, world_size)

    def exclude_test_files(self, slow_files=None, not_run_files=None, mode="slow_test"):
        """
        Args:
            slow_files: slow test files.
            not_run_files: not_run_directly test files.
            mode: "slow_test" or "not_run_directly". Default: "slow_test".

        Returns:
        """
        def remove_test_files(key):
            block_list = not_run_files.keys() if mode == "not_run_directly" else slow_files
            for test_name in block_list:
                test_files_copy = self.test_files.get(key, [])[:]
                for test_file in test_files_copy:
                    is_remove = False
                    if mode == "slow_test" and test_name + ".py" in test_file:
                        print(f'Excluding slow test: {test_name}')
                        is_remove = True
                    if mode == "not_run_directly":
                        # remove not run directly files
                        is_folder_in = not test_name.endswith(".py") and "/" + test_name + "/" in test_file
                        is_file_in = test_name.endswith(".py") and test_name in test_file
                        if is_folder_in or is_file_in:
                            if test_name in ["jit"] and re.search("|".join(INCLUDE_FILES), test_file):
                                continue
                            is_remove = True
                            # add instead file
                            instead_files.add(str(TEST_DIR.joinpath(not_run_files[test_name])))
                    if is_remove:
                        test_files = self.test_files.get(key, [])
                        if test_file in test_files:
                            test_files.remove(test_file)

        for test_files_key in self.test_files.keys():
            instead_files = set()
            remove_test_files(test_files_key)
            for instead_file in instead_files:
                if instead_file not in self.test_files[test_files_key]:
                    self.test_files[test_files_key].append(instead_file)

    def get_test_files(self):
        return self.test_files

    def print_modify_files(self):
        print("modify files:")
        for modify_file in self.modify_files:
            print(modify_file)

    def print_ut_files(self):
        print("ut files:")
        for ut_file in self.test_files.get('ut_files', []):
            print(ut_file)

    def print_op_ut_files(self):
        print("op ut files:")
        for op_ut_file in self.test_files.get('op_ut_files', []):
            print(op_ut_file)
