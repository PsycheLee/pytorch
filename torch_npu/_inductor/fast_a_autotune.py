import bisect
import copy
import math
import heapq
import os
from typing import Optional, Callable, List
import time
import logging
from queue import Queue
import threading
import re
import dataclasses
import functools
import itertools

import scipy
import numpy as np
import triton
import torch
from torch._inductor.runtime.triton_heuristics import (
    CachingAutotuner,
    Config,
    unique_configs,
    _dump_launch_params,
)
from torch._inductor.triton_bundler import TritonBundler
from torch._inductor.runtime.runtime_utils import triton_hash_to_path_key
from torch._inductor import config

try:
    import torch.autograd.profiler as autograd_profiler
except ImportError:
    autograd_profiler = None

from .config import log
from .npu_triton_heuristics import NPUCachingAutotuner
from . import config as npu_config
from .codegen.triton_utils import get_byte_per_numel


class FastASetting:
    def __init__(self):
        self.fast_a_on = os.environ.get('AUTOTUNERTYPE', "0") == 'fastAAutoTuner'
        # [废弃] self.tile_gen_all_on = os.getenv("TILE_GEN_ALL_ON", "0") == "1"
        self.use_tile_exp = os.getenv("USE_TILE_EXP", "0") == "1"
        self.times_for_triton_op = int(os.getenv("TRITON_OP_TIMES", "1"))

        self.step_minimize = os.getenv("TILEGEN_STEP_MINIMIZE", "0") == "1"
        self.skip_r_sub_block = os.getenv("SKIP_R_SUB", "0") == "1"

        self.FastA_Method_Lib = ["Model", "SampleStack", "MultiTest", "Expert", "FullConfigs"]
        self.autotune_method = os.getenv("AUTOTUNE_METHOD", "SampleStack")
        if self.autotune_method not in self.FastA_Method_Lib:
            log.warning(f'[fastA setting] no {self.autotune_method}, use SampleStack method instead')
            self.autotune_method = 'SampleStack'
        self.profiling_clear_L2 = False

        # 超参数集合
        # for bucket
        self.bucket_max_config_num = 10

        # for sample stack
        self.tolerance_rate = 0.05  # both for model
        self.max_tolerance = float('inf')
        self.bucket_max_find_times = 2
        self.autotuner_max_find_times = 3

        # for prob compare
        self.p_threshold = 0.3

        # for expert
        self.expert_min_bucket_num = 5
        self.expert_min_config_num = 100

        self.kernel_no_fastA = []

        if self.fast_a_on:
            log.info(f'[fastA setting] fastA autotuner online, the tile gen all will be the same')
            log.info(f'[fastA setting] use tiling generation expert: {self.use_tile_exp}')
            log.info(f'[fastA setting] tiling step minimize: {self.step_minimize}')
            if self.skip_r_sub_block:
                log.info(f'[fastA setting] ignore R axis sub_block tiling')
            else:
                log.info(f'[fastA setting] process R axis sub_block tiling')
            log.info(f'[fastA setting] profiling clear L2: {self.profiling_clear_L2}')

            log.info(f'[fastA setting] fastA autotune method: {self.autotune_method}')

            if self.autotune_method == 'SampleStack':
                log.info(f'[fastA setting] bucket_max_find_times: {self.bucket_max_find_times}')
                log.info(f'[fastA setting] autotuner_max_find_times: {self.autotuner_max_find_times}')

            if self.autotune_method == 'Expert':
                fast_a_log_message(content='expert_min_bucket_num is {}'.format(self.expert_min_bucket_num),
                                   tag='setting')
                fast_a_log_message(content='expert_min_config_num is {}'.format(self.expert_min_config_num),
                                   tag='setting')

            if len(self.kernel_no_fastA) > 0:
                log.info(f'[fastA setting] fastA ignores kernel: {self.kernel_no_fastA}')
        else:
            log.info(f'[fastA setting] fastA autotune off')

    def is_in_kernel_black_list(self, kernel_name):
        for name in self.kernel_no_fastA:
            if name in kernel_name:
                return True
        return False


FASTA_SETTING = FastASetting()


def get_ub_size():
    if '910b' in npu_config.target.arch.lower():
        # 说明是A2
        return 192
    else:
        return 256


def fast_a_log_message(content, tag='autotuner', level='info'):
    full_content = '[fastA {}]'.format(tag) + content
    if level == 'debug':
        log.debug(full_content)
    elif level == 'info':
        log.info(full_content)
    elif level == 'warning':
        log.warning(full_content)
    elif level == 'error':
        log.error(full_content)




class FastAConfig(Config):
    def __init__(self, kwargs, num_warps=4, num_stages=2, num_ctas=1, num_buffers_warp_spec=0, num_consumer_groups=0,
                 reg_dec_producer=0, reg_inc_consumer=0, maxnreg=None, pre_hook=None):
        super().__init__(kwargs, num_warps, num_stages, num_ctas, num_buffers_warp_spec, num_consumer_groups,
                         reg_dec_producer, reg_inc_consumer, maxnreg, pre_hook)
        self.num_vector_core = None
        self.ub_size = None
        self.ub_usage = None
        self.core_num = None
        self.core_usage = None
        self.from_expert = False  # 专家经验

    def add_core_ub_info(self, num_vector_core, ub_size, ub_usage, core_num):
        self.num_vector_core = num_vector_core
        self.ub_size = ub_size
        self.ub_usage = ub_usage
        self.core_num = core_num
        self.core_usage = self.core_num / self.num_vector_core

    def get_config_info(self):
        return "config: {}, core num {}, UB usage ratio {:.5f}, from expert {}".format(
            self.kwargs, self.core_num, self.ub_usage, self.from_expert)


class TileConfig:
    def __init__(self):
        self.blocks: List[int] = []
        self.sub_blocks: List[int] = []
        self.core_num: int = 0
        self.ub: int = 0

    def cal_vector_core_num(self, origin_numels, split_axis_set):
        grids = []
        for axis in split_axis_set:
            numel = origin_numels[axis]
            block_size = self.blocks[axis]
            programs = (numel + block_size - 1) // block_size
            grids.append(programs)
        self.core_num = functools.reduce(lambda x, y: x * y, grids) if grids else 1

    def cal_ub_size(self, tiling_axis_set):
        total_numel = 1
        for axis in tiling_axis_set:
            total_numel = total_numel * self.sub_blocks[axis]
        self.ub = total_numel

    def generate_base_config(self, block_name, sub_block_name, split_axis_set, tiling_axis_set, deal_function=None):
        cfg = {}

        def default_deal_function(x):
            return x

        if deal_function is None:
            deal_function = default_deal_function
        for axis in split_axis_set:
            cfg[block_name[axis]] = self.blocks[axis]
        for axis in tiling_axis_set:
            cfg[sub_block_name[axis]] = deal_function(self.sub_blocks[axis])
        return cfg


def calc_total_programs_by_config(self, this_config):
    grids = []
    for axis in self.split_axis:
        numel = self.numels[axis]
        block_size = this_config[self.block_name[axis]]
        programs = (numel + block_size - 1) // block_size
        grids.append(programs)
    total_programs = functools.reduce(lambda x, y: x * y, grids) if grids else 1
    return total_programs


def _descend_split_tiling(self):
    # [待办] 如何读取卡的UB大小
    max_ub_size_byte = get_ub_size() * 1024  # A2:192kb A5:256kb
    self.max_ub_size_numel = max_ub_size_byte // self.dtype_bytes // FASTA_SETTING.times_for_triton_op
    self.num_vector_core = npu_config.num_vector_core
    self.aligned_numel_num = 32 // self.dtype_bytes  # step size need to adjust

    if len(self.split_axis) == 1 and len(self.tiling_axis) == 1:
        origin_core_num_stop_times = 2  # stop_core_num=self.num_vector_core // origin_core_num_stop_times
        min_stop_ub_ration = self.aligned_numel_num / self.max_ub_size_numel
    else:
        origin_core_num_stop_times = self.num_vector_core
        min_stop_ub_ration = self.aligned_numel_num / self.max_ub_size_numel
    min_avg_core_config_num = 3

    if FASTA_SETTING.use_tile_exp:
        # 获取专家经验
        self.old_descend_split_tiling()
        self.expert_configs = copy.deepcopy(self.configs)
        self.configs.clear()
        # 处理专家经验的config，打上标签
        for _, cfg in enumerate(self.expert_configs):
            temp_config = FastAConfig(cfg.kwargs, num_warps=1, num_stages=1)
            temp_config.from_expert = True
            temp_config.add_core_ub_info(num_vector_core=npu_config.num_vector_core,
                                         ub_size=self.calculate_config_numel(cfg.kwargs),
                                         ub_usage=self.calculate_config_numel(cfg.kwargs) / self.max_ub_size_numel,
                                         core_num=self.calc_total_programs_by_config(cfg.kwargs))
            self.configs.append(temp_config)
        log.info(f'[fastA tile_gen] we get {len(self.configs)} expert tiling configs')

    # 我们的思路是以一个点出发，遍历每一个生成；block和sub block一一对应，形成一个二维矩阵

    # [待办] 此处缺乏自适应步长调节机制
    def get_block_and_sub_list(start_core_num, stop_core_num, core_num_step,
                               start_ub, stop_ub, sub_block_step):
        """
        generate block and sub block list with parameters
        start_core_num(int): for block, start means a bigger value
        stop_core_num(int): for block, stop means a smaller value
        core_num_step(int): for block, the step
        start_ub_ratio(float): for sub_block, start means a bigger value
        stop_ub_ratio(float): for sub_block, stop means a smaller value
        sub_block_step_times(int): the aligned step times for sub_block
        """

        block_and_sub_list_in_function = []
        for axis, _ in enumerate(self.axis_name):
            final_list = []
            if axis not in self.tiling_axis and axis not in self.split_axis:
                final_list.append([1, 1])
                block_and_sub_list_in_function.append(copy.deepcopy(final_list))
                continue
            elif axis in self.split_axis:
                if self.persistent_reduction and self.axis_name[axis][0] == "r":
                    final_list = [[self.blocks[axis], self.blocks[axis]]]
                    block_and_sub_list_in_function.append(copy.deepcopy(final_list))
                    continue
                else:
                    block_list = []
                    for use_core_num in range(start_core_num, stop_core_num - core_num_step, -core_num_step):
                        block_list.append(math.ceil(self.numels[axis] / use_core_num))  # ����ȡ��
                    block_set = set(block_list)
                    block_list = sorted(list(block_set), reverse=True)
            else:
                block_list = [self.blocks[axis]]
            # 这里是发现有些轴不是split轴但是却是tiling轴
            if self.persistent_reduction and self.axis_name[axis][0] == "r":
                if not FASTA_SETTING.skip_r_sub_block:
                    for b in block_list:
                        final_list.append([b, b])
                else:
                    for b in block_list:
                        start_sub_block = min(self.aligned_numel(b), start_ub)
                        stop_sub_block = stop_ub
                        now_sub_block = start_sub_block
                        while now_sub_block >= stop_sub_block:
                            final_list.append([b, self.aligned_numel(now_sub_block)])
                            now_sub_block //= 2
            elif axis in self.tiling_axis and axis not in self.no_loop_axis:  # TODO1
                for b in block_list:
                    start_sub_block = min(self.aligned_numel(b), start_ub)
                    if b > 32:
                        # 此处将低维轴亦放开进行解集生成 if b > 32 and axis not in self.low_dims:
                        stop_sub_block = stop_ub
                        # 这里是最小UB的使用情况，在旧有方法中使用的是self.stop_numel
                        sub_block_list = list(
                            range(start_sub_block, stop_sub_block - sub_block_step, -sub_block_step))
                        if self.persistent_reduction:
                            add_list = list(range(stop_sub_block - 1, 0, -1))
                            sub_block_list += add_list
                    else:
                        stop_sub_block = 1
                        sub_block_list = list(range(start_sub_block, stop_sub_block - 1, -1))

                    for sb in sub_block_list:
                        final_list.append([b, sb])
            else:
                for b in block_list:
                    final_list.append([b, b])
            block_and_sub_list_in_function.append(copy.deepcopy(final_list))
        return block_and_sub_list_in_function

    # 如果是小shape就使用全量生成
    log.info(f"[fastA tile_gen] we use tiny_kernel mode: {self.tiny_kernel}")
    if not self.tiny_kernel:
        if FASTA_SETTING.step_minimize:
            sub_block_step_set = 1
        else:
            sub_block_step_set = self.aligned_numel_num
        block_and_sub_list = get_block_and_sub_list(start_core_num=self.num_vector_core,
                                                    stop_core_num=self.num_vector_core // origin_core_num_stop_times,
                                                    core_num_step=1,
                                                    start_ub=self.aligned_numel(int(self.max_ub_size_numel)),
                                                    stop_ub=self.aligned_numel(
                                                        int(self.max_ub_size_numel * min_stop_ub_ration)),
                                                    sub_block_step=sub_block_step_set)
        all_configs_num = 1
        for i in range(len(self.axis_name)):
            all_configs_num *= len(block_and_sub_list[i])
        if all_configs_num <= (
                self.num_vector_core - self.num_vector_core // origin_core_num_stop_times) * min_avg_core_config_num:
            log.info(f'[fastA tile_gen] config generation num {all_configs_num} is not enough, use max mode')
            block_and_sub_list = get_block_and_sub_list(start_core_num=self.num_vector_core,
                                                        stop_core_num=1,
                                                        core_num_step=1,
                                                        start_ub=self.aligned_numel(int(self.max_ub_size_numel)),
                                                        stop_ub=1,
                                                        sub_block_step=1)

    else:
        block_and_sub_list = get_block_and_sub_list(start_core_num=self.num_vector_core,
                                                    stop_core_num=1,
                                                    core_num_step=1,
                                                    start_ub=self.aligned_numel(int(self.max_ub_size_numel)),
                                                    stop_ub=1,
                                                    sub_block_step=1)

    core_bucket = [[] for _ in range(self.num_vector_core)]

    all_configs = [list(item) for item in itertools.product(*block_and_sub_list)]
    configs_now = []
    for c_item in all_configs:
        this_config = TileConfig()
        for _, content in enumerate(c_item):
            this_config.blocks.append(content[0])
            this_config.sub_blocks.append(content[1])
        this_config.cal_vector_core_num(origin_numels=self.numels, split_axis_set=self.split_axis)
        this_config.cal_ub_size(tiling_axis_set=self.tiling_axis)

        if this_config.core_num <= self.num_vector_core and this_config.ub <= self.max_ub_size_numel:
            configs_now.append(this_config)
            core_bucket[this_config.core_num - 1].append(this_config.ub)  # debug info

    log.info(f"[fastA tile_gen] num vector core is {self.num_vector_core}")
    log.info(f"[fastA tile_gen] UB info is {self.max_ub_size_numel}")
    log.info(f"[fastA tile_gen] numel info is {self.numels}")
    log.info(f"[fastA tile_gen] spilit axis {self.split_axis}")
    log.info(f"[fastA tile_gen] tiling axis {self.tiling_axis}")
    log.info(f"[fastA tile_gen] low dim axis {self.low_dims}")

    use_deal = None
    for _, cfg in enumerate(configs_now):
        base_cfg = cfg.generate_base_config(block_name=self.block_name,
                                            sub_block_name=self.sub_block_name,
                                            split_axis_set=self.split_axis,
                                            tiling_axis_set=self.tiling_axis,
                                            deal_function=use_deal)
        temp_config = FastAConfig(base_cfg, num_warps=1, num_stages=1)
        temp_config.from_expert = False
        temp_config.add_core_ub_info(num_vector_core=npu_config.num_vector_core,
                                     ub_size=cfg.ub,
                                     ub_usage=cfg.ub / self.max_ub_size_numel,
                                     core_num=cfg.core_num)

        self.configs.append(temp_config)
    log.info(f'[fastA tile_gen] tile_gen gives {len(self.configs)} configs')


class NPUFastABucket:
    def __init__(self, core_num, config_list, ub_max_valid_usage=1., config_list_length=10):
        self.core_num = core_num
        self.config_list = config_list
        self.state = "start"  # start/running/end
        self.last_profile_value_list = []
        self.profile_value_list = []
        self.best_config_profile_value = None
        self.best_config = None  # 存在冗余
        self.need_profile_configs = []
        self._sort_config_by_usage()
        self.method_name = self._method_set_up()

        self.ub_max_valid_usage = ub_max_valid_usage
        self.config_list_length = config_list_length
        self.start_deal_end = False
        if not self.config_list:
            self.valid_data_num = 0
            self.state = "end"
            self.have_tested = None
            return
        elif self.config_list[-1].ub_usage <= ub_max_valid_usage:
            self.valid_data_num = len(self.config_list)
        else:
            self.valid_data_num = bisect.bisect_right(
                self.config_list, self.ub_max_valid_usage, key=lambda x: x.ub_usage)
            if self.valid_data_num <= 0:
                log.info(f'[fastA bucket] can not find valid data in core num {self.core_num} bucket, self.valid_data_num is {self.valid_data_num}/{len(self.config_list)}')
                self.state = "end"
                self.have_tested = None
                return

        self.have_tested = [False for _ in range(self.valid_data_num)]
        self.target_ub_point = [x * self.ub_max_valid_usage for x in [0.5, 0.6, 0.8, 0.9, 1.]]
        self.start_search_interval = True
        self.info_stack = []
        self.find_times = 0

        #  超参数集合
        self.max_find_times = FASTA_SETTING.bucket_max_find_times  # 不想用就设为float('inf')
        self.tolerance_rate = FASTA_SETTING.tolerance_rate
        self.max_tolerance = FASTA_SETTING.max_tolerance
        self.p_threshold = FASTA_SETTING.p_threshold

        log.info(f"[fastA bucket] bucket {self.core_num}: method: {self.method_name}, config: {self.valid_data_num}/{len(self.config_list)}")

    def _sort_config_by_usage(self):
        self.config_list = sorted(self.config_list, key=lambda x: x.ub_usage)

    def _method_set_up(self):
        method_name = os.getenv("AUTOTUNE_METHOD", "SampleStack")
        if method_name not in FASTA_SETTING.FastA_Method_Lib:
            log.warning(f'no {method_name}, use SampleStack method instead')
            method_name = 'SampleStack'
        if method_name == 'Model':
            self.start = self.model_start
            self.find_best = self.model_find_best
        return method_name

    def dynamic_generate_config(self, ref_ub_usage=None):
        if self.state == "end":
            return []

        self.find_times += 1
        if self.find_times > self.max_find_times:
            self.state = "end"
            log.info(f'[fastA bucket] core num {self.core_num} find time is over')
            return []

        if self.state == "start":
            self.start(ref_ub_usage=ref_ub_usage)

        if self.state == "running":
            self.find_best()

        return self.need_profile_configs

    def model_start(self, ref_ub_usage=None):
        # 用于大步长查找优秀区间
        if self.valid_data_num <= self.config_list_length:
            self.need_profile_configs = copy.deepcopy(self.config_list[:self.valid_data_num])
            self.start_deal_end = True
        # 目前仅考虑没有来自其他桶的参考UB值的情况
        elif not ref_ub_usage:
            self.need_profile_configs = []

            interval_index_count = self.valid_data_num // (self.config_list_length + 1)
            # [待办]：先不考虑最后一段步长偏大的问题了
            this_index = interval_index_count
            for _ in range(self.config_list_length):
                self.need_profile_configs.append(self.config_list[this_index])
                self.have_tested[this_index] = True
                this_index += interval_index_count
                this_index = min(this_index, self.valid_data_num - 1)
        else:
            # [待办]：如果给了参考的ub值，可以根据可以接受的步长大小，在参考值前后进行搜索，忽略远端的数据
            self._get_next_request_list(target_ub_usage=ref_ub_usage, direction='mid')
        self.state = "running"
        return self.need_profile_configs

    def model_find_best(self):
        valid_data = []
        for pv in self.profile_value_list:
            if pv.config is not None and pv.profiler_time is not None:
                valid_data.append((pv.config.ub_usage, pv.profiler_time, pv.profiler_time_std))
        if len(self.profile_value_list) != len(self.need_profile_configs):
            log.info(f'[fastA model] core num {self.core_num} lost results')

        # 数据量不足时返回
        this_valid_num = len(valid_data)
        if this_valid_num < 3:  # 至少三分区间各要有一个
            log.info("[fastA model] not enough valid data")
            self.state = 'end'
            return []

        # 按ub_usage排序
        ub_usages, times, stds = zip(*valid_data)
        if not self.start_deal_end:
            # 说明是start的request结果返回了，进行大步长的思路处理
            # [待办] 如果某些值有极大的畸变怎么办
            curve_degree = 2
            gradient_threshold = 0.
            curve_coefficients = np.polyfit(ub_usages, times, curve_degree)
            test_ub_usage = [ub_usages[0], ub_usages[-1]]
            curve_gradient = np.polyder(curve_coefficients)
            deriv_func = np.poly1d(curve_gradient)
            test_gradients = deriv_func(test_ub_usage)
            log.info(f'[fastA model] test gradients are {test_gradients}')

            if test_gradients[0] <= gradient_threshold < test_gradients[1]:
                # 具有谷底的曲线
                predict_min_ub_usage = - curve_gradient[1] / curve_gradient[0]  # 导数为0的位置
                log.info(f"[fastA model] valley bottom result: index near {predict_min_ub_usage}")
            elif test_gradients[0] <= gradient_threshold and test_gradients[1] <= gradient_threshold:
                predict_min_ub_usage = self.config_list[self.valid_data_num - 1].ub_usage
                log.info(f"[fastA model] down result: index near {predict_min_ub_usage}")
            elif test_gradients[0] > gradient_threshold and test_gradients[1] > gradient_threshold:
                predict_min_ub_usage = self.config_list[0].ub_usage
                log.info(f"[fastA model] up result: index near {predict_min_ub_usage}")
                # 如果真是这种情况，那需要判断最端点的ub利用率是不是已经拉到最小了，要不然解集生成就是有问题的
            else:
                # 反曲线，头尾取一个
                log.warning('[fastA model] We came across an anomalous curve')
                if times[0] < times[1]:
                    predict_min_ub_usage = self.config_list[0].ub_usage
                else:
                    predict_min_ub_usage = self.config_list[self.valid_data_num - 1].ub_usage

            # [旧待办] 如果现在步长太大了怎么办，需要再在大区间里面划分小格子散点找最小值，类似start的过程吧
            self.state = self._get_next_request_list(target_ub_usage=predict_min_ub_usage, direction='mid')
            self.start_deal_end = True
        else:
            # 这里采用一个三分区间的方法
            interval_ratio = [0.2, 0.8, 1.]
            interval_flag = [max(1, int(this_valid_num * interval_ratio[0])),
                             max(2, min(this_valid_num - 1, int(this_valid_num * interval_ratio[1]))),
                             this_valid_num]
            intervals_min_index = [np.argmin(times[0:interval_flag[0]]),
                                   np.argmin(times[interval_flag[0]:interval_flag[1]]),
                                   np.argmin(times[interval_flag[1]:this_valid_num])]
            intervals_min_value = [times[intervals_min_index[0]],
                                   times[intervals_min_index[1]],
                                   times[intervals_min_index[2]]]
            global_min_index = np.argmin(times)
            global_min_value = times[global_min_index]
            if None in stds:
                # 现在没有std数据的接口
                error_bar = FASTA_SETTING.tolerance_rate
                if (interval_flag[0] <= global_min_index < interval_flag[1] and
                        intervals_min_value[0] >= global_min_value * (1 + error_bar) and
                        intervals_min_value[-1] >= global_min_value * (1 + error_bar)):
                    # 说明大概率就是谷底了
                    self.state = "end"
                    self.need_profile_configs = []
                elif global_min_index < interval_flag[0] or intervals_min_value[0] < intervals_min_value[-1]:
                    self.state = self._get_next_request_list(target_ub_usage=ub_usages[0], direction='left')
                else:
                    self.state = self._get_next_request_list(target_ub_usage=ub_usages[-1], direction='right')
            else:
                p_threshold = FASTA_SETTING.p_threshold
                if (interval_flag[0] <= global_min_index < interval_flag[1] and
                        self._is_small_with_std(value1=global_min_value, std1=stds[global_min_index],
                                                value2=intervals_min_value[0],
                                                std2=stds[intervals_min_index[0]],
                                                mode='1-std', p_threshold=p_threshold) and
                        self._is_small_with_std(value1=global_min_value, std1=stds[global_min_index],
                                                value2=intervals_min_value[-1],
                                                std2=stds[intervals_min_index[-1]],
                                                mode='1-std', p_threshold=p_threshold)):
                    # 说明大概率就是谷底了
                    self.state = "end"
                    self.need_profile_configs = []
                elif global_min_index < interval_flag[0] or intervals_min_value[0] < intervals_min_value[-1]:
                    self.state = self._get_next_request_list(target_ub_usage=ub_usages[0], direction='left')
                else:
                    self.state = self._get_next_request_list(target_ub_usage=ub_usages[-1], direction='right')
        return self.need_profile_configs

    def start(self, ref_ub_usage=None):
        # 这一版本的思路就是直接在最有可能是最优的区间里面分别撒点，然后再在后面聚焦于某个区间
        if self.valid_data_num <= self.config_list_length:
            self.need_profile_configs = copy.deepcopy(self.config_list[:self.valid_data_num])
            self.start_deal_end = True

        elif not ref_ub_usage:
            if self.start_search_interval:
                point_index = []
                for _, rp in enumerate(self.target_ub_point):
                    this_index = bisect.bisect_left(self.config_list[:self.valid_data_num],
                                                    rp, key=lambda x: x.ub_usage)
                    point_index.append(this_index)

                interval_num = [self.config_list_length // len(point_index) - 1] * (len(point_index) - 1)
                interval_num[-1] += self.config_list_length - sum(interval_num)
                for i in range(len(point_index) - 1):
                    # 区间是一个左闭右开的区间
                    choose_indexes_here, remain_num = self._get_equal_spaced_points(left=point_index[i],
                                                                                    right=point_index[i + 1],
                                                                                    n=interval_num[i])
                    for pi in choose_indexes_here:
                        if pi > self.valid_data_num - 1:
                            continue
                        self.need_profile_configs.append(self.config_list[pi])
                        self.have_tested[pi] = True
                    interval_num[-1] += remain_num
                if len(self.need_profile_configs) < self.config_list_length:
                    choose_indexes_here, _ = self._get_equal_spaced_points(left=0, right=point_index[0],
                                                                           n=self.config_list_length - len(
                                                                               self.need_profile_configs))
                    for pi in choose_indexes_here:
                        self.need_profile_configs.append(self.config_list[pi])
                        self.have_tested[pi] = True
            else:
                # 没有启发式的话，就等间距的进行采点，为了避免最后异步过长的问题，使用float和int并行的方案
                # 当前的方案是兼顾头尾的方案
                self.need_profile_configs = []
                interval_index_count = self.valid_data_num / (self.config_list_length - 1)
                real_float_index = 0.
                this_index = round(real_float_index)
                for _ in range(self.config_list_length):
                    self.need_profile_configs.append(self.config_list[this_index])
                    self.have_tested[this_index] = True
                    real_float_index += interval_index_count
                    this_index = round(real_float_index)
                    this_index = min(this_index, self.valid_data_num - 1)

        else:
            self._get_next_request_list(target_ub_usage=ref_ub_usage, direction='mid')
        self.state = "running"
        return self.need_profile_configs

    def find_best(self):
        valid_data = self._deal_return_profiling_data()
        if len(valid_data) == 0:
            self.state = 'end'
            return []

        if not self.start_deal_end:
            self._deal_sample_data(valid_data=valid_data)
            self.start_deal_end = True
        else:
            self._deal_data_use_interval(valid_data=valid_data)

        while len(self.info_stack) > 0:
            this_time, this_data = heapq.heappop(self.info_stack)
            if this_time <= self._get_tolerable_degradation_value(self.best_config_profile_value.profiler_time):
                deal_state = self._get_next_request_list(target_ub_usage=this_data[0], direction=this_data[3])
                if deal_state == "running":
                    return self.need_profile_configs

        # 如果到了这里，说明没有能拿的出来的值了，那就可以停了
        self.state = 'end'
        return []

    def _deal_return_profiling_data(self):
        valid_data = []
        for pv in self.profile_value_list:
            if pv.config is not None and pv.profiler_time is not None:
                valid_data.append([pv.config.ub_usage, pv.profiler_time, pv.profiler_time_std])

        # 数据量不足时返回
        this_valid_num = len(valid_data)
        if this_valid_num < 3:  # 至少三分区间各要有一个
            self.state = 'end'
            return []
        return valid_data

    def _deal_sample_data(self, valid_data):
        valid_data.sort(key=lambda x: x[1])  # 按照times进行从小到大排序
        up_limit = self._get_tolerable_degradation_value(valid_data[0][1])
        for _, this_data in enumerate(valid_data):
            if this_data[1] <= up_limit:
                this_data.append('mid')
                heapq.heappush(self.info_stack, (this_data[1], this_data))

    def _deal_data_use_interval(self, valid_data):
        this_valid_num = len(valid_data)
        ub_usages, times, stds = zip(*valid_data)
        # 这里采用一个三分区间的方法
        interval_ratio = [0.2, 0.8, 1.]
        interval_flag = [max(1, int(this_valid_num * interval_ratio[0])),
                         max(2, min(this_valid_num - 1, int(this_valid_num * interval_ratio[1]))),
                         this_valid_num]
        intervals_min_index = [np.argmin(times[0:interval_flag[0]]),
                               np.argmin(times[interval_flag[0]:interval_flag[1]]),
                               np.argmin(times[interval_flag[1]:this_valid_num])]
        intervals_min_value = [times[intervals_min_index[0]],
                               times[intervals_min_index[1]],
                               times[intervals_min_index[2]]]
        if intervals_min_value[0] <= self._get_tolerable_degradation_value(
                self.best_config_profile_value.profiler_time):
            heapq.heappush(self.info_stack, (intervals_min_value[0], [ub_usages[intervals_min_index[0]],
                                                                      times[intervals_min_index[0]],
                                                                      stds[intervals_min_index[0]],
                                                                      'left']))
        if intervals_min_value[2] <= self._get_tolerable_degradation_value(
                self.best_config_profile_value.profiler_time):
            heapq.heappush(self.info_stack, (intervals_min_value[2], [ub_usages[intervals_min_index[2]],
                                                                      times[intervals_min_index[2]],
                                                                      stds[intervals_min_index[2]],
                                                                      'right']))

    def _get_tolerable_degradation_value(self, the_better_time):
        level = min(self.max_tolerance, the_better_time * self.tolerance_rate)
        return the_better_time + level

    @staticmethod
    def _get_equal_spaced_points(left: int, right: int, n: int):
        """
        从 [left, right) 区间等间距取 n 个整数点（步长为整数）
        :param left: 区间左边界（包含）
        :param right: 区间右边界（不包含）
        :param n: 取点数量（n ≥ 1）
        :return: 等间距的整数列表
        """
        if n <= 0:
            return None, 0
        if n == 1:
            return [left], n - 1  # 只取1个点时，返回左边界a（满足[a,b)）
        if right - left < n:
            return list(range(left, right)), n - (right - left)

        # 计算步长（整数步长，确保等间距）
        step = (right - 1 - left) // (n - 1)  # 用 b-1 确保最后一个点 < b
        # 生成等间距点
        points = [left + i * step for i in range(n)]
        # [待办] 试一下会不会出现边缘点
        return points, 0

    @staticmethod
    def _is_small_with_std(value1, std1, value2, std2, mode='1-std', p_threshold=0.3):  # [待办] 这个值要调参
        # 这里的value1永远是对标的值（即一般是最小值）
        if mode not in ['1-std', '2-std', 'pro']:
            log.warning(f"[fastA bucket] do not support mode: {mode}, use 1-std instead")
            mode = '1-std'
        if mode == '1-std':
            return value1 + std1 >= value2
        elif mode == '2-std':
            return value1 + std1 >= value2 - std2
        elif mode == 'pro':
            return scipy.stats.norm.cdf(
                0., loc=value2 - value1, scale=math.sqrt(std2 ** 2 + std1 ** 2)) >= p_threshold
        else:
            log.info(f'[fastA _is_small_with_std] no this compare method: {mode}')
            return value1 >= value2

    def _get_next_request_list(self, target_ub_usage, direction):
        if direction not in ['left', 'mid', 'right']:
            log.warning(f"[fastA autotuner] no direction: {direction}, use mid instead")
            direction = 'mid'
        self.need_profile_configs = []
        # 添加需要的config的同时判断是否已经测试过了
        choose_indexes = []
        if direction == 'left':
            target_index = bisect.bisect_left(self.config_list, target_ub_usage, key=lambda x: x.ub_usage)
            this_index = target_index
            for _ in range(self.config_list_length):
                if this_index < 0:
                    break
                choose_indexes.append(this_index)
                this_index -= 1
        elif direction == 'right':
            target_index = bisect.bisect_right(self.config_list, target_ub_usage, key=lambda x: x.ub_usage)
            this_index = target_index
            for _ in range(self.config_list_length):
                if this_index >= self.valid_data_num:
                    break
                choose_indexes.append(this_index)
                this_index += 1
        else:
            target_index = bisect.bisect_left(self.config_list, target_ub_usage, key=lambda x: x.ub_usage)
            target_index = min(max(target_index, 0), len(self.config_list) - 1)
            left_index = target_index - 1
            right_index = target_index + 1
            choose_indexes = [target_index]
            while len(choose_indexes) <= self.config_list_length:
                in_new_data = False
                if right_index < self.valid_data_num:
                    choose_indexes.append(right_index)
                    right_index += 1
                    in_new_data = True
                if left_index > -1:
                    choose_indexes.append(left_index)
                    left_index -= 1
                    in_new_data = True
                if not in_new_data:
                    break  # 说明两边都到头了，避免进入死循环
            while len(choose_indexes) > self.config_list_length:
                del choose_indexes[-1]

        if len(choose_indexes) <= 1:
            # 说明最多就是刚才那个能用
            self.need_profile_configs = []
            log.info('[fastA autotuner] there is nothing to explore, please stop')
            return 'end'

        have_test_num = 0
        choose_indexes.sort()
        log.info(f'[fastA autotuner] we want give config indexes is {choose_indexes}')
        self.need_profile_configs = []
        for this_index in choose_indexes:
            self.need_profile_configs.append(self.config_list[this_index])
            have_test_num += self.have_tested[this_index]
            self.have_tested[this_index] = True

        if have_test_num / len(self.need_profile_configs) > 0.5:
            # 说明一半都测过了，大概率是开始重复区间了
            # 注意这里测过的区间会有一部分依次标记了但是没下卡
            self.need_profile_configs = []
            log.info(f'[fastA autotuner] {have_test_num} we have tested, please stop explore')
            return 'end'

        log.info(f"[fastA autotuner] this time we give {len(self.need_profile_configs)} configs")
        return "running"

    def get_best_config(self):
        return self.best_config_profile_value.config

    def get_need_profile_configs(self):
        t = self.need_profile_configs
        self.need_profile_configs = []
        return t

    def add_profile_value(self, pv):
        if isinstance(pv, list):
            self.profile_value_list.extend(pv)
        else:
            self.profile_value_list.append(pv)
        self.profile_value_list = sorted(self.profile_value_list, key=lambda x: x.config.ub_usage)
        self.update_best_config(pv)

    def update_best_config(self, profile_values):
        if self.best_config_profile_value is None:
            self.best_config_profile_value = profile_values[0]

        for pv in profile_values:
            if self.best_config_profile_value.profiler_time > pv.profiler_time:
                self.best_config_profile_value = pv

        self.best_config = self.best_config_profile_value.config


@dataclasses.dataclass(order=True)
class ProfileValue:
    launcher: None = dataclasses.field(default=None, compare=False)
    profiler_time: float = None
    config: Config = dataclasses.field(default=None, compare=False)
    profiler_time_std: float = None


def print_profile_value(this_pv: ProfileValue, full_info=False):
    if not this_pv:
        log.info('[fastA autotuner] no value')
        return
    if this_pv.profiler_time_std is None:
        log.info(
            f"[fastA autotuner] config:{this_pv.config.kwargs}, cost time:{this_pv.profiler_time:.3f}, expert: {this_pv.config.from_expert}")
    else:
        log.info(
            f"[fastA autotuner] config:{this_pv.config.kwargs}, cost time:{this_pv.profiler_time:.3f}, std:{this_pv.profiler_time_std:.3f}, expert: {this_pv.config.from_expert}")

    if full_info:
        log.info(
            f"[fastA autotuner] core num is {this_pv.config.core_num}, ub usage is {this_pv.config.ub_usage}, expert: {this_pv.config.from_expert}")


class NPUFastAutotuner(NPUCachingAutotuner):
    def __init__(
            self,
            fn,
            triton_meta,  # passed directly to triton
            configs: List[FastAConfig],
            save_cache_hook,
            mutated_arg_names: List[str],  # see [Note: clone mutated buffers]
            optimize_mem,
            heuristic_type,
            size_hints=None,
            inductor_meta=None,  # metadata not relevant to triton
            custom_kernel=False,  # whether the kernel is inductor-generated or custom
            filename: Optional[str] = None,
            reset_to_zero_arg_names: Optional[List[str]] = None,
    ):
        super().__init__(fn, triton_meta, configs, save_cache_hook, mutated_arg_names, optimize_mem, heuristic_type,
                         size_hints, inductor_meta, custom_kernel, filename, reset_to_zero_arg_names)

        if len(self.configs) == 1:
            log.info("[fastA autotuner] autotuner get one best config")
            return

        self.compile_results = None
        self._reload_kernel = None
        self.skip_precompile = True

        self.num_vector_core = configs[0].num_vector_core  # 获取核数
        self.origin_configs = configs
        self.expert_configs = []
        self.use_tile_experience = os.getenv("USE_TILE_EXP", "0") == "1"
        self.expert_configs_profiling = self.use_tile_experience
        if self.use_tile_experience:
            self._config_separation(configs=configs)
        self.ub_step = 0.1
        self.compiled_configs = []
        self.bucket_list = {}
        self.max_ub_usage = None
        self.precompiled_thread_num = npu_config.max_precompiled_thread_num
        self.ub_max_valid_usage = 1.
        log.info(f"[fastA autotuner] precompiled_thread_num is {self.precompiled_thread_num}")

        self.best_profiling_value = None
        # 另一种实现方法 self.no_update_best_times = 0

        self.record_core_best_value = None
        self.best_value_from_core = -1
        self.best_launcher = None

        # debug
        self.profiling_config_num = 0
        self.get_result_config_num = 0

        self.bucket_score = []  # [i,0] is core_num, [i, 1] is score
        self.init_best_core_ratio = 0.9
        self.check_best_bucket_neighbor_num = 2
        self.best_profiling_ub_usage = None
        self.find_best_times = 0
        self.max_find_best_times = FASTA_SETTING.autotuner_max_find_times
        self.dtype = self.inductor_meta["split_axis_dtype"]

    def _config_separation(self, configs):
        # 注意：专家解集也会出现在寻优解集当中
        self.expert_configs = []
        for _, cfg in enumerate(configs):
            if cfg.from_expert:
                self.expert_configs.append(cfg)
        log.info(f"[fastA autotuner] we get {len(self.expert_configs)} expert configs")

    def run(self, *args, stream, benchmark_run=False, **kwargs):  # type:ignore[override]
        log.info(f'[fastA autotuner] ======= enter fast autotuner kernalname: {self.get_fn_name()} =====')
        start_time = time.time()
        if log.isEnabledFor(logging.DEBUG):
            log.debug(f'{self.get_fn_name()} get configs as follows:')
            for _, cfg in enumerate(self.origin_configs):
                log.debug(cfg.get_config_info())
        log.info(f"[fastA autotuner] autotuner get config {len(self.origin_configs)}")

        if len(self.configs) == 1:
            super().precompile()
            log.info(f"[fastA autotuner] autotuner get one best config, use base autotuner instead")
            log.info(f'[fastA autotuner] auto_tune_by_fastA_parallel use time {time.time() - start_time} s')
            return super().run(*args, stream=stream, benchmark_run=benchmark_run, **kwargs)

        if self.triton_interpret:
            super().precompile()
            log.info(f'[fastA autotuner] auto_tune_by_fastA_parallel use time {time.time() - start_time} s')
            return super().run(*args, stream=stream, benchmark_run=benchmark_run, **kwargs)

        if self.best_launcher is not None:
            log.info("[fastA autotuner] find best launch in cache!")
            log.info(f'[fastA autotuner] auto_tune_by_fastA_parallel use time {time.time() - start_time} s')
            return self.best_launcher(
                *args,
                **kwargs,
                stream=stream,
            )

        if FASTA_SETTING.is_in_kernel_black_list(self.get_fn_name()):
            self.configs = self.expert_configs
            super().precompile()
            log.info(f"[fastA autotuner] ignore the kenrel ({self.get_fn_name()})")
            return super().run(*args, stream=stream, benchmark_run=benchmark_run, **kwargs)

        self.skip_precompile = False
        best_launcher = self.auto_tune_by_fastA_parallel(*args, stream=stream, benchmark_run=benchmark_run, **kwargs)
        self.best_launcher = best_launcher
        log.info(f'[fastA autotuner] auto_tune_by_fastA_parallel use time {time.time() - start_time} s')


        if best_launcher.store_cubin and (not benchmark_run or not self.cuda_kernel_saved):
            self.save_gpu_kernel(stream, best_launcher)

        if self.dump_launch_params:
            _dump_launch_params(args, kwargs, best_launcher, self.fn.__name__, "")

        _, grid = self._interpret_args_grid(args, best_launcher.config)
        debug_mode = self.maybe_run_debug(*args, grid_=grid, stream=stream, launcher=best_launcher, **kwargs)
        if debug_mode:
            log.info(f"[fastA autotuner] Kernel {self.get_fn_name()} goes into {debug_mode} and return.")
            return None

        # it is faster than entering and exiting a context manager, even if the context
        # manager is a nullcontext.
        if autograd_profiler._is_profiler_enabled:
            with torch._C._profiler._RecordFunctionFast(
                    self.inductor_meta.get("kernel_name", "triton kernel"),
                    args,
                    {
                        "kernel_file": (self.filename or ""),
                        "kernel_hash": self.kernel_hash,
                        "kernel_backend": "triton",
                        "stream": stream,
                    },
            ):
                return best_launcher(
                    *args,
                    **kwargs,
                    stream=stream,
                )
        else:
            return best_launcher(
                *args,
                **kwargs,
                stream=stream,
            )

    def precompile(
            self,
            warm_cache_only=False,
            reload_kernel: Optional[Callable[[], CachingAutotuner]] = None,
    ):
        if self.skip_precompile:
            log.info('[fastA autotuner] no precompile before run function')
            return None

        config_len = len(self.configs)
        compile_results = [None for _ in range(config_len)]
        exc_results = [None for _ in range(config_len)]
        exc_stack_results = ["" for _ in range(config_len)]
        task_queue = Queue()

        for i, c in enumerate(self.configs):
            task_queue.put((i, c))

        def worker():
            while not task_queue.empty():
                try:
                    i, c = task_queue.get_nowait()
                    compile_results[i] = self._precompile_config(c)
                except Exception as e:
                    import traceback
                    exc_stack_results[i] = traceback.format_exc()
                    exc_results[i] = e
                    continue
                finally:
                    task_queue.task_done()

        if warm_cache_only:
            self._precompile_worker()
            return None

        with self.lock:
            thread_num = min(config_len, npu_config.max_precompiled_thread_num)
            threads = []
            if self.compile_results:
                for result in self.compile_results:
                    TritonBundler.put(
                        triton_hash_to_path_key(result.kernel.hash),
                        self.triton_meta.get("device", 0),
                    )
                return None
            if self.launchers:
                raise AssertionError("Before _precompile_worker, launchers must bt empty")

            if not self.configs:
                return None

            if reload_kernel is not None:
                self._reload_kernel = reload_kernel

            for _ in range(thread_num):
                t = threading.Thread(target=worker)
                t.start()
                threads.append(t)
            # Helper function for reloading a kernel generated in a worker
            # in the parent class. Normally we don't need to reload the kernel
            # in the parent process, but in certain cases (coordesc tuning, dynamic_scale_rblock),
            # we need to actually run compilation on the parent process
            task_queue.join()

            for t in threads:
                t.join()

            compile_results = [result for result in compile_results if result]
            exc_results = [result for result in exc_results if result]
            exc_stack_results = [result for result in exc_stack_results if result]
            if len(compile_results) == 0:
                exc = exc_results[-1]
                exc_stack = exc_stack_results[-1]
                return "NoneCompileResults"

            self.compile_results = compile_results
            self.configs = None
            self._make_launchers()

    def _filter_unable_compile_config_precompile(self,
                                                 need_compile_configs=None,
                                                 warm_cache_only=False,
                                                 reload_kernel: Optional[Callable[[], CachingAutotuner]] = None):

        need_compile_configs = self.configs if need_compile_configs is None else need_compile_configs

        if not isinstance(need_compile_configs, list):
            need_compile_configs = [need_compile_configs]

        config_len = len(need_compile_configs)
        compile_results = [None for _ in range(config_len)]
        exc_results = [None for _ in range(config_len)]
        exc_stack_results = ["" for _ in range(config_len)]
        task_queue = Queue()

        for i, c in enumerate(need_compile_configs):
            task_queue.put((i, c))

        def worker():
            while not task_queue.empty():
                try:
                    i, c = task_queue.get_nowait()
                    compile_results[i] = self._precompile_config(c)
                except Exception as e:
                    import traceback
                    exc_stack_results[i] = traceback.format_exc()
                    exc_results[i] = e
                    continue
                finally:
                    task_queue.task_done()

        if warm_cache_only:
            self._precompile_worker()
            return None, None, None

        with self.lock:
            thread_num = min(config_len, npu_config.max_precompiled_thread_num)
            threads = []
            if self.compile_results:
                for result in self.compile_results:
                    TritonBundler.put(
                        triton_hash_to_path_key(result.kernel.hash),
                        self.triton_meta.get("device", 0),
                    )
                return None, None, None

            if not self.configs and need_compile_configs and not need_compile_configs:
                log.info("[fastA _filter_unable_compile_config_precompile]config is none")
                return None, None, None

            if reload_kernel is not None:
                self._reload_kernel = reload_kernel

            for _ in range(thread_num):
                t = threading.Thread(target=worker)
                t.start()
                threads.append(t)
            # Helper function for reloading a kernel generated in a worker
            # in the parent class. Normally we don't need to reload the kernel
            # in the parent process, but in certain cases (coordesc tuning, dynamic_scale_rblock),
            # we need to actually run compilation on the parent process
            task_queue.join()

            for t in threads:
                t.join()

        return compile_results, exc_results, exc_stack_results

    def filter_unable_compile_config(self):
        self.origin_configs = sorted(self.origin_configs, key=lambda x: x.ub_usage, reverse=True)
        left_config = self.origin_configs[0]
        log.info(f"[fastA filter config] left config is {left_config.get_config_info()}")
        compile_result, exc_results, _ = self._filter_unable_compile_config_precompile(left_config)
        if compile_result[0] is not None:
            log.info(f"[fastA filter config] compile left config is ok, ub usage is 1.0")
            self.ub_max_valid_usage = left_config.ub_usage
            return

        pattern = r'requires (\d+) bits while (\d+) bits'
        results = re.findall(pattern, str(exc_results[0]))  # exc_results: List[MLIRCompilationError]

        # 输出结果（去重，因为日志中重复出现多次相同数值）
        unique_results = list(set(results))
        max_req = 0
        max_avail = 0
        for req, avail in unique_results:  # 两个数字都是str类型
            max_req = max(int(req), max_req)
            max_avail = max(int(avail), max_avail)

        cal_times = max_req / (left_config.ub_size * get_byte_per_numel(self.inductor_meta["split_axis_dtype"]) * 8)
        near_times = round(cal_times)
        if abs(near_times - cal_times) > 0.2:
            log.info(f"[fastA filter ub] we can not find a near int for {cal_times}")
            threshold = 1. / cal_times
            log.info(f"[fastA filter ub] find valid ub usage is {threshold} ({1. / cal_times})")
        else:
            threshold = 1. / near_times
            log.info(
                f"[fastA filter ub] find valid ub usage is {threshold} (1/{near_times}), before fix is {1. / cal_times}")

        self.origin_configs = [c for c in self.origin_configs if c.ub_usage <= threshold]
        self.ub_max_valid_usage = threshold
        return

    def _make_core_num_bucket(self):
        def max_divisor_except_self(n, max_set=None):
            if n <= 1:
                return 1  # 1 没有除自身以外的除数
            # 从 2 开始找最小质因数（能整除 n 的最小数）
            for i in range(1, int(n ** 0.5) + 1):
                if n % i == 0:
                    # 找到最小质因数 i，最大除数为 n//i
                    if max_set is None or n // i <= max_set:
                        return n // i
            # 若未找到除数（n 是质数），返回 1
            return n

        ans = {}
        core_num_list = self.generate_core_num_list()
        self.record_core_best_value = {}

        # [待办] 设置的思路
        if self.precompiled_thread_num <= 10:
            bucket_config_list_setting = 10
        else:
            bucket_config_list_setting = max_divisor_except_self(self.precompiled_thread_num,
                                                                 max_set=FASTA_SETTING.bucket_max_config_num)
        target_core_num = self.num_vector_core * self.init_best_core_ratio
        for core_num in core_num_list:
            filter_config_by_core_num = [c for c in self.origin_configs if c.core_num == core_num]
            if len(filter_config_by_core_num) > 0:
                bucket = NPUFastABucket(core_num, filter_config_by_core_num,
                                        ub_max_valid_usage=self.ub_max_valid_usage,
                                        config_list_length=bucket_config_list_setting)
                ans[core_num] = bucket
                self.bucket_score.append([core_num, abs(core_num - target_core_num)])
                self.record_core_best_value[core_num] = -1
        self.bucket_score.sort(key=lambda x: x[1])
        return ans

    def _update_value_record(self, bucket):
        # [待办] 如果不用debug了，整个逻辑还可以优化
        if bucket.state == 'end':
            if bucket.best_config_profile_value:
                self.record_core_best_value[bucket.core_num] = bucket.best_config_profile_value.profiler_time
                if self.best_value_from_core < 0:
                    self.best_value_from_core = bucket.core_num
                    self.best_profiling_ub_usage = bucket.best_config_profile_value.config.ub_usage
                elif bucket.best_config_profile_value.profiler_time < self.record_core_best_value[
                    self.best_value_from_core]:
                    self.best_value_from_core = bucket.core_num
                    self.best_profiling_ub_usage = bucket.best_config_profile_value.config.ub_usage
                log.info(f"[fastA autotuner] core num {bucket.core_num} is stop")
                print_profile_value(bucket.best_config_profile_value, full_info=True)
            else:
                if bucket.core_num in self.record_core_best_value.keys():
                    del self.record_core_best_value[bucket.core_num]
                    log.info(f"[fastA autotuner] core num {bucket.core_num} is stop, but do not have valid data")

    def dynamic_generate_config_parallel(self):
        if self.expert_configs_profiling:
            need_compile_configs = copy.deepcopy(self.expert_configs)
        else:
            need_compile_configs = []

        for _, bucket_info in enumerate(self.bucket_score):
            bucket = self.bucket_list[bucket_info[0]]
            if self.best_profiling_ub_usage:
                ref_ub_usage = self.best_profiling_ub_usage
            else:
                ref_ub_usage = None

            t = bucket.dynamic_generate_config(ref_ub_usage)
            if t:
                log.info(f"[fastA generate config] core num {bucket.core_num} give {len(t)} configs")
                # 在保证至少满足一个桶能进行compile的同时，不超过最多的编译次数
                if len(need_compile_configs) + len(t) <= self.precompiled_thread_num or len(need_compile_configs) == 0:
                    need_compile_configs.extend(t)
                else:
                    log.info('[fastA generate config] precompiled_thread_num is oversize, we must stop')
                    break
            else:
                self._update_value_record(bucket)
        return need_compile_configs

    def dispatch_profile_value(self, profile_value_list):
        # [待办] 考虑一下专家经验是否需要被剔除出去 # if not pv.config.from_expert
        # [回复] 暂时不用
        temp_profile_value_dict = {}
        for pv in profile_value_list:
            temp_profile_value_dict.setdefault(pv.config.core_num, [])
            temp_profile_value_dict[pv.config.core_num].append(pv)

        for core_num, pv_list in temp_profile_value_dict.items():
            if core_num in self.bucket_list.keys():
                self.bucket_list[core_num].add_profile_value(pv_list)

    def find_best_config_in_bucket_list(self):
        ans = None
        for _, bucket in self.bucket_list.items():
            if ans is None:
                ans = bucket.best_config_profile_value
                continue

            if ans.best_config_profile_value.profiler_time > bucket.best_config_profile_value.profiler_time:
                ans = bucket.best_config_profile_value
        return ans

    def _use_expert_configs(self, *args, stream, benchmark_run, **kwargs):
        log.info('[fastA expert] start to find best with expert')
        need_compile_config = copy.deepcopy(self.expert_configs)
        best_profile = None
        profiling_num = max(FASTA_SETTING.expert_min_config_num, self.precompiled_thread_num)
        fast_a_log_message(content='profiling_num is {}'.format(profiling_num), tag='expert')

        core_num_list = sorted(list(self.bucket_list.keys()), reverse=True)
        log.info(f"[fastA expert] choose core num order: {core_num_list}")
        my_config_sum = 0
        choose_bucket_list = []
        for _, core_num in enumerate(core_num_list):
            if (my_config_sum + len(need_compile_config) >= profiling_num * 2 and
                    len(choose_bucket_list) >= FASTA_SETTING.expert_min_bucket_num):
                break
            else:
                my_config_sum += self.bucket_list[core_num].valid_data_num
                choose_bucket_list.append(core_num)
        log.info(f"[fastA expert] choose core num {choose_bucket_list}")

        # 在选中的桶中轮询最大的几个UB利用率的几个config
        bucket_index = 0
        ub_index = 0
        while len(need_compile_config) < profiling_num and len(choose_bucket_list) > 0:
            this_bucket = self.bucket_list[choose_bucket_list[bucket_index]]
            this_bucket_ub_index = this_bucket.valid_data_num - 1 - ub_index
            if this_bucket_ub_index >= 0:
                t = this_bucket.config_list[this_bucket_ub_index]
                if not t.from_expert:  # 如果遇到了之前的专家解集，那就直接跳过
                    need_compile_config.append(t)
                else:
                    log.info(f"[fastA expert] ignore expert config {t.kwargs}")
                bucket_index += 1
                if bucket_index >= len(choose_bucket_list):
                    bucket_index = 0
                    ub_index += 1
            else:
                log.info(f"[fastA expert] core num {choose_bucket_list[bucket_index]} uses up all its config")
                del choose_bucket_list[bucket_index]
                if bucket_index >= len(choose_bucket_list):
                    bucket_index = 0
                    ub_index += 1

        self.profiling_config_num += len(need_compile_config)
        self.configs = need_compile_config
        log.info(f'[fastA expert] this time we send {len(self.configs)} config to profile')
        ans = self.precompile()
        if ans == "NoneCompileResults":
            return None

        benchmark_start_time = time.time()
        timings = self.benchmark_all_configs_with_std(*args, **kwargs)
        benchmark_time = time.time() - benchmark_start_time
        profile_values = self.make_profile_values(timings)
        best_profile = self.find_best_launcher(profile_values, best_profile)
        self.clear_last_record()
        self.get_result_config_num += len(profile_values)
        log.info(f"[fastA expert] now our best profile is ")
        print_profile_value(best_profile)
        log.info(
            f"[fastA expert] this time config num is {len(profile_values)} / {len(need_compile_config)}, benmark time is {benchmark_time} s")
        return best_profile

    def _full_configs_with_pruning(self, *args, stream, benchmark_run, **kwargs):
        # 在筛选完UB利用率和分桶之后
        if self.use_tile_experience:
            need_compile_configs = copy.deepcopy(self.expert_configs)
        else:
            need_compile_configs = []
        best_profile = None

        def profiling_deal(this_need_compile_configs, this_best_profile):
            self.profiling_config_num += len(this_need_compile_configs)
            self.configs = this_need_compile_configs
            log.info(f'[fastA full_configs] this time we send {len(self.configs)} config to profile')
            ans = self.precompile()
            if ans == "NoneCompileResults":
                return None

            benchmark_start_time = time.time()
            timings = self.benchmark_all_configs_with_std(*args, **kwargs)
            benchmark_time = time.time() - benchmark_start_time
            profile_values = self.make_profile_values(timings)
            this_best_profile = self.find_best_launcher(profile_values, this_best_profile)
            self.clear_last_record()
            self.get_result_config_num += len(profile_values)
            log.info(f"[fastA full_configs] now our best profile is ")
            print_profile_value(this_best_profile)
            log.info(
                f"[fastA full_configs] this time config num is {len(profile_values)} / {len(this_need_compile_configs)}, benchmark time is {benchmark_time} s")
            this_need_compile_configs.clear()
            return this_best_profile

        self.origin_configs.sort(key=lambda x: (x.core_num, x.ub_usage), reverse=True)
        for _, cfg in enumerate(self.origin_configs):
            if cfg.ub_usage <= self.ub_max_valid_usage * 0.3 or cfg.ub_usage > self.ub_max_valid_usage:
                continue
            if (cfg.core_num <= self.num_vector_core // 3 and
                    self.profiling_config_num >= len(self.origin_configs) * 0.5):
                continue
            need_compile_configs.append(cfg)

            if len(need_compile_configs) >= self.precompiled_thread_num:
                best_profile = profiling_deal(need_compile_configs, best_profile)

        if len(need_compile_configs) > 0:
            # 说明有了剩余
            best_profile = profiling_deal(need_compile_configs, best_profile)
        return best_profile

    def auto_tune_by_fastA_parallel(self, *args, stream, benchmark_run=False, **kwargs):
        start_time = time.time()
        self.filter_unable_compile_config()
        log.info(f'[fastA autotuner] filter_unable_compile_config use {time.time() - start_time} s')
        if len(self.origin_configs) == 0:
            log.error("[fastA autotuner] there is not config after filter ub usage")

        self.bucket_list = self._make_core_num_bucket()
        log.info(f'[fastA autotuner] we get bucket {len(self.bucket_list)}')

        log.info(f'[fastA autotuner] method name is {FASTA_SETTING.autotune_method}')
        if FASTA_SETTING.autotune_method == 'Expert':
            best_profile = self._use_expert_configs(*args, stream=stream, benchmark_run=benchmark_run, **kwargs)
        elif FASTA_SETTING.autotune_method == "MultiTest":
            best_profile = self.multi_test_model_op(*args, stream=stream, benchmark_run=benchmark_run, **kwargs)
        elif FASTA_SETTING.autotune_method == "FullConfigs":
            best_profile = self._full_configs_with_pruning(*args, stream=stream, benchmark_run=benchmark_run, **kwargs)
        else:
            best_profile = None
            while not self._is_all_bucket_end() and self.find_best_times < self.max_find_best_times:
                start_time = time.time()
                self.find_best_times += 1
                need_compile_configs = self.dynamic_generate_config_parallel()
                if need_compile_configs is None or len(need_compile_configs) == 0:
                    log.info(f'[fastA {FASTA_SETTING.autotune_method}] all buckets are stop')
                    break

                self.configs = need_compile_configs
                self.profiling_config_num += len(need_compile_configs)
                log.info(
                    f'[fastA {FASTA_SETTING.autotune_method}]this time we send {len(self.configs)} config to profile')
                ans = self.precompile()
                if ans == "NoneCompileResults":
                    log.warning(f'[fastA {FASTA_SETTING.autotune_method}] precompile give no results')
                    break

                if hasattr(self.launchers[0], "fallback"):
                    self.clear_last_record()
                    self.configs = self.origin_configs
                    super().precompile()
                    return super().run(*args, stream=stream, benchmark_run=benchmark_run, **kwargs)

                benchmark_start_time = time.time()
                timings = self.benchmark_all_configs_with_std(*args, **kwargs)
                benchmark_time = time.time() - benchmark_start_time
                profile_values = self.make_profile_values(timings)
                best_profile = self.find_best_launcher(profile_values, best_profile)
                self.dispatch_profile_value(profile_values)
                self.clear_last_record()
                self.get_result_config_num += len(profile_values)
                log.info(f"[fastA {FASTA_SETTING.autotune_method}]now our best profile is ")
                print_profile_value(best_profile)
                log.info(f'[fastA {FASTA_SETTING.autotune_method}]this turn use time {time.time() - start_time} s')
                log.info(
                    f"[fastA {FASTA_SETTING.autotune_method}]this time config num is {len(profile_values)} / {len(need_compile_configs)}, benchmark time is {benchmark_time} s")

        log.info(f"[fastA autotuner]finally our best profile is ")
        print_profile_value(best_profile, full_info=True)
        log.info(
            f"[fastA autotuner]finally, our config num info is {self.get_result_config_num}/{self.profiling_config_num} (up/down), the kernal name: ({self.get_fn_name()})")
        return best_profile.launcher

    def clear_last_record(self):
        self.configs = []
        self.launchers = []
        self.compile_results = []

    def generate_core_num_list(self):
        log.info(f"[fastA autotuner] num vecotor core:   {self.num_vector_core}")
        return range(self.num_vector_core, 0, -1)

    def _split_config_by_core_num(self, core_num):
        return [c for c in self.origin_configs if c.core_num == core_num]

    @staticmethod
    def make_profile_values(timings):
        ans = []
        for launcher, time_info in timings.items():
            tmp = ProfileValue(launcher, time_info[0], launcher.config, time_info[1])
            print_profile_value(tmp)
            ans.append(tmp)
        return ans

    def find_best_launcher(self, profile_values, best_profile):
        ans = profile_values[0]
        for pv in profile_values:
            if ans.profiler_time > pv.profiler_time:
                ans = pv

        if best_profile is None:
            self.best_profiling_value = ans.profiler_time
            best_core_num = ans.config.core_num
            for _, core_info in enumerate(self.bucket_score):
                # [待办] 后续可以通过这个语句避免总是访问到已经结束的桶，现阶段还需要访问到以输出内容
                # [] if core_info[0] not in self.record_core_best_value.keys() or self.record_core_best_value[core_info[0]] > 0:
                # []    core_info[1] = len(self.bucket_score)
                core_info[1] = abs(core_info[0] - best_core_num)
            self.bucket_score.sort(key=lambda x: x[1])
            log.info(f"[fastA autotuner] we update self.bucket_score: {self.bucket_score}")
            return ans
        elif best_profile.profiler_time < ans.profiler_time:
            self.best_profiling_value = best_profile.profiler_time
            return best_profile
        else:
            self.best_profiling_value = ans.profiler_time
            best_core_num = ans.config.core_num
            for _, core_info in enumerate(self.bucket_score):
                core_info[1] = abs(core_info[0] - best_core_num)
            self.bucket_score.sort(key=lambda x: x[1])
            log.info(f"[fastA autotuner] we update self.bucket_score: {self.bucket_score}")
            return ans

    def _is_all_bucket_end(self):
        if self.best_value_from_core > 0:
            find_num = 0
            this_core_num = self.best_value_from_core + 1
            while find_num < self.check_best_bucket_neighbor_num and this_core_num <= self.num_vector_core:
                if this_core_num in self.record_core_best_value.keys():
                    if self.record_core_best_value[this_core_num] > self.record_core_best_value[
                        self.best_value_from_core]:
                        find_num += 1
                    else:
                        return False
                this_core_num += 1

            find_num = 0
            this_core_num = self.best_value_from_core - 1
            while find_num < self.check_best_bucket_neighbor_num and this_core_num > 0:
                if this_core_num in self.record_core_best_value.keys():
                    if (self.record_core_best_value[this_core_num]
                            > self.record_core_best_value[self.best_value_from_core]):
                        find_num += 1
                    else:
                        return False
                this_core_num -= 1
            return True
        return False

    def multi_model_update_heap(self, this_heap, new_profile_values):
        for _, pv in enumerate(new_profile_values):
            # 我们是最大堆，所以要用负值入堆
            if len(this_heap) < self.precompiled_thread_num or -pv.profiler_time > this_heap[0][0]:
                heapq.heappush(this_heap, (-pv.profiler_time, -pv.profiler_time_std, pv))
        # 维护一个和最大编译次数一致的堆
        while len(this_heap) > self.precompiled_thread_num:
            heapq.heappop(this_heap)
        log.info(f'[fastA multi model] {this_heap[:min(10, len(this_heap))]}')

    def multi_test_model_op(self, *args, stream, benchmark_run=False, **kwargs):
        log.info("[fastA multi test] start to find best with multi test")
        best_profile = None
        best_profiles_from_event = []
        while not self._is_all_bucket_end() and self.find_best_times < self.max_find_best_times:
            start_time = time.time()
            self.find_best_times += 1
            need_compile_configs = self.dynamic_generate_config_parallel()
            if need_compile_configs is None or len(need_compile_configs) == 0:
                log.info('[fastA multi test] all are stop')
                break

            self.configs = need_compile_configs
            self.profiling_config_num += len(need_compile_configs)
            log.info(f'[fastA multi test]this time we send {len(self.configs)} config to profile')
            ans = self.precompile()
            if ans == "NoneCompileResults":
                break

            if hasattr(self.launchers[0], "fallback"):
                self.clear_last_record()
                self.configs = self.origin_configs
                super().precompile()
                return super().run(*args, stream=stream, benchmark_run=benchmark_run, **kwargs)

            benchmark_start_time = time.time()
            timings = self.benchmark_event_all_configs_with_std(*args, **kwargs)
            benchmark_time = time.time() - benchmark_start_time
            profile_values = self.make_profile_values(timings)
            best_profile = self.find_best_launcher(profile_values, best_profile)
            self.multi_model_update_heap(this_heap=best_profiles_from_event, new_profile_values=profile_values)
            self.dispatch_profile_value(profile_values)
            self.clear_last_record()
            self.get_result_config_num += len(profile_values)
            log.info(f"[fastA multi test]now our best profile is ")
            print_profile_value(best_profile)
            log.info(f'[fastA multi test]this turn use time {time.time() - start_time} s')
            log.info(
                f"[fastA multi test]this time config num is {len(profile_values)} / {len(need_compile_configs)}, benchmark time is {benchmark_time} s")

        # 最后使用profiler接口找到真正的最优值
        self.launchers = []
        best_profile = None
        for _, content in enumerate(best_profiles_from_event):
            self.launchers.append(content[-1].launcher)
        benchmark_start_time = time.time()
        timings = self.benchmark_all_configs_with_std(*args, **kwargs)
        benchmark_time = time.time() - benchmark_start_time
        profile_values = self.make_profile_values(timings)
        best_profile = self.find_best_launcher(profile_values, best_profile)
        log.info(
            f"[fastA multi test] finally bench profiling config {len(self.launchers)} / {len(profile_values)} (up/down), benchmark time is {benchmark_time}")
        return best_profile

    def benchmark_all_configs_with_std(self, *args, **kwargs):
        log.info(f"[fastA benchmark profiling]candidate launcher count = {len(self.launchers)}")

        tilling_kernel_list = []

        def kernel_call(this_launcher):
            def call_kernel():
                if this_launcher.config.pre_hook is not None:
                    this_launcher.config.pre_hook(
                        {**dict(zip(self.arg_names, args)), **this_launcher.config.kwargs}
                    )
                cloned_args, cloned_kwargs = self.clone_args(*args, **kwargs)
                this_launcher(
                    *cloned_args,
                    **cloned_kwargs,
                    stream=stream,
                )

            return call_kernel

        for launcher in self.launchers:
            if not self.custom_kernel and launcher.n_spills > config.triton.spill_threshold:
                return [float("inf"), None]

            device_interface = self.get_device_interface()
            stream = device_interface.get_raw_stream(device_interface.current_device())
            tilling_kernel_list.append(kernel_call(launcher))

        def do_batch_profiling(
                funcs: List[Callable], key: Optional[str] = None):
            log.info(f"[fastA profiling] profiling with L2")
            import torch_npu
            import shutil
            import uuid
            import hashlib

            def delete_file(base_path):
                if os.path.exists(base_path):
                    shutil.rmtree(base_path)

            experimental_config = torch_npu.profiler._ExperimentalConfig(
                aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
                profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
                l2_cache=False,
                data_simplification=False,
            )

            random_uuid = uuid.uuid4().hex
            md5_hash = hashlib.md5(random_uuid.encode()).hexdigest()

            num_funcs = len(funcs)
            torch_path = os.path.join(os.getcwd(), "profile_results", md5_hash)
            TOTAL_STEP = 10
            l2_cache_size = 192 * (1 << 20)
            buffer = torch.empty(l2_cache_size // 4, dtype=torch.int, device="npu")
            buffer.zero_()
            torch.npu.synchronize()  # shake out of any npu error
            with torch_npu.profiler.profile(
                    activities=[torch_npu.profiler.ProfilerActivity.NPU],
                    on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(torch_path),
                    record_shapes=False,
                    profile_memory=False,
                    with_stack=False,
                    with_flops=False,
                    with_modules=False,
                    experimental_config=experimental_config,
            ):
                for fn in funcs:
                    for _ in range(TOTAL_STEP):
                        buffer.zero_()
                        fn()
                        torch.npu.synchronize()
            del buffer

            import pandas as pd

            for root, _, files in os.walk(torch_path):
                for file in files:
                    if file != "kernel_details.csv":
                        continue
                    target_file = os.path.join(root, file)
                    df = pd.read_csv(target_file)
                    # filter out l2 cache clear operation
                    filter_cond = ~df["Name"].str.contains(r"zero|ZerosLike", case=False, na=False)
                    filter_df = df[filter_cond]
                    if key is not None:
                        key_rows = filter_df[filter_df["Name"].str.contains(key, na=False)]
                    else:
                        key_rows = filter_df
                    time_cost = [0] * num_funcs
                    time_std = [0] * num_funcs
                    for func_idx in range(num_funcs):
                        data_list = []
                        for active_index in range(TOTAL_STEP):
                            row_index = active_index + func_idx * TOTAL_STEP
                            time_cost[func_idx] += key_rows.iloc[row_index][
                                "Duration(us)"
                            ]
                            data_list.append(key_rows.iloc[row_index]["Duration(us)"])
                        time_std[func_idx] = np.std(data_list)
                    time_cost = [x / TOTAL_STEP for x in time_cost]
                    delete_file(torch_path)
                    return time_cost, time_std

            delete_file(torch_path)
            return [], []

        def do_batch_benchmark(tilling_kernel_list):
            log.info(f"[fastA profiling] profiling without L2")
            import torch_npu
            import shutil
            import uuid
            import hashlib

            def delete_file(base_path):
                if os.path.exists(base_path):
                    shutil.rmtree(base_path)

            stream = torch.npu.current_stream()
            experimental_config = torch_npu.profiler._ExperimentalConfig(
                aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
                profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
                l2_cache=False,
                data_simplification=False
            )

            random_uuid = uuid.uuid4().hex
            md5_hash = hashlib.md5(random_uuid.encode()).hexdigest()

            tiling_length = len(tilling_kernel_list)
            torch_path = os.path.join(os.getcwd(), "profile_result", f"triton_{md5_hash}")
            WAIT = 1
            WARMUP = 1
            ACTIVE = 10
            REPEAT = 1
            SKIP_FIRST = 1
            TOTAL_STEP = (WAIT + WARMUP + ACTIVE + SKIP_FIRST) * REPEAT
            with torch_npu.profiler.profile(
                    activities=[
                        torch_npu.profiler.ProfilerActivity.NPU
                    ],
                    schedule=torch_npu.profiler.schedule(wait=WAIT, warmup=WARMUP, active=ACTIVE, repeat=REPEAT,
                                                         skip_first=SKIP_FIRST),
                    on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(torch_path),
                    record_shapes=False,
                    profile_memory=False,
                    with_stack=False,
                    with_flops=False,
                    with_modules=False,
                    experimental_config=experimental_config) as prof:
                stream.synchronize()
                for _ in range(TOTAL_STEP):
                    for fn in tilling_kernel_list:
                        fn()
                    torch.npu.synchronize()
                    prof.step()
                stream.synchronize()

            import pandas as pd
            for root, _, files in os.walk(torch_path):
                for file in files:
                    if file != 'kernel_details.csv':
                        continue
                    target_file = os.path.join(root, file)
                    df = pd.read_csv(target_file)
                    triton_rows = df[df['Name'].str.startswith('triton', na=False)]
                    time_cost = [0] * tiling_length
                    time_std = [0] * tiling_length
                    for tiling_index in range(tiling_length):
                        data_list = []
                        for active_index in range(ACTIVE):
                            time_cost[tiling_index] += triton_rows.iloc[tiling_index + tiling_length * active_index][
                                'Duration(us)']
                            data_list.append(triton_rows.iloc[
                                                 tiling_index + tiling_length * active_index]['Duration(us)'])
                        time_std[tiling_index] = np.std(data_list)
                    time_cost = list(map(lambda x: x / ACTIVE, time_cost))
                    delete_file(torch_path)
                    return time_cost, time_std

            delete_file(torch_path)
            return [], []

        try:
            if FASTA_SETTING.profiling_clear_L2:
                timing_list, timing_std_list = do_batch_profiling(tilling_kernel_list)
            else:
                timing_list, timing_std_list = do_batch_benchmark(tilling_kernel_list)
            if not len(timing_list) == len(self.launchers):
                raise RuntimeError("not len(timing_list) == len(self.launchers)")
            timings_and_stds = {}
            for launcher, timing, std in zip(self.launchers, timing_list, timing_std_list):
                timings_and_stds[launcher] = [timing, std]
            log.info("[fastA benchmark profiling]finish batch_benchmark")

        except Exception as e:
            log.info("some cases in batch benchmark has error! Logging Exception as:")
            log.info(e)
            log.info("switched to single bench...")
            timings_and_stds = {}
            for launcher in self.launchers:
                try:
                    log.info(f"[fastA benchmark profiling] single bencher config is ({launcher.config})")
                    timings_and_stds[launcher] = [self.bench(launcher, *args, **kwargs), None]
                except Exception as f:
                    log.warning(f"[fastA benchmark profiling] the case ({launcher.config}) is error and we ignore it")
                    log.warning(f"[fastA benchmark profiling] the case name is ({self.get_fn_name()})")
                    log.warning(f)

        for k, v in timings_and_stds.items():
            self.coordesc_tuner.cache_benchmark_result(k.config, v[0])

        if log.isEnabledFor(logging.DEBUG):
            for k, v in timings_and_stds.items():
                log.debug(
                    "%s: %f, nreg %d, nspill %d, #shared-mem %s",
                    k.config,
                    v,
                    k.n_regs,
                    k.n_spills,
                    k.shared,
                )
        return timings_and_stds

    def benchmark_event_all_configs_with_std(self, *args, **kwargs):
        timings_and_stds = {
            launcher: self.bench_event(launcher, *args, **kwargs)
            for launcher in self.launchers
        }

        for k, v in timings_and_stds.items():
            self.coordesc_tuner.cache_benchmark_result(k.config, v[0])

        if log.isEnabledFor(logging.DEBUG):
            log.debug("Benchmark all input configs for %s, get:", self.fn.__name__)
            for k, v in timings_and_stds.items():
                log.debug(
                    "%s: %f, nreg %d, nspill %d, #shared-mem %s",
                    k.config,
                    v,
                    k.n_regs,
                    k.n_spills,
                    k.shared,
                )

        self.reset_to_zero_args(*args, **kwargs)
        return timings_and_stds

    def bench_event(self, launcher, *args, **kwargs):
        """Measure the performance of a given launcher"""

        if not self.custom_kernel and launcher.n_spills > self.inductor_meta.get(
                "spill_threshold", 16
        ):
            return float("inf")

        device_interface = self.get_device_interface()
        stream = device_interface.get_raw_stream(device_interface.current_device())

        def kernel_call():
            cloned_args, cloned_kwargs = self.clone_args(*args, **kwargs)
            launcher(
                *cloned_args,
                **cloned_kwargs,
                stream=stream,
            )

        return self._do_bench_with_event(kernel_call)

    # [待办] event 接口还是用的清除L2cache的，需要改正
    @staticmethod
    def _do_bench_with_event(fn, warmup_times=1, rep_times=2):
        """
        Benchmark the runtime of the provided function. By default, return the median runtime of :code:`fn` along with
        the 20-th and 80-th performance percentile.

        :param fn: Function to benchmark
        :type fn: Callable
        :param warmup_times: Warmup times
        :param rep_times: Repetition times
        """

        di = triton.runtime.driver.active.get_device_interface()

        fn()
        di.synchronize()

        cache = triton.runtime.driver.active.get_empty_cache_for_benchmark()

        # compute number of warmup and repeat
        start_event = [di.Event(enable_timing=True) for i in range(rep_times)]
        end_event = [di.Event(enable_timing=True) for i in range(rep_times)]
        # Warm-up
        for _ in range(warmup_times):
            fn()
        # Benchmark
        for i in range(rep_times):

            if FASTA_SETTING.profiling_clear_L2:
                # we clear the L2 cache before each run
                cache.zero_()
            # record time of `fn`
            start_event[i].record()
            fn()
            end_event[i].record()
        # Record clocks
        di.synchronize()
        times = torch.tensor([s.elapsed_time(e) for s, e in zip(start_event, end_event)], dtype=torch.float)
        std, mean = torch.std_mean(times)
        return [mean.item() * 1e3, std.item() * 1e3]