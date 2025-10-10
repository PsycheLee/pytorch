import math
import warnings

from torch_npu._inductor import config
from .library import *


def _generate_tile_desc(Block_M, Block_N, Block_K_l1, Block_K_l0):
    return TileDesription(
        [Block_M, Block_N, Block_K_l1], [Block_M, Block_N, Block_K_l0]
    )


def _is_support_tile_autotune(dispatch_policy):
    return dispatch_policy not in [
        # MatmulBias
        DispatchPolicyType.MmadA2PingPongBiasEUnitFlag,
        # Gemm
        DispatchPolicyType.GemmA2EUnitFlagDShuffleKDABBA,
        DispatchPolicyType.GemmA2EUnitFlagEShuffleKDABBA,
        DispatchPolicyType.GemmA2EUnitFlagEShuffleKEABBA,
    ]


def _is_support_tuning_swizzle(op_kind):
    return op_kind not in [
        GemmKind.Gemm,
        GemmKind.BasicMatmulTla,
        GemmKind.BatchedMatmulTla,
    ]


_default_tile_descs = {
    "default": {
        2: [
            _generate_tile_desc(256, 128, 256, 64),
            _generate_tile_desc(128, 256, 256, 64),
        ],
        4: [
            _generate_tile_desc(128, 128, 256, 64),
            _generate_tile_desc(128, 128, 128, 64),
            _generate_tile_desc(256, 64, 64, 32),
        ],
    },
    # MatmulBias occupy more L1 cache
    GemmKind.MatmulBias: {
        4: [
            _generate_tile_desc(112, 128, 256, 64),
        ],
        2: [
            _generate_tile_desc(256, 128, 256, 64),
            _generate_tile_desc(128, 256, 256, 64),
        ],
    },
    GemmKind.Gemm: {
        4: [
            _generate_tile_desc(128, 128, 128, 64),
        ],
        2: [
            _generate_tile_desc(256, 128, 128, 64),
            _generate_tile_desc(128, 256, 128, 64),
            _generate_tile_desc(128, 128, 128, 64),
        ],
    },
}

_default_block_swizzles = {
    "default": [
        BlockSwizzle.GemmIdentityBlockSwizzle_30,
        BlockSwizzle.GemmIdentityBlockSwizzle_31,
    ],
    GemmKind.OptimizedMatmul: [
        BlockSwizzle.GemmIdentityBlockSwizzle_30,
    ],
}


class Config:
    __slots__ = ["tile_desc", "block_swizzle"]

    def __init__(self, tile_desc, blk_swizzle):
        self.tile_desc = tile_desc
        self.block_swizzle = blk_swizzle


class TileAutotune:

    _supported_archs = [
        ArchType.A2,
        ArchType.A5,
    ]

    _l1_l0_stages = {
        DispatchPolicyType.MmadPreloadAsyncWithCallback_12221EUnitFlagEShuffleK: (
            2,
            2,
            2,
            1,
        ),
        DispatchPolicyType.MmadPreloadAsyncWithCallback_12221EUnitFlagDShuffleK: (
            2,
            2,
            2,
            1,
        ),
    }

    def __init__(self, arch_type):
        self.arch_type = arch_type
        # default stages
        self.L1Stages: int = 2
        self.L0AStages: int = 2
        self.L0BStages: int = 2
        self.L0CStages: int = 2
        self.aicCoreNum: int = 24
        self.init_l1_l0_size(arch_type)

    def init_l1_l0_size(self, arch_type):
        if arch_type not in self._supported_archs:
            warnings.warn(
                f"Unknown arch type to get specific tile size: {arch_type}."
                f"Will use the default tile size to generate tile configs."
            )
            arch_type = ArchType.A2

        if arch_type == ArchType.A2:
            self.L1Size = 512 * 1024
            self.L0CSize = 128 * 1024
            self.L0ASize = 64 * 1024
            self.L0BSize = 64 * 1024
            self.aicCoreNum = 24
        if arch_type == ArchType.A5:
            self.L1Size = 512 * 1024
            self.L0CSize = 256 * 1024
            self.L0ASize = 64 * 1024
            self.L0BSize = 64 * 1024
            self.aicCoreNum = 32

    @staticmethod
    def floor_power_of_2(n):
        if n <= 1:
            return n
        return 1 << (n.bit_length() - 1)

    @staticmethod
    def align_down(n, alignment=32):
        return n // alignment * alignment

    @staticmethod
    def aligned_decrease_iterator(value, alignment=32, ratio=0.5, down_limit=0):
        if value < alignment:
            yield alignment // 2
            return

        current = (value // alignment) * alignment
        target = TileAutotune.align_down(int(value * ratio), alignment=16)
        if down_limit > 0:
            target = min(target, down_limit)
        while current >= target:
            yield current
            current -= alignment

    def tile_heuristics(self, shape_desc, configs, num_left=4):
        M, N, _ = shape_desc

        def calculate_iter(cfg):
            m_iter = math.ceil(M / cfg[0])
            n_iter = math.ceil(N / cfg[1])
            return math.ceil((m_iter * n_iter) / self.aicCoreNum)

        # Heuristics principle:
        # 1. Calculate the num iteration that needs to scheduler,
        #    select the smallest tile (l1m * l1n) when the iter is the same
        # 2. When the tile is the same, select larger l1k/l0k
        best_by_iter = {}
        for cfg in configs:
            num_iter = calculate_iter(cfg)
            tile_mn = cfg[0] * cfg[1]
            key = (tile_mn, -cfg[2], -cfg[3])

            if num_iter not in best_by_iter:
                best_by_iter[num_iter] = (key, [cfg])
            else:
                best_key, cfg_list = best_by_iter[num_iter]
                if key < best_key:
                    best_by_iter[num_iter] = (key, [cfg])
                elif key == best_key:
                    cfg_list.append(cfg)

        final_configs = []
        for num_iter in sorted(best_by_iter.keys()):
            _, cfg_list = best_by_iter[num_iter]
            curr_num = len(final_configs)
            if curr_num > 0 and (curr_num + len(cfg_list)) > num_left:
                return final_configs
            final_configs.extend(cfg_list)

        return final_configs

    def filter_configs(self, shape_desc, dispatch_policy, configs):
        M, N, K = shape_desc

        def filter_mmad_multi_batch(tile_config) -> bool:
            """Filter for MmadMultiBatch: l1_m >= M && l1_n >= N"""
            return tile_config[0] >= M and tile_config[1] >= N

        def filter_small(tile_config) -> bool:
            """Filter for MmadSmall: checks core count constraints and dimensions"""
            a = math.ceil(M / tile_config[0])
            b = math.ceil(N / tile_config[1])
            return a * b <= self.aicCoreNum and tile_config[2] >= K

        filter_funcs = {
            DispatchPolicyType.MmadMultiBatch: filter_mmad_multi_batch,
        }
        if dispatch_policy not in filter_funcs:
            return configs

        filter_func = filter_funcs[dispatch_policy]
        return [cfg for cfg in configs if filter_func(cfg)]

    def gen_tile_configs(self, op_kind, dispatch_policy, dtype_size, shape_desc):
        if dispatch_policy in self._l1_l0_stages:
            self.L1Stages, self.L0AStages, self.L0BStages, self.L0CStages = (
                self._l1_l0_stages[dispatch_policy]
            )

        L1Size = self.L1Size // self.L1Stages
        L0CSize = self.L0CSize // self.L0CStages
        L0BSize = self.L0BSize // self.L0BStages
        L0ASize = self.L0ASize // self.L0AStages
        L0Size = min(L0ASize, L0BSize)

        configs = set()
        M, N, K = shape_desc
        min_mn, max_mn = min(M, N), max(M, N)

        # helper method
        def add_block_sizes_to_configs(BLOCK_min_mn):
            BLOCK_max_mn_start = self.align_down(
                min(max_mn, int(L0CSize // BLOCK_min_mn // 4))
            )
            BLOCK_max_mn_start = min(BLOCK_max_mn_start, 512)
            down_limit = self.align_down(math.ceil(max_mn / 8))
            for BLOCK_max_mn in self.aligned_decrease_iterator(
                BLOCK_max_mn_start, down_limit=down_limit
            ):
                BLOCK_K_start = self.floor_power_of_2(
                    min(K, L1Size // (BLOCK_min_mn + BLOCK_max_mn) // dtype_size)
                )

                BLOCK_K = max(BLOCK_K_start, 16)
                SUB_BLOCK_K = L0Size // max(BLOCK_min_mn, BLOCK_max_mn) // dtype_size
                if SUB_BLOCK_K < 16:
                    continue
                SUB_BLOCK_K = max(min(self.align_down(SUB_BLOCK_K), BLOCK_K), 16)

                if M < N:
                    BLOCK_M, BLOCK_N = BLOCK_min_mn, BLOCK_max_mn
                else:
                    BLOCK_M, BLOCK_N = BLOCK_max_mn, BLOCK_min_mn

                if dispatch_policy == DispatchPolicyType.MmadMultiBatch:
                    # this policy need l1_k == l0_k
                    configs.add((BLOCK_M, BLOCK_N, SUB_BLOCK_K, SUB_BLOCK_K))
                else:
                    configs.add((BLOCK_M, BLOCK_N, BLOCK_K, SUB_BLOCK_K))

        # accumulator type is float or int32
        upper_limit = self.floor_power_of_2(int((L0CSize // 4) ** 0.5))
        if min_mn < 128:
            # non-split case
            min_mn = max(min_mn, 16)
            add_block_sizes_to_configs(min_mn)

        BLOCK_min_mn_start = min(self.align_down(min_mn), upper_limit)
        down_limit = self.align_down(math.ceil(min_mn / 8))
        for BLOCK_min_mn in self.aligned_decrease_iterator(
            BLOCK_min_mn_start, down_limit=down_limit
        ):
            add_block_sizes_to_configs(BLOCK_min_mn)

        if dispatch_policy != DispatchPolicyType.MmadMultiBatch:
            # Tile heuristics to decrease the number of tile configs
            configs = self.tile_heuristics(shape_desc, configs)

        # NB: for specific dispatch policy, some tile shapes are illegal,
        # so we need to filter them out
        configs = self.filter_configs(shape_desc, dispatch_policy, configs)
        return [_generate_tile_desc(*tile_cfg) for tile_cfg in configs]


class GemmAutotune:
    def __init__(self, arch_type):
        self.arch_type = arch_type
        self.tile_autotune = (
            TileAutotune(arch_type) if config.npu.catlass_use_gemm_autotune else None
        )
        self.caches = {}

    def gen_configs(self, op_kind, dispatch_policy, dtype, shape_desc):
        dtype_size = DataTypeSize[dtype] // 8

        key = (op_kind, dtype_size, dispatch_policy, shape_desc)
        if key in self.caches:
            return self.caches[key]

        tile_cfgs = self._get_tile_configs(
            op_kind, dispatch_policy, dtype_size, shape_desc
        )
        blk_swizzle_cfgs = self._get_default_block_swizzle_configs(op_kind)

        cfgs = []
        if blk_swizzle_cfgs is not None:
            for tile_desc in tile_cfgs:
                for blk_swizzle in blk_swizzle_cfgs:
                    cfgs.append(Config(tile_desc, blk_swizzle))
        else:
            cfgs = [Config(tile_desc, None) for tile_desc in tile_cfgs]

        self.caches[key] = cfgs
        return cfgs

    def _get_tile_configs(self, op_kind, dispatch_policy, dtype_size, shape_desc):
        if (
            self.tile_autotune is not None
            and shape_desc is not None
            and _is_support_tile_autotune(dispatch_policy)
        ):
            res = self.tile_autotune.gen_tile_configs(
                op_kind, dispatch_policy, dtype_size, shape_desc
            )
            return res

        return _default_tile_descs.get(op_kind, _default_tile_descs["default"])[
            dtype_size
        ]

    def _get_default_block_swizzle_configs(self, op_kind):
        if _is_support_tuning_swizzle(op_kind):
            return _default_block_swizzles.get(
                op_kind, _default_block_swizzles["default"]
            )
        return None


def get_gemm_autotune(arch_type=None):
    if not hasattr(get_gemm_autotune, "instance"):
        if arch_type is None:
            arch_type = ArchType.A2
        get_gemm_autotune.instance = GemmAutotune(arch_type)
    return get_gemm_autotune.instance


def generate_configs(arch_type, op_kind, dispatch_policy, data_type, shape_desc):
    autotune = get_gemm_autotune(arch_type)
    return autotune.gen_configs(op_kind, dispatch_policy, data_type, shape_desc)
