from torch_npu._inductor import config
from .library import *


def _generate_tile_desc(Block_M, Block_N, Block_K_l1, Block_K_l0):
    return TileDesription(
        [Block_M, Block_N, Block_K_l1], [Block_M, Block_N, Block_K_l0]
    )


def _is_support_tile_autotune(op_kind):
    return op_kind not in [
        GemmKind.MatmulBias,
        GemmKind.Gemm,
    ]


def _is_support_tuning_swizzle(op_kind):
    return op_kind not in [
        GemmKind.Gemm,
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

    stages: int = 2

    def __init__(self, arch_type):
        self.arch_type = arch_type
        self.init_l1_l0_size(arch_type)

    def init_l1_l0_size(self, arch_type):
        if arch_type != ArchType.A2:
            print(
                f"[Warning] Unknown arch type to get specific tile size: {arch_type}."
                f"Will use the default tile size to generate tile configs."
            )
            arch_type = ArchType.A2

        if arch_type == ArchType.A2:
            self.L1Size = 512 * 1024 // self.stages
            self.L0CSize = 128 * 1024 // self.stages
            self.L0ASize = 64 * 1024 // self.stages
            self.L0BSize = 64 * 1024 // self.stages
            self.L0Size = min(self.L0ASize, self.L0BSize)

    @staticmethod
    def floor_power_of_2(n):
        if n <= 1:
            return n
        return 1 << (n.bit_length() - 1)

    def gen_tile_configs(self, op_kind, dtype_size, shape_desc):
        if not _is_support_tile_autotune(op_kind):
            # TODO: currently autotune does not support MatmulBias & Gemm
            return []

        configs = []
        M, N, K = shape_desc
        min_mn, max_mn = min(M, N), max(M, N)

        # helper method
        def add_block_sizes_to_configs(BLOCK_min_mn):
            BLOCK_max_mn_start = self.floor_power_of_2(
                min(max_mn, self.L0CSize // BLOCK_min_mn // 4)
            )
            for j in [1, 2]:
                BLOCK_max_mn = max(BLOCK_max_mn_start // j, 16)
                BLOCK_K_start = self.floor_power_of_2(
                    min(K, self.L1Size // (BLOCK_min_mn + BLOCK_max_mn) // dtype_size)
                )

                BLOCK_K = max(BLOCK_K_start, 16)
                SUB_BLOCK_K = (
                    self.L0Size // max(BLOCK_min_mn, BLOCK_max_mn) // dtype_size
                )
                SUB_BLOCK_K = max(min(SUB_BLOCK_K, BLOCK_K), 16)

                if M < N:
                    BLOCK_M, BLOCK_N = BLOCK_min_mn, BLOCK_max_mn
                else:
                    BLOCK_M, BLOCK_N = BLOCK_max_mn, BLOCK_min_mn

                configs.append(
                    _generate_tile_desc(BLOCK_M, BLOCK_N, BLOCK_K, SUB_BLOCK_K)
                )

        if min_mn < 128:
            # non-split case
            min_mn = max(min_mn, 16)
            add_block_sizes_to_configs(min_mn)

        BLOCK_min_mn_start = min(self.floor_power_of_2(min_mn), 128)
        for i in [1, 2]:
            BLOCK_min_mn = max(BLOCK_min_mn_start // i, 16)
            add_block_sizes_to_configs(BLOCK_min_mn)

        return configs


class GemmAutotune:
    def __init__(self, arch_type):
        self.arch_type = arch_type
        self.tile_autotune = (
            TileAutotune(arch_type) if config.npu.catlass_use_gemm_autotune else None
        )
        self.caches = {}

    def gen_configs(self, op_kind, dtype, shape_desc):
        dtype_size = DataTypeSize[dtype] // 8

        key = (op_kind, dtype_size, shape_desc)
        if key in self.caches:
            return self.caches[key]

        tile_cfgs = self._get_tile_configs(op_kind, dtype_size, shape_desc)
        blk_swizzle_cfgs = self._get_default_block_swizzle_configs(op_kind)
        if config.npu.catlass_use_cost_model:
            pass
        else:
            cfgs = []
            if blk_swizzle_cfgs is not None:
                for tile_desc in tile_cfgs:
                    for blk_swizzle in blk_swizzle_cfgs:
                        cfgs.append(Config(tile_desc, blk_swizzle))
            else:
                cfgs = [Config(tile_desc, None) for tile_desc in tile_cfgs]

            self.caches[key] = cfgs
            return cfgs

    def _get_tile_configs(self, op_kind, dtype_size, shape_desc):
        if self.tile_autotune is not None and shape_desc is not None:
            res = self.tile_autotune.gen_tile_configs(op_kind, dtype_size, shape_desc)
            if res:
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


def generate_configs(arch_type, op_kind, data_type, shape_desc):
    autotune = get_gemm_autotune(arch_type)
    return autotune.gen_configs(op_kind, data_type, shape_desc)
