from .library import *
from .gemm_operation import GemmOperation
from .gemm_autotune import generate_configs


def CreateGemmOperator(
    manifest,
    arch,
    gemm_kind,
    layouts,
    dispatch_policies,
    tile_description,
    data_type,
    block_swizzle=None,
    shape_desc=None,
):

    element_a, element_b, element_c, element_epilogue = data_type

    operations = []

    for layout in layouts:
        for dispatch_policy in dispatch_policies:
            A = TensorDescription(element_a, layout[0])
            B = TensorDescription(element_b, layout[1])
            C = TensorDescription(element_c, layout[2])

            new_operation = GemmOperation(
                gemm_kind,
                arch,
                dispatch_policy,
                tile_description,
                A,
                B,
                C,
                element_epilogue,
                block_swizzle,
            )
            manifest.append(new_operation, shape_desc)
            operations.append(new_operation)

    return operations


def Generate910B(manifest, shape_desc=None):
    if manifest.get_ops(shape_desc) is not None:
        # use cached ops
        return

    Generate910B_MM(manifest, shape_desc)
    Generate910B_GEMM(manifest, shape_desc)


def Generate910B_MM(manifest, shape_desc):
    layouts = [
        (LayoutType.ColumnMajor, LayoutType.RowMajor, LayoutType.RowMajor),
        (LayoutType.RowMajor, LayoutType.ColumnMajor, LayoutType.RowMajor),
        (LayoutType.RowMajor, LayoutType.RowMajor, LayoutType.RowMajor),
        (LayoutType.ColumnMajor, LayoutType.ColumnMajor, LayoutType.RowMajor),
    ]

    dispatch_policies = [
        DispatchPolicyType.MmadA2PingPongEUnitFlag,  # only for BasicMatmul
    ]

    # dtype of A, B, C and epilogue
    data_types = [
        (DataType.f16, DataType.f16, DataType.f32, DataType.f32),
        (DataType.f16, DataType.f16, DataType.f16, DataType.f32),
        (DataType.bf16, DataType.bf16, DataType.f32, DataType.f32),
        (DataType.bf16, DataType.bf16, DataType.bf16, DataType.f32),
        (DataType.f32, DataType.f32, DataType.f32, DataType.f32),
    ]

    gemm_kinds = [
        GemmKind.BasicMatmul,
        GemmKind.BatchedMatmul,
    ]

    arch = ArchType.A2
    for data_type in data_types:
        for gemm_kind in gemm_kinds:
            configs = generate_configs(arch, gemm_kind, data_type[0], shape_desc)
            for cfg in configs:
                CreateGemmOperator(
                    manifest,
                    arch,
                    gemm_kind,
                    layouts,
                    dispatch_policies,
                    cfg.tile_desc,
                    data_type,
                    cfg.block_swizzle,
                    shape_desc,
                )

    # MatmulBias op
    gemm_kinds = [
        GemmKind.MatmulBias,
    ]
    dispatch_policies = [
        DispatchPolicyType.MmadA2PingPongBiasEUnitFlag,  # only for MatmulBias
    ]
    for data_type in data_types:
        for gemm_kind in gemm_kinds:
            configs = generate_configs(arch, gemm_kind, data_type[0], shape_desc)
            for cfg in configs:
                CreateGemmOperator(
                    manifest,
                    arch,
                    gemm_kind,
                    layouts,
                    dispatch_policies,
                    cfg.tile_desc,
                    data_type,
                    cfg.block_swizzle,
                )

    # Optimized Matmul
    gemm_kinds = [
        GemmKind.OptimizedMatmul,
    ]
    dispatch_policies = [
        DispatchPolicyType.MmadA2PreloadEUnitFlagESuffleK,  # only for OptimizedMatmul
    ]
    for data_type in data_types:
        for gemm_kind in gemm_kinds:
            configs = generate_configs(arch, gemm_kind, data_type[0], shape_desc)
            for cfg in configs:
                CreateGemmOperator(
                    manifest,
                    arch,
                    gemm_kind,
                    layouts,
                    dispatch_policies,
                    cfg.tile_desc,
                    data_type,
                    cfg.block_swizzle,
                )


def Generate910B_GEMM(manifest, shape_desc):
    layouts = [
        (LayoutType.ColumnMajor, LayoutType.RowMajor, LayoutType.RowMajor),
        (LayoutType.RowMajor, LayoutType.ColumnMajor, LayoutType.RowMajor),
        (LayoutType.RowMajor, LayoutType.RowMajor, LayoutType.RowMajor),
        (LayoutType.ColumnMajor, LayoutType.ColumnMajor, LayoutType.RowMajor),
    ]

    dispatch_policies = [
        DispatchPolicyType.GemmA2EUnitFlagEShuffleKEABBA,
    ]

    # dtype of A, B, C and epilogue
    # GEMM does not support bfloat16
    data_types = [
        (DataType.f16, DataType.f16, DataType.f32, DataType.f32),
        (DataType.f16, DataType.f16, DataType.f16, DataType.f32),
        # (DataType.bf16, DataType.bf16, DataType.f32, DataType.f32),
        # (DataType.bf16, DataType.bf16, DataType.bf16, DataType.f32),
        (DataType.f32, DataType.f32, DataType.f32, DataType.f32),
    ]

    arch = ArchType.A2
    for data_type in data_types:
        configs = generate_configs(arch, GemmKind.Gemm, data_type[0], shape_desc)
        for cfg in configs:
            CreateGemmOperator(
                manifest,
                arch,
                GemmKind.Gemm,
                layouts,
                dispatch_policies,
                cfg.tile_desc,
                data_type,
            )
