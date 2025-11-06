import functools
import logging
from typing import Any, Dict, List, Optional

import torch
from torch._inductor.autoheuristic.autoheuristic import AutoHeuristicSelectAlgorithm
from torch._inductor.autoheuristic.autoheuristic_utils import (
    mm_operations,
)
import torch._inductor.codegen
from torch._inductor.codegen.cpp_gemm_template import CppGemmTemplate
import torch._inductor.kernel
from torch._inductor.virtualized import V

from torch._inductor import config as inductor_config, ir
from torch._inductor.codegen.common import BackendFeature
from torch._inductor.codegen.rocm.ck_universal_gemm_template import CKGemmTemplate
from torch._inductor.codegen.wrapper import PythonWrapperCodegen
from torch._inductor.ir import FixedLayout, FlexibleLayout, is_triton
from torch._inductor.lowering import register_lowering
from torch._inductor.select_algorithm import (
    autotune_select_algorithm,
    ExternKernelChoice,
    NoValidChoicesError,
    TritonTemplate,
)
from torch._inductor.utils import (
    use_aten_gemm_kernels,
    use_ck_gemm_template,
    use_cpp_gemm_template,
    use_max_autotune,
    is_pointwise_use,
)
from torch._inductor.kernel.mm_common import (
    _is_static_problem,
    addmm_epilogue,
    extra_mm_configs,
    mm_args,
    mm_configs,
    mm_grid,
    mm_options,
    triton_config,
)

from ..codegen.npu.gemm_template import CATLASS1xGemmTemplate
from ..utils import use_catlass_template, use_triton_template


log = logging.getLogger("torch._inductor")
aten = torch.ops.aten

lazy_register_extern_choice = torch._inductor.kernel.mm.lazy_register_extern_choice
aten_mm = torch._inductor.kernel.mm.aten_mm
aten_addmm = torch._inductor.kernel.mm.aten_addmm
mm_config_kwargs = torch._inductor.kernel.mm.mm_config_kwargs
mm_autoheuristic = torch._inductor.kernel.mm.mm_autoheuristic
mm_template = torch._inductor.kernel.mm.mm_template


def _register_npu_inductor_mm():
    @register_lowering(aten.mm, type_promotion_kind=None)
    def tuned_mm(mat1, mat2, *, layout=None):
        m, n, k, layout, mat1, mat2 = mm_args(mat1, mat2, layout=layout)
        name = "mm"

        aten_layout = layout
        if not use_max_autotune():
            aten_layout = FlexibleLayout(
                device=layout.device, dtype=layout.dtype, size=layout.size
            )

        # options to tune from
        choices = (
            [aten_mm.bind((mat1, mat2), aten_layout)] if use_aten_gemm_kernels() else []
        )
        static_shape, is_nonzero = _is_static_problem(layout)
        if is_nonzero and use_triton_template(layout):
            for config in mm_configs(
                m, n, k, **mm_config_kwargs(ir.get_device_type(mat1))
            ):
                mm_template.maybe_append_choice(
                    choices,
                    input_nodes=(mat1, mat2),
                    layout=layout,
                    **mm_options(config, m, n, k, layout),
                )

        if is_nonzero and use_catlass_template(layout, m, n, k):
            CATLASS1xGemmTemplate.add_catlass_gemm_choices(
                choices, layout, [mat1, mat2]
            )
            # debug log
            log.info(f"Choices number after catlass template: {len(choices)}")

        if is_nonzero and use_ck_gemm_template(layout, m, n, k):
            CKGemmTemplate.add_ck_gemm_choices(choices, layout, [mat1, mat2])

        if use_cpp_gemm_template(layout, mat1, mat2):
            CppGemmTemplate.add_choices(
                choices,
                layout,
                [mat1, mat2],
            )

        input_nodes = [mat1, mat2]
        if (
            is_nonzero
            and use_triton_template(layout)
            and torch._inductor.config.run_autoheuristic(name)
            and is_triton(mat1)
        ):
            always_included = []
            if use_aten_gemm_kernels():
                always_included.append("extern_mm")
            num_choices_before_extra_configs = len(choices)
            for config in extra_mm_configs(
                m, n, k, **mm_config_kwargs(ir.get_device_type(mat1))
            ):
                mm_template.maybe_append_choice(
                    choices,
                    input_nodes=(mat1, mat2),
                    layout=layout,
                    **mm_options(config, m, n, k, layout),
                )

            # using AutoHeuristic for ranking
            ah_choices = mm_autoheuristic(
                mat1,
                mat2,
                m,
                n,
                k,
                choices,
                name,
                input_nodes,
                mm_operations(),
                None,
                top_k=10,
                always_included=always_included,
            )
            if not torch._inductor.config.collect_autoheuristic(name):
                # if we are collecting data, we do not want to modify choices
                if ah_choices is not None and len(ah_choices) > 0:
                    # the order in which autoheuristic returns choices is not the same as
                    # as the order of choices, which affects things like epilogue fusion.
                    # once epilogue fusion benchmarks choices in sorted order, I think we can
                    # just use the order returned by autoheuristic
                    choices = [choice for choice in choices if choice in ah_choices]
                else:
                    choices = choices[:num_choices_before_extra_configs]

        if (
            len(choices) == 0
            and not use_aten_gemm_kernels()
            and inductor_config.autotune_fallback_to_aten
        ):
            log.warning("No choices for GEMM, using ATen backend as fallback")
            return aten_mm.bind((mat1, mat2), aten_layout).output_node()

        for k in inductor_config.external_matmul:
            choices.append(lazy_register_extern_choice(k).bind((mat1, mat2), layout))

        try:
            return autotune_select_algorithm(name, choices, [mat1, mat2], layout)
        except NoValidChoicesError:
            if not inductor_config.autotune_fallback_to_aten:
                raise
            log.warning(
                "All choices for GEMM were invalid, using ATen backend as fallback"
            )
            return aten_mm.bind((mat1, mat2), aten_layout).output_node()


def patch_should_prefer_unfused_addmm():
    import torch
    from torch._inductor.pattern_matcher import (
        register_graph_pattern,
        KeywordArg,
        Arg,
        Match,
        CallFunction,
    )
    from torch._inductor.utils import is_gpu
    from torch._inductor.fx_passes.post_grad import pass_patterns

    aten = torch.ops.aten

    from ..lowering import _init_set
    from ..config import npu

    addmm_overload_set = set()
    _init_set([aten.addmm], addmm_overload_set)

    relu_overload_set = set()
    _init_set([aten.relu], relu_overload_set)

    def is_aten_in_overload_set(aten_op, overload_set):
        return aten_op in overload_set

    def should_prefer_unfused_addmm_npu(match):
        inp = match.kwargs["inp"]
        if not is_gpu(inp.meta["val"].device.type):
            return False

        output = match.output_node()
        user_elements = list(output.users.keys())

        if npu.catlass_epilogue_fusion_enable:
            # checking the adjacent pattern is addmm + relu
            if (len(user_elements) == 1) and is_aten_in_overload_set(
                user_elements[0].target, relu_overload_set
            ):
                return False

        return all(is_pointwise_use(use) for use in output.users)

    list_pattern = []
    for op in addmm_overload_set:
        for pattern in pass_patterns[2].patterns:
            if pattern[1] == op:
                list_pattern.append(pattern)
    for pattern in list_pattern:
        del pass_patterns[2].patterns[pattern]

    @register_graph_pattern(
        CallFunction(aten.addmm, KeywordArg("inp"), Arg(), Arg()),
        pass_dict=pass_patterns[2],
        extra_check=should_prefer_unfused_addmm_npu,
    )
    def unfuse_bias_add_to_pointwise(match: Match, mat1, mat2, *, inp):
        def repl(inp, x1, x2):
            return x1 @ x2 + inp

        match.replace_by_example(repl, [inp, mat1, mat2])


def _register_npu_inductor_addmm():
    @register_lowering(aten.addmm, type_promotion_kind=None)
    def tuned_addmm(inp, mat1, mat2, *, alpha=1, beta=1, layout=None):
        ordered_kwargs_for_cpp_kernel = ("beta", "alpha")
        m, n, k, layout, mat1, mat2, inp_expanded = mm_args(
            mat1, mat2, inp, layout=layout
        )
        static_shape, is_nonzero = _is_static_problem(layout)
        if (not is_nonzero) or (not use_max_autotune()):
            if isinstance(layout, FixedLayout):
                layout = FlexibleLayout(
                    device=layout.device, dtype=layout.dtype, size=layout.size
                )
            choices = (
                [
                    aten_addmm.bind(
                        (inp, mat1, mat2),
                        layout,
                        alpha=alpha,
                        beta=beta,
                    )
                ]
                if use_aten_gemm_kernels()
                else []
            )
            return autotune_select_algorithm(
                "addmm", choices, [inp, mat1, mat2], layout
            )

        choices = (
            [
                aten_addmm.bind(
                    (inp_expanded, mat1, mat2),
                    layout,
                    alpha=alpha,
                    beta=beta,
                )
            ]
            if use_aten_gemm_kernels()
            else []
        )

        if is_nonzero and use_triton_template(layout):
            for config in mm_configs(
                m, n, k, **mm_config_kwargs(ir.get_device_type(mat1))
            ):
                mm_template.maybe_append_choice(
                    choices,
                    input_nodes=(inp_expanded, mat1, mat2),
                    layout=layout,
                    **mm_options(config, m, n, k, layout),
                    prefix_args=1,
                    epilogue_fn=addmm_epilogue(layout.dtype, alpha, beta),
                )

        if static_shape and is_nonzero and use_catlass_template(layout, m, n, k):
            # Filter out broadcasting on the last dim of the bias term
            # since catlass does not support it yet.
            if (
                PythonWrapperCodegen.statically_known_int_or_none(
                    inp_expanded.layout.stride[-1]
                )
                != 0
            ):
                CATLASS1xGemmTemplate.add_catlass_gemm_choices(
                    choices,
                    layout,
                    [mat1, mat2, inp_expanded],
                    alpha=alpha,
                    beta=beta,
                )

        if is_nonzero and use_ck_gemm_template(layout, m, n, k):
            CKGemmTemplate.add_ck_gemm_choices(
                choices,
                layout,
                [mat1, mat2, inp_expanded],
                alpha=alpha,
                beta=beta,
            )

        if use_cpp_gemm_template(layout, mat1, mat2):
            CppGemmTemplate.add_choices(
                choices,
                layout,
                [inp_expanded, mat1, mat2],
                alpha=alpha,
                beta=beta,
                has_bias=True,
            )

        add_aten_fallback = False
        if len(choices) == 0:
            log.warning("No choices for GEMM, using ATen backend as fallback")
            add_aten_fallback = True

        if add_aten_fallback:
            choices.append(
                aten_addmm.bind(
                    (inp_expanded, mat1, mat2),
                    layout,
                    ordered_kwargs_for_cpp_kernel,
                    alpha=alpha,
                    beta=beta,
                )
            )

        try:
            return autotune_select_algorithm(
                "addmm", choices, [inp_expanded, mat1, mat2], layout
            )
        except NoValidChoicesError:
            if not inductor_config.autotune_fallback_to_aten:
                raise
            log.warning(
                "All choices for GEMM were invalid, using ATen backend as fallback"
            )
            fallback_choice = aten_addmm.bind(
                (inp, mat1, mat2),
                layout,
                ordered_kwargs_for_cpp_kernel,
                alpha=alpha,
                beta=beta,
            )
            return fallback_choice.output_node()
