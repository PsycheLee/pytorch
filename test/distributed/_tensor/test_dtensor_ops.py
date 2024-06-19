# Copyright (c) Meta Platforms, Inc. and affiliates
# Owner(s): ["oncall: distributed"]

import unittest
import warnings

import torch
import torch_npu
import torch.distributed as dist
import torch.testing._internal.common_methods_invocations as common_ops
from torch_npu.testing.common_distributed import with_comms, skipIfUnsupportMultiNPU

from torch.distributed._tensor import DeviceMesh, DTensor

from torch.overrides import resolve_name
from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    ops,
)
from torch.testing._internal.common_methods_invocations import DecorateInfo, op_db
from torch.testing._internal.common_utils import (
    suppress_warnings,
    TEST_WITH_ASAN,
)
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorConverter,
    DTensorOpTestBase,
)
from torch.utils import _pytree as pytree
from torch.utils._pytree import tree_map
from torch_npu.testing.testcase import run_tests

# rewrite common size variables to sth can be sharded evenly
# we can enable uneven shards later, but need to adjust more on
# sample inputs (i.e. view/reshape need to adjust shape size as well)
common_ops.L = 24
common_ops.M = 12
common_ops.S = 4
common_ops.XS = 2

def skip(op_name, variant_name="", *, device_type=None, dtypes=None):
    return (op_name, variant_name, device_type, dtypes, False)

def skipOps(test_case_name, base_test_name, to_skip):
    all_opinfos = op_db
    for skip in to_skip:
        op_name, variant_name, device_type, dtypes, expected_failure = skip
        matching_opinfos = [
            o
            for o in all_opinfos
            if o.name == op_name and o.variant_test_name == variant_name
        ]
        assert len(matching_opinfos) >= 1, f"Couldn't find OpInfo for {skip}"
        for opinfo in matching_opinfos:
            decorators = list(opinfo.decorators)
            if expected_failure:
                decorator = DecorateInfo(
                    unittest.expectedFailure,
                    test_case_name,
                    base_test_name,
                    device_type=device_type,
                    dtypes=dtypes,
                )
                decorators.append(decorator)
            else:
                decorator = DecorateInfo(
                    unittest.skip("Skipped!"),
                    test_case_name,
                    base_test_name,
                    device_type=device_type,
                    dtypes=dtypes,
                )
                decorators.append(decorator)
            opinfo.decorators = tuple(decorators)

    # This decorator doesn't modify fn in any way
    def wrapped(fn):
        return fn

    return wrapped


# Re-generate this failed list, turn on dry_run of the below func
# check_dtensor_func(self, test, op, dry_run=True), then run sth
# like python test/distributed/_tensor/test_dtensor_ops.py > failed.expect
dtensor_fails = {
    # these sometimes pass and sometimes fail
    # we need to remove many of them from list once op
    # get full support with varying sharding specs
    skip("__getitem__"),
    skip("__rsub__"),
    skip("_chunk_cat"),
    skip("_native_batch_norm_legit"),
    skip("_upsample_bilinear2d_aa"),
    skip("addbmm"),
    skip("addmv"),
    skip("addr"),
    skip("all"),
    skip("allclose"),
    skip("alias_copy"),
    skip("amax"),
    skip("amin"),
    skip("aminmax"),
    skip("any"),
    skip("arange"),
    skip("argmax"),
    skip("argmin"),
    skip("argsort"),
    skip("as_strided"),
    skip("as_strided", "partial_views"),
    skip("as_strided_scatter"),
    skip("bernoulli"),
    skip("_batch_norm_with_update"),
    skip("block_diag"),
    skip("broadcast_shapes"),
    skip("cauchy"),
    skip("cdist"),
    skip("cholesky"),
    skip("cholesky_inverse"),
    skip("cholesky_solve"),
    skip("chunk"),
    skip("clamp"),
    skip("clamp_max"),
    skip("clamp_min"),
    skip("combinations"),
    skip("complex"),
    skip("constant_pad_nd"),
    skip("corrcoef"),
    skip("count_nonzero"),
    skip("cross"),
    skip("cummax"),
    skip("cummin"),
    skip("cumsum"),
    skip("cumulative_trapezoid"),
    skip("diag"),
    skip("diag_embed"),
    skip("diagflat"),
    skip("diagonal"),
    skip("diagonal_copy"),
    skip("diagonal_scatter"),
    skip("dist"),
    skip("dot"),
    skip("einsum"),
    skip("empty"),
    skip("empty_strided"),
    skip("empty_like"),
    skip("empty_permuted"),
    skip("exponential"),
    skip("equal"),
    skip("eye"),
    skip("fft.fft2"),
    skip("fft.fft"),
    skip("fft.fftn"),
    skip("fft.fftshift"),
    skip("fft.ifft2"),
    skip("fft.ifft"),
    skip("fft.ifftshift"),
    skip("fft.ihfft2"),
    skip("fft.ihfft"),
    skip("fft.ihfftn"),
    skip("fft.irfft2"),
    skip("fft.irfftn"),
    skip("fft.rfft2"),
    skip("fft.rfft"),
    skip("fft.rfftn"),
    skip("fill"),
    skip("flip"),
    skip("fliplr"),
    skip("flipud"),
    skip("floor_divide"),
    skip("fmax"),
    skip("fmin"),
    skip("frexp"),
    skip("full"),
    skip("full_like"),
    skip("gather"),
    skip("geometric"),
    skip("geqrf"),
    skip("grid_sampler_2d"),
    skip("gradient"),
    skip("heaviside"),
    skip("histc"),
    skip("histogram"),
    skip("histogramdd"),
    skip("index_add"),
    skip("index_copy"),
    skip("index_fill"),
    skip("index_put"),
    skip("index_reduce", "prod"),
    skip("index_reduce", "mean"),
    skip("index_reduce", "amax"),
    skip("index_reduce", "amin"),
    skip("index_select"),
    skip("isin"),
    skip("isinf"),
    skip("isneginf"),
    skip("isposinf"),
    skip("kthvalue"),
    skip("linalg.cholesky"),
    skip("linalg.cholesky_ex"),
    skip("linalg.cross"),
    skip("linalg.det"),
    skip("linalg.det", "singular"),
    skip("linalg.diagonal"),
    skip("linalg.eig"),
    skip("linalg.eigh"),
    skip("linalg.eigvals"),
    skip("linalg.eigvalsh"),
    skip("linalg.householder_product"),
    skip("linalg.inv"),
    skip("linalg.inv_ex"),
    skip("linalg.ldl_factor"),
    skip("linalg.ldl_factor_ex"),
    skip("linalg.ldl_solve"),
    skip("linalg.lstsq"),
    skip("linalg.lstsq", "grad_oriented"),
    skip("linalg.lu"),
    skip("linalg.lu_factor"),
    skip("linalg.lu_factor_ex"),
    skip("linalg.lu_solve"),
    skip("linalg.matrix_norm"),
    skip("linalg.matrix_power"),
    skip("linalg.matrix_rank"),
    skip("linalg.matrix_rank", "hermitian"),
    skip("linalg.multi_dot"),
    skip("linalg.norm"),
    skip("linalg.norm", "subgradients_at_zero"),
    skip("linalg.pinv"),
    skip("linalg.pinv", "hermitian"),
    skip("linalg.qr"),
    skip("linalg.slogdet"),
    skip("linalg.solve"),
    skip("linalg.solve_ex"),
    skip("linalg.solve_triangular"),
    skip("linalg.tensorinv"),
    skip("linalg.tensorsolve"),
    skip("linalg.vander"),
    skip("linalg.vecdot"),
    skip("linspace"),
    skip("linspace", "tensor_overload"),
    skip("log_normal"),
    skip("logcumsumexp"),
    skip("logdet"),
    skip("logspace"),
    skip("logspace", "tensor_overload"),
    skip("logsumexp"),
    skip("lu"),
    skip("lu_solve"),
    skip("lu_unpack"),
    skip("masked_fill"),
    skip("masked_scatter"),
    skip("masked_select"),
    skip("masked.amax"),
    skip("masked.amin"),
    skip("masked.argmax"),
    skip("masked.argmin"),
    skip("masked.cumprod"),
    skip("masked.cumsum"),
    skip("masked.logsumexp"),
    skip("masked.median"),
    skip("matrix_exp"),
    skip("max", "binary"),
    skip("max", "reduction_with_dim"),
    skip("maximum"),
    skip("median"),
    skip("min", "binary"),
    skip("min", "reduction_with_dim"),
    skip("minimum"),
    skip("mode"),
    skip("msort"),
    skip("multinomial"),
    skip("mv"),
    skip("max_pool2d_with_indices_backward", ""),
    skip("nanmean"),
    skip("nanmedian"),
    skip("nanquantile"),
    skip("nansum"),
    skip("native_batch_norm"),
    skip("native_dropout_backward"),
    skip("narrow_copy"),
    skip("ne"),
    skip("new_empty"),
    skip("new_empty_strided"),
    skip("transpose"),
    skip("nn.functional.adaptive_avg_pool1d"),
    skip("nn.functional.adaptive_avg_pool2d"),
    skip("nn.functional.adaptive_avg_pool3d"),
    skip("nn.functional.adaptive_max_pool1d"),
    skip("nn.functional.adaptive_max_pool2d"),
    skip("nn.functional.adaptive_max_pool3d"),
    skip("nn.functional.alpha_dropout"),
    skip("nn.functional.avg_pool1d"),
    skip("nn.functional.avg_pool2d"),
    skip("nn.functional.avg_pool3d"),
    skip("nn.functional.batch_norm"),
    skip("nn.functional.batch_norm", "without_cudnn"),
    skip("nn.functional.bilinear"),
    skip("nn.functional.binary_cross_entropy"),
    skip("nn.functional.binary_cross_entropy_with_logits"),
    skip("nn.functional.celu"),
    skip("nn.functional.conv1d"),
    skip("nn.functional.conv2d"),
    skip("nn.functional.conv3d"),
    skip("nn.functional.conv_transpose1d"),
    skip("nn.functional.conv_transpose2d"),
    skip("nn.functional.conv_transpose3d"),
    skip("nn.functional.cosine_similarity"),
    skip("nn.functional.ctc_loss"),
    skip("nn.functional.dropout"),
    skip("nn.functional.dropout2d"),
    skip("nn.functional.dropout3d"),
    skip("nn.functional.elu"),
    skip("nn.functional.fractional_max_pool2d"),
    skip("nn.functional.fractional_max_pool3d"),
    skip("nn.functional.gaussian_nll_loss"),
    skip("nn.functional.glu"),
    skip("nn.functional.grid_sample"),
    skip("nn.functional.group_norm"),
    skip("nn.functional.hardshrink"),
    skip("nn.functional.hardsigmoid"),
    skip("nn.functional.hardswish"),
    skip("nn.functional.hardtanh"),
    skip("nn.functional.huber_loss"),
    skip("nn.functional.instance_norm"),
    skip("nn.functional.interpolate", "area"),
    skip("nn.functional.interpolate", "bicubic"),
    skip("nn.functional.interpolate", "bilinear"),
    skip("nn.functional.interpolate", "linear"),
    skip("nn.functional.interpolate", "nearest"),
    skip("nn.functional.interpolate", "nearest-exact"),
    skip("nn.functional.interpolate", "trilinear"),
    skip("nn.functional.leaky_relu"),
    skip("nn.functional.linear"),
    skip("nn.functional.local_response_norm"),
    skip("nn.functional.logsigmoid"),
    skip("nn.functional.margin_ranking_loss"),
    skip("nn.functional.max_pool1d"),
    skip("nn.functional.max_pool2d"),
    skip("nn.functional.max_pool3d"),
    skip("nn.functional.max_unpool1d"),
    skip("nn.functional.max_unpool1d", "grad"),
    skip("nn.functional.max_unpool2d"),
    skip("nn.functional.max_unpool2d", "grad"),
    skip("nn.functional.max_unpool3d"),
    skip("nn.functional.max_unpool3d", "grad"),
    skip("nn.functional.mish"),
    skip("nn.functional.mse_loss"),
    skip("nn.functional.multi_margin_loss"),
    skip("nn.functional.multi_head_attention_forward"),
    skip("nn.functional.multilabel_margin_loss"),
    skip("nn.functional.multilabel_soft_margin_loss"),
    skip("nn.functional.normalize"),
    skip("nn.functional.pad", "constant"),
    skip("nn.functional.pad", "reflect"),
    skip("nn.functional.pad", "replicate"),
    skip("nn.functional.pad", "replicate_negative"),
    skip("nn.functional.pairwise_distance"),
    skip("nn.functional.pdist"),
    skip("nn.functional.pixel_shuffle"),
    skip("nn.functional.pixel_unshuffle"),
    skip("nn.functional.poisson_nll_loss"),
    skip("nn.functional.prelu"),
    skip("nn.functional.relu6"),
    skip("nn.functional.rrelu"),
    skip("nn.functional.selu"),
    skip("nn.functional.smooth_l1_loss"),
    skip("nn.functional.soft_margin_loss"),
    skip("nn.functional.softplus"),
    skip("nn.functional.softshrink"),
    skip("nn.functional.threshold"),
    skip("nn.functional.triplet_margin_loss"),
    skip("nn.functional.triplet_margin_with_distance_loss"),
    skip("nn.functional.unfold"),
    skip("nn.functional.upsample_bilinear"),
    skip("nn.functional.upsample_nearest"),
    skip("nonzero"),
    skip("normal"),
    skip("normal", "number_mean"),
    skip("normal", "in_place"),
    skip("ormqr"),
    skip("ones"),
    skip("pca_lowrank"),
    skip("pinverse"),
    skip("polar"),
    skip("put"),
    skip("qr"),
    skip("quantile"),
    skip("rand_like"),
    skip("randint_like"),
    skip("randint"),
    skip("randn"),
    skip("randn_like"),
    skip("renorm"),
    skip("repeat_interleave"),
    skip("resize_"),
    skip("resize_as_"),
    skip("roll"),
    skip("rot90"),
    skip("rsub"),
    skip("scalar_tensor"),
    skip("scatter_add"),
    skip("scatter_reduce", "amax"),
    skip("scatter_reduce", "amin"),
    skip("scatter_reduce", "mean"),
    skip("scatter_reduce", "prod"),
    skip("scatter_reduce", "sum"),
    skip("searchsorted"),
    skip("select"),
    skip("select_scatter"),
    skip("sort"),
    skip("sparse.sampled_addmm"),
    skip("sparse.mm", "reduce"),
    skip("special.airy_ai"),
    skip("special.bessel_j0"),
    skip("special.bessel_j1"),
    skip("special.bessel_y0"),
    skip("special.bessel_y1"),
    skip("special.chebyshev_polynomial_t"),
    skip("special.chebyshev_polynomial_u"),
    skip("special.entr"),
    skip("special.erfcx"),
    skip("special.hermite_polynomial_h"),
    skip("special.hermite_polynomial_he"),
    skip("special.i0e"),
    skip("special.i1"),
    skip("special.i1e"),
    skip("special.laguerre_polynomial_l"),
    skip("special.log_ndtr"),
    skip("special.modified_bessel_i0"),
    skip("special.modified_bessel_i1"),
    skip("special.modified_bessel_k0"),
    skip("special.modified_bessel_k1"),
    skip("special.ndtri"),
    skip("special.scaled_modified_bessel_k0"),
    skip("special.scaled_modified_bessel_k1"),
    skip("special.spherical_bessel_j0"),
    skip("special.xlog1py"),
    skip("special.zeta"),
    skip("squeeze", "multiple"),
    skip("signal.windows.bartlett"),
    skip("signal.windows.blackman"),
    skip("signal.windows.cosine"),
    skip("signal.windows.exponential"),
    skip("signal.windows.gaussian"),
    skip("signal.windows.general_cosine"),
    skip("signal.windows.general_hamming"),
    skip("signal.windows.hamming"),
    skip("signal.windows.hann"),
    skip("signal.windows.nuttall"),
    skip("signal.windows.kaiser"),
    skip("stack"),
    skip("std"),
    skip("std", "unbiased"),
    skip("std_mean"),
    skip("std_mean", "unbiased"),
    skip("stft"),
    skip("svd_lowrank"),
    skip("take"),
    skip("tensor_split"),
    skip("to_sparse"),
    skip("trace"),
    skip("trapezoid"),
    skip("trapz"),
    skip("triangular_solve"),
    skip("tril"),
    skip("triu"),
    skip("unbind"),
    skip("unfold"),
    skip("unfold_copy"),
    skip("uniform"),
    skip("unflatten"),
    skip("unique_consecutive"),
    skip("unique"),
    skip("unsafe_split"),
    skip("unsafe_chunk"),
    skip("var_mean"),
    skip("var_mean", "unbiased"),
    skip("vdot"),
    skip("view_copy"),
    skip("zeros"),
    # ops inside this might even fail without dtensor
    # tests, as we rescale op db common test size factor (i.e. L, M, S)
    # which triggered the original function run failures with input
    # generation becomes wrong, we skip them for now but should enable later.
    # TODO: need to clean this list and remove all cases
    skip("argwhere"),
    skip("cumprod"),
    skip("__rmatmul__"),
    skip("meshgrid", "list_of_tensors"),
    skip("meshgrid", "variadic_tensors"),
    skip("nn.functional.scaled_dot_product_attention"),
    skip("nn.functional.softmin"),
    skip("nn.functional.embedding"),
    skip("nn.functional.embedding_bag"),
    skip("nn.functional.feature_alpha_dropout", "with_train"),
    skip("nn.functional.feature_alpha_dropout", "without_train"),
    skip("nn.functional.hinge_embedding_loss"),
    skip("nn.functional.cosine_embedding_loss"),
    skip("fft.hfft"),
    skip("fft.hfft2"),
    skip("fft.hfft2"),
    skip("fft.hfftn"),
    skip("fft.ifftn"),
    skip("fft.irfft"),
    skip("istft"),
    skip("isclose"),
    skip("isreal"),
    skip("matmul"),
    skip("masked.mean"),
    skip("masked.var"),
    skip("masked.std"),
    skip("masked.normalize"),
    skip("prod"),
    skip("_segment_reduce", "lengths"),
    skip("_segment_reduce", "offsets"),
    # TODO: fix the following ops
    skip("squeeze"),
    # npu not support or problematic
    skip("addmm"),
    skip("addmm", "decomposed"),
    skip("atan2"),
    skip("atleast_1d"),
    skip("atleast_2d"),
    skip("atleast_3d"),
    skip("broadcast_tensors"),
    skip("bucketize"),
    skip("cat"),
    skip("cdouble"),
    skip("cfloat"),
    skip("chalf"),
    skip("copysign"),
    skip("digamma"),
    skip("double"),
    skip("float_power"),
    skip("hypot"),
    skip("i0"),
    skip("igamma"),
    skip("igammac"),
    skip("lgamma"),
    skip("linalg.vector_norm"),
    skip("log_softmax", "with_dtype"),
    skip("logit"),
    skip("masked.softmax"),
    skip("masked.softmin"),
    skip("mm"),
    skip("mvlgamma", "mvlgamma_p_1"),
    skip("mvlgamma", "mvlgamma_p_3"),
    skip("mvlgamma", "mvlgamma_p_5"),
    skip("native_layer_norm"),
    skip("new_full"),
    skip("new_ones"),
    skip("new_zeros"),
    skip("nextafter"),
    skip("nn.functional.kl_div"),
    skip("nn.functional.l1_loss"),
    skip("nn.functional.soft_min", "with_dtype"),
    skip("ones_like"),
    skip("polygamma", "polygamma_n_0"),
    skip("polygamma", "polygamma_n_1"),
    skip("polygamma", "polygamma_n_2"),
    skip("polygamma", "polygamma_n_3"),
    skip("polygamma", "polygamma_n_4"),
    skip("softmax"),
    skip("softmax", "with_dtype"),
    skip("special.polygamma", "special_polygamma_n_0"),
    skip("to"),
    skip("zeros_like"),
    # These use cast execution time is too long
    skip("masked.norm"),
    skip("masked.sum"),
    skip("norm", "inf"),
    skip("norm"),
    skip("real"),
    skip("round", "decimals_3"),
    skip("sub"),
}

# Add a list of ops that are currently failing BW pass
skip_bw = [
    None,  # corresponds to the transpose ops 'H' and 'T'
    "torch.bucketize",
    "torch.conj_physical",
    "torch.eq",
    "torch.isfinite",
    "torch.isnan",
]

OP_DB_WORLD_SIZE = 4
# DEVICE_TYPE = "cuda" if torch.cuda.is_available() and torch.cuda.device_count() >= OP_DB_WORLD_SIZE else "cpu"
# TODO: debug cuda illegal memory access issue and re-enable cuda tests
DEVICE_TYPE = "npu"


class TestDTensorOps(DTensorOpTestBase):
    @property
    def world_size(self) -> int:
        return OP_DB_WORLD_SIZE

    # only allow float dytpe for now, we can relax this constraint
    # when feel necessary later (i.e when adding quantization support).
    @unittest.skipIf(TEST_WITH_ASAN, "Skipped under ASAN")
    @suppress_warnings
    @ops(op_db, allowed_dtypes=(torch.float,))
    @skipOps("TestDTensorOps", "test_dtensor_op_db", dtensor_fails)
    @with_comms
    def test_dtensor_op_db(self, dtype, op):
        self.mesh = DeviceMesh(DEVICE_TYPE, torch.arange(self.world_size))

        # test each op with dist tensor inputs and normal inputs
        def test():
            samples = op.sample_inputs(DEVICE_TYPE, dtype, requires_grad=True)
            for sample_input in samples:
                args = [sample_input.input] + list(sample_input.args)
                kwargs = sample_input.kwargs

                self.run_dtensor_crossref(op.op, args, kwargs)
                # we need to figure out a way to test the out variant, out variant testing
                # is tricky, as we need to pre allocate the dtensor out, some of them rely
                # on sharding placements to be pre-known (i.e. mm.out)
                # if isinstance(expected, torch.Tensor) and op.supports_out:
                #     func(*args, **kwargs, out=expected)

        self.check_dtensor_func(test, op)

    def assert_ref_dtensor_equal(self, dtensor_rs, rs):
        flat_dtensor_rs = pytree.tree_leaves(dtensor_rs)
        flat_rs = pytree.tree_leaves(rs)
        self.assertEqual(len(flat_dtensor_rs), len(flat_rs))
        for dtensor_r, r in zip(flat_dtensor_rs, flat_rs):
            if not isinstance(r, torch.Tensor):
                continue

            self.assertIsInstance(dtensor_r, torch.Tensor)
            self.assertEqualOnRank(
                dtensor_r.shape,
                r.shape,
                f"Shape mismatch! original shape:{r.shape}, dtensor shape: {dtensor_r.shape}",
            )
            self.assertEqualOnRank(
                dtensor_r.requires_grad,
                r.requires_grad,
                "op result requires_grad mismatch!"
                f"original requires_grad: {r.requires_grad}, "
                f"dtensor requires_grad: {dtensor_r.requires_grad}",
            )

            self.assertEqualOnRank(dtensor_r, r)

    def run_dtensor_crossref(self, func, args, kwargs):
        to_dtensor = DTensorConverter(self.mesh, args, kwargs)

        def concat_res_if_necessary(func, res: object) -> object:
            # concat the result on corresponding dim for ops like
            # split, so that we can call backward on a single tensor
            if (resolve_name(func) is not None) and ("split" in resolve_name(func)):
                dim = args[2] if len(args) == 3 else 0
                return torch.cat(res, dim=dim)
            else:
                return res

        # TODO: also handle cases where func raise an exception
        rs = func(*args, **kwargs)
        rs = concat_res_if_necessary(func, rs)

        def to_replicate(e: object) -> object:
            return e.full_tensor() if isinstance(e, DTensor) else e

        try:
            # Suppress warnings, this doesn't matter for test_meta.py
            # but it does matter if you want to use this decorator
            # for cross-ref testing, as some tests may be looking at
            # errors
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                # for every comb of sharding choices, we test if it works
                for dtensor_args, dtensor_kwargs in to_dtensor:
                    # Only attempt if we managed to convert all tensors to DTensor
                    # (if any of them failed, we're in a mixed tensor situation and
                    # this is not allowed in DTensor)
                    if to_dtensor.successful():
                        # Handle special cases first if there's any
                        # Suppress warnings, this doesn't matter for test_meta.py
                        # but it does matter if you want to use this decorator
                        # for cross-ref testing, as some tests may be looking at
                        # errors
                        dtensor_rs = func(*dtensor_args, **dtensor_kwargs)

                        # we need to skip tests containing tensors of zero elements for now.
                        # see issue: https://github.com/pytorch/tau/issues/470
                        # TODO remove this once issue above fixed.
                        flat_args = pytree.tree_leaves(dtensor_rs)
                        if any(
                            isinstance(e, torch.Tensor) and e.numel() == 0
                            for e in flat_args
                        ):
                            continue

                        # redistribute/all_gather the results to compare with normal output
                        dtensor_rs = tree_map(to_replicate, dtensor_rs)
                        dtensor_rs = concat_res_if_necessary(func, dtensor_rs)
                        try:
                            if resolve_name(func) not in skip_bw:
                                if isinstance(dtensor_rs, DTensor):
                                    dtensor_rs.to_local().sum().backward()
                                elif isinstance(dtensor_rs, tuple):
                                    dtensor_rs[0].to_local().sum().backward()

                        except Exception as e:
                            # TODO(anj): Remove this guard exception after gaining more confidence.
                            if torch.distributed.get_rank() == 0:
                                print(
                                    f"failed to run BW: {resolve_name(func)}, {func}, {str(e)})"
                                )
                        self.assert_ref_dtensor_equal(dtensor_rs, rs)
                    else:
                        raise RuntimeError(
                            f"failed to convert args to DTensor; "
                            f"originally (*{args}, **{kwargs})"
                        )
        except Exception as e:
            raise RuntimeError(
                f"failed to run: {resolve_name(func)}, with (*{args}, **{kwargs})"
            ) from e

        return rs

    def check_dtensor_func(self, test_func, opinfo, dry_run=False):
        try:
            test_func()
        except Exception:
            if not dry_run:
                raise
            if dist.get_rank() == 0:
                if opinfo.variant_test_name:
                    print(f"skip('{opinfo.name}', '{opinfo.variant_test_name}'),")
                else:
                    print(f"skip('{opinfo.name}'),")


# only instantiate tests for DEVICE_TYPE alone (i.e. either CPU or GPU)
instantiate_device_type_tests(TestDTensorOps, globals(), only_for='privateuse1')


if __name__ == "__main__":
    run_tests()
