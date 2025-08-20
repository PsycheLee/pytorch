// ${generated_comment}

#include <ATen/core/LegacyTypeDispatch.h>
#include <ATen/EmptyTensor.h>
#include <ATen/FunctionalTensorWrapper.h>
#include <ATen/MemoryOverlap.h>
#include <torch/library.h>

#include <ATen/Operators.h>
#include <ATen/NativeFunctions.h>
#include "torch_npu/csrc/aten/CustomFunctions.h"
#include "torch_npu/csrc/core/npu/NPUException.h"


namespace at_npu {
namespace functionalization {

// This keyset is used by functionalization when it calls into meta kernels
// to accurately propagate stride metadata.
// Exclude any modes: the purpose of calling into meta kernels is only as an implementation
// detail to perform shape inference, and we don't want any modal keys to run.
// Specifically, we want to prevent functionalization and Python modes from running.
constexpr auto exclude_keys_for_meta_dispatch =
    c10::functorch_transforms_ks |
    c10::DispatchKeySet({
        c10::DispatchKey::FuncTorchDynamicLayerBackMode,
        c10::DispatchKey::FuncTorchDynamicLayerFrontMode,
        c10::DispatchKey::Python
    });

// Helper around at::has_internal_overlap.
// The ATen util is used in hot-path eager mode: it's always fast,
// but might return TOO_HARD sometimes.
// During functionalization, we're ok taking a bit longer
// to detect memory overlap.
inline bool has_internal_overlap_helper(const at::Tensor t)
{
    auto has_overlap = at::has_internal_overlap(t);
    if (has_overlap == at::MemOverlap::Yes) {
        return true;
    }
    if (has_overlap == at::MemOverlap::No) {
        return false;
    }
    return false;
}


inline at::Tensor to_meta(const at::Tensor& t)
{
    if (!t.defined()) return t;
    return at::native::empty_strided_meta_symint(t.sym_sizes(), t.sym_strides(),
        c10::make_optional(t.scalar_type()) /* dtype */, c10::make_optional(t.layout() /* layout */),
        c10::make_optional(c10::Device(at::kMeta)) /* device */, c10::nullopt /* pin_memory */);
}

inline c10::optional<at::Tensor> to_meta(const c10::optional<at::Tensor>& t)
{
    if (t.has_value()) {
        return c10::make_optional<at::Tensor>(to_meta(*t));
    }
    return c10::nullopt;
}

inline std::vector<at::Tensor> to_meta(at::ITensorListRef t_list)
{
    std::vector<at::Tensor> outputs;
    outputs.reserve(t_list.size());
    for (const auto& tensor : t_list) {
        outputs.push_back(to_meta(tensor));
    }
    return outputs;
}

inline c10::List<at::Tensor> to_meta(const c10::List<at::Tensor>& t_list)
{
    c10::List<at::Tensor> outputs;
    outputs.reserve(t_list.size());
    for (const auto i : c10::irange(t_list.size())) {
        outputs.push_back(to_meta(t_list[i]));
    }
    return outputs;
}

inline c10::List<c10::optional<at::Tensor>> to_meta(const c10::List<c10::optional<at::Tensor>>& t_list)
{
    c10::List<c10::optional<at::Tensor>> outputs;
    outputs.reserve(t_list.size());
    for (const auto i : c10::irange(t_list.size())) {
        outputs.push_back(to_meta(t_list[i]));
    }
    return outputs;
}

::std::tuple<at::Tensor, at::Tensor> npu_scatter_pa_kv_cache_functional(c10::DispatchKeySet dispatchKeySet,
    const at::Tensor& key, const at::Tensor& value, const at::Tensor& key_cache, const at::Tensor& value_cache,
    const at::Tensor& slot_mapping, const c10::optional<at::Tensor>& compress_lens,
    const c10::optional<at::Tensor>& compress_seq_offsets, const c10::optional<at::Tensor>& seq_lens,
    at::TensorList out)
{
    at::Tensor key_cache_ref = out[0];
    at::Tensor value_cache_ref = out[1];
    at::functionalization::impl::sync(key);
    at::functionalization::impl::sync(value);
    at::functionalization::impl::sync(slot_mapping);
    at::functionalization::impl::sync(compress_lens);
    at::functionalization::impl::sync(compress_seq_offsets);
    at::functionalization::impl::sync(seq_lens);
    at::functionalization::impl::sync(key_cache_ref);
    at::functionalization::impl::sync(value_cache_ref);

    auto key_unwarp = at::functionalization::impl::from_functional_tensor(key);
    auto value_unwarp = at::functionalization::impl::from_functional_tensor(value);
    auto slot_mapping_unwarp = at::functionalization::impl::from_functional_tensor(slot_mapping);
    auto compress_lens_unwarp = at::functionalization::impl::from_functional_tensor(compress_lens);
    auto compress_seq_offsets_unwarp = at::functionalization::impl::from_functional_tensor(compress_seq_offsets);
    auto seq_lens_unwarp = at::functionalization::impl::from_functional_tensor(seq_lens);
    auto key_cache_ref_unwarp = at::functionalization::impl::from_functional_tensor(key_cache_ref);
    auto value_cache_ref_unwarp = at::functionalization::impl::from_functional_tensor(value_cache_ref);

    at::Tensor tmp_input1;
    at::Tensor tmp_input2;
    {
        at::AutoDispatchSkipFunctionalize guard;
        auto tmp_result = at_npu::native::custom_ops::npu_scatter_pa_kv_cache(key_unwarp, value_unwarp,
            key_cache_ref_unwarp, value_cache_ref_unwarp, slot_mapping_unwarp, compress_lens_unwarp,
            compress_seq_offsets_unwarp, seq_lens_unwarp);
        tmp_input1 = std::get<0>(tmp_result);
        tmp_input2 = std::get<1>(tmp_result);
    }

    at::functionalization::impl::replace_(key_cache_ref, tmp_input1);
    at::functionalization::impl::replace_(value_cache_ref, tmp_input2);
    at::functionalization::impl::commit_update(key_cache_ref);
    at::functionalization::impl::commit_update(value_cache_ref);
    at::functionalization::impl::sync(key_cache_ref);
    at::functionalization::impl::sync(value_cache_ref);
    return ::std::tuple<at::Tensor, at::Tensor>(key_cache_ref, value_cache_ref);
}

${func_definitions}

}  // namespace functionalization

namespace {

TORCH_LIBRARY_IMPL(npu, Functionalize, m) {
    ${func_registrations};
    m.impl("npu_scatter_pa_kv_cache.out", TORCH_FN(functionalization::npu_scatter_pa_kv_cache_functional));
}

}  // namespace

} // namespace at_npu
