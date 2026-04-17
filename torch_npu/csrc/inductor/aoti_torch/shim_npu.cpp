#include <ATen/TensorUtils.h>
#include <ATen/ops/empty_strided.h>
#include <ATen/ops/from_blob.h>
#include <c10/core/DeviceType.h>
#include <c10/core/ScalarType.h>
#include <torch_npu/csrc/core/npu/NPUCachingAllocator.h>
#include <torch_npu/csrc/core/npu/NPUFunctions.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/inductor/aoti_torch/c/shim.h>
#include <torch_npu/csrc/inductor/aoti_torch/utils.h>
#include <torch_npu/csrc/inductor/inductor_ops.h>

#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#ifdef __cplusplus
extern "C" {
#endif
int32_t aoti_torch_device_type_npu() { return (int32_t)c10::DeviceType::PrivateUse1; }

#ifdef __cplusplus
} // extern "C"
#endif

namespace {
enum class NPUAOTIStreamGuardMode : uint8_t {
    MANAGED,
    EXTERNAL,
};

struct NPUAOTIStreamGuard {
    NPUAOTIStreamGuardMode mode = NPUAOTIStreamGuardMode::MANAGED;
    c10_npu::NPUStreamGuard* managed_guard = nullptr;
    c10_npu::NPUGuard* device_guard = nullptr;
    c10::DeviceIndex device_index = -1;
    aclrtStream raw_stream = nullptr;
};

thread_local std::unordered_map<c10::DeviceIndex, std::vector<aclrtStream>> aoti_external_stream_stack;

std::mutex& registered_external_npu_streams_mutex()
{
    static std::mutex mutex;
    return mutex;
}

std::unordered_map<void*, c10::DeviceIndex>& registered_external_npu_streams()
{
    static std::unordered_map<void*, c10::DeviceIndex> streams;
    return streams;
}

static c10::Device c10_device(int32_t device_type, int32_t device_index)
{
    if (device_type == aoti_torch_device_type_cpu()) {
        return c10::Device(static_cast<c10::DeviceType>(device_type));
    } else {
        return c10::Device(static_cast<c10::DeviceType>(device_type), static_cast<c10::DeviceIndex>(device_index));
    }
}

static void check_aclrt_success(aclError err, const char* op)
{
    TORCH_CHECK(
        err == ACL_ERROR_NONE,
        op,
        " failed with error code ",
        err);
}

static c10::DeviceIndex normalize_npu_device_index(int32_t device_index)
{
    if (device_index == -1) {
        return c10_npu::current_device();
    }

    const auto normalized = static_cast<c10::DeviceIndex>(device_index);
    const auto device_count = c10_npu::device_count();
    TORCH_CHECK(
        normalized >= 0 && normalized < device_count,
        "invalid device index ",
        device_index,
        ", valid device index range is [0, ",
        device_count,
        ")");
    return normalized;
}

static aclrtStream get_current_aoti_npu_stream(c10::DeviceIndex device_index)
{
    auto it = aoti_external_stream_stack.find(device_index);
    if (it != aoti_external_stream_stack.end() && !it->second.empty()) {
        return it->second.back();
    }
    return c10_npu::getCurrentNPUStream(device_index).stream(false);
}

static void register_external_npu_stream(void* stream, c10::DeviceIndex device_index)
{
    TORCH_CHECK(stream != nullptr, "stream is nullptr");
    std::lock_guard<std::mutex> lock(registered_external_npu_streams_mutex());
    registered_external_npu_streams().insert_or_assign(stream, device_index);
}

static void unregister_external_npu_stream(void* stream, c10::DeviceIndex device_index)
{
    TORCH_CHECK(stream != nullptr, "stream is nullptr");
    std::lock_guard<std::mutex> lock(registered_external_npu_streams_mutex());
    auto it = registered_external_npu_streams().find(stream);
    TORCH_CHECK(
        it != registered_external_npu_streams().end(),
        "external NPU stream is not registered");
    TORCH_CHECK(
        it->second == device_index,
        "external NPU stream was registered for device ",
        it->second,
        ", but unregister was requested for device ",
        device_index);
    registered_external_npu_streams().erase(it);
}

static bool is_registered_external_npu_stream(
    void* stream,
    c10::DeviceIndex device_index)
{
    std::lock_guard<std::mutex> lock(registered_external_npu_streams_mutex());
    auto it = registered_external_npu_streams().find(stream);
    return it != registered_external_npu_streams().end() && it->second == device_index;
}

static void enter_external_aoti_npu_stream_scope(
    aclrtStream stream,
    c10::DeviceIndex device_index)
{
    TORCH_CHECK(stream != nullptr, "stream is nullptr");
    const auto current_stream = get_current_aoti_npu_stream(device_index);
    if (current_stream != stream) {
        check_aclrt_success(
            aclrtUseStreamResInCurrentThread(stream),
            "aclrtUseStreamResInCurrentThread");
    }
    aoti_external_stream_stack[device_index].push_back(stream);
}

static void exit_external_aoti_npu_stream_scope(
    aclrtStream stream,
    c10::DeviceIndex device_index)
{
    auto it = aoti_external_stream_stack.find(device_index);
    TORCH_CHECK(
        it != aoti_external_stream_stack.end() && !it->second.empty(),
        "No active external NPU stream scope on device ",
        device_index);
    TORCH_CHECK(
        it->second.back() == stream,
        "Mismatched external NPU stream scope on device ",
        device_index);

    it->second.pop_back();
    const auto restore_stream =
        (it->second.empty() ? c10_npu::getCurrentNPUStream(device_index).stream(false)
                            : it->second.back());
    if (it->second.empty()) {
        aoti_external_stream_stack.erase(it);
    }

    if (stream != restore_stream) {
        check_aclrt_success(
            aclrtUnuseStreamResInCurrentThread(stream),
            "aclrtUnuseStreamResInCurrentThread");
        if (restore_stream != nullptr) {
            check_aclrt_success(
                aclrtUseStreamResInCurrentThread(restore_stream),
                "aclrtUseStreamResInCurrentThread(restore)");
        }
    }
}
} // namespace

AOTITorchError aoti_torch_create_tensor_from_blob_npu(void* data, int64_t ndim, const int64_t* sizes_ptr,
                                                      const int64_t* strides_ptr, int64_t storage_offset, int32_t dtype,
                                                      int32_t device_type, int32_t device_index,
                                                      AtenTensorHandle* ret_new_tensor)
{
    AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
        c10::IntArrayRef sizes(sizes_ptr, ndim);
        c10::IntArrayRef strides(strides_ptr, ndim);
        c10::Device device = c10_device(device_type, device_index);
        c10::TensorOptions options = c10::TensorOptions().device(device).dtype(static_cast<c10::ScalarType>(dtype));
        *ret_new_tensor = torch::aot_inductor::new_tensor_handle(
            // data == nullptr can happen for a 0-size tensor
            (data != nullptr) ? at::for_blob(data, sizes)
                                    .strides(strides)
                                    .storage_offset(storage_offset)
                                    .options(options)
                                    .make_tensor()
                              : at::empty_strided(sizes, strides, options));
    });
}

AOTITorchError aoti_torch_create_tensor_from_blob_npu_v2(void* data, int64_t ndim, const int64_t* sizes_ptr,
                                                         const int64_t* strides_ptr, int64_t storage_offset,
                                                         int32_t dtype, int32_t device_type, int32_t device_index,
                                                         AtenTensorHandle* ret_new_tensor, int32_t layout,
                                                         const uint8_t* opaque_metadata, int64_t opaque_metadata_size)
{
    return aoti_torch_create_tensor_from_blob_v2(
        data,
        ndim,
        sizes_ptr,
        strides_ptr,
        storage_offset,
        dtype,
        device_type,
        device_index,
        ret_new_tensor,
        layout,
        opaque_metadata,
        opaque_metadata_size);
}

AOTITorchError aoti_torch_create_npu_guard(int32_t device_index, NPUGuardHandle* ret_guard)
{
    AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
        c10_npu::NPUGuard* guard = new c10_npu::NPUGuard(static_cast<c10::DeviceIndex>(device_index));
        *ret_guard = reinterpret_cast<NPUGuardHandle>(guard);
    });
}

AOTITorchError aoti_torch_delete_npu_guard(NPUGuardHandle guard)
{
    AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
        delete reinterpret_cast<c10_npu::NPUGuard*>(guard);
    });
}

AOTITorchError aoti_torch_npu_guard_set_index(NPUGuardHandle guard, int32_t device_index)
{
    AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
        reinterpret_cast<c10_npu::NPUGuard*>(guard)->set_index(static_cast<c10::DeviceIndex>(device_index));
    });
}

AOTITorchError aoti_torch_create_npu_stream_guard(void* stream, int32_t device_index, NPUStreamGuardHandle* ret_guard)
{
    AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
        TORCH_CHECK(ret_guard != nullptr, "ret_guard is nullptr");
        *ret_guard = nullptr;

        const auto normalized_device_index = normalize_npu_device_index(device_index);
        auto raw_stream = static_cast<aclrtStream>(stream);
        TORCH_CHECK(raw_stream != nullptr, "stream is nullptr");

        auto guard = std::make_unique<NPUAOTIStreamGuard>();
        c10_npu::NPUStream managed_stream = c10_npu::getDefaultNPUStream(normalized_device_index);
        if (c10_npu::tryGetNPUStreamFromAclrtStream(
                raw_stream,
                &managed_stream,
                normalized_device_index)) {
            guard->mode = NPUAOTIStreamGuardMode::MANAGED;
            guard->managed_guard =
                new c10_npu::NPUStreamGuard(static_cast<c10::Stream>(managed_stream));
        } else {
            TORCH_CHECK(
                is_registered_external_npu_stream(stream, normalized_device_index),
                "The aclrtStream is not managed by torch_npu and has not been registered as an external NPU stream on device ",
                normalized_device_index);
            guard->mode = NPUAOTIStreamGuardMode::EXTERNAL;
            guard->device_index = normalized_device_index;
            guard->raw_stream = raw_stream;
            guard->device_guard = new c10_npu::NPUGuard(normalized_device_index);
            enter_external_aoti_npu_stream_scope(raw_stream, normalized_device_index);
        }

        *ret_guard = reinterpret_cast<NPUStreamGuardHandle>(guard.release());
    });
}

AOTITorchError aoti_torch_register_npu_external_stream(
    void* stream,
    int32_t device_index)
{
    AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
        const auto normalized_device_index = normalize_npu_device_index(device_index);
        register_external_npu_stream(stream, normalized_device_index);
    });
}

AOTITorchError aoti_torch_unregister_npu_external_stream(
    void* stream,
    int32_t device_index)
{
    AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
        const auto normalized_device_index = normalize_npu_device_index(device_index);
        unregister_external_npu_stream(stream, normalized_device_index);
    });
}

AOTITorchError aoti_torch_delete_npu_stream_guard(NPUStreamGuardHandle guard)
{
    AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
        auto guard_ptr = std::unique_ptr<NPUAOTIStreamGuard>(
            reinterpret_cast<NPUAOTIStreamGuard*>(guard));
        if (!guard_ptr) {
            return AOTI_TORCH_SUCCESS;
        }

        if (guard_ptr->mode == NPUAOTIStreamGuardMode::MANAGED) {
            delete guard_ptr->managed_guard;
            guard_ptr->managed_guard = nullptr;
        } else {
            exit_external_aoti_npu_stream_scope(
                guard_ptr->raw_stream,
                guard_ptr->device_index);
            delete guard_ptr->device_guard;
            guard_ptr->device_guard = nullptr;
        }
    });
}

AOTITorchError aoti_torch_get_current_npu_stream(int32_t device_index, void** ret_stream)
{
    AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
        TORCH_CHECK(ret_stream != nullptr, "ret_stream is nullptr");
        const auto normalized_device_index = normalize_npu_device_index(device_index);
        *ret_stream = reinterpret_cast<void*>(get_current_aoti_npu_stream(normalized_device_index));
    });
}

AOTITorchError aoti_torch_npu_caching_allocator_raw_alloc(uint64_t nbytes, void** ret_ptr)
{
    AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
        if (nbytes == 0) {
            *ret_ptr = nullptr;
            return AOTI_TORCH_SUCCESS;
        }

        *ret_ptr = c10_npu::NPUCachingAllocator::raw_alloc(nbytes);

        TORCH_CHECK(*ret_ptr != nullptr, "Failed to allocate ", nbytes, " bytes from NPU caching allocator");
    });
}

AOTITorchError aoti_torch_npu_caching_allocator_raw_delete(void* ptr)
{
    AOTI_TORCH_CONVERT_EXCEPTION_TO_ERROR_CODE({
        if (ptr != nullptr) {
            c10_npu::NPUCachingAllocator::raw_delete(ptr);
        }
    });
}
