#include <torch/csrc/distributed/c10d/SymmetricMemory.hpp>
#include <cstdint>
#include "torch_npu/csrc/core/npu/NPUException.h"
#include "torch_npu/csrc/core/npu/NPUFunctions.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/core/npu/register/OptionsManager.h"
#include "torch_npu/csrc/logging/LogContext.h"
#include "torch_npu/csrc/distributed/symm_mem/NPUSymmetricMemoryUtils.hpp"
#include "torch_npu/csrc/distributed/symm_mem/NPUSHMEMInterface.h"
#include "torch_npu/csrc/distributed/symm_mem/NPUSHMEMExtension.h"
#include "torch_npu/csrc/distributed/symm_mem/NPUSHMEMSymmetricMemory.hpp"

namespace c10d::npushmem_extension {

static std::shared_ptr<npu_logging::Logger> logger = npu_logging::logging().getLogger("torch_npu.symmetric_memory");
using c10d::symmetric_memory::NPUStoreExchange;
static NPUStoreExchange storeExchange = NPUStoreExchange("npushmem_ext");
static NPUStoreExchange collectiveStoreExchange = NPUStoreExchange("npushmem_ext_collective");

namespace {

inline aclrtStream get_current_stream(const at::Tensor& tensor)
{
    return c10_npu::getCurrentNPUStream(tensor.device().index()).stream();
}

inline void sync_current_stream(const at::Tensor& tensor)
{
    // For host-side SHMEM APIs, synchronize current stream first so that
    // tensor writes enqueued before collective/one-sided ops are visible.
    auto stream = get_current_stream(tensor);
    c10_npu::stream_synchronize(stream);
}

inline void check_peer_in_world(int64_t peer, int world_size, const char* op_name)
{
    TORCH_CHECK(peer >= 0 && peer < world_size,
        op_name, ": peer must be in [0, ", world_size, "], got ", peer,
        DIST_ERROR(ErrCode::PARAM));
}

inline c10::intrusive_ptr<c10d::symmetric_memory::NPUSHMEMSymmetricMemory> as_npushmem_symm_mem(
    const c10::intrusive_ptr<c10d::symmetric_memory::SymmetricMemory>& hdl,
    const char* op_name)
{
    auto npushmem_hdl =
        c10::dynamic_intrusive_pointer_cast<c10d::symmetric_memory::NPUSHMEMSymmetricMemory>(hdl);
    TORCH_CHECK(npushmem_hdl,
        op_name, ": expected NPUSHMEM symmetric memory handle",
        DIST_ERROR(ErrCode::INTERNAL));
    return npushmem_hdl;
}

} // namespace

void initialize_npushmem_with_store(
    c10::intrusive_ptr<c10d::Store> store,
    int rank,
    int world_size)
{
    static bool is_initialized = false;
    if (is_initialized) {
        return;
    }

    logger->debug("NPUSHMEMSymmetricMemoryAllocator initialize_npushmem_with_store, rank is %d, world_size is %d.", rank, world_size);

    uint32_t status = c10d::symmetric_memory::Aclshmemx_set_conf_store_tls(false, nullptr, 0);
    TORCH_CHECK(status == 0, "shmem_set_conf_store_tls failed, status is ", status, DIST_ERROR(ErrCode::INTERNAL));

    int64_t init_size = c10_npu::option::OptionsManager::GetShmemSymmetricSize();
    auto init_sizes = storeExchange.all_gather(store, rank, world_size, init_size);
    for (int r = 0; r < world_size; ++r) {
        TORCH_CHECK(
            init_sizes[r] == init_size,
            "NPU_SHMEM_SYMMETRIC_SIZE must be identical across all ranks. "
            "rank ", rank, " uses ", init_size, " bytes, while rank ", r,
            " uses ", init_sizes[r], " bytes.",
            DIST_ERROR(ErrCode::VALUE));
    }
    if (c10d::symmetric_memory::Aclshmemx_get_uniqueid_exist()) {
        // gitcode version
        aclshmemx_uniqueid_t unique_id = ACLSHMEM_UNIQUEID_INITIALIZER;
        if (rank == 0) {
            status = c10d::symmetric_memory::Aclshmemx_get_uniqueid(&unique_id);
            TORCH_CHECK(status == 0, "aclshmemx_get_uniqueid failed, status is ", status, DIST_ERROR(ErrCode::INTERNAL));
            logger->debug("NPUSHMEMSymmetricMemoryAllocator initialize_npushmem_with_store, aclshmemx_get_uniqueid rank is %d, version %d, internal is %s.",
                rank, unique_id.version, unique_id.internal);
        }
        auto unique_ids = storeExchange.all_gather(store, rank, world_size, unique_id);
        logger->debug("NPUSHMEMSymmetricMemoryAllocator initialize_npushmem_with_store, unique_id rank is %d, version %d, internal is %s.",
            rank, unique_ids[0].version, unique_ids[0].internal);

        aclshmemx_init_attr_t attr{};
        logger->debug("NPUSHMEMSymmetricMemoryAllocator initialize_npushmem_with_store, start aclshmemx_set_attr_uniqueid_args rank is %d, world_size is %d, size is %llu.",
            rank, world_size, init_size);

        status = c10d::symmetric_memory::Aclshmemx_set_attr_uniqueid_args(rank, world_size, init_size, &unique_ids[0], &attr);
        TORCH_CHECK(status == 0, "aclshmemx_set_attr_uniqueid_args failed, status is ", status, DIST_ERROR(ErrCode::INTERNAL));

        status = c10d::symmetric_memory::Aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_UNIQUEID, &attr);
        TORCH_CHECK(status == 0, "aclshmemx_init_attr failed, status is ", status, DIST_ERROR(ErrCode::INTERNAL));
        logger->debug("NPUSHMEMSymmetricMemoryAllocator initialize_npushmem_with_store success, rank is %d, world_size is %d.", rank, world_size);
    } else {
        shmem_uniqueid_t unique_id = SHMEM_UNIQUEID_INITIALIZER;
        if (rank == 0) {
            status = c10d::symmetric_memory::Shmemx_get_uniqueid(&unique_id);
            TORCH_CHECK(status == 0, "shmem_get_uniqueid failed, status is ", status, DIST_ERROR(ErrCode::INTERNAL));
            logger->debug("NPUSHMEMSymmetricMemoryAllocator initialize_npushmem_with_store, Shmem_get_uniqueid rank is %d, version %d, internal is %s.",
                rank, unique_id.version, unique_id.internal);
        }
        auto unique_ids = storeExchange.all_gather(store, rank, world_size, unique_id);
        logger->debug("NPUSHMEMSymmetricMemoryAllocator initialize_npushmem_with_store, unique_id rank is %d, version %d, internal is %s.",
            rank, unique_ids[0].version, unique_ids[0].internal);

        shmem_init_attr_t* attributes;
        logger->debug("NPUSHMEMSymmetricMemoryAllocator initialize_npushmem_with_store, start shmem_set_attr rank is %d, world_size is %d, size is %llu.",
            rank, world_size, init_size);
        status = c10d::symmetric_memory::Shmem_set_attr(rank, world_size, init_size, nullptr, &attributes);
        TORCH_CHECK(status == 0, "shmem_set_attr failed, status is ", status, DIST_ERROR(ErrCode::INTERNAL));
        logger->debug("NPUSHMEMSymmetricMemoryAllocator initialize_npushmem_with_store, end shmem_set_attr rank is %d, world_size is %d, size is %llu.",
            rank, world_size, init_size);

        status = c10d::symmetric_memory::Shmem_set_attr_uniqueid_args(rank, world_size, &unique_ids[0], attributes);
        TORCH_CHECK(status == 0, "shmem_set_attr_uniqueid_args failed, status is ", status, DIST_ERROR(ErrCode::INTERNAL));
        logger->debug("NPUSHMEMSymmetricMemoryAllocator initialize_npushmem_with_store success, rank is %d, world_size is %d.", rank, world_size);
    }
    is_initialized = true;
}

void nvshmem_put(at::Tensor& tensor, int64_t peer)
{
    TORCH_CHECK(tensor.is_contiguous(),
        "put op currently supports contiguous tensors only", DIST_ERROR(ErrCode::PARAM));
    auto hdl = c10d::symmetric_memory::rendezvous(tensor, "0");
    auto npushmem_hdl = as_npushmem_symm_mem(hdl, "nvshmem_put");
    auto rank = hdl->get_rank();
    check_peer_in_world(peer, hdl->get_world_size(), "nvshmem_put");
    void* buffer_ptr = hdl->get_buffer_ptrs()[rank];
    auto buffer_size = tensor.numel() * tensor.element_size();

    at::DeviceGuard device_guard(tensor.device());
    auto stream = get_current_stream(tensor);
    auto global_peer = npushmem_hdl->get_rank_to_global_rank().at(peer);
    // Write local tensor payload to the corresponding symmetric buffer on peer.
    c10d::symmetric_memory::Aclshmemx_putmem_on_stream(
        buffer_ptr,
        tensor.mutable_data_ptr(),
        buffer_size,
        global_peer,
        stream);
}

void nvshmem_get(at::Tensor& tensor, int64_t peer)
{
    TORCH_CHECK(tensor.is_contiguous(),
        "get op currently supports contiguous tensors only", DIST_ERROR(ErrCode::PARAM));
    auto hdl = c10d::symmetric_memory::rendezvous(tensor, "0");
    auto npushmem_hdl = as_npushmem_symm_mem(hdl, "nvshmem_get");
    auto rank = hdl->get_rank();
    check_peer_in_world(peer, hdl->get_world_size(), "nvshmem_get");
    void* buffer_ptr = hdl->get_buffer_ptrs()[rank];
    auto buffer_size = tensor.numel() * tensor.element_size();

    at::DeviceGuard device_guard(tensor.device());
    auto stream = get_current_stream(tensor);
    auto global_peer = npushmem_hdl->get_rank_to_global_rank().at(peer);
    // Pull peer symmetric buffer content into local tensor.
    c10d::symmetric_memory::Aclshmemx_getmem_on_stream(
        tensor.mutable_data_ptr(),
        buffer_ptr,
        buffer_size,
        global_peer,
        stream);
}

at::Tensor nvshmem_broadcast(at::Tensor& input, int64_t root, const std::string& group_name)
{
    TORCH_CHECK(input.is_contiguous(),
        "broadcast op currently supports contiguous tensors only", DIST_ERROR(ErrCode::PARAM));
    auto input_hdl = c10d::symmetric_memory::rendezvous(input, group_name);
    auto npushmem_hdl = as_npushmem_symm_mem(input_hdl, "nvshmem_broadcast");
    auto rank = input_hdl->get_rank();
    auto world_size = input_hdl->get_world_size();
    TORCH_CHECK(root >= 0 && root < world_size,
        "root must be smaller than group size", DIST_ERROR(ErrCode::PARAM));

    // Ensure local writes are visible before entering cross-rank synchronization.
    sync_current_stream(input);

    // Use Store barrier to avoid rank skew causing indefinite wait/timeout.
    auto& group_info = c10d::symmetric_memory::get_group_info(group_name);
    collectiveStoreExchange.barrier(group_info.store, rank, world_size);

    if (rank == root) {
        return input;
    }

    auto stream = get_current_stream(input);
    void* root_ptr = input_hdl->get_buffer_ptrs().at(root);
    auto buffer_size = input.numel() * input.element_size();
    auto global_root = npushmem_hdl->get_rank_to_global_rank().at(root);
    // Non-root rank fetches root payload from root symmetric buffer.
    c10d::symmetric_memory::Aclshmemx_getmem_on_stream(
        input.mutable_data_ptr(),
        root_ptr,
        buffer_size,
        global_root,
        stream);
    return input;
}

at::Tensor nvshmem_all_to_all(at::Tensor& input, at::Tensor& out, std::string group_name)
{
    auto out_hdl = c10d::symmetric_memory::rendezvous(out, group_name);
    auto npushmem_hdl = as_npushmem_symm_mem(out_hdl, "nvshmem_all_to_all");
    auto rank = out_hdl->get_rank();
    auto world_size = out_hdl->get_world_size();

    TORCH_CHECK(input.is_contiguous() && out.is_contiguous(),
        "all_to_all currently supports contiguous tensors only", DIST_ERROR(ErrCode::PARAM));
    TORCH_CHECK_EQ(input.device(), out.device());
    TORCH_CHECK_EQ(input.numel(), out.numel());
    TORCH_CHECK_EQ(input.dtype(), out.dtype());
    TORCH_CHECK_EQ(input.numel() % world_size, 0);

    // Publish local input to this rank's symmetric output buffer first so that
    // all peers can pull their dedicated chunks from it.
    sync_current_stream(input);
    out.copy_(input);
    sync_current_stream(out);

    // Keep ordering deterministic across ranks and reduce timeout risk.
    auto& group_info = c10d::symmetric_memory::get_group_info(group_name);
    collectiveStoreExchange.barrier(group_info.store, rank, world_size);

    auto stream = get_current_stream(input);
    auto buffer_size = input.numel() * input.element_size();
    size_t bytes_per_rank = buffer_size / world_size;

    auto* out_ptr = static_cast<uint8_t*>(out.mutable_data_ptr());
    for (int peer = 0; peer < world_size; ++peer) {
        // Each rank pulls its dedicated chunk from every peer:
        // src offset = rank * bytes_per_rank in peer's published output buffer
        // dst offset = peer * bytes_per_rank in local output buffer
        if (peer == rank) {
            continue;
        }
        auto* peer_out_ptr = static_cast<uint8_t*>(out_hdl->get_buffer_ptrs().at(peer));
        auto* src_ptr = peer_out_ptr + (rank * bytes_per_rank);
        auto* dst_ptr = out_ptr + (peer * bytes_per_rank);
        auto global_peer = npushmem_hdl->get_rank_to_global_rank().at(peer);
        c10d::symmetric_memory::Aclshmemx_getmem_on_stream(
            dst_ptr,
            src_ptr,
            bytes_per_rank,
            global_peer,
            stream);
    }
    return out;
}

} // namespace c10d::npushmem_extension


TORCH_LIBRARY_IMPL(symm_mem, PrivateUse1, m) {
    m.impl("nvshmem_broadcast", c10d::npushmem_extension::nvshmem_broadcast);
    m.impl("nvshmem_put", c10d::npushmem_extension::nvshmem_put);
    m.impl("nvshmem_get", c10d::npushmem_extension::nvshmem_get);
    m.impl("nvshmem_all_to_all", c10d::npushmem_extension::nvshmem_all_to_all);
}
