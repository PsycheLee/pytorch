#include <c10/core/DeviceGuard.h>
#include <c10/util/llvmMathExtras.h>
#include "torch_npu/csrc/core/npu/npu_log.h"
#include <c10/util/Logging.h>
#include "torch_npu/csrc/core/npu/sys_ctrl/npu_sys_ctrl.h"
#include "torch_npu/csrc/core/npu/interface/AsyncTaskQueueInterface.h"
#include "torch_npu/csrc/core/npu/interface/AclInterface.h"
#include "torch_npu/csrc/core/npu/register/OptionsManager.h"
#include "torch_npu/csrc/core/npu/NPUFunctions.h"

#ifndef BUILD_LIBTORCH
#include <Python.h>
#endif

#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <c10/util/irange.h>

#include "torch_npu/csrc/core/npu/CachingHostAllocator.h"
#include "torch_npu/csrc/core/npu/NPUEvent.h"

namespace at_npu {
    namespace native {

        namespace {
            constexpr size_t kMinBlockSize = 512;                 // all sizes are rounded to at least 512 bytes
            constexpr size_t kSmallSize = 1048576;                // largest "small" allocation is 1 MiB
            constexpr size_t kSmallBuffer = 2097152;              // "small" allocations are packed in 2 MiB blocks
            constexpr size_t kLargeBuffer = 20971520;             // "large" allocations may be packed in 20 MiB blocks
            constexpr size_t kExtraLargeBuffer = 1073741824;      // "extra large" allocations may be packed in 1 GB blocks
            constexpr size_t kMinLargeAlloc = 10485760;           // allocations between 1 and 10 MiB may use kLargeBuffer
            constexpr size_t kRoundLarge = 2097152;               // round up large allocs to 2 MiB
            constexpr size_t kAlignRoundLarge = 16384;            // round up large allocs to 16 KB
            constexpr size_t kSmallPoolVirAddrSize = 2147483648;  // 2 GB
            constexpr size_t kLargePoolVirAddrSize = 10737418240; // 10 GB
            constexpr size_t device_total = static_cast<size_t>(64) * 1024 * 1024 * 1024; // 64 GB

            void update_stat(Stat &stat, int64_t amount)
            {
                stat.current += amount;
                stat.peak = std::max(stat.current, stat.peak);
            }
            void reset_stat(Stat &stat)
            {
                stat.current = 0;
                stat.peak = 0;
            }

            struct Block;
            using Comparison = bool (*)(const Block *, const Block *);
            static bool BlockComparatorSize(const Block *a, const Block *b);
            static bool BlockComparatorAddress(const Block *a, const Block *b);

            struct BlockPool {
                std::set<Block *, Comparison> blocks;
                std::set<Block *, Comparison> unmapped;
                // store unmapped handles
                std::vector<aclrtDrvMemHandle> free_physical_handles_;
                BlockPool() : blocks(BlockComparatorSize), unmapped(BlockComparatorAddress) {

                }
            };

            struct BlockSize {
                size_t size; // allocation size
                void *ptr;   // host memory pointer

                explicit BlockSize(size_t size, void *ptr = nullptr) : size(size), ptr(ptr) {}
            };

            struct ExpandableSegment;

            struct Block : public BlockSize {
                bool allocated;  // true if the block is currently allocated
                int event_count; // number of outstanding npu events
                size_t requested_size;  // memory originally requested
                BlockPool *pool;        // owning memory pool
                bool mapped{ true };    // is the virtual address range this Block references
                                        // backed by physical pages. Always true when
                                        // expandable_segment_ is null. When false
                                        // This Block will be aligned to the segment size
                                        // of its expandable_segment_.
                Block *prev;            // prev block if split from a larger allocation
                Block *next;            // next block if split from a larger allocation
                ExpandableSegment *expandable_segment_{ nullptr };
                std::unordered_set<c10_npu::NPUStream> streams;
                Block(size_t size, void *ptr, bool allocated)
                    : BlockSize(size, ptr), allocated(allocated), event_count(0) {}

                Block(size_t size, BlockPool *pool, void *ptr)
                    : BlockSize(size, ptr),
                    requested_size(0),
                    pool(pool),
                    allocated(0),
                    prev(nullptr),
                    next(nullptr),
                    event_count(0)
                {}

                // constructor for search key
                Block(size_t size)
                    : BlockSize(size, nullptr),
                    requested_size(0),
                    pool(nullptr),
                    allocated(0),
                    prev(nullptr),
                    next(nullptr),
                    event_count(0)
                {}

                bool is_split() const
                {
                    return (prev != nullptr) || (next != nullptr);
                }
                void splice(Block *before, Block *after)
                {
                    if (before) {
                        TORCH_INTERNAL_ASSERT(before->next == after, PTA_ERROR(ErrCode::PTR));
                        before->next = this;
                    }
                    prev = before;
                    if (after) {
                        TORCH_INTERNAL_ASSERT(after->prev == before, PTA_ERROR(ErrCode::PTR));
                        after->prev = this;
                    }
                    next = after;
                }

            };

            static bool BlockComparatorSize(const Block *a, const Block *b)
            {
                if (a->size != b->size) {
                    return a->size < b->size;
                }
                return reinterpret_cast<uintptr_t>(a->ptr) < reinterpret_cast<uintptr_t>(b->ptr);
            }

            static bool BlockComparatorAddress(const Block *a, const Block *b)
            {
                return reinterpret_cast<uintptr_t>(a->ptr) < reinterpret_cast<uintptr_t>(b->ptr);
            }

            struct SegmentRange {
                char *ptr;
                size_t size;
                SegmentRange(void *p, size_t s) : ptr(static_cast<char *>(p)), size(s) {}
            };

            /*
            Note [Expandable Segments]
            Rationale
            For large (>2MB) allocations, the allocator calls aclrtMalloc to get allocations
            that are the same size as whataclrtMalloc the user requests. In the future, parts of these
            allocations can be reused for other requests if they are free. This works well
            when the program makes many requests of exactly the same size or of sizes that
            even multiples of that size. Many deep learning models follow this behavior.
            However, one common exception is when the batch size changes slightly from one
            iteration to the next, e.g. in batched inference. When the program runs
            initially with batch size N, it will make allocations appropriate for that size.
            If in the future, it runs at size N - 1, the existing allocations will still be
            big enough. However, if it runs at size N + 1, then it will have to make new
            allocations that are slightly larger. Not all the tensors are the same size.
            Some might be (N + 1)*A and others (N + 1)*A*B where A and B are some non-batch
            dimensions in the model. Because the allocator reuses existing allocations when
            they are big enough, some number of (N + 1)*A allocations will actually fit in
            the already existing N*B*A segments, though not perfectly. As the model runs it
            will partially fill up all of these segments leaving unusable free slices of
            memory at the end of these segments. The allocator at some point will need to
            aclrtMalloc a new (N + 1)*A*B segment. If there is not enough memory, there is
            now no way to recover the slices of memory that are free at the end of existing
            segments. With models 50+ layers deep, this pattern might repeat 50+ times
            creating many slivers.
            Approach
            Expandable segments allows the allocator to create a segment initially and then
            expand its size later when more memory is needed. Instead of making one segment
            per allocation, it tries to make one segment (per stream) that grows as
            necessary. Now when the N + 1 case runs, the allocations will tile nicely into
            the one large segment until it fills up. Then more memory is requested and
            appended to the end of the segment. This process does not create as many slivers
            of unusable memory, so it is more likely to succeed at finding this memory.
            Implementation
            The expandable_segments:True option is used to enable/disable this behavior. We
            use npu's low-level memory APIs, which are similar to mmap, to extend the
            memory segments. These APIs separate the allocation of physical memory
            (AclrtMallocPhysical) from the allocation of virtual address space (AclrtReserveMemAddress)
            and the associate between them AclrtMapMem.
            When we allocate a new segment, we allocate enough address space to map
            basically the entire physical memory of the NPU (there is 256TiB of address
            space), but we only map enough physical memory to handle the current amount of
            memory needed by the program. As more is requested, we add more physical memory
            to the segment. This can work at the granularity of NPU pages which are 2MiB
            currently.
            If we end up out of memory, we can unmap all the memory in our segment
            corresponding to empty physical pages, and return it to NPU for use at another
            address in the segment or in a segment for a different stream.
            A current limitation of NPU's API is that physical memory
            (aclrtDrvMemHandle) cannot be split up after it is mapped even if the
            handle holds multiple NPU pages. The cost to map/unmap memory is proportional to
            the number of physical memory chunks that were allocated (mapping 10 separately
            allocated 2MiB pages takes 10x time compared to mapping one 20MiB physical
            allocation of 10 pages).  Changing memory mappings also appears to involve at
            least some synchronous actions with the NPU and so should be considered an
            expensive operation. To limit overhead, we use 2MiB pages for our small pool and
            20MiB pages for our large pool. Initially allocation using expandable_blocks
            will be slower than aclrtMalloc, though still in the milliseconds range for
            mapping the entire memory.
            When mapping new memory to expand the segment, we look for the lowest address at
            which we can fit a new allocation by adding new pages. Normally this will be at
            the end of the block. But if have previously unmapped blocks earlier in the
            segment during an OOM, it will first try to fill in those gaps to keep the
            segment as a single block. By allocating at the lowest address we encourage
            the split up parts of the block to merge into a single block again, reducing
            fragmentation potential.
            Allocation of blocks in the segment uses the same best-fit heuristics of the
            rest of the allocator.
            Expandable blocks can be enabled/disabled throughout the run of a program. When
            disabled, the allocator will not put new allocations in an expandable block.
            Limitations
            * Slightly slower initial memory allocation speed.
            * IPC of npu tensors (e.g. for multiprocess dataloaders) is not supported.
            However, it is possible to temporarily disable (expandable_segments:False) the
            bevhavior for allocator tensors that need to be used cross-process.
            */
            struct ExpandableSegment {
                ExpandableSegment(size_t size) : segment_size_(size)
                {
                    if (max_handles_ == 0) {
                        // we allocate enough address space for 1 1/8 the total memory on the NPU.
                        // This allows for some cases where we have to unmap pages earlier in the
                        // segment to put them at the end.
                        max_handles_ = numSegments(device_total + device_total / 8);
                    }

                    NPU_CHECK_ERROR(
                        c10_npu::acl::AclrtReserveMemAddress(&ptr_, segment_size_ * max_handles_, 0, nullptr, 1, nullptr));
                    ASCEND_LOGD("ExpandableHostAllocator malloc by AclrtReserveMemAddress: size=%zu, segment_size=%zu",
                        segment_size_ * max_handles_, segment_size_);
                }
                // begin must be aligned to segment_size_.
                // returns the actual range mapped, which may be
                // greater than requested if size is not aligned to segment_size_.
                // return size of 0 indicates OOM
                SegmentRange map(SegmentRange range, BlockPool *pool)
                {
                    auto begin = segmentLeft(range.ptr);
                    auto end = segmentRight(range.ptr + range.size);
                    TORCH_INTERNAL_ASSERT(ptr() + begin * segment_size_ == range.ptr, PTA_ERROR(ErrCode::PTR));
                    if (begin == end) {
                        return rangeFromHandles(begin, end);
                    }
                    while (end > handles_.size()) {
                        handles_.emplace_back(std::nullopt);
                    }
                    for (auto i : c10::irange(begin, end)) {
                        TORCH_INTERNAL_ASSERT(!handles_.at(i), PTA_ERROR(ErrCode::VALUE));
                        aclrtDrvMemHandle handle = nullptr;
                        if (!pool->free_physical_handles_.empty()) {
                            ASCEND_LOGD("Remap cached physical handles for block %zu", i);
                            handle = pool->free_physical_handles_.back();
                            pool->free_physical_handles_.pop_back();
                            handles_.at(i) = Handle{handle, std::nullopt};
                            continue;
                        }
                        aclrtPhysicalMemProp prop = {};
                        prop.handleType = ACL_MEM_HANDLE_TYPE_NONE;
                        prop.allocationType = ACL_MEM_ALLOCATION_TYPE_PINNED;
                        prop.memAttr = ACL_HBM_MEM_HUGE;
                        prop.location.type = ACL_MEM_LOCATION_TYPE_HOST;
                        prop.location.id = 0;
                        prop.reserve = 0;
                        ASCEND_LOGD("Alloc memory from physical device for block %zu", i);
                        auto status = c10_npu::acl::AclrtMallocPhysical(&handle, segment_size_, &prop, 0);
                        if (status == ACL_ERROR_RT_MEMORY_ALLOCATION) {
                            for (auto j : c10::irange(begin, i)) {
                                auto h = handles_.at(j).value();
                                handles_.at(j) = std::nullopt;
                                NPU_CHECK_ERROR(c10_npu::acl::AclrtFreePhysical(h.handle));
                            }
                            trimHandles();
                            return rangeFromHandles(begin, begin);
                        }
                        NPU_CHECK_ERROR(status, "aclrtMallocPhysical");
                        handles_.at(i) = Handle{handle, std::nullopt};
                    }
                    for (auto i : c10::irange(begin, end)) {
                        NPU_CHECK_ERROR(c10_npu::acl::AclrtMapMem((char *)ptr_ + i * segment_size_, segment_size_, 0,
                            handles_.at(i).value().handle, 0, nullptr));
                    }
                    ASCEND_LOGD("ExpandableHostAllocator map: segment_size=%zu", segment_size_);
                    return rangeFromHandles(begin, end);
                }

                // unmaps all the completely empty segment_size_ segments between
                // [begin, begin + size), returns the offset where the range begin,
                // and the actual size unmapped (multiple of segment_size_)
                SegmentRange unmap(SegmentRange range, BlockPool *pool)
                {
                    auto begin = segmentRight(range.ptr);
                    auto end = segmentLeft(range.ptr + range.size);
                    if (begin >= end) {
                        return SegmentRange{ range.ptr, 0 };
                    }
                    unmapHandles(begin, end, pool);
                    return rangeFromHandles(begin, end);
                }

                char *ptr() const
                {
                    return (char *)ptr_;
                }

                size_t size() const
                {
                    return max_handles_ * segment_size_;
                }

                ~ExpandableSegment()
                {
                    forEachAllocatedRange([&](size_t begin, size_t end) { unmapHandles(begin, end); });
                    NPU_CHECK_ERROR(c10_npu::acl::AclrtReleaseMemAddress(ptr_, nullptr));
                    ASCEND_LOGD("ExpandableHostAllocator free by AclrtReleaseMemAddress");
                }

            private:
                void unmapHandles(size_t begin, size_t end, BlockPool *pool = nullptr)
                {
                    for (auto i : c10::irange(begin, end)) {
                        Handle h = handles_.at(i).value();
                        handles_.at(i) = std::nullopt;
                        NPU_CHECK_ERROR(c10_npu::acl::AclrtUnmapMem((char *)ptr_ + segment_size_ * i, nullptr));
                        if (!pool) {
                            NPU_CHECK_ERROR(c10_npu::acl::AclrtFreePhysical(h.handle));
                        } else {
                            pool->free_physical_handles_.push_back(h.handle);
                        }
                    }
                    ASCEND_LOGD("ExpandableHostAllocator unmap: segment_size=%zu", segment_size_);
                    trimHandles();
                }

                void trimHandles()
                {
                    while (!handles_.empty() && !handles_.back()) {
                        handles_.pop_back();
                    }
                }

                void forEachAllocatedRange(std::function<void(size_t, size_t)> fn)
                {
                    size_t start = 0;
                    for (auto i : c10::irange(handles_.size())) {
                        if (handles_.at(i) && (i == 0 || !handles_.at(i - 1))) {
                            start = i;
                        }
                        if (handles_.at(i) && (i + 1 == handles_.size() || !handles_.at(i + 1))) {
                            fn(start, i + 1);
                        }
                    }
                }

                size_t numSegments(size_t size)
                {
                    return (size + segment_size_ - 1) / segment_size_;
                }

                size_t segmentLeft(char *p)
                {
                    auto size = p - ptr();
                    return static_cast<size_t>(size) / segment_size_;
                }

                size_t segmentRight(char *p)
                {
                    auto size = p - ptr();
                    return numSegments(size);
                }

                SegmentRange rangeFromHandles(size_t begin, size_t end)
                {
                    return SegmentRange(ptr() + segment_size_ * begin, segment_size_ * (end - begin));
                }

                void *ptr_{};
                size_t max_handles_;
                size_t segment_size_;
                struct Handle {
                    aclrtDrvMemHandle handle;
                    std::optional<uint64_t> shareableHandle;
                };
                std::vector<std::optional<Handle>> handles_;
            };


            class EventPool {
            public:
                using Event = std::unique_ptr<
                    c10_npu::NPUEvent,
                    std::function<void(c10_npu::NPUEvent *)>>;
                EventPool() : pools_(c10_npu::device_count()) {}

                Event get(at::DeviceIndex device)
                {
                    TORCH_INTERNAL_ASSERT(0 <= device, PTA_ERROR(ErrCode::PARAM));
                    TORCH_INTERNAL_ASSERT(device < static_cast<at::DeviceIndex>(pools_.size()), PTA_ERROR(ErrCode::PARAM));
                    auto &pool = pools_[device];
                    auto destructor = [&pool](c10_npu::NPUEvent *event) {
                        std::lock_guard<std::mutex> g(pool.mutex_);
                        pool.event_pool_.push_back(std::unique_ptr<c10_npu::NPUEvent>(event));
                    };

                    // Try to acquire an event from the per-device pool.
                    {
                        std::lock_guard<std::mutex> g(pool.mutex_);
                        if (!pool.event_pool_.empty()) {
                            auto *event = pool.event_pool_.back().release();
                            pool.event_pool_.pop_back();
                            return Event(event, destructor);
                        }
                    }
                    // otherwise, allocate a new event that will be returned to the pool on
                    // destruction.
                    return Event(
                        std::make_unique<c10_npu::NPUEvent>(ACL_EVENT_CAPTURE_STREAM_PROGRESS).release(),
                        destructor);
                }

                void empty_cache()
                {
                    for (auto &pool : pools_) {
                        std::lock_guard<std::mutex> g(pool.mutex_);
                        pool.event_pool_.clear();
                    }
                }

            private:
                struct PerDevicePool {
                    alignas(64) std::mutex mutex_;
                    std::vector<std::unique_ptr<c10_npu::NPUEvent>> event_pool_;
                };
                std::vector<PerDevicePool> pools_;
            };

            class CachingAllocatorConfig {
            public:
                static bool expandable_segments()
                {
                    return instance().m_expandable_segments;
                }
                static size_t base_addr_aligned_size()
                {
                    return instance().m_base_addr_aligned_size;
                }

                static CachingAllocatorConfig &instance()
                {
                    static CachingAllocatorConfig *s_instance = ([]() {
                        auto inst = new CachingAllocatorConfig();
                        const char *env = getenv("PYTORCH_HOST_ALLOC_CONF");
                        inst->parseArgs(env);
                        return inst;
                    })();
                    return *s_instance;
                }

                void parseArgs(const char *env);

            private:
                bool m_expandable_segments;
                size_t m_base_addr_aligned_size = kAlignRoundLarge;

                CachingAllocatorConfig()
                    : m_expandable_segments(false),
                      m_base_addr_aligned_size(kAlignRoundLarge)
                {}

                void lexArgs(const char *env, std::vector<std::string> &config);
                void consumeToken(const std::vector<std::string> &config, size_t i, const char c);
                size_t parseExpandableSegments(const std::vector<std::string> &config, size_t i);
                size_t parseAddrAlignSize(const std::vector<std::string> &config, size_t i);
            };

            void CachingAllocatorConfig::lexArgs(const char *env, std::vector<std::string> &config)
            {
                std::vector<char> buf;

                size_t env_length = strlen(env);
                for (size_t i = 0; i < env_length; i++) {
                    if (env[i] == ',' || env[i] == ':' || env[i] == '[' || env[i] == ']') {
                        if (!buf.empty()) {
                            config.emplace_back(buf.begin(), buf.end());
                            buf.clear();
                        }
                        config.emplace_back(1, env[i]);
                    } else if (env[i] != ' ') {
                        buf.emplace_back(static_cast<char>(env[i]));
                    }
                }
                if (!buf.empty()) {
                    config.emplace_back(buf.begin(), buf.end());
                }
            }

            void CachingAllocatorConfig::consumeToken(const std::vector<std::string> &config, size_t i, const char c)
            {
                TORCH_CHECK(i < config.size() && config[i].compare(std::string(1, c)) == 0,
                    "Error parsing CachingAllocator settings, expected ", c, PTA_ERROR(ErrCode::PARAM));
            }

            size_t CachingAllocatorConfig::parseExpandableSegments(const std::vector<std::string> &config, size_t i)
            {
                consumeToken(config, ++i, ':');
                if (++i < config.size()) {
                    TORCH_CHECK(i < config.size() && (config[i] == "True" || config[i] == "False"),
                        "Expected a single True/False argument for expandable_segments", OPS_ERROR(ErrCode::PARAM));
                    m_expandable_segments = (config[i] == "True");
                    if (m_expandable_segments) {
                        void *ptr = nullptr;
                        auto status = c10_npu::acl::AclrtReserveMemAddress(&ptr, 512, 0, nullptr, 1);
                        if (status == ACL_ERROR_NONE && ptr != nullptr) {
                            NPU_CHECK_ERROR(c10_npu::acl::AclrtReleaseMemAddress(ptr));
                        } else {
                            NPU_CHECK_ERROR(status, "aclrtReserveMemAddress");
                            TORCH_NPU_WARN_ONCE("expandable_segments setting failure, now change to `False`.");
                            m_expandable_segments = false;
                        }
                    }
                } else {
                    TORCH_CHECK(false, "Error, expecting expandable_segments value", OPS_ERROR(ErrCode::VALUE));
                }
                return i;
            }

            size_t CachingAllocatorConfig::parseAddrAlignSize(const std::vector<std::string> &config, size_t i)
            {
                consumeToken(config, ++i, ':');
                if (++i < config.size()) {
                    size_t val = static_cast<size_t>(stoi(config[i]));
                    TORCH_CHECK(config[i].length() == std::to_string(val).length(),
                        "CachingAllocator option base_addr_aligned_kb error, must be [0~16], dtype is int",
                        OPS_ERROR(ErrCode::VALUE));
                    TORCH_CHECK(val >= 0, "CachingAllocator option base_addr_aligned_kb error, must be [0~16], dtype is int",
                        OPS_ERROR(ErrCode::VALUE));
                    TORCH_CHECK(val <= kAlignRoundLarge / 1024,
                        "CachingAllocator option base_addr_aligned_kb error, must be [0~16], dtype is int",
                        OPS_ERROR(ErrCode::VALUE));
                    m_base_addr_aligned_size = val * 1024;
                } else {
                    TORCH_CHECK(false, "Error, expecting base_addr_aligned_kb value", OPS_ERROR(ErrCode::VALUE));
                }
                return i;
            }

            void CachingAllocatorConfig::parseArgs(const char *env)
            {
                if (env == nullptr) {
                    return;
                }

                std::vector<std::string> config;
                lexArgs(env, config);

                for (size_t i = 0; i < config.size(); i++) {
                    if (config[i] == "expandable_segments") {
                        i = parseExpandableSegments(config, i);
                    } else if (config[i] == "base_addr_aligned_kb") {
                        i = parseAddrAlignSize(config, i);
                    } else {
                        TORCH_CHECK(false, "Unrecognized CachingHostAllocator option: ", config[i], OPS_ERROR(ErrCode::PARAM));
                    }
                    if (i + 1 < config.size()) {
                        consumeToken(config, ++i, ',');
                    }
                }
            }

            static bool BlockComparator(const BlockSize &a, const BlockSize &b)
            {
                // sort by size, break ties with pointer
                if (a.size != b.size) {
                    return a.size < b.size;
                }
                return reinterpret_cast<uintptr_t>(a.ptr) < reinterpret_cast<uintptr_t>(b.ptr);
            }

            struct HostAllocator {
                using Comparison = bool (*)(const BlockSize &, const BlockSize &);

                HostAllocator() : available(BlockComparator) {}

                virtual aclError malloc(void **ptr, size_t size)
                {
                    std::lock_guard<std::mutex> lock(mutex);

                    // process outstanding npu events which may have occurred
                    aclError err = processEvents();
                    if (err != ACL_ERROR_NONE) {
                        return err;
                    }

                    // search for the smallest block which can hold this allocation
                    BlockSize search_key(size);
                    auto it = available.lower_bound(search_key);
                    if (it != available.end()) {
                        Block &block = blocks.at(it->ptr);
                        AT_ASSERT(!block.allocated && block.event_count == 0, PTA_ERROR(ErrCode::PARAM));
                        block.allocated = true;
                        *ptr = block.ptr;
                        available.erase(it);
                        update_stat(stats.allocated_bytes, static_cast<std::int64_t>(block.size));
                        return ACL_ERROR_NONE;
                    }

                    *ptr = nullptr;
                    // for pin_memory in dataloader, it should be set device first when new a thread
                    if (c10_npu::GetLocalDevice() < 0) {
                        c10_npu::SetCurrentDevice();
                    }

                    // Round up the allocation to the nearest power of two to improve reuse.
                    size_t roundSize = c10::llvm::PowerOf2Ceil(size);
                    // allocate a new block if no cached allocation is found
                    err = aclrtMallocHost(ptr, roundSize);
                    if (err != ACL_ERROR_NONE) {
                        CHECK_AND_THROW_ERROR_WITH_SPECIFIC_MESSAGE(err);
                        return err;
                    }

                    blocks.insert({*ptr, Block(roundSize, *ptr, true)});
                    update_stat(stats.reserved_bytes, static_cast<std::int64_t>(roundSize));
                    update_stat(stats.allocated_bytes, static_cast<std::int64_t>(roundSize));
                    return ACL_ERROR_NONE;
                }

                virtual aclError free(void *ptr)
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    if (!ptr) {
                        return ACL_ERROR_NONE;
                    }

                    auto it = blocks.find(ptr);
                    AT_ASSERT(it != blocks.end(), PTA_ERROR(ErrCode::VALUE));

                    Block &block = it->second;
                    AT_ASSERT(block.allocated, PTA_ERROR(ErrCode::VALUE));

                    // free (on valid memory) shouldn't fail, so mark unallocated before
                    // we process the streams.
                    block.allocated = false;

                    update_stat(stats.allocated_bytes, -static_cast<std::int64_t>(block.size));

                    // insert npu events for each stream on which this block was used. This
                    aclError err = insertEvents(block);
                    if (err != ACL_ERROR_NONE) {
                        CHECK_AND_THROW_ERROR_WITH_SPECIFIC_MESSAGE(err);
                        return err;
                    }

                    if (block.event_count == 0) {
                        // the block can be re-used if there are no outstanding npu events
                        available.insert(block);
                    }
                    return ACL_ERROR_NONE;
                }

                virtual aclError recordEvent(void *ptr, aclrtMemcpyKind kind, c10_npu::NPUStream stream)
                {
                    std::lock_guard<std::mutex> lock(mutex);

                    auto it = blocks.find(ptr);
                    if (it == blocks.end()) {
                        if (c10_npu::acl::AclrtMemcpyAsyncWithConditionExist() && kind == aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST) {
                            return ACL_ERROR_NONE;
                        }
                        // Sync when host memory is allocated by malloc
                        aclError error = c10_npu::acl::AclrtSynchronizeStreamWithTimeout(stream);
                        if (error != ACL_ERROR_NONE) {
                            CHECK_AND_THROW_ERROR_WITH_SPECIFIC_MESSAGE(error);
                            C10_NPU_SHOW_ERR_MSG();
                            AT_ERROR("ACL stream synchronize failed.");
                            return error;
                        }
                        return ACL_ERROR_NONE;
                    }

                    Block &block = it->second;
                    AT_ASSERT(block.allocated, PTA_ERROR(ErrCode::VALUE));

                    block.streams.insert(stream);
                    return ACL_ERROR_NONE;
                }

                virtual bool isPinndPtr(void *ptr)
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    return blocks.find(ptr) != blocks.end();
                }

                aclError processEvents()
                {
                    // Process outstanding npuEvents. Events that are completed are removed
                    // from the queue, and the 'event_count' for the corresponding allocation
                    // is decremented. Stops at the first event which has not been completed.
                    // Since events on different devices or streams may occur out of order,
                    // the processing of some events may be delayed.
                    while (!npu_events.empty()) {
                        auto &e = npu_events.front();
                        EventPool::Event event = std::move(e.first);
                        if (!event->query()) {
                            e.first = std::move(event);
                            break;
                        }

                        Block &block = blocks.at(e.second);
                        block.event_count--;
                        if (block.event_count == 0 && !block.allocated) {
                            available.insert(block);
                        }
                        npu_events.pop_front();
                    }
                    return ACL_ERROR_NONE;
                }

                virtual void emptyCache()
                {
                    std::lock_guard<std::mutex> lock(mutex);

                    // process outstanding npu events which may have occurred
                    processEvents();

                    // Release cached events from the event pool.
                    event_pool_.empty_cache();

                    // clear list of available blocks
                    available.clear();

                    // free and erase non-allocated blocks
                    for (auto it = blocks.begin(); it != blocks.end();) {
                        Block &block = it->second;
                        if (aclrtFreeHost(block.ptr) != ACL_ERROR_NONE) {
                            ASCEND_LOGE("free host pin failed!");
                        }
                        if (!block.allocated) {
                            it = blocks.erase(it);
                        } else {
                            block.streams.clear();
                            ++it;
                        }
                    }

                    reset_stat(stats.allocated_bytes);
                    reset_stat(stats.reserved_bytes);
                }

                aclError insertEvents(Block &block)
                {
                    aclError err = ACL_ERROR_NONE;

                    int prev_device = 0;
                    err = c10_npu::GetDevice(&prev_device);
                    if (err != ACL_ERROR_NONE) {
                        return err;
                    }

                    std::unordered_set<c10_npu::NPUStream> streams(std::move(block.streams));
                    for (auto it = streams.begin(); it != streams.end(); ++it) {
                        err = c10_npu::SetDevice(it->device_index());
                        if (err != ACL_ERROR_NONE) {
                            C10_NPU_SHOW_ERR_MSG();
                            break;
                        }

                        EventPool::Event event = event_pool_.get(it->device_index());
                        event->record(*it);
                        ASCEND_LOGI("Event: record HostAllocator is successfully executed, event=%p", event.get());

                        block.event_count++;
                        npu_events.emplace_back(std::move(event), block.ptr);
                    }

                    c10_npu::SetDevice(prev_device);

                    return err;
                }
                                /* * Returns a copy of the memory allocator stats * */
                PinMemoryStats getStats()
                {
                    return stats;
                }

            protected:
                EventPool event_pool_;

                // lock around all operations
                std::mutex mutex;

                // blocks by pointer
                std::unordered_map<void *, Block> blocks;

                // pointers that are ready to be allocated (event_count=0)
                std::set<BlockSize, Comparison> available;

                // outstanding ACL events
                std::deque<std::pair<EventPool::Event, void *>> npu_events;

                // pin memory statistics
                PinMemoryStats stats;
            };

            struct AllocParams {
                AllocParams(size_t size, BlockPool *pool, size_t alloc_size)
                    : search_key(size), pool(pool), alloc_size(alloc_size), block(nullptr), err(ACL_ERROR_NONE)
                {}

                size_t size() const
                {
                    return search_key.size;
                }

                Block search_key;
                BlockPool *pool;
                size_t alloc_size;
                Block *block;
                aclError err;
            };

            struct ExpandableHostAllocator: HostAllocator {

            public:
                ExpandableHostAllocator() : HostAllocator(), blocks_pool() {

                }

                /* * combine previously split blocks. returns the size of the subsumed block, or 0 on failure. * */
                size_t try_merge_blocks(Block *dst, Block *src, BlockPool &pool)
                {
                    if (!src || src->allocated || src->event_count > 0 || !src->streams.empty() || dst->mapped != src->mapped) {
                        return 0;
                    }

                    AT_ASSERT(dst->is_split() && src->is_split(), PTA_ERROR(ErrCode::VALUE));

                    if (dst->prev == src) {
                        dst->ptr = src->ptr;
                        dst->prev = src->prev;
                        if (dst->prev) {
                            dst->prev->next = dst;
                        }
                    } else {
                        dst->next = src->next;
                        if (dst->next) {
                            dst->next->prev = dst;
                        }
                    }

                    const size_t subsumed_size = src->size;
                    dst->size += subsumed_size;
                    auto erased = src->mapped ? pool.blocks.erase(src) : pool.unmapped.erase(src);
                    delete src;
                    src = nullptr;

                    return subsumed_size;
                }

                /* * moves a block into a pool of cached free blocks * */
                void free_block(Block *block)
                {
                    AT_ASSERT(!block->allocated && block->event_count == 0, PTA_ERROR(ErrCode::VALUE));

                    update_stat(stats.allocated_bytes, -static_cast<std::int64_t>(block->size));
                    auto &pool = *block->pool;
                    const std::array<Block *, 2> merge_candidates = { block->prev, block->next };
                    for (Block *merge_candidate : merge_candidates) {
                        try_merge_blocks(block, merge_candidate, pool);
                    }
                    active_blocks.erase(block->ptr);
                    pool.blocks.insert(block);
                }

                aclError process_events()
                {
                    // Process outstanding npuEvents. Events that are completed are removed
                    // from the queue, and the 'event_count' for the corresponding allocation
                    // is decremented. Stops at the first event which has not been completed.
                    // Since events on different devices or streams may occur out of order,
                    // the processing of some events may be delayed.
                    while (!npu_events.empty()) {
                        auto &e = npu_events.front();
                        EventPool::Event event = std::move(e.first);
                        if (!event->query()) {
                            e.first = std::move(event);
                            break;
                        }

                        Block *block = active_blocks.at(e.second);
                        block->event_count--;
                        if (block->event_count == 0 && !block->allocated) {
                            free_block(block);
                        }
                        npu_events.pop_front();
                    }
                    return ACL_ERROR_NONE;
                }

                static size_t round_size(size_t size)
                {
                    size = size + 32;
                    if (size < kMinBlockSize) {
                        return kMinBlockSize;
                    } else {
                        return kMinBlockSize * ((size + kMinBlockSize - 1) / kMinBlockSize);
                    }
                }

                static size_t get_allocation_size(size_t size)
                {
                    if (size < kMinLargeAlloc) {
                        return kLargeBuffer;
                    } else {
                        return kRoundLarge * ((size + kRoundLarge - 1) / kRoundLarge);
                    }
                }

                bool get_free_block(AllocParams &p)
                {
                    BlockPool &pool = *p.pool;
                    auto it = pool.blocks.lower_bound(&p.search_key);
                    if (it == pool.blocks.end()) {
                        return false;
                    }

                    if ((*it)->expandable_segment_) {
                        // if we are allocated to the part of the block that is expandable
                        // for the purposes of "best fit" we consider its size to be the size it
                        // can expand to, not the size it currently is. This means that we
                        // sometimes have to search for blocks with bigger 'size' before
                        // choosing this segment.
                        auto expandable_size = [](Block *b) {
                            return b->size + (b->next && !b->next->mapped ? b->next->size : 0);
                        };
                        auto next = it;
                        next++;
                        while ((*it)->expandable_segment_ && next != pool.blocks.end() &&
                            expandable_size(*next) < expandable_size(*it)) {
                            it = next++;
                        }
                    }

                    p.block = *it;
                    pool.blocks.erase(it);
                    return true;
                }


                bool alloc_block(AllocParams &p)
                {
                    p.block = try_allocate_expandable_block(p.pool, p.size());
                    if (p.block) {
                        p.err = ACL_ERROR_NONE;
                    } else {
                        p.err = ACL_ERROR_RT_MEMORY_ALLOCATION;
                    }
                    return bool(p.block);
                }

                // returns the smallest possible address in any segment
                // where there is enough free address space to fit size
                // may be composed of free and unmapped segments
                Block *find_expandable_block(BlockPool *pool, size_t size)
                {
                    Block key(0);

                    auto allocatable = [](Block *b) { return b && !b->allocated && b->event_count == 0 && b->streams.empty(); };
                    auto has_available_address_space = [&](Block *b) {
                        size_t bytes = 0;
                        while (bytes < size && allocatable(b)) {
                            bytes += b->size;
                            b = b->next;
                        }
                        return bytes >= size;
                    };
                    for (auto it = pool->unmapped.lower_bound(&key); it != pool->unmapped.end(); ++it) {
                        Block *c = *it;
                        // we found the lowest address of an unmapped segment
                        // but there might be a free segment we can also use
                        // right before it
                        if (allocatable(c->prev)) {
                            c = c->prev;
                        }
                        if (has_available_address_space(c)) {
                            return c;
                        }
                    }
                    auto segment_size = kLargeBuffer;

                    auto segment = new (std::nothrow) ExpandableSegment(segment_size);
                    if (!segment) {
                        ASCEND_LOGE("Failed to allocate ExpandableSegment.");
                        return nullptr;
                    }

                    expandable_segments_.emplace_back(segment);

                    ExpandableSegment *es = expandable_segments_.back();
                    Block *candidate = new (std::nothrow) Block(es->size(), pool, es->ptr());
                    if (!candidate) {
                        ASCEND_LOGE("Failed to allocate Block.");
                        return nullptr;
                    }
                    candidate->mapped = false;
                    candidate->expandable_segment_ = es;
                    pool->unmapped.insert(candidate);
                    return candidate;
                }

                bool map_block(Block *to_map, size_t size, BlockPool *map_pool)
                {
                    TORCH_INTERNAL_ASSERT(!to_map->mapped && size <= to_map->size, PTA_ERROR(ErrCode::VALUE));

                    auto mapped_range = to_map->expandable_segment_->map(SegmentRange{ to_map->ptr, size }, map_pool);
                    // failed to map the memory
                    if (mapped_range.size == 0) {
                        return false;
                    }
                    TORCH_INTERNAL_ASSERT(mapped_range.ptr == to_map->ptr && mapped_range.size >= size,
                        PTA_ERROR(ErrCode::INTERNAL));

                    BlockPool &pool = *to_map->pool;
                    pool.unmapped.erase(to_map);
                    to_map->mapped = true;

                    if (mapped_range.size < to_map->size) {
                        // to_map -> remaining -> to_map->next(?)
                        Block *remaining = new Block(to_map->size - mapped_range.size, &pool,
                            static_cast<char *>(to_map->ptr) + mapped_range.size);
                        remaining->mapped = false;
                        remaining->expandable_segment_ = to_map->expandable_segment_;
                        remaining->splice(to_map, to_map->next);
                        pool.unmapped.insert(remaining);
                        to_map->size = mapped_range.size;
                    }

                    try_merge_blocks(to_map, to_map->prev, pool);
                    try_merge_blocks(to_map, to_map->next, pool);
                    update_stat(stats.reserved_bytes, static_cast<std::int64_t>(mapped_range.size));
                    pool.blocks.insert(to_map);
                    return true;
                }

                Block *try_allocate_expandable_block(BlockPool *pool, size_t size)
                {
                    Block *candidate = find_expandable_block(pool, size);
                    // Candidate is now a list free/unmapped blocks with at least size room:
                    // unmapped -> null
                    // unmapped -> free -> *
                    // free -> unmapped -> *

                    if (!candidate->mapped && !map_block(candidate, std::min(candidate->size, size), pool)) {
                        return nullptr;
                    }
                    TORCH_INTERNAL_ASSERT(candidate->mapped, PTA_ERROR(ErrCode::INTERNAL));

                    while (candidate->size < size) {
                        // invariant: free -> unmapped -> *
                        // map_block will map some of unmapped and merge with free
                        auto remaining = size - candidate->size;
                        auto new_candidate = candidate->next;
                        if (C10_UNLIKELY(new_candidate == nullptr)) {
                            return nullptr;
                        }
                        if (!map_block(new_candidate, std::min(remaining, candidate->next->size), pool)) {
                            return nullptr;
                        }
                        candidate = new_candidate;
                    }
                    pool->blocks.erase(candidate);
                    return candidate;
                }

                void synchronize_and_free_events(bool check_error)
                {
                    while (!npu_events.empty()) {
                        auto &e = npu_events.front();
                        EventPool::Event event = std::move(e.first);
                        auto err = aclrtSynchronizeEvent(*event);
                        if (err != ACL_ERROR_NONE) {
                            if (check_error) {
                                NPU_CHECK_ERROR(err);
                            } else {
                                ASCEND_LOGE("Event: aclrtSynchronizeEvent failed, event = %p", event.get());
                            }
                        } else {
                            ASCEND_LOGI("Event: aclrtSynchronizeEvent is successfully executed, event=%p", event.get());
                        }

                        Block *block = active_blocks.at(e.second);
                        block->event_count--;
                        if (block->event_count == 0 && !block->allocated) {
                            free_block(block);
                        }
                        npu_events.pop_front();
                    }
                }

                Block *alloc_found_block(AllocParams params, size_t orig_size, bool split_remainder)
                {
                    auto size = params.size();
                    auto pool = params.pool;

                    TORCH_INTERNAL_ASSERT(params.err == ACL_ERROR_NONE && params.block != nullptr && params.block->ptr != nullptr,
                        PTA_ERROR(ErrCode::PTR));
                    Block *block = params.block;
                    Block *remaining = nullptr;

                    const bool already_split = block->is_split();
                    if (split_remainder) {
                        remaining = block;

                        block = new Block(size, pool, block->ptr);
                        block->expandable_segment_ = remaining->expandable_segment_;
                        block->prev = remaining->prev;
                        if (block->prev) {
                            block->prev->next = block;
                        }
                        block->next = remaining;

                        remaining->prev = block;
                        remaining->ptr = static_cast<char *>(remaining->ptr) + size;
                        remaining->size -= size;
                        pool->blocks.insert(remaining);
                    }

                    block->allocated = true;
                    block->requested_size = orig_size;
                    active_blocks[block->ptr] = block;
                    return block;
                }


                // npuSynchronizeDevice must be executed before this function can be called
                bool release_cached_blocks(bool check_error, bool free_physical)
                {
                    // First ensure that all blocks that can't currently be allocated due to
                    // outstanding events are returned to the pool.
                    synchronize_and_free_events(check_error);

                    // Free all non-split cached blocks
                    release_blocks(blocks_pool, free_physical);
                    return true;
                }

                bool should_split(const Block *block, size_t size)
                {
                    return block->size - size >= kMinBlockSize;
                }

                aclError malloc(void **ptr, size_t orig_size) override {
                    std::lock_guard<std::mutex> lock(mutex);
                        // process outstanding npu events which may have occurred
                    aclError err = process_events();
                    if (err != ACL_ERROR_NONE) {
                        return err;
                    }
                    auto size = round_size(orig_size);
                    auto &pool = blocks_pool;

                    const size_t alloc_size = get_allocation_size(size);
                    AllocParams params(size, &pool, alloc_size);

                    // First, try to get a block from the existing pool.
                    bool block_found = get_free_block(params) || alloc_block(params);


                    if (!block_found) {
                        ASCEND_LOGE("Get a block from the existing pool failed. Try to free cached blocks and reallocate. This error log can be ignored.");
                        block_found = release_cached_blocks(true, true) && alloc_block(params);
                    }

                    if (!block_found) {
                        if (params.err == ACL_ERROR_RT_MEMORY_ALLOCATION) {
                            ASCEND_LOGE("Malloc pin memory failed, host out of memory, Rried to allocate size: ", orig_size,
                             ", total_allocated_memory: ", stats.allocated_bytes.current, ", total_reserved_memory: ", stats.reserved_bytes.current,
                             ". You might be able to retry after freeing up memory using torch_npu.pin_memory.empty_cache().");
                        }
                        return params.err;
                    }

                    int64_t ori_block_ptr = int64_t(params.block->ptr);
                    size_t align_round = CachingAllocatorConfig::base_addr_aligned_size();
                    if (params.size() >= kRoundLarge && ori_block_ptr % align_round != 0) {
                        char *align_ptr = reinterpret_cast<char *>((ori_block_ptr + align_round) - (ori_block_ptr % align_round));
                        size_t offset_size = align_ptr - (char *)params.block->ptr;
                        if (offset_size + params.size() <= params.block->size) {
                            auto size = params.block->size;
                            Block *remaining = params.block;

                            Block *block = new Block(size - offset_size, params.pool, align_ptr);
                            block->expandable_segment_ = remaining->expandable_segment_;
                            block->next = remaining->next;
                            if (block->next) {
                                block->next->prev = block;
                            }
                            block->prev = remaining;

                            remaining->next = block;
                            remaining->size = offset_size;
                            params.pool->blocks.insert(remaining);

                            params.block = block;
                        }
                    }
                    bool split_remainder = should_split(params.block, params.size());
                    auto found_block = alloc_found_block(std::move(params), orig_size, split_remainder);
                    update_stat(stats.allocated_bytes, static_cast<std::int64_t>(found_block->size));
                    *ptr = found_block->ptr;
                    return ACL_ERROR_NONE;
                }

                aclError free(void *ptr) override {
                    if (!ptr) {
                        AT_ERROR("invalid pointer: ", ptr);
                    }
                    std::lock_guard<std::mutex> lock(mutex);
                    Block *block = get_active_block(ptr, true);
                    if (!block) {
                        AT_ERROR("invalid pointer: ", ptr);
                    }

                    free(block);
                }

                void emptyCache() override {
                    std::lock_guard<std::mutex> lock(mutex);
                    release_cached_blocks(false, true);
                    reset_stat(stats.allocated_bytes);
                    reset_stat(stats.reserved_bytes);
                }

                aclError recordEvent(void *ptr, aclrtMemcpyKind kind, c10_npu::NPUStream stream) override
                {
                    std::lock_guard<std::mutex> lock(mutex);

                    auto it = active_blocks.find(ptr);
                    if (it == active_blocks.end()) {
                        if (c10_npu::acl::AclrtMemcpyAsyncWithConditionExist() && kind == aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST) {
                            return ACL_ERROR_NONE;
                        }
                        // Sync when host memory is allocated by malloc
                        aclError error = c10_npu::acl::AclrtSynchronizeStreamWithTimeout(stream);
                        if (error != ACL_ERROR_NONE) {
                            CHECK_AND_THROW_ERROR_WITH_SPECIFIC_MESSAGE(error);
                            C10_NPU_SHOW_ERR_MSG();
                            AT_ERROR("ACL stream synchronize failed.");
                            return error;
                        }
                        return ACL_ERROR_NONE;
                    }

                    Block *block = it->second;
                    AT_ASSERT(block->allocated, PTA_ERROR(ErrCode::VALUE));

                    block->streams.insert(stream);
                    return ACL_ERROR_NONE;
                }

                bool isPinndPtr(void *ptr) override
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    return active_blocks.find(ptr) != active_blocks.end();
                }
                /* * Returns a copy of the memory allocator stats * */
//                PinMemoryStats getStats()
//                {
//                    std::lock_guard<std::recursive_mutex> lock(mutex);
//                    return stats;
//                }

            private:
                BlockPool blocks_pool;

                // allocated or in use by a stream
                ska::flat_hash_map<void *, Block *> active_blocks;

                // all live expandable segments
                std::vector<ExpandableSegment *> expandable_segments_;

                // pin memory statistics
//                PinMemoryStats stats;

                void free(Block *block)
                {
                    block->allocated = false;

                    if (!block->streams.empty() && c10_npu::NpuSysCtrl::GetInstance().GetInitFlag()) {
                        aclError err = insertEvents(*block);
                        if (err != ACL_ERROR_NONE) {
                            CHECK_AND_THROW_ERROR_WITH_SPECIFIC_MESSAGE(err);
                            return;
                        }
                    } else {
                        free_block(block);
                    }
                }

                Block *get_active_block(void *ptr, bool remove = false)
                {
                    auto it = active_blocks.find(ptr);
                    if (it == active_blocks.end()) {
                        return nullptr;
                    }
                    Block *block = it->second;
                    if (remove) {
                        active_blocks.erase(it);
                    }
                    return block;
                }

                void release_blocks(BlockPool &pool, bool free_physical)
                {
                    std::vector<Block *> to_unmap;
                    // Frees all non-split blocks
                    auto it = pool.blocks.begin();
                    while (it != pool.blocks.end()) {
                        Block *block = *it;
                        ++it;
                        if (block->expandable_segment_) {
                            // unmapping will mutate the free pool
                            // so just gather what needs to be freed
                            // to avoid invalidating the iterator
                            to_unmap.push_back(block);
                        }
                    }
                    for (Block *block : to_unmap) {
                        unmap_block(block, free_physical);
                        if (!block->prev && !block->next) {
                            release_expandable_segment(block);
                        }
                    }
                    // free cached physical handles
                    if (free_physical) {
                        while (!pool.free_physical_handles_.empty()) {
                            aclrtDrvMemHandle handle = pool.free_physical_handles_.back();
                            NPU_CHECK_ERROR(c10_npu::acl::AclrtFreePhysical(handle));
                            pool.free_physical_handles_.pop_back();
                        }
                    }
                }

                void unmap_block(Block *block, bool free_physical)
                {
                    auto pool = free_physical ? nullptr : block->pool;
                    auto unmapped = block->expandable_segment_->unmap(SegmentRange{ block->ptr, block->size }, pool);
                    if (unmapped.size == 0) {
                        return;
                    }
                    block->pool->blocks.erase(block);

                    ptrdiff_t before_size = static_cast<char *>(unmapped.ptr) - static_cast<char *>(block->ptr);
                    if (before_size > 0) {
                        // prev? -> before_free -> block
                        Block *before_free = new Block(before_size, block->pool, block->ptr);
                        before_free->expandable_segment_ = block->expandable_segment_;
                        before_free->splice(block->prev, block);
                        block->pool->blocks.insert(before_free);
                    }

                    auto after_size = block->size - (before_size + unmapped.size);
                    if (after_size > 0) {
                        // block -> after_free -> next?
                        Block *after_free = new Block(after_size, block->pool, static_cast<char *>(unmapped.ptr) + unmapped.size);
                        after_free->expandable_segment_ = block->expandable_segment_;
                        after_free->splice(block, block->next);
                        block->pool->blocks.insert(after_free);
                    }

                    block->ptr = unmapped.ptr;
                    block->size = unmapped.size;
                    block->mapped = false;
                    update_stat(stats.reserved_bytes, -static_cast<std::int64_t>(unmapped.size));

                    try_merge_blocks(block, block->prev, *block->pool);
                    try_merge_blocks(block, block->next, *block->pool);
                    block->pool->unmapped.insert(block);
                }

                void release_expandable_segment(Block *block)
                {
                    TORCH_INTERNAL_ASSERT(block->size == block->expandable_segment_->size(), "block disagrees with segment",
                        PTA_ERROR(ErrCode::INTERNAL));
                    TORCH_INTERNAL_ASSERT(!block->mapped, PTA_ERROR(ErrCode::INTERNAL));
                    auto it = std::find(expandable_segments_.begin(), expandable_segments_.end(), block->expandable_segment_);
                    TORCH_INTERNAL_ASSERT(it != expandable_segments_.end(), PTA_ERROR(ErrCode::INTERNAL));
                    expandable_segments_.erase(it);
                    block->pool->unmapped.erase(block);
                    delete block->expandable_segment_;
                    block->expandable_segment_ = nullptr;
                    delete block;
                    block = nullptr;
                }

            };
        }

        static HostAllocator& getHostAllocator()
        {
            // Construct allocator inside a function to prevent initialization when import
            if (CachingAllocatorConfig::expandable_segments()) {
                static ExpandableHostAllocator allocator;
                return allocator;
            }
            // 判断环境变量获取allocator
            static HostAllocator allocator;
            return allocator;
        }

        aclError CachingHostAllocator_recordEvent(
            void *ptr,
            aclrtMemcpyKind kind,
            c10_npu::NPUStream stream)
        {
            return getHostAllocator().recordEvent(ptr, kind, stream);
        }

        bool CachingHostAllocator_isPinned(void *ptr)
        {
            return getHostAllocator().isPinndPtr(ptr);
        }

        void CachingHostAllocator_emptyCache()
        {
            getHostAllocator().emptyCache();
        }

        PinMemoryStats CachingHostAllocator_stats()
        {
            return getHostAllocator().getStats();
        }

        static void CachingHostDeleter(void *ptr)
        {
        #ifndef BUILD_LIBTORCH
            // check the current thread have hold GIL Lock.
            if (PyGILState_Check()) {
                // the current thread should not hold GIL.
                Py_BEGIN_ALLOW_THREADS;
                getHostAllocator().free(ptr);
                Py_END_ALLOW_THREADS;
            } else {
                getHostAllocator().free(ptr);
            }
        #else
            getHostAllocator().free(ptr);
        #endif
        }

        struct CachingHostAllocator final : public at::Allocator {
            at::DataPtr allocate(size_t size) const override
            {
                AT_ASSERT(size >= 0, PTA_ERROR(ErrCode::VALUE));
                void *ptr = nullptr;
                if (size > 0) {
                    if (getHostAllocator().malloc(&ptr, size) != ACL_ERROR_NONE) {
                        ASCEND_LOGE("allocate host pinned memory fail");
                    }
                }
                return {ptr, ptr, &CachingHostDeleter, at::DeviceType::CPU};
            }
            at::DeleterFnPtr raw_deleter() const override
            {
                return &CachingHostDeleter;
            }
        };

        static CachingHostAllocator caching_host_allocator;
        at::Allocator *getCachingHostAllocator()
        {
            return &caching_host_allocator;
        }

        c10::Allocator *getPinnedMemoryAllocator()
        {
            C10_LOG_API_USAGE_ONCE("aten.init.npu");
            c10_npu::NpuSysCtrl::SysStatus status = c10_npu::NpuSysCtrl::GetInstance().Initialize();
            if (status != c10_npu::NpuSysCtrl::SysStatus::INIT_SUCC) {
                ASCEND_LOGE("Npu init fail.");
            }
            return getCachingHostAllocator();
        }
    }
}
