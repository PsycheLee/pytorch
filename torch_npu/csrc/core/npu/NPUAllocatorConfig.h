#pragma once
#include <atomic>
#include <unordered_set>

#include <c10/core/AllocatorConfig.h>
#include <c10/util/Deprecated.h>
#include <c10/util/env.h>

#include "torch_npu/csrc/core/npu/NPUMacros.h"

namespace c10_npu {
namespace NPUCachingAllocator {

// Constants used by CachingAllocatorConfig
constexpr size_t kAlignRoundLarge = 16384;            // round up large allocs to 16 KB
constexpr size_t kSmallBuffer = 2097152;              // "small" allocations are packed in 2 MiB blocks
constexpr size_t kLargeBuffer = 20971520;             // "large" allocations may be packed in 20 MiB blocks
constexpr size_t kMB = 1024 * 1024;                   // 1 MB
constexpr size_t k20MB = 20;                          // 20 MB for segmemt_size
constexpr size_t k512MB = 512;                        // 512 MB for segmemt_size
constexpr size_t kRoundUpPowerOfTwoStart = 1ULL << 20; // 1 MB
constexpr size_t kRoundUpPowerOfTwoEnd = 1ULL << 36;   // 64 GB
constexpr size_t kRoundUpPowerOfTwoIntervals = 16;

class CachingAllocatorConfig {
public:
    static size_t max_split_size()
    {
        return instance().m_max_split_size;
    }

    static double garbage_collection_threshold()
    {
        return instance().m_garbage_collection_threshold;
    }

    static bool expandable_segments()
    {
        return instance().m_expandable_segments;
    }

    static bool pin_memory_expandable_segments()
    {
            return instance().m_pin_memory_expandable_segments;
    }

    static bool pinned_mem_register()
    {
        return instance().m_pinned_mem_register;
    }

    static size_t base_addr_aligned_size()
    {
        return instance().m_base_addr_aligned_size;
    }

    static bool page_size_1g_enable()
    {
        return instance().m_page_size_1g;
    }
    static bool multi_stream_lazy_reclaim()
    {
        return instance().m_multi_stream_lazy_reclaim;
    }

    static size_t segment_size_mb()
    {
        return instance().m_segment_size_mb;
    }

    static size_t roundup_power2_divisions(size_t size);

    static bool pinned_use_background_threads()
    {
        return c10::CachingAllocator::AcceleratorAllocatorConfig::pinned_use_background_threads();
    }

    static size_t pinned_reserve_segment_size_mb()
    {
        return instance().m_pinned_reserve_segment_size_mb;
    }

    static CachingAllocatorConfig &instance()
    {
        static CachingAllocatorConfig *s_instance = ([]() {
            auto inst = new CachingAllocatorConfig();
            auto env = c10::utils::get_env("PYTORCH_NPU_ALLOC_CONF");
            if (!env.has_value()) {
                env = c10::utils::get_env("PYTORCH_ALLOC_CONF");
            }
            if (env.has_value()) {
                inst->parseArgs(*env);
            }
            return inst;
        })();
        return *s_instance;
    }

    // Required by REGISTER_ALLOCATOR_CONFIG_PARSE_HOOK macro
    static const std::unordered_set<std::string>& getKeys() {
        static std::unordered_set<std::string> keys{
            "max_split_size_mb",
            "garbage_collection_threshold",
            "expandable_segments",
            "pin_memory_expandable_segments",
            "pinned_mem_register",
            "base_addr_aligned_kb",
            "page_size",
            "segment_size_mb",
            "roundup_power2_divisions",
            "multi_stream_lazy_reclaim",
            "pinned_reserve_segment_size_mb"
        };
        return keys;
    }

    // Parse environment variable string (compatible with AcceleratorAllocatorConfig framework)
    void parseArgs(const std::string& env);

private:
    size_t m_max_split_size;
    double m_garbage_collection_threshold;
    bool m_expandable_segments;
    bool m_pin_memory_expandable_segments;
    bool m_pinned_mem_register;
    bool set_expandable_segments_flag = false;
    size_t m_base_addr_aligned_size = kAlignRoundLarge;
    bool m_page_size_1g = false; // 新增1G页配置标志
    size_t m_segment_size_mb;
    std::vector<size_t> m_roundup_power2_divisions;
    bool m_multi_stream_lazy_reclaim = false;
    size_t m_pinned_reserve_segment_size_mb{0};

    CachingAllocatorConfig()
        : m_max_split_size(std::numeric_limits<size_t>::max()),
          m_garbage_collection_threshold(0),
          m_expandable_segments(false),
          m_pin_memory_expandable_segments(false),
          m_pinned_mem_register(false),
          m_base_addr_aligned_size(kAlignRoundLarge),
          m_segment_size_mb(0),
          m_roundup_power2_divisions(kRoundUpPowerOfTwoIntervals, 0)
    {}

    size_t parseMaxSplitSize(const c10::CachingAllocator::ConfigTokenizer& config, size_t i);
    size_t parseGarbageCollectionThreshold(const c10::CachingAllocator::ConfigTokenizer& config, size_t i);
    size_t parseExpandableSegments(const c10::CachingAllocator::ConfigTokenizer& config, size_t i);
    size_t parsePinMemoryExpandableSegments(const c10::CachingAllocator::ConfigTokenizer& config, size_t i);
    size_t parsePinnedMemRegister(const c10::CachingAllocator::ConfigTokenizer& config, size_t i);
    size_t parseAddrAlignSize(const c10::CachingAllocator::ConfigTokenizer& config, size_t i);
    size_t parsePageSize(const c10::CachingAllocator::ConfigTokenizer& config, size_t i);
    size_t parseSegmentSizeMb(const c10::CachingAllocator::ConfigTokenizer& config, size_t i);
    size_t parseRoundUpPower2Divisions(const c10::CachingAllocator::ConfigTokenizer& config, size_t i);
    size_t parseMultiStreamLazyReclaim(const c10::CachingAllocator::ConfigTokenizer& config, size_t i);
};

} // namespace NPUCachingAllocator
} // namespace c10_npu
