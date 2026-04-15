#pragma once
#include <atomic>
#include <unordered_set>

#include <c10/core/AllocatorConfig.h>
#include <c10/util/Deprecated.h>
#include <c10/util/env.h>

#include "torch_npu/csrc/core/npu/NPUMacros.h"

namespace c10_npu {
namespace NPUCachingAllocator {

// Constants used by NPUAllocatorConfig
constexpr size_t kAlignRoundLarge = 16384;            // round up large allocs to 16 KB
constexpr size_t kSmallBuffer = 2097152;              // "small" allocations are packed in 2 MiB blocks
constexpr size_t kLargeBuffer = 20971520;             // "large" allocations may be packed in 20 MiB blocks
constexpr size_t kMB = 1024 * 1024;                   // 1 MB
constexpr size_t k20MB = 20;                          // 20 MB for segmemt_size
constexpr size_t k512MB = 512;                        // 512 MB for segmemt_size
constexpr size_t kRoundUpPowerOfTwoStart = 1ULL << 20; // 1 MB
constexpr size_t kRoundUpPowerOfTwoEnd = 1ULL << 36;   // 64 GB
constexpr size_t kRoundUpPowerOfTwoIntervals = 16;

 
/*
 *  Considering that users may configure only via the PYTORCH_NPU_ALLOC_CONF environment variable, the
    AcceleratorAllocatorConfig class cannot parse PYTORCH_NPU_ALLOC_CONF. Therefore, torch_npu must uniformly obtain
    configuration values from the NPUAllocatorConfig class instance, rather than from the AcceleratorAllocatorConfig
    class instance. Otherwise, some configurations in the PYTORCH_NPU_ALLOC_CONF environment variable may not take
    effect, leading to errors.
*/
class NPUAllocatorConfig {
public:
    static size_t max_split_size()
    {
        return c10::CachingAllocator::AcceleratorAllocatorConfig::max_split_size();
    }

    static double garbage_collection_threshold()
    {
        return c10::CachingAllocator::AcceleratorAllocatorConfig::garbage_collection_threshold();
    }

    static bool expandable_segments()
    {
        return c10::CachingAllocator::AcceleratorAllocatorConfig::use_expandable_segments();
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

    static size_t roundup_power2_divisions(size_t size) {
        return c10::CachingAllocator::AcceleratorAllocatorConfig::roundup_power2_divisions(size);
    }

    static bool pinned_use_background_threads()
    {
        return c10::CachingAllocator::AcceleratorAllocatorConfig::pinned_use_background_threads();
    }

    static size_t pinned_reserve_segment_size_mb()
    {
        return instance().m_pinned_reserve_segment_size_mb;
    }

    static NPUAllocatorConfig &instance()
    {
        static NPUAllocatorConfig *s_instance = ([]() {
            auto inst = new NPUAllocatorConfig();
            auto env = c10::utils::get_env("PYTORCH_NPU_ALLOC_CONF");
            if (!env.has_value()) {
                env = c10::utils::get_env("PYTORCH_ALLOC_CONF");
            } else {
                // If PYTORCH_NPU_ALLOC_CONF is set, assign its value to PYTORCH_ALLOC_CONF,
                // because the AcceleratorAllocatorConfig parses PYTORCH_ALLOC_CONF.
                c10::utils::set_env("PYTORCH_ALLOC_CONF", env.value().c_str(), true);
            }
            if (!env.has_value()) {
                // Use default configuration
                return inst;
            }
            auto& accAllocConfIns = c10::CachingAllocator::AcceleratorAllocatorConfig::instance();
            // check if the environment variable is valid
            if (accAllocConfIns.use_expandable_segments()) {
                TORCH_CHECK(accAllocConfIns.max_split_size() == std::numeric_limits<size_t>::max() &&
                    accAllocConfIns.garbage_collection_threshold() == 0,
                    "`max_split_size_mb` or `garbage_collection_threshold`, cannot be enabled with "
                    "`expandable_segments`, please set `expandable_segments` to `False`.", OPS_ERROR(ErrCode::PARAM));
                void *ptr = nullptr;
                auto status = c10_npu::acl::AclrtReserveMemAddress(&ptr, 512, 0, nullptr, 1);
                if (status == ACL_ERROR_NONE && ptr != nullptr) {
                    NPU_CHECK_ERROR(c10_npu::acl::AclrtReleaseMemAddress(ptr), "aclrtReleaseMemAddress failed.");
                } else {
                    NPU_CHECK_ERROR(status, "aclrtReserveMemAddress failed.");
                    TORCH_NPU_WARN_ONCE("expandable_segments setting failure, now change to `False`.");
                    accAllocConfIns.parseArgs("expandable_segments:False");
                }
            }
            inst->parseArgs(env.value());
            return inst;
        })();
        return *s_instance;
    }

    // Required by REGISTER_ALLOCATOR_CONFIG_PARSE_HOOK macro
    static const std::unordered_set<std::string>& getKeys() {
        static std::unordered_set<std::string> keys{
            "pin_memory_expandable_segments",
            "pinned_mem_register",
            "base_addr_aligned_kb",
            "page_size",
            "segment_size_mb",
            "multi_stream_lazy_reclaim",
            "pinned_reserve_segment_size_mb"
        };
        return keys;
    }

    // torch_npu only support these keys in AcceleratorAllocatorConfig
    static const std::unordered_set<std::string>& getSupportedPubilcKeys() {
        static std::unordered_set<std::string> keys {
            "max_split_size_mb",
            "garbage_collection_threshold",
            "roundup_power2_divisions",
            "expandable_segments",
            "pinned_use_background_threads"
        };
        return keys;
    }

    void parseArgs(const std::string& env, std::set<std::string> supported_settings = {});

private:
    bool m_pin_memory_expandable_segments;
    bool m_pinned_mem_register;
    size_t m_base_addr_aligned_size;
    bool m_page_size_1g; // 新增1G页配置标志
    size_t m_segment_size_mb;
    bool m_multi_stream_lazy_reclaim;
    size_t m_pinned_reserve_segment_size_mb;

    NPUAllocatorConfig()
        : m_pin_memory_expandable_segments(false),
          m_pinned_mem_register(false),
          m_base_addr_aligned_size(kAlignRoundLarge),
          m_page_size_1g(false),
          m_segment_size_mb(0),
          m_multi_stream_lazy_reclaim(false),
          m_pinned_reserve_segment_size_mb(0)
    {}

    size_t parsePinMemoryExpandableSegments(const c10::CachingAllocator::ConfigTokenizer& config, size_t i);
    size_t parsePinnedMemRegister(const c10::CachingAllocator::ConfigTokenizer& config, size_t i);
    size_t parseAddrAlignSize(const c10::CachingAllocator::ConfigTokenizer& config, size_t i);
    size_t parsePageSize(const c10::CachingAllocator::ConfigTokenizer& config, size_t i);
    size_t parseSegmentSizeMb(const c10::CachingAllocator::ConfigTokenizer& config, size_t i);
    size_t parseMultiStreamLazyReclaim(const c10::CachingAllocator::ConfigTokenizer& config, size_t i);
};

} // namespace NPUCachingAllocator
} // namespace c10_npu
