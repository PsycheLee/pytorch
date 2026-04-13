#include <set>
#include <string>

#include <c10/core/AllocatorConfig.h>
#include <c10/util/Deprecated.h>

#include "third_party/acl/inc/acl/acl_base.h"
#include "torch_npu/csrc/core/npu/GetCANNInfo.h"
#include "torch_npu/csrc/core/npu/NPUException.h"
#include "torch_npu/csrc/core/npu/NPUAllocatorConfig.h"

namespace c10_npu {
namespace NPUCachingAllocator {
const std::string pinMemoryExpandableMinCannVersion = "8.5.0";
const std::string pinMemoryExpandableMinDriverVersion = "25.5.0";
const std::string cannModule = "CANN";

bool isDigit(std::string str)
{
    if (str.empty()) {
        return false;
    }
    return std::all_of(str.begin(), str.end(), [](unsigned char c) {
        return std::isdigit(c);
    });
}

size_t CachingAllocatorConfig::parseMaxSplitSize(const c10::CachingAllocator::ConfigTokenizer& tokenizer, size_t i)
{
    tokenizer.checkToken(++i, ":");
    if (++i < tokenizer.size()) {
        TORCH_CHECK(isDigit(tokenizer[i]), "CachingAllocator option max_split_size_mb is invalid.");
        size_t val1 = static_cast<size_t>(stoi(tokenizer[i]));
        TORCH_CHECK(val1 > kLargeBuffer / (1024 * 1024),
            "CachingAllocator option max_split_size_mb too small, must be > ", kLargeBuffer / (1024 * 1024),
            PTA_ERROR(ErrCode::VALUE));
        val1 = std::max(val1, kLargeBuffer / (1024 * 1024));
        val1 = std::min(val1, (std::numeric_limits<size_t>::max() / (1024 * 1024)));
        m_max_split_size = val1 * 1024 * 1024;
    } else {
        TORCH_CHECK(false, "Error, expecting max_split_size_mb value", PTA_ERROR(ErrCode::PARAM));
    }
    return i;
}

size_t CachingAllocatorConfig::parseGarbageCollectionThreshold(const c10::CachingAllocator::ConfigTokenizer& tokenizer, size_t i)
{
    tokenizer.checkToken(++i, ":");
    if (++i < tokenizer.size()) {
        double val1 = stod(tokenizer[i]);
        TORCH_CHECK(val1 > 0, "garbage_collect_threshold too small, set it 0.0~1.0", PTA_ERROR(ErrCode::VALUE));
        TORCH_CHECK(val1 < 1.0, "garbage_collect_threshold too big, set it 0.0~1.0", PTA_ERROR(ErrCode::VALUE));
        m_garbage_collection_threshold = val1;
    } else {
        TORCH_CHECK(false, "Error, expecting garbage_collection_threshold value", PTA_ERROR(ErrCode::VALUE));
    }
    return i;
}

size_t CachingAllocatorConfig::parseExpandableSegments(const c10::CachingAllocator::ConfigTokenizer& tokenizer, size_t i)
{
    tokenizer.checkToken(++i, ":");
    if (++i < tokenizer.size()) {
        TORCH_CHECK(i < tokenizer.size() && (tokenizer[i] == "True" || tokenizer[i] == "False"),
            "Expected a single True/False argument for expandable_segments", PTA_ERROR(ErrCode::PARAM));
        m_expandable_segments = (tokenizer[i] == "True");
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
        TORCH_CHECK(false, "Error, expecting expandable_segments value", PTA_ERROR(ErrCode::PARAM));
    }
    return i;
}

size_t CachingAllocatorConfig::parsePinMemoryExpandableSegments(const c10::CachingAllocator::ConfigTokenizer& tokenizer, size_t i)
{
    tokenizer.checkToken(++i, ":");
    if (++i < tokenizer.size()) {
        TORCH_CHECK(i < tokenizer.size() && (tokenizer[i] == "True" || tokenizer[i] == "False"),
            "Expected a single True/False argument for pin_memory_expandable_segments", OPS_ERROR(ErrCode::PARAM));
        m_pin_memory_expandable_segments = (tokenizer[i] == "True");
        if (m_pin_memory_expandable_segments) {
            if (!IsGteCANNVersion(pinMemoryExpandableMinCannVersion, cannModule)) {
                TORCH_NPU_WARN_ONCE("m_pin_memory_expandable_segments setting failure, the current cann version does not support this feature, now change to `False`."
                "To use this feature, you need to upgrade to version " + pinMemoryExpandableMinCannVersion + " or higher");
                m_pin_memory_expandable_segments = false;
                return i;
            }
            if (!IsGteDriverVersion(pinMemoryExpandableMinDriverVersion)) {
                TORCH_NPU_WARN_ONCE("m_pin_memory_expandable_segments setting failure, the current driver version does not support this feature, now change to `False`."
                "To use this feature, you need to upgrade to version " + pinMemoryExpandableMinDriverVersion + " or higher");
                m_pin_memory_expandable_segments = false;
                return i;
            }
        }
    } else {
        TORCH_CHECK(false, "Error, expecting m_pin_memory_expandable_segments value", OPS_ERROR(ErrCode::VALUE));
    }
    return i;
}

size_t CachingAllocatorConfig::parsePinnedMemRegister(const c10::CachingAllocator::ConfigTokenizer& tokenizer, size_t i)
{
    tokenizer.checkToken(++i, ":");
    if (++i < tokenizer.size()) {
        TORCH_CHECK(i < tokenizer.size() && (tokenizer[i] == "True" || tokenizer[i] == "False"),
                    "Expected a single True/False argument for pinned_mem_register", OPS_ERROR(ErrCode::PARAM));
        m_pinned_mem_register = (tokenizer[i] == "True");
    } else {
        TORCH_CHECK(false, "Error, expecting m_pinned_mem_register value", OPS_ERROR(ErrCode::VALUE));
    }
    return i;
}

size_t CachingAllocatorConfig::parseAddrAlignSize(const c10::CachingAllocator::ConfigTokenizer& tokenizer, size_t i)
{
    tokenizer.checkToken(++i, ":");
    if (++i < tokenizer.size()) {
        TORCH_CHECK(isDigit(tokenizer[i]), "CachingAllocator option base_addr_aligned_kb is invalid.");
        size_t val = static_cast<size_t>(stoi(tokenizer[i]));
        TORCH_CHECK(tokenizer[i].length() == std::to_string(val).length(),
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

size_t CachingAllocatorConfig::parseMultiStreamLazyReclaim(const c10::CachingAllocator::ConfigTokenizer& tokenizer, size_t i)
{
    tokenizer.checkToken(++i, ":");
    if (++i < tokenizer.size()) {
        TORCH_CHECK(i < tokenizer.size() && (tokenizer[i] == "True" || tokenizer[i] == "False"),
            "Expected a single True/False argument for multi_stream_lazy_reclaim", PTA_ERROR(ErrCode::PARAM));
        m_multi_stream_lazy_reclaim = (tokenizer[i] == "True");
    } else {
        TORCH_CHECK(false, "Error, expecting multi_stream_lazy_reclaim value", PTA_ERROR(ErrCode::PARAM));
    }
    return i;
}

size_t CachingAllocatorConfig::parsePageSize(const c10::CachingAllocator::ConfigTokenizer& tokenizer, size_t i)
{
    TORCH_CHECK(i + 2 < tokenizer.size(), "page_size requires format 'page_size:1g'", OPS_ERROR(ErrCode::VALUE));
    tokenizer.checkToken(++i, ":");

    if (tokenizer[++i] == "1g") {
        m_page_size_1g = true;
    } else {
        TORCH_CHECK(false, "Unsupported page_size value: ", tokenizer[i], OPS_ERROR(ErrCode::VALUE));
    }
    return i;
}

size_t CachingAllocatorConfig::parseSegmentSizeMb(const c10::CachingAllocator::ConfigTokenizer& tokenizer, size_t i)
{
    tokenizer.checkToken(++i, ":");
    if (++i < tokenizer.size()) {
        TORCH_CHECK(isDigit(tokenizer[i]), "CachingAllocator option segment_size_mb is invalid.");
        size_t val = static_cast<size_t>(stoi(tokenizer[i]));
        TORCH_CHECK(val >= k20MB && val <= k512MB,
                    "CachingAllocator option segment_size_mb error, must be [20, 512], dtype is int",
                    OPS_ERROR(ErrCode::VALUE));
        m_segment_size_mb = val * kMB;
    } else {
        TORCH_CHECK(false, "Error, expecting segment_size_mb value", OPS_ERROR(ErrCode::VALUE));
    }
    return i;
}

size_t CachingAllocatorConfig::parseRoundUpPower2Divisions(const c10::CachingAllocator::ConfigTokenizer& tokenizer, size_t i)
{
    tokenizer.checkToken(++i, ":");
    TORCH_CHECK(i + 1 < tokenizer.size(), "Error, expecting roundup_power2_divisions value",
        OPS_ERROR(ErrCode::VALUE));
    if (tokenizer[++i] == "[") {
        bool first_value = true;
        size_t last_index = 0;
        // NOLINTNEXTLINE(bugprone-inc-dec-in-conditions)
        while (++i < tokenizer.size()) {
            if (tokenizer[i] == "]") {
                break;
            }

            size_t value_index = i;
            tokenizer.checkToken(++i, ":");
            TORCH_CHECK(++i < tokenizer.size(), "Expected a value for roundup_power2_divisions entry",
                OPS_ERROR(ErrCode::VALUE));
            size_t value = static_cast<size_t>(stoull(tokenizer[i]));
            TORCH_CHECK(value == 0 || c10::llvm::isPowerOf2_64(value),
                "For roundups, the divisions has to be power of 2 or 0 to disable roundup ",
                OPS_ERROR(ErrCode::VALUE));
            if (tokenizer[value_index] == ">") {
                std::fill(
                    m_roundup_power2_divisions.begin() +
                        static_cast<std::vector<size_t>::difference_type>(last_index + 1),
                    m_roundup_power2_divisions.end(),
                    value);
            } else {
                size_t boundary = static_cast<size_t>(stoull(tokenizer[value_index]));
                TORCH_CHECK(c10::llvm::isPowerOf2_64(boundary),
                    "For roundups, the intervals have to be power of 2 ",
                    OPS_ERROR(ErrCode::VALUE));
                size_t index = 63 - c10::llvm::countLeadingZeros(boundary);
                index = std::clamp(index, size_t{0}, m_roundup_power2_divisions.size() - 1);

                if (first_value) {
                    std::fill(
                        m_roundup_power2_divisions.begin(),
                        m_roundup_power2_divisions.begin() +
                            static_cast<std::vector<size_t>::difference_type>(index),
                        value);
                    first_value = false;
                }
                m_roundup_power2_divisions[index] = value;
                last_index = index;
            }

            if (i + 1 < tokenizer.size() && tokenizer[i + 1] != "]") {
                tokenizer.checkToken(++i, ",");
            }
        }
        TORCH_INTERNAL_ASSERT(
            i < tokenizer.size(),
            "Expected closing bracket ']' while parsing roundup_power2_divisions");
    } else {
        size_t value = static_cast<size_t>(stoull(tokenizer[i]));
        TORCH_CHECK(value == 0 || c10::llvm::isPowerOf2_64(value),
            "For roundups, the divisions has to be power of 2 or 0 to disable roundup ",
            OPS_ERROR(ErrCode::VALUE));
        std::fill(
            m_roundup_power2_divisions.begin(),
            m_roundup_power2_divisions.end(),
            value);
    }
    return i;
}

size_t CachingAllocatorConfig::roundup_power2_divisions(size_t size)
{
    if (size == 0 || instance().m_roundup_power2_divisions.empty()) {
        return 0;
    }

    size_t log_size = 63 - c10::llvm::countLeadingZeros(size);

    // Our intervals start at 1MB and end at 64GB
    const size_t interval_start = 63 - c10::llvm::countLeadingZeros(kRoundUpPowerOfTwoStart);
    const size_t interval_end = 63 - c10::llvm::countLeadingZeros(kRoundUpPowerOfTwoEnd);

    TORCH_INTERNAL_ASSERT(
        interval_end - interval_start == kRoundUpPowerOfTwoIntervals,
        "kRoundUpPowerOfTwoIntervals mismatch");

    size_t index = (log_size > interval_start) ? (log_size - interval_start) : 0ul;
    index = std::min(index, kRoundUpPowerOfTwoIntervals - 1);
    return instance().m_roundup_power2_divisions[index];
}

void CachingAllocatorConfig::parseArgs(const std::string& env)
{
    // Reset to default values each time
    m_max_split_size = std::numeric_limits<size_t>::max();
    m_garbage_collection_threshold = 0;
    m_roundup_power2_divisions.assign(kRoundUpPowerOfTwoIntervals, 0);
    set_expandable_segments_flag = false;

    if (env.empty()) {
        return;
    }

    c10::CachingAllocator::ConfigTokenizer tokenizer(env);
    for (size_t i = 0; i < tokenizer.size(); i++) {
        const auto& key = tokenizer[i];
        if (key == "max_split_size_mb") {
            i = parseMaxSplitSize(tokenizer, i);
        } else if (key == "garbage_collection_threshold") {
            i = parseGarbageCollectionThreshold(tokenizer, i);
        } else if (key == "expandable_segments") {
            set_expandable_segments_flag = true;
            i = parseExpandableSegments(tokenizer, i);
        } else if (key == "pin_memory_expandable_segments") {
            i = parsePinMemoryExpandableSegments(tokenizer, i);
        } else if (key == "pinned_mem_register") {
            i = parsePinnedMemRegister(tokenizer, i);
        } else if (key == "base_addr_aligned_kb") {
            i = parseAddrAlignSize(tokenizer, i);
        } else if (key == "page_size") {
            i = parsePageSize(tokenizer, i);
        } else if (key == "segment_size_mb") {
            i = parseSegmentSizeMb(tokenizer, i);
        } else if (key == "pinned_reserve_segment_size_mb") {
            tokenizer.checkToken(++i, ":");
            m_pinned_reserve_segment_size_mb = tokenizer.toSizeT(++i);
        } else if (key == "roundup_power2_divisions") {
            i = parseRoundUpPower2Divisions(tokenizer, i);
        } else if (key == "multi_stream_lazy_reclaim") {
            i = parseMultiStreamLazyReclaim(tokenizer, i);
        } else {
            // Check if it's a common key handled by AcceleratorAllocatorConfig
            const auto& common_keys =
                c10::CachingAllocator::AcceleratorAllocatorConfig::getKeys();
            TORCH_CHECK_VALUE(
                common_keys.find(key) != common_keys.end() ||
                    getKeys().find(key) != getKeys().end(),
                "Unrecognized key '",
                key,
                "' in NPU allocator config.");
            // Skip the key and its value
            i = tokenizer.skipKey(i);
        }

        if (i + 1 < tokenizer.size()) {
            tokenizer.checkToken(++i, ",");
        }
    }

    if (m_expandable_segments) {
        if (set_expandable_segments_flag) {
            TORCH_CHECK(m_max_split_size == std::numeric_limits<size_t>::max() && m_garbage_collection_threshold == 0,
                "`max_split_size_mb` or `garbage_collection_threshold`, cannot be enabled with "
                "`expandable_segments`, please set `expandable_segments` to `False`.",
                OPS_ERROR(ErrCode::PARAM));
        } else if (m_max_split_size != std::numeric_limits<size_t>::max() || m_garbage_collection_threshold != 0) {
            m_expandable_segments = false;
            TORCH_NPU_WARN_ONCE("`max_split_size_mb` or `garbage_collection_threshold` is enabled, and the "
                "`expandable_segments` is changed to `False` by default.");
        }
    }

    if (m_pinned_mem_register) {
        if (!c10_npu::acl::AclrtMallocHostWithCfgExist()) {
            TORCH_NPU_WARN_ONCE("pinned_mem_register setting failure, the current cann version or driver version does not support this feature, now change to `False`."
                                "To use this feature, you need to upgrade to cann version 8.5.0 or higher and driver version 25.5.2 or higher.");
            m_pinned_mem_register = false;
        }

        if (m_pinned_mem_register && m_pin_memory_expandable_segments) {
            m_pinned_mem_register = false;
            TORCH_NPU_WARN_ONCE("pinned_mem_register setting failure, this feature is not supported when pin_memory_expandable_segments is set to `True`,"
                " now change to `False`.");
        }
    }
}
// Register CachingAllocatorConfig as the main NPU allocator config parser
// This hooks into the AcceleratorAllocatorConfig framework
REGISTER_ALLOCATOR_CONFIG_PARSE_HOOK(CachingAllocatorConfig)
} // namespace NPUCachingAllocator
} // namespace c10_npu
