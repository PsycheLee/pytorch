#include "torch_npu/csrc/core/npu/NPUAllocatorConfig.h"
#include "torch_npu/csrc/core/npu/NPUException.h"
#include <set>

namespace c10_npu {
    namespace NPUCachingAllocator {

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

        size_t CachingAllocatorConfig::parseMaxSplitSize(const std::vector<std::string> &config, size_t i)
        {
            consumeToken(config, ++i, ':');
            if (++i < config.size()) {
                size_t val1 = static_cast<size_t>(stoi(config[i]));
                TORCH_CHECK(val1 > minMaxSplitSizeMb / (1024 * 1024),
                    "CachingAllocator option max_split_size_mb too small, must be > ", minMaxSplitSizeMb / (1024 * 1024),
                    OPS_ERROR(ErrCode::VALUE));
                val1 = std::max(val1, minMaxSplitSizeMb / (1024 * 1024));
                val1 = std::min(val1, (std::numeric_limits<size_t>::max() / (1024 * 1024)));
                m_max_split_size = val1 * 1024 * 1024;
            } else {
                TORCH_CHECK(false, "Error, expecting max_split_size_mb value", OPS_ERROR(ErrCode::VALUE));
            }
            return i;
        }

        size_t CachingAllocatorConfig::parseGarbageCollectionThreshold(const std::vector<std::string> &config, size_t i)
        {
            consumeToken(config, ++i, ':');
            if (++i < config.size()) {
                double val1 = stod(config[i]);
                TORCH_CHECK(val1 > 0, "garbage_collect_threshold too small, set it 0.0~1.0", OPS_ERROR(ErrCode::VALUE));
                TORCH_CHECK(val1 < 1.0, "garbage_collect_threshold too big, set it 0.0~1.0", OPS_ERROR(ErrCode::VALUE));
                m_garbage_collection_threshold = val1;
            } else {
                TORCH_CHECK(false, "Error, expecting garbage_collection_threshold value", OPS_ERROR(ErrCode::VALUE));
            }
            return i;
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

        size_t CachingAllocatorConfig::parsePinMemoryExpandableSegments(const std::vector<std::string> &config, size_t i)
        {
            consumeToken(config, ++i, ':');
            if (++i < config.size()) {
                TORCH_CHECK(i < config.size() && (config[i] == "True" || config[i] == "False"),
                    "Expected a single True/False argument for pin_memory_expandable_segments", OPS_ERROR(ErrCode::PARAM));
                m_pin_memory_expandable_segments = (config[i] == "True");
                if (m_pin_memory_expandable_segments) {
                    // 待补充CANN包兼容性相关校验
                    void *ptr = nullptr;
                    auto status = c10_npu::acl::AclrtReserveMemAddress(&ptr, 512, 0, nullptr, 1);
                    if (status == ACL_ERROR_NONE && ptr != nullptr) {
                        NPU_CHECK_ERROR(c10_npu::acl::AclrtReleaseMemAddress(ptr));
                    } else {
                        NPU_CHECK_ERROR(status, "aclrtReserveMemAddress");
                        TORCH_NPU_WARN_ONCE("m_pin_memory_expandable_segments setting failure, now change to `False`.");
                        m_pin_memory_expandable_segments = false;
                    }
                }
            } else {
                TORCH_CHECK(false, "Error, expecting m_pin_memory_expandable_segments value", OPS_ERROR(ErrCode::VALUE));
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

        size_t CachingAllocatorConfig::parsePageSize(const std::vector<std::string> &config, size_t i)
        {
            TORCH_CHECK(i + 2 < config.size(), "page_size requires format 'page_size:1g'", OPS_ERROR(ErrCode::VALUE));
            TORCH_CHECK(config[i + 1] == ":", "Expected ':' after page_size", OPS_ERROR(ErrCode::VALUE));

            if (config[i + 2] == "1g") {
                m_page_size_1g = true;
            } else {
                TORCH_CHECK(false, "Unsupported page_size value: ", config[i + 2], OPS_ERROR(ErrCode::VALUE));
            }
            return i + 2; // 返回最后处理的索引位置
        }

        size_t CachingAllocatorConfig::parseSegmentSizeMb(const std::vector<std::string> &config, size_t i)
        {
            consumeToken(config, ++i, ':');
            if (++i < config.size()) {
                size_t val = static_cast<size_t>(stoi(config[i]));
                TORCH_CHECK(val >= k20MB && val <= k512MB,
                            "CachingAllocator option segment_size_mb error, must be [20, 512], dtype is int",
                            OPS_ERROR(ErrCode::VALUE));
                m_segment_size_mb = val * kMB;
            } else {
                TORCH_CHECK(false, "Error, expecting segment_size_mb value", OPS_ERROR(ErrCode::VALUE));
            }
            return i;
        }

        void CachingAllocatorConfig::parseArgs(const char *env, const std::set<std::string> supported_settings)
        {
            // If empty, set the default values
            m_max_split_size = std::numeric_limits<size_t>::max();
            m_garbage_collection_threshold = 0;

            if (env == nullptr) {
                return;
            }

            std::vector<std::string> config;
            lexArgs(env, config);

            for (size_t i = 0; i < config.size(); i++) {
                // If supported_settings is not empty,
                // check if the setting is supported by torch_npu.npu.memory._set_allocator_settings().
                if (!supported_settings.empty() && supported_settings.count(config[i]) == 0) {
                    TORCH_CHECK(false, "torch_npu.npu.memory._set_allocator_settings() unsupported setting: ", config[i],
                        OPS_ERROR(ErrCode::VALUE));
                }
                if (config[i].compare("max_split_size_mb") == 0) {
                    i = parseMaxSplitSize(config, i);
                } else if (config[i].compare("garbage_collection_threshold") == 0) {
                    i = parseGarbageCollectionThreshold(config, i);
                } else if (config[i] == "expandable_segments") {
                    set_expandable_segments_flag = true;
                    i = parseExpandableSegments(config, i);
                } else if (config[i] == "host_expandable_segments") {
                    i = parseHostExpandableSegments(config, i);
                } else if (config[i] == "base_addr_aligned_kb") {
                    i = parseAddrAlignSize(config, i);
                } else if (config[i] == "page_size") {
                    i = parsePageSize(config, i);
                } else if (config[i] == "segment_size_mb") {
                    i = parseSegmentSizeMb(config, i);
                } else {
                    TORCH_CHECK(false, "Unrecognized CachingAllocator option: ", config[i], OPS_ERROR(ErrCode::PARAM));
                }

                if (i + 1 < config.size()) {
                    consumeToken(config, ++i, ',');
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
        }

    } // namespace NPUCachingAllocator
} // namespace c10_npu
