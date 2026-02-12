# HCCL通信域展开模式配置功能设计文档

## 1. 功能概述

本功能支持通过`pg_options`配置HCCL通信域参数`hccl_op_expansion_mode`，允许用户在初始化通信域时指定CCU（集合通信硬件加速单元）的使用模式。

## 2. 需求背景

A5代际硬件新增了集合通信硬件加速单元CCU，具有以下特点：
- 减少HBM带宽占用
- 消除冗余拷贝
- 提供两种工作模式：CCU_MS和CCU_SCHED

### 2.1 CCU工作模式

| 模式 | 枚举值 | 说明 | 资源限制 |
|------|--------|------|----------|
| CCU_MS | 5 | 使用CCU片上缓存作为中转，节省HBM读写带宽 | 片上缓存4K，仅支持一个通信域 |
| CCU_SCHED | 6 | CCU作为调度器，直接HBM到HBM传输 | CCU channel数限制（128） |

### 2.2 回退机制

当配置的模式因资源限制无法使用或算法不支持时，自动回退：
```
CCU_MS -> CCU_SCHED -> AICPU
```

## 3. 技术方案

### 3.1 API设计

通过`pg_options`中的`hccl_config`字段配置展开模式：

```python
options = torch_npu._C._distributed_c10d.ProcessGroupHCCL.Options()
options.hccl_config = {"hccl_op_expansion_mode": 5}  # CCU_MS模式
dist.init_process_group(backend='hccl', pg_options=options, world_size=2, rank=rank)
```

### 3.2 展开模式枚举值

| 值 | 模式名称 | 说明 |
|----|----------|------|
| 0 | DEFAULT | 默认值 |
| 1 | HOST(host_ts) | Host时间戳模式 |
| 2 | AICPU(aicpu_ts) | AICPU时间戳模式 |
| 3 | AIV | AIV模式 |
| 4 | AIV_ONLY | 仅AIV模式 |
| 5 | CCU_MS | CCU片上缓存模式 |
| 6 | CCU_SCHED | CCU调度模式 |
| 7 | AICPU(aicpu_ub/roce) | AICPU UB/ROCE模式 |

### 3.3 实现细节

在`ProcessGroupHCCL.cpp`中添加配置处理逻辑：

```cpp
if (options_->hccl_config.find("hccl_op_expansion_mode") != options_->hccl_config.end()) {
    if (std::holds_alternative<uint32_t>(options_->hccl_config["hccl_op_expansion_mode"])) {
        config.hcclOpExpansionMode = std::get<uint32_t>(options_->hccl_config["hccl_op_expansion_mode"]);
        
        // 记录配置信息到日志
        static const char* expansionModeNames[] = {
            "DEFAULT", "HOST(host_ts)", "AICPU(aicpu_ts)", "AIV",
            "AIV_ONLY", "CCU_MS", "CCU_SCHED", "AICPU(aicpu_ub/roce)"
        };
        const char* modeName = (config.hcclOpExpansionMode <= 7) ? 
                               expansionModeNames[config.hcclOpExpansionMode] : "UNKNOWN";
        
        ASCEND_LOGI("HCCL communication domain expansion mode configured: %u (%s), group_id: %s",
                    config.hcclOpExpansionMode, modeName, options_->group_id.c_str());
        logger->info("HCCL communication domain expansion mode configured: %u (%s), group_id: %s",
                    config.hcclOpExpansionMode, modeName, options_->group_id.c_str());
    } else {
        TORCH_CHECK(false, "Value type of hccl_op_expansion_mode should be int.", DIST_ERROR(ErrCode::TYPE));
    }
}
```

### 3.4 日志输出

配置成功后，在HCCL plog info日志中输出：
```
HCCL communication domain expansion mode configured: 5 (CCU_MS), group_id: <group_id>
```

## 4. 验收标准

1. 支持通过`pg_options`配置`hccl_op_expansion_mode`参数
2. 支持所有8种展开模式枚举值（0-7）
3. 类型检查：非整型值抛出异常
4. HCCL plog info日志中显示展开模式配置信息
5. 不同展开模式下精度达标

## 5. 适用范围

- PyTorch版本：2.6+在研分支
- 硬件型号：A5
- 交付时间：2024年12月30日
- 交付质量：商用

## 6. 注意事项

1. CCU_MS模式仅支持单通信域，多通信域场景会自动回退
2. 资源不足时会自动回退到低级别模式
3. 配置值必须为整型，否则抛出类型错误异常
4. 建议默认使用CCU_SCHED模式（mode=6）以获得最佳兼容性
