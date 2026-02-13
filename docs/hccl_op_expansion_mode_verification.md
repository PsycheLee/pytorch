# HCCL通信域展开模式配置功能验证文档

## 1. 验证目标

验证`hccl_op_expansion_mode`配置功能是否正确实现，包括：
- 配置参数正确传递到HCCL层
- 日志正确输出展开模式信息
- 不同模式下通信功能正常
- 类型检查正确工作

## 2. 验证环境要求

### 2.1 硬件环境
- 硬件型号：A5
- NPU卡数：至少2张NPU卡

### 2.2 软件环境
- PyTorch版本：2.6+
- torch_npu：已安装并编译
- Python版本：3.7+

## 3. 验证步骤

### 3.1 单元测试验证

在服务器上运行单元测试：

```bash
cd /path/to/pytorch
python test/distributed/test_hccl_op_expansion_mode.py
```

**预期结果：**
- 所有测试用例通过
- 无异常或错误

### 3.2 日志验证

#### 步骤1：运行验证脚本

将以下脚本保存为`verify_expansion_mode.py`：

```python
import os
import torch
import torch.distributed as dist
import torch_npu

def verify_expansion_mode(rank, world_size, mode):
    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = '29500'
    os.environ['HCCL_WHITELIST_DISABLE'] = '1'
    
    torch_npu.npu.set_device(rank)
    
    # 配置展开模式
    options = torch_npu._C._distributed_c10d.ProcessGroupHCCL.Options()
    options.hccl_config = {"hccl_op_expansion_mode": mode}
    
    dist.init_process_group(
        backend='hccl',
        pg_options=options,
        world_size=world_size,
        rank=rank
    )
    
    # 执行简单的all_reduce操作
    tensor = torch.ones(10).npu()
    dist.all_reduce(tensor)
    
    print(f"Rank {rank}: All reduce completed with mode {mode}")
    dist.destroy_process_group()

if __name__ == '__main__':
    import torch.multiprocessing as mp
    
    world_size = 2
    mode = 6  # 测试CCU_SCHED模式
    
    mp.spawn(verify_expansion_mode, args=(world_size, mode), nprocs=world_size, join=True)
```

#### 步骤2：执行验证

```bash
# 设置日志级别以查看详细输出
export ASCEND_GLOBAL_LOG_LEVEL=1
export ASCEND_SLOG_PRINT_TO_STDOUT=1

# 运行验证脚本
python verify_expansion_mode.py
```

#### 步骤3：检查日志输出

在输出日志中查找以下关键信息：

```
HCCL communication domain expansion mode configured: 6 (CCU_SCHED), group_id: <group_id>
```

**验证点：**
- 日志中包含展开模式配置信息
- 模式值正确（6）
- 模式名称正确（CCU_SCHED）

### 3.3 多模式验证

测试不同展开模式：

```bash
# 创建批量测试脚本
cat > test_all_modes.sh << 'EOF'
#!/bin/bash

export ASCEND_GLOBAL_LOG_LEVEL=1
export ASCEND_SLOG_PRINT_TO_STDOUT=1

modes=(0 5 6)
mode_names=("DEFAULT" "CCU_MS" "CCU_SCHED")

for i in "${!modes[@]}"; do
    mode=${modes[$i]}
    name=${mode_names[$i]}
    
    echo "=========================================="
    echo "Testing mode: $mode ($name)"
    echo "=========================================="
    
    python -c "
import os
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch_npu

def test_mode(rank, world_size, mode):
    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = '29500'
    os.environ['HCCL_WHITELIST_DISABLE'] = '1'
    torch_npu.npu.set_device(rank)
    
    options = torch_npu._C._distributed_c10d.ProcessGroupHCCL.Options()
    options.hccl_config = {'hccl_op_expansion_mode': mode}
    
    dist.init_process_group(backend='hccl', pg_options=options, world_size=world_size, rank=rank)
    tensor = torch.ones(10).npu()
    dist.all_reduce(tensor)
    dist.destroy_process_group()

if __name__ == '__main__':
    mp.spawn(test_mode, args=(2, $mode), nprocs=2, join=True)
" 2>&1 | grep -i "expansion mode"
    
    if [ $? -eq 0 ]; then
        echo "✓ Mode $mode ($name) test passed"
    else
        echo "✗ Mode $mode ($name) test failed"
    fi
    echo ""
done
EOF

chmod +x test_all_modes.sh
./test_all_modes.sh
```

### 3.4 类型检查验证

验证错误类型输入的处理：

```python
# 保存为 test_type_check.py
import os
import torch
import torch.distributed as dist
import torch_npu

def test_wrong_type():
    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = '29500'
    os.environ['HCCL_WHITELIST_DISABLE'] = '1'
    
    torch_npu.npu.set_device(0)
    
    options = torch_npu._C._distributed_c10d.ProcessGroupHCCL.Options()
    options.hccl_config = {"hccl_op_expansion_mode": "invalid"}  # 错误类型
    
    try:
        dist.init_process_group(backend='hccl', pg_options=options, world_size=1, rank=0)
        print("✗ 类型检查失败：应该抛出异常")
    except RuntimeError as e:
        if "Value type of hccl_op_expansion_mode should be int" in str(e):
            print("✓ 类型检查通过：正确抛出类型错误异常")
        else:
            print(f"✗ 异常信息不匹配: {e}")

if __name__ == '__main__':
    test_wrong_type()
```

运行：
```bash
python test_type_check.py
```

## 4. 验证检查清单

| 验证项 | 验证方法 | 预期结果 | 状态 |
|--------|----------|----------|------|
| 单元测试通过 | 运行test_hccl_op_expansion_mode.py | 所有测试通过 | [ ] |
| CCU_MS模式配置 | 配置mode=5并检查日志 | 日志显示"CCU_MS" | [ ] |
| CCU_SCHED模式配置 | 配置mode=6并检查日志 | 日志显示"CCU_SCHED" | [ ] |
| 默认模式配置 | 配置mode=0并检查日志 | 日志显示"DEFAULT" | [ ] |
| 类型检查 | 传入字符串类型 | 抛出类型错误异常 | [ ] |
| 通信功能正常 | 执行all_reduce操作 | 操作成功完成 | [ ] |
| 日志输出格式 | 检查日志内容 | 包含模式值和名称 | [ ] |

## 5. 问题排查

### 5.1 日志未输出

**可能原因：**
- 日志级别设置不正确
- 日志输出路径配置问题

**解决方法：**
```bash
export ASCEND_GLOBAL_LOG_LEVEL=1
export ASCEND_SLOG_PRINT_TO_STDOUT=1
```

### 5.2 通信失败

**可能原因：**
- NPU卡数不足
- HCCL环境未正确配置
- 资源限制导致模式回退

**解决方法：**
- 确认至少有2张NPU卡可用
- 检查HCCL库版本
- 查看HCCL日志确认是否发生模式回退

### 5.3 测试超时

**可能原因：**
- 网络配置问题
- 进程间通信阻塞

**解决方法：**
```bash
export HCCL_WHITELIST_DISABLE=1
export HCCL_CONNECT_TIMEOUT=600
```

## 6. 验证报告模板

```
HCCL通信域展开模式配置功能验证报告

验证时间：YYYY-MM-DD
验证人员：<姓名>
硬件环境：A5 x <数量>
软件版本：PyTorch <版本>, torch_npu <版本>

验证结果：
1. 单元测试：[通过/失败]
2. CCU_MS模式：[通过/失败]
3. CCU_SCHED模式：[通过/失败]
4. 日志输出：[通过/失败]
5. 类型检查：[通过/失败]

问题记录：
<如有问题，详细描述>

结论：
[功能正常/存在问题]
```

## 7. 快速验证脚本

将以下内容保存为`quick_verify.sh`，用于快速验证：

```bash
#!/bin/bash

echo "HCCL通信域展开模式配置功能快速验证"
echo "======================================"

# 设置环境变量
export ASCEND_GLOBAL_LOG_LEVEL=1
export ASCEND_SLOG_PRINT_TO_STDOUT=1
export HCCL_WHITELIST_DISABLE=1

# 检查NPU设备
echo "1. 检查NPU设备..."
npu-smi info | grep "NPU" || { echo "错误：未检测到NPU设备"; exit 1; }

# 运行单元测试
echo "2. 运行单元测试..."
cd /path/to/pytorch
python test/distributed/test_hccl_op_expansion_mode.py || { echo "错误：单元测试失败"; exit 1; }

# 验证日志输出
echo "3. 验证日志输出..."
python verify_expansion_mode.py 2>&1

# 在Ascend plog日志文件中搜索展开模式配置信息
PLOG_PATH="${ASCEND_PROCESS_LOG_PATH:-$HOME/ascend/log/plog}"
echo "   搜索plog日志路径: $PLOG_PATH"
if grep -r "expansion mode configured" "$PLOG_PATH"/ 2>/dev/null; then
    echo "✓ 在plog日志中找到展开模式配置信息"
else
    # 回退搜索整个ascend日志目录
    if grep -r "expansion mode configured" "$HOME/ascend/log/" 2>/dev/null; then
        echo "✓ 在ascend日志中找到展开模式配置信息"
    else
        echo "警告：未在plog日志中找到展开模式配置信息，请检查ASCEND_GLOBAL_LOG_LEVEL是否>=1"
    fi
fi

echo "======================================"
echo "验证完成！"
```

使用方法：
```bash
chmod +x quick_verify.sh
./quick_verify.sh
