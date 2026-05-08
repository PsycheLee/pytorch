# torch_npu 外部依赖梳理

## 一、业务运行时依赖（Runtime Dependencies）

| 依赖名称 | 版本约束 | 声明位置 | 依赖合理性分析 |
|---|---|---|---|
| **torch** | `==2.12.0.dev`（requirements.txt）/ 动态匹配（setup.py） | `requirements.txt`, `setup.py:133` | **核心依赖，合理**。torch_npu 本质是 PyTorch 的 NPU 后端扩展，与 torch 版本强绑定，动态版本匹配机制设计合理 |
| **libascendcl.so**（CANN ACL） | 无版本约束 | `CMakeLists.txt:333`, `third_party/acl/` | **核心依赖，合理**。华为昇腾 NPU 的底层运行时库，无法替代 |
| **libhccl.so**（HCCL） | 无版本约束 | `CMakeLists.txt:327`, `third_party/hccl/` | **合理**。华为集合通信库，NPU 分布式训练必需 |
| **libacl_op_compiler.so** | 无版本约束 | `CMakeLists.txt:334` | **合理**。ACL 算子编译器，NPU 算子 JIT 编译必需 |
| **libge_runner.so / libgraph.so** | 无版本约束 | `CMakeLists.txt:335-336` | **合理**。华为 GE（Graph Engine）图执行引擎，支持静态图模式 |
| **torchair**（子模块） | commit 锁定 | `third_party/torchair/`, `CMakeLists.txt:318` | **合理**。torch_npu 的 dynamo/torch.compile 后端，NPU 图编译核心组件 |
| **op-plugin**（子模块） | commit 锁定 | `third_party/op-plugin/`, `.gitmodules` | **合理**。NPU 算子插件库，提供 NPU 专用算子实现，与主仓解耦设计合理 |
| **Tensorpipe**（子模块，可选） | commit 锁定 | `third_party/Tensorpipe/`, `setup.py:366` | **合理但可选**。RPC 通信框架，通过 `DISABLE_RPC_FRAMEWORK` 可关闭，按需引入 |
| **pyyaml** | 无版本约束 | `requirements.txt` | **合理**。代码生成脚本解析 YAML 算子描述文件必需 |

---

## 二、构建工具依赖（Build Tool Dependencies）

| 依赖名称 | 版本约束 | 声明位置 | 引入原因 |
|---|---|---|---|
| **CMake** | `>= 3.18` | `CMakeLists.txt:1`, `setup.py:170` | C++ 扩展标准构建系统，PyTorch 生态统一选择 |
| **setuptools** | 无版本约束 | `requirements.txt`, `setup.py:23` | Python 包构建标准工具，`setup.py` 依赖 |
| **wheel / bdist_wheel** | 无版本约束 | `setup.py:26` | 构建 `.whl` 分发包必需 |
| **auditwheel** | 无版本约束 | `requirements.txt`, `setup.py:631` | 修复 Linux wheel 的动态库依赖，生成 manylinux 兼容包 |
| **ninja**（可选） | 无版本约束 | `setup.py:328` | 替代 make 的并行构建工具，显著加速 C++ 编译 |
| **ccache**（可选） | 无版本约束 | `CMakeLists.txt:3` | 编译缓存，加速增量构建，CI 环境收益明显 |
| **mold**（可选） | 无版本约束 | `CMakeLists.txt:16` | 高性能链接器，替代 ld，加速链接阶段 |
| **patchelf**（可选） | 无版本约束 | `setup.py:256`, `setup.py:612` | 修改 `.so` 的 RPATH 和动态库依赖，移除 `libgomp` 硬依赖 |
| **eu-strip**（可选） | 无版本约束 | `setup.py:247` | 剥离调试符号生成独立 `.debug` 文件，减小发布包体积 |
| **fmt**（子模块） | commit 锁定 | `third_party/fmt/`, `CMakeLists.txt:322` | C++ 格式化库，以 header-only 模式引入，替代 `printf`/`std::format` |
| **nlohmann/json**（子模块） | commit 锁定 | `third_party/nlohmann/`, `CMakeLists.txt:220` | header-only JSON 解析库，用于 C++ 侧配置/算子描述解析 |
| **dlpack** | 无版本约束 | `third_party/dlpack/` | 张量内存共享协议头文件，跨框架零拷贝数据交换标准 |
| **torch-mlir**（子模块，update=none） | 不自动更新 | `.gitmodules` | MLIR 编译基础设施，torchair 图编译后端依赖，`update=none` 说明当前未激活使用 |

---

## 三、测试 / CI 依赖（Test & CI Dependencies）

| 依赖名称 | 版本约束 | 声明位置 | 引入原因 |
|---|---|---|---|
| **pytest** | `==8.1.1` | `test/requirements.txt:18` | Python 测试框架，所有 Python 单元测试运行器 |
| **googletest**（子模块） | commit 锁定 | `third_party/googletest/`, `CMakeLists.txt:370` | C++ 单元测试框架，用于 C++ API 测试 |
| **mypy** | `==1.16.0`（test）/ `==1.9.0`（CI） | `test/requirements.txt:8`, `.ci/docker/requirements-ci.txt` | 静态类型检查，**两处版本不一致（1.9.0 vs 1.16.0）存在风险** |
| **numpy** | `==1.25.2` | `test/requirements.txt:9` | 数值计算基础库，测试中用于构造张量数据和结果验证 |
| **hypothesis** | 无版本约束 | `test/requirements.txt:7` | 属性测试框架，生成随机测试用例 |
| **parameterized** | `==0.9.0` | `test/requirements.txt:19` | 参数化测试装饰器 |
| **coverage** | 无版本约束 | `test/requirements.txt:4` | 代码覆盖率统计 |
| **beartype** | `==0.17.0` | `test/requirements.txt:5` | 运行时类型检查，用于测试类型注解正确性 |
| **expecttest** | `==0.1.3` | `test/requirements.txt:6` | 期望值测试工具，PyTorch 测试生态标准组件 |
| **onnx / onnxruntime / onnxscript / onnx-ir** | 各有固定版本 | `test/requirements.txt:10-13` | ONNX 导出/导入测试，验证模型互操作性 |
| **transformers** | `==4.40.0` | `test/requirements.txt:17` | 测试主流 LLM 模型在 NPU 上的兼容性 |
| **torchvision** | `==0.26.0.dev20260317` | `test/requirements.txt:21` | 视觉模型测试，验证 NPU 对 CV 算子的支持 |
| **torch_geometric / torch-scatter** | 固定版本 | `test/requirements.txt:16,20` | 图神经网络测试，验证 NPU 对 GNN 算子的支持 |
| **Pillow** | `==10.3.0` | `test/requirements.txt:14` | 图像处理，torchvision 测试的间接依赖 |
| **requests** | `==2.32.0` | `test/requirements.txt:15` | HTTP 客户端，测试中下载数据集或模型 |
| **protobuf** | `==6.33.5` | `test/requirements.txt:23` | ONNX 序列化格式依赖 |
| **ml-dtypes** | `==0.2.0` | `test/requirements.txt:22` | 特殊数值类型（bfloat16 等）支持，ONNX 测试依赖 |
| **mstx / shmem / dcmi** | 无版本约束 | `third_party/` | 华为昇腾专有：性能分析工具（mstx）、共享内存通信（shmem）、设备管理（dcmi） |

---

## 四、依赖消除建议

| 依赖名称 | 是否建议消除 | 消除方法与建议 |
|---|---|---|
| **torch-mlir**（`update=none`） | **建议清理** | 当前 `.gitmodules` 中 `update=none`，说明已停止维护但未移除。若 torchair 已不依赖，应从 `.gitmodules` 和 `third_party/` 中彻底删除，减少仓库体积和混淆 |
| **mypy 版本不一致**（1.9.0 vs 1.16.0） | **建议统一** | `.ci/docker/requirements-ci.txt` 用 1.9.0，`test/requirements.txt` 用 1.16.0，应统一到同一版本，避免 CI 与本地检查结果不一致 |
| **torchvision dev 版本** | **建议固定** | `torchvision==0.26.0.dev20260317` 是开发版，存在不稳定风险，建议等正式版发布后切换到稳定版本 |
| **torch dev 版本** | **建议关注** | `torch==2.12.0.dev20260317` 同为开发版，正式发布后应及时更新 `requirements.txt` |
| **Tensorpipe** | **可选消除** | 已通过 `DISABLE_RPC_FRAMEWORK` 支持关闭。若 RPC 场景使用率低，可评估是否从默认构建中移除，降低构建复杂度 |
| **eu-strip / patchelf** | **保留但文档化** | 这两个系统工具在 CI 环境中隐式依赖，建议在 Dockerfile 中显式安装并注明用途，避免环境差异导致构建行为不一致 |
| **dlpack** | **建议评估** | PyTorch 2.x 已内置 DLPack 支持，需确认 `third_party/dlpack` 是否仍被直接引用，若已由 torch 提供则可移除 |
| **torch_geometric / torch-scatter** | **建议移至可选** | 这两个测试依赖安装较重且版本敏感，建议移入单独的 `requirements-optional.txt`，非 GNN 测试场景可跳过 |
| **requests** | **建议评估** | 若测试中仅用于下载数据集，可替换为 `urllib`（标准库），消除外部依赖 |