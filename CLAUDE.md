# CLAUDE INSTRUCTIONS: torch-npu Inductor Refactoring

## 🎯 CORE MISSION
You are building `_inductor_new`, a clean, simplified NPU Inductor backend for `torch-npu`. 
The goal is to reuse the PyTorch GPU backend as much as possible rather than relying on heavy NPU-specific patching.

## 🛑 STRICT DEVELOPMENT RULES

1. **ISOLATION:** DO NOT modify the original `torch_npu/_inductor` codebase. All new work happens exclusively in `torch_npu/_inductor_new/`.
2. **NO CROSS-POLLINATION:** NEVER import anything from `torch_npu._inductor` into the new backend. 
3. **REUSE GPU COMPONENTS:** ALWAYS import and extend components from PyTorch's core GPU backend (`torch._inductor`). 
4. **NO PYTORCH MUTATION:** DO NOT modify any code inside the main PyTorch repository. Only modify the `torch-npu` repository.
5. **API ENFORCEMENT:** Use PyTorch's official extension APIs to register the backend:
   - `register_device_op_overrides`
   - `register_backend_for_device`

## 📁 CRITICAL PATHS
- **New NPU Backend (Your Workspace):** `torch_npu/_inductor_new/`
- **Old NPU Backend (Do Not Touch):** `torch_npu/_inductor/`
- **Reference PyTorch Source:** `/root/inductor/pytorch`
- **Reference GPU Backend:** `/root/inductor/pytorch/torch/_inductor`
- **Architecture Differences:** `docs/inductor_backend_comparison.md`

## 🛠️ ENVIRONMENT & BUILD CONTROLS

**Environment:**
- ALWAYS use python venv to run all the commands (build/install/test etc.). The virtual environment at `/root/inductor/torch-npu-test-venv`. Create it if it doesn't exist.
- Python version MUST remain 3.11.

**Fast Iteration (Python only):**
If you only change Python files, DO NOT run a full build. Directly sync/modify the Python files in the installed `torch-npu-test-venv` location to match the source location.

**Full Build (If C++ changes):**
Run the following command under python venv:
```bash
# Execute from repo root
bash ci/build.sh --python=3.11
# Reinstall the generated wheel from the dist/ folder
```

**Build triton-ascend from Source:**
triton-ascend is a dependency of torch-npu Inductor, pip binary installation by default, source build and installation on demand with triton-ascend home folder under `third_party/triton-ascend`.
Steps:
1. Uninstall triton and triton-ascend pip packages from the designated python venv before build.
2. Make sure its submodules are updated:
```bash
cd <triton-ascend home folder>
git submodule update --init
```
3. Build and install (strict follow the command below):
```bash
VENV_NAME=<full python venv path> bash <triton-ascend home folder>/scripts/build-triton-ascend.sh
```

## 🧪 TESTING PROTOCOLS

**CRITICAL:** ALWAYS run tests from a directory outside the project root (e.g., `/tmp`) to prevent circular dependency errors.

**Test Commands:**

Bash

```
# 1. New backend smoke test:
TORCHINDUCTOR_NPU_BACKEND=new python <project_root>/test/smoke/test_new_backend.py

# 2. Full unit tests:
pytest <project_root>/test/inductor/
```

**Useful Environment Variables for Debugging:**

- `TORCHINDUCTOR_NPU_BACKEND` = `new` | `old` | `mlir` | `dvm`
- `ASCEND_GLOBAL_LOG_LEVEL` = `1` (INFO) | `3` (ERROR)
- `ASCEND_SLOG_PRINT_TO_STDOUT` = `1` (Enable) | `0` (Disable)

## DEBUGGING TIPS
### Debug `torch.compile`
Refer to `TORCH_COMPILE_DEBUG.md`

