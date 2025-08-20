import os
import subprocess
import datetime
from enum import IntEnum
from pathlib import Path

import torch
import torch_npu
import torch_npu.npu.utils as utils
from .config import log

_uninstall_path = None

class SocVersion(IntEnum):
    UnsupportedSocVersion = -1
    Ascend910PremiumA = 100
    Ascend910ProA = 101
    Ascend910A = 102
    Ascend910ProB = 103
    Ascend910B = 104
    Ascend310P1 = 200
    Ascend310P2 = 201
    Ascend310P3 = 202
    Ascend310P4 = 203
    Ascend310P5 = 204
    Ascend310P7 = 206
    Ascend910B1 = 220
    Ascend910B2 = 221
    Ascend910B2C = 222
    Ascend910B3 = 223
    Ascend910B4 = 224
    Ascend910B4_1 = 225
    Ascend310B1 = 240
    Ascend310B2 = 241
    Ascend310B3 = 242
    Ascend310B4 = 243
    Ascend910_9391 = 250
    Ascend910_9392 = 251
    Ascend910_9381 = 252
    Ascend910_9382 = 253
    Ascend910_9372 = 254
    Ascend910_9362 = 255

def get_soc_version_name():
    soc_version = utils.get_soc_version()
    try:
        return SocVersion(soc_version).name
    except ValueError:
        return SocVersion(-1).name

def safe_resolve_output_dir(build_dir: str):
    base_dir = Path.cwd().resolve()
    if build_dir is not None:
        if "\x00" in build_dir:
            raise ValueError("build_dir contains null byte")

        candidate = Path(build_dir)
        if ".." in candidate.parts:
            raise ValueError("build_dir must not contain '..'")

        script_dir = candidate if candidate.is_absolute() else base_dir / candidate

        cur = Path(script_dir.anchor)
        for part in script_dir.parts[1:]:
            cur = cur / part
            if cur.exists() and cur.is_symlink():
                raise ValueError(f"symlink detected in path: {cur}")

        try:
            script_dir = script_dir.resolve(strict=False)
        except Exception as e:
            raise ValueError(f"cannot resolve path {script_dir}: {e}")
    else:
        script_dir = base_dir  # 在同目录生成临时dump的文件夹，用于保存生成的算子信息json

    timestamp = f"{datetime.datetime.now().strftime('%Y%m%d%H%M%S%f')}_{os.getpid()}"
    result_root = script_dir / f"{timestamp}_kernel_aot_optimization_build_outputs"

    try:
        result_root.mkdir(exist_ok=True)
    except (PermissionError, OSError) as e:
        raise RuntimeError(f"failed to create output directory {result_root}: {e}") from e

    return result_root

class AclopDumpContext:
    def __init__(self, save_path: str):
        self.save_path = save_path

    def __enter__(self):
        torch_npu._C._aclop_start_dmp(self.save_path)
        return self  # 可选

    def __exit__(self, exc_type, exc_val, exc_tb):
        torch_npu._C._aclop_stop_dump()

def save_uninstall_info(filename: str):
    global _uninstall_path
    latest = Path(os.environ["ASCEND_HOME_PATH"])
    root = latest.parent
    pattern = f"*/opp/static_kernel/ai_core/{filename}/uninstall.sh"
    match = next(root.glob(pattern), None)
    if match is None:
        _uninstall_path = None
        log.debug(f"can not find uninstall path, pattern: {pattern}")
        print(f"can not find uninstall path, pattern: {pattern}")
    else:
        _uninstall_path = str(match)

class StaticKernelCompiler:
    """
    上下文管理器，用于自动处理静态 Kernel 的 dump、编译和安装过程。
    """
    def __init__(self, build_dir=None):
        """
        初始化编译器，并创建用于存放编译产物的目录。
        :param build_dir: 可选，指定编译产物的存放目录。如果为 None，则在当前工作目录下创建。
        """
        self.result_root = safe_resolve_output_dir(build_dir)
        print(f"StaticKernelCompiler initialized. Build directory: {self.result_root}")

    def __enter__(self):
        """
        进入 with 代码块时调用，启动 aclop dump。
        """
        print("[INFO] Starting operator dump...")
        # 注意：这里假设 torch_npu._C._aclop_start_dump 是正确的 dump 启动函数
        torch_npu._C._aclop_start_dump(str(self.result_root))
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """
        退出 with 代码块时调用，停止 dump 并执行编译和安装。
        """
        print("[INFO] Stopping operator dump.")
        # 确保 dump 进程被停止，即使在 with 块内发生异常
        torch_npu._C._aclop_stop_dump()

        if exc_type:
            print(f" An exception occurred during model execution: {exc_val}")
            print("[INFO] Skipping static kernel compilation due to the error.")
            return # 不抑制异常，让调用者知道发生了错误

        print("[INFO] Starting static kernel compilation process...")
        
        debug_dirs = [d for d in self.result_root.iterdir()
                      if d.is_dir() and d.name.endswith("_debug")]
        if not debug_dirs:
            print(" Can not find json of ops, skipping op_compiler.")
            return

        debug_dir = max(debug_dirs, key=lambda d: d.stat().st_mtime)
        json_files = list(debug_dir.glob("*.json"))
        if not json_files:
            print(f" No JSON files in {debug_dir}, skipping op_compiler.")
            return

        cmd = [
            "op_compiler",
            "-p", str(debug_dir),
            "-v", get_soc_version_name(),
            "-l", "info",
            "-j", "4",
            "-o", str(self.result_root),
        ]
        try:
            print(f" Executing op_compiler command: {' '.join(cmd)}")
            res = subprocess.run(cmd, check=True, capture_output=True, text=True)
            print(f" op_compiler execution successful, msg: {res.stdout}")
        except subprocess.CalledProcessError as e:
            print(f" op_compiler execution failed, msg: {e.stderr}")
            return

        for run_pkg in self.result_root.glob("*.run"):
            filename = run_pkg.name
            try:
                print(f"[INFO] Installing static kernel package: {filename}")
                result = subprocess.run([str(run_pkg)], check=True, capture_output=True, text=True)
                print(f" {filename} install successful, msg: {result.stdout}")
                save_uninstall_info(filename[:-4])
                torch_npu.npu._aclnn_reselect_static_kernel()
            except subprocess.CalledProcessError as e:
                print(f" {filename} install failed, msg: {e.stderr}")

def compile_static_kernel(build_dir = None, *args, **kwargs):
    log.info(f"start compiler static kernel")
    print(f"Start compiler static kernel")
    result_root = safe_resolve_output_dir(build_dir)

    # 执行单算子，用于生成算子信息json
    torch_npu._C._aclop_start_dump(str(result_root))
    try:
        # torch.fx.Interpreter(fx_graph).run(*args, **kwargs)
        test_model()
    finally:
        torch_npu._C.aclop_stop_dump_args()

    with AclopDumpContext(result_root):
        test_model()


    debug_dirs = [d for d in result_root.iterdir()
                  if d.is_dir() and d.name.endswith("_debug")]
    if not debug_dirs:
        log.error("Can not find json of ops, do not excute op_compiler")
        print("Can not find json of ops, do not excute op_compiler")
        return

    debug_dir = max(debug_dirs, key=lambda d: d.stat().st_mtime)

    json_files = list(debug_dir.glob("*.json"))
    if not json_files:
        log.error(f"[ERROR] No JSON files in {debug_dir}, skip op_compiler")
        print(f"No JSON files in {debug_dir}, skip op_compiler")
        return

    cmd = [
        "op_compiler",
        "-p", str(debug_dir),
        "-v", get_soc_version_name(),
        "-l", "info",
        "-j", "4",
        "-o", str(result_root),
    ]
    try:
        res = subprocess.run(cmd, check=True, capture_output=True, text=True)
        log.debug(f"excute op_compiler, msg: {res.stdout}")
        print(f"excute op_compiler, msg: {res.stdout}")
    except subprocess.CalledProcessError as e:
        log.warning(f"[WARNING] excute op_compiler error, msg: {e.stderr}")
        print(f"excute op_compiler error, msg: {e.stderr}")
        return

    for run_pkg in result_root.glob("*.run"):
        filepath = run_pkg
        filename = run_pkg.name
        try:
            result = subprocess.run(
                [str(filepath)],
                check=True,
                capture_output=True,
                text=True
            )
            log.debug(f"{filename} static kernel run pkg install success, msg: {result.stdout}")
            print(f"{filename} static kernel run pkg install success, msg: {result.stdout}")
            save_uninstall_info(filename[:-4])
            torch_npu.npu._aclnn_reselect_static_kernel()
        except subprocess.CalledProcessError as e:
            log.warning(f"{filename} static kernel run pkg install failed, msg: {e.stderr}")
            print(f"{filename} static kernel run pkg install failed, msg: {e.stderr}")

def uninstall_static_kernel():
    global _uninstall_path
    if not _uninstall_path:
        log.debug(f"uninstall_path is none, skip uninstall static kernel")
        print(f"uninstall_path is none, skip uninstall static kernel")
        return

    try:
        result = subprocess.run(
            [_uninstall_path],
            check=True,
            capture_output=True,
            text=True,
        )
        log.debug(f"{_uninstall_path} uninstall success, msg: \n{result.stdout}")
        print(f"[DEBUG] {_uninstall_path} uninstall success, msg: \n{result.stdout}")
    except subprocess.CalledProcessError as e:
        logger.debug(f"{_uninstall_path} uninstall failed, msg: \n{e.stderr}")
        print(f"[ERROR] {_uninstall_path} uninstall failed, msg: \n{e.stderr}")
    finally:
        _uninstall_path = None

def test_model():
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear1 = torch.nn.Linear(1024, 2048)
            self.relu1 = torch.nn.ReLU()
            self.linear2 = torch.nn.Linear(2048, 1024)

        def forward(self, x):
            ln1 = self.linear1(x)
            ln2 = self.relu1(ln1)
            ln3 = self.linear2(ln2)
            return ln3

    model = Model().npu()
    # config = CompilerConfig()
    # config.mode = "reduce-overhead"
    # config.debug.aclgraph.enable_aclnn_kernel = True
    # aclgraph_backend = torchair.get_npu_backend(compiler_config=config)
    # model = torch.compile(Model(), backend=aclgraph_backend, dynamic=False)
    x = torch.randn(32, 1024).npu()
    y = model(x)

if __name__=="__main__":
    static_kernel_complier = StaticKernelCompiler()
    with staric_kernel_complier:
        test_model()
    # exc_info=(None, None, None)
    # try:
    #     static_kernel_complier.__enter__()
    #     test_model()
    # except Exception:
    #     print("ERROR")
    # finally:
    #     static_kernel_complier.__exit__(*exc_info)

    uninstall_static_kernel()
    