
import os
import shutil
import subprocess
import torch
import torch_npu
import stat
import sysconfig

from setuptools import setup
from pybind11.setup_helpers import Pybind11Extension

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
asc_path = os.getenv("ASCEND_HOME_PATH", "")
if asc_path == "":
    raise Exception("ASCEND_HOME_PATH is not set, source <ascend-toolkit>/set_env.sh first")

torch_npu_path = os.path.dirname(os.path.realpath(torch_npu.__file__))
def anir_build_libcpp_common():
    lib_dir = os.path.join(BASE_DIR, "ascend_npu_ir/lib")
    os.makedirs(lib_dir, exist_ok=True)
    os.chmod(lib_dir, mode=stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP)
    
    src_path = os.path.join(BASE_DIR, "ascend_npu_ir/cpp_common/cpp_common.cpp")
    so_path = os.path.join(lib_dir, "libcpp_common.so")
    if os.path.exists(so_path):
        return
    
    # 获取C++编译器
    cxx = os.environ.get("CC")
    if cxx is None:
        clangxx = shutil.which("clang++")
        gxx = shutil.which("g++")
        cxx = clangxx if clangxx is not None else gxx
        if cxx is None:
            raise RuntimeError("Failed to find C++ compiler")
    
    if hasattr(sysconfig, 'get_default_scheme'):
        scheme = sysconfig.get_default_scheme()
    else:
        scheme = sysconfig._get_default_scheme()
    if scheme == 'posix_local':
        scheme = 'posix_prefix'
    py_include_dir = sysconfig.get_paths(scheme=scheme)["include"]
    
    cc_cmd = [
        cxx,
        src_path,
        f"-I{py_include_dir}",
        f"-I{os.path.join(BASE_DIR, 'ascend_npu_ir/_C/include')}",
        f"-I{os.path.join(asc_path, 'include')}",
        f"-L{os.path.join(asc_path, 'lib64')}",
        f"-I{os.path.dirname(os.path.realpath(torch.__file__))}/include",
        f"-I{os.path.join(torch_npu_path, 'include')}",
        f"-L{os.path.join(torch_npu_path, 'lib')}",
        "-lruntime", "-lascendcl", "-ltorch_npu", "-lprofapi",
        "-std=c++17", 
        f"-D_GLIBCXX_USE_CXX11_ABI={int(0)}",
        "-fPIC", "-shared", "-o", so_path
    ]
    
    print(f"Building libcpp_common.so with command:\n{' '.join(cc_cmd)}")
    ret = subprocess.call(cc_cmd)
    
    if ret == 0:
        print(f"Successfully built: {so_path}")
    else:
        raise RuntimeError(f"Failed to build libcpp_common.so (exit code {ret})")

def anir_build_pybind_extension():
    lib_dir = os.path.join(BASE_DIR, "ascend_npu_ir/lib")
    lib_path = os.path.join(lib_dir, "libcpp_common.so")
    if os.path.exists(lib_path):
        return
    
    if not os.path.exists(lib_path):
        raise RuntimeError(f"libcpp_common.so not found at {lib_path}. Build it first.")
    
    extension = Pybind11Extension(
        os.path.join(BASE_DIR, 'ascend_npu_ir._C'), 
        [os.path.join(BASE_DIR, 'ascend_npu_ir/_C/extension.cpp')], 
        include_dirs=[
            os.path.join(BASE_DIR, 'ascend_npu_ir/_C/include'),
            os.path.join(asc_path, 'include')
        ],
        library_dirs=[
            os.path.join(asc_path, 'lib64'),
            lib_dir
        ],
        libraries=['runtime', 'cpp_common'],  # 链接 libcpp_common.so
        extra_link_args=[
            f'-Wl,-rpath,{os.path.join(asc_path, "lib64")}',
            f'-Wl,-rpath,{lib_dir}'
        ],
        extra_compile_args=["-std=c++17"],
        build_lib='dist',
    )
    
    setup(
        name="ascend_npu_ir",
        version="0.1",
        ext_modules=[extension],
        script_args=["build_ext", "--inplace"]
    )