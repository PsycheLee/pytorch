# Copyright (c) 2022 Huawei Technologies Co., Ltd
# All rights reserved.
#
# Licensed under the BSD 3-Clause License  (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# https://opensource.org/licenses/BSD-3-Clause
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import os
import sys
import platform
import subprocess
import setuptools
import importlib
from typing import List, Optional, Union

import torch
import torch.utils.cpp_extension as TorchExtension
import torch_npu


BISHENGCPP_ROOT = os.environ.get('BISHENGCPP_ROOT', '/opt/BiShengCPP')
BUILD_ROOT_DIR = "/root/.cache/torch_extensions"
PYTORCH_INSTALL_PATH = os.path.dirname(os.path.abspath(torch.__file__))
PYTORCH_NPU_INSTALL_PATH = os.path.dirname(os.path.abspath(torch_npu.__file__))
PYTHON_INCLUES = subprocess.getoutput("python3-config --includes")

CANN_INSTALL_PATH_CONF = '/etc/Ascend/ascend_cann_install.info'
if os.path.exists(CANN_INSTALL_PATH_CONF):
    cmd = f"cat {CANN_INSTALL_PATH_CONF} | grep Install_Path | cut -d \"=\" -f 2"
    CANN_INSTALL_PATH = subprocess.getoutput(cmd)
else:
    CANN_INSTALL_PATH = "/usr/local/Ascend"

CANN_ARCH = platform.machine() + "-linux"

out = subprocess.getoutput("npu-smi info")
if out.find("310") != -1:
    SYNC_TARGET = "ascend_310-cce"
elif out.find("610") != -1:
    SYNC_TARGET = "ascend_610-cce"
elif out.find("710") != -1:
    SYNC_TARGET = "ascend_710-cce"
elif out.find("910") != -1:
    SYNC_TARGET = "ascend_910-cce"
else:
    SYNC_TARGET = "ascend_920-cce"
print("SYNC_TARGET:", SYNC_TARGET)

def NpuExtension(name, sources, *args, **kwargs):
    r'''
    Creates a :class:`setuptools.Extension` for C++.

    Convenience method that creates a :class:`setuptools.Extension` with the
    bare minimum (but often sufficient) arguments to build a C++ extension.

    All arguments are forwarded to the :class:`setuptools.Extension`
    constructor.

    Example:
        >>> from setuptools import setup
        >>> from torch_npu.utils.cpp_extension import NpuExtension
        >>> setup(
                name='extension',
                ext_modules=[
                    NpuExtension(
                        name='extension',
                        sources=['extension.cpp'],
                        extra_compile_args=['-g']),
                ],
                cmdclass={
                    'build_ext': BuildExtension
                })
    '''

    torch_npu_dir = os.path.dirname(os.path.abspath(torch_npu.__file__))
    include_dirs = kwargs.get('include_dirs', [])    
    include_dirs.append(os.path.join(torch_npu_dir, 'include'))
    include_dirs += TorchExtension.include_paths()
    kwargs['include_dirs'] = include_dirs

    library_dirs = kwargs.get('library_dirs', [])    
    library_dirs.append(os.path.join(torch_npu_dir, 'lib'))
    library_dirs += TorchExtension.library_paths()
    kwargs['library_dirs'] = library_dirs

    libraries = kwargs.get('libraries', [])
    libraries.append('c10')
    libraries.append('torch')
    libraries.append('torch_cpu')
    libraries.append('torch_python')
    libraries.append('torch_npu')
    kwargs['libraries'] = libraries

    kwargs['language'] = 'c++'
    return setuptools.Extension(name, sources, *args, **kwargs)


def BiShengExtension(name, sources, *args, **kwargs):
    r'''
    Creates a :class:`setuptools.Extension` for C++.

    Convenience method that creates a :class:`setuptools.Extension` with the
    bare minimum (but often sufficient) arguments to build a C++ extension.

    All arguments are forwarded to the :class:`setuptools.Extension`
    constructor.

    Example:
        >>> from setuptools import setup
        >>> from torch.utils.cpp_extension import BuildExtension
        >>> from torch_npu.utils.cpp_extension import BiShengExtension
        >>> setup(
                name='extension',
                ext_modules=[
                    BiShengExtension(
                        name='extension',
                        sources=['extension.cpp']),
                ],
                cmdclass={
                    'build_ext': BuildExtension
                })
        /root/anaconda3/envs/denglian181/lib/python3.7/site-packages/extension-0.0.0-py3.7-linux-x86_64.egg
    '''

    torch_npu_dir = os.path.dirname(os.path.abspath(torch_npu.__file__))
    include_dirs = kwargs.get('include_dirs', [])    
    include_dirs.append(os.path.join(torch_npu_dir, 'include'))
    include_dirs.append(f"{CANN_INSTALL_PATH}/ascend-toolkit/latest/{CANN_ARCH}/include")
    include_dirs += TorchExtension.include_paths()
    
    kwargs['include_dirs'] = include_dirs

    library_dirs = kwargs.get('library_dirs', [])    
    library_dirs.append(os.path.join(torch_npu_dir, 'lib'))
    library_dirs.append(f"{CANN_INSTALL_PATH}/ascend-toolkit/latest/{CANN_ARCH}/lib64")
    library_dirs += TorchExtension.library_paths()
    kwargs['library_dirs'] = library_dirs

    libraries = kwargs.get('libraries', [])
    libraries.append('c10')
    libraries.append('torch')
    libraries.append('torch_cpu')
    libraries.append('torch_python')
    libraries.append('torch_npu')
    libraries.append('sycl')
    libraries.append('ascendcl')
    kwargs['libraries'] = libraries

    extra_compile_args = kwargs.get('extra_compile_args', [])
    extra_compile_args.append('-fsycl')
    extra_compile_args.append(f'-fsycl-targets={SYNC_TARGET}')
    extra_compile_args.append('-std=c++17')
    kwargs['extra_compile_args'] = extra_compile_args

    extra_link_args = kwargs.get('extra_link_args', [])
    extra_link_args.append('-fsycl')
    extra_link_args.append(f'-fsycl-targets={SYNC_TARGET}')
    extra_link_args.append('-std=c++17')
    kwargs['extra_link_args'] = extra_link_args

    kwargs['language'] = 'c++'
    os.environ["CC"] = f"{BISHENGCPP_ROOT}/bin/clang"
    os.environ["CXX"] = f"{BISHENGCPP_ROOT}/bin/clang++"
    return setuptools.Extension(name, sources, *args, **kwargs)


def _build_source_file(name, source, build_directory):
    obj_name = source.replace(".cpp", ".o")
    cmd = f"{BISHENGCPP_ROOT}/bin/clang++  \
    -I{PYTORCH_NPU_INSTALL_PATH}/include \
    -I{PYTORCH_INSTALL_PATH}/include \
    -I{PYTORCH_INSTALL_PATH}/include/torch/csrc/api/include \
    -I{CANN_INSTALL_PATH}/ascend-toolkit/latest/{CANN_ARCH}/include \
    {PYTHON_INCLUES} \
    -D_GLIBCXX_USE_CXX11_ABI=1 -fPIC -std=c++17 \
    -fsycl -fsycl-targets={SYNC_TARGET} \
    -c {source} -o {build_directory}/{obj_name}"
    os.system(cmd)


def _link_target(name, sources, build_directory):
    obj_name_list = []
    for source in sources:
        obj_name_list.append(os.path.join(
            build_directory, source.replace(".cpp", ".o")))
    obj_str = " ".join(obj_name_list)
    cmd = f"{BISHENGCPP_ROOT}/bin/clang++ {obj_str} -shared -fsycl -fsycl-targets={SYNC_TARGET} \
    -L{PYTORCH_INSTALL_PATH}/lib \
    -L{PYTORCH_NPU_INSTALL_PATH}/lib \
    -L{CANN_INSTALL_PATH}/ascend-toolkit/latest/{CANN_ARCH}/lib64 \
    -lc10 -ltorch_cpu -ltorch -ltorch_python -lsycl -lascendcl -ltorch_npu\
    -o {build_directory}/{name}.so -v"
    os.system(cmd)


def _import_module_from_library(module_name, path, is_python_module):
    filepath = os.path.join(path, f"{module_name}.so")
    if is_python_module:
        spec = importlib.util.spec_from_file_location(module_name, filepath)
        assert spec is not None
        module = importlib.util.module_from_spec(spec)
        assert isinstance(spec.loader, importlib.abc.Loader)
        spec.loader.exec_module(module)
        return module
    else:
        torch.ops.load_library(filepath)

def _get_build_directory(name: str, verbose: bool) -> str:
    build_directory = os.path.join(BUILD_ROOT_DIR, name)
    if not os.path.exists(build_directory):
        if verbose:
            print(
                f'Creating extension directory {build_directory}...', file=sys.stderr)
        # This is like mkdir -p, i.e. will also create parent directories.
        os.makedirs(build_directory, exist_ok=True)

    return build_directory

def load(name,
         sources: Union[str, List[str]],
         extra_cflags=None,
         extra_cuda_cflags=None,
         extra_ldflags=None,
         extra_include_paths=None,
         build_directory=None,
         verbose=False,
         with_cuda: Optional[bool] = None,
         is_python_module=True,
         is_standalone=False,
         keep_intermediates=True):
    build_directory = build_directory or _get_build_directory(name, verbose)
    for source in sources:
        _build_source_file(name, source, build_directory)
    _link_target(name, sources, build_directory)
    return _import_module_from_library(name, build_directory, is_python_module)
