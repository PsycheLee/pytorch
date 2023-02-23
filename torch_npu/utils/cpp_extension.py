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
import importlib
from typing import List, Optional, Union

import setuptools
import torch
import torch.utils.cpp_extension as TorchExtension

import torch_npu


def _find_bisheng_cpp_home() -> Optional[str]:
    r'''Finds the BISHENG_CPP install path.'''
    bisheng_cpp_home = os.environ.get('BISHENG_CPP_HOME')
    return bisheng_cpp_home

BISHENG_CPP_HOME = _find_bisheng_cpp_home()

def _find_cann_home() -> Optional[str]:
    cann_home = os.environ.get('ASCEND_HOME_PATH', '/usr/local/Ascend/ascend-toolkit/latest')
    return cann_home
ASCEND_HOME_PATH = _find_cann_home()

PYTORCH_INSTALL_PATH = os.path.dirname(os.path.abspath(torch.__file__))
PYTORCH_NPU_INSTALL_PATH = os.path.dirname(os.path.abspath(torch_npu.__file__))
PYTHON_INCLUES = subprocess.getoutput("python3-config --includes")
CANN_ARCH = platform.machine() + "-linux"

SOC_VERSION_SYCL_TARGET_DICT = {
    100 : "ascend_910-cce",
    101 : "ascend_910-cce",
    102 : "ascend_910-cce",
    103 : "ascend_910-cce",
    104 : "ascend_910-cce",
    200 : "ascend_310-cce",
    201 : "ascend_310-cce",
    202 : "ascend_310-cce",
    203 : "ascend_310-cce",
    220 : "ascend_910-cce",
    221 : "ascend_910-cce",
    222 : "ascend_910-cce",
    223 : "ascend_910-cce",
    240 : "ascend_310-cce",
    241 : "ascend_310-cce",
    242 : "ascend_310-cce",
    250 : "ascend_910-cce",
    251 : "ascend_910-cce",
    252 : "ascend_910-cce",
    253 : "ascend_910-cce"
}

def _get_sycl_target():
    npu_device = os.environ.get('SET_NPU_DEVICE')
    if npu_device is None:
        torch.npu.set_device("npu:0")
    else:
        torch.npu.set_device(f"npu:{npu_device}")

    soc_version = torch_npu.npu.utils.get_soc_version()
    sycl_target = SOC_VERSION_SYCL_TARGET_DICT.get(soc_version, "ascend_920-cce")
    return sycl_target

SYCL_TARGET = _get_sycl_target()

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
    Creates a :class:`setuptools.Extension` for BISHENGCPP.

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
    '''
    if ASCEND_HOME_PATH is None:
        raise RuntimeError(f"ASCEND_HOME_PATH not exist, please run 'source set_env.sh' in the CANN install path.")

    if BISHENG_CPP_HOME is None:
        raise RuntimeError("BISHENG_CPP_HOME not exist, \
            Place make sure that you have installed BiShengCpp and run 'source set_env.sh' in the install path.")

    torch_npu_dir = os.path.dirname(os.path.abspath(torch_npu.__file__))
    include_dirs = kwargs.get('include_dirs', [])    
    include_dirs.append(os.path.join(torch_npu_dir, 'include'))
    include_dirs.append(f"{ASCEND_HOME_PATH}/{CANN_ARCH}/include")
    include_dirs += TorchExtension.include_paths()

    kwargs['include_dirs'] = include_dirs

    library_dirs = kwargs.get('library_dirs', [])    
    library_dirs.append(os.path.join(torch_npu_dir, 'lib'))
    library_dirs.append(f"{ASCEND_HOME_PATH}/{CANN_ARCH}/lib64")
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
    extra_compile_args.append(f'-fsycl-targets={SYCL_TARGET}')
    extra_compile_args.append('-std=c++17')
    kwargs['extra_compile_args'] = extra_compile_args

    extra_link_args = kwargs.get('extra_link_args', [])
    extra_link_args.append('-fsycl')
    extra_link_args.append(f'-fsycl-targets={SYCL_TARGET}')
    extra_link_args.append('-std=c++17')
    kwargs['extra_link_args'] = extra_link_args

    kwargs['language'] = 'c++'
    os.environ["CC"] = f"{BISHENG_CPP_HOME}/bin/clang"
    os.environ["CXX"] = f"{BISHENG_CPP_HOME}/bin/clang++"
    return setuptools.Extension(name, sources, *args, **kwargs)


def load(name,
         sources: Union[str, List[str]],
         extra_cflags=None,
         extra_bishengcpp_cflags=None,
         extra_ldflags=None,
         extra_include_paths=None,
         build_directory=None,
         verbose=False,
         with_bishengcpp: Optional[bool] = None,
         is_python_module=True,
         is_standalone=False,
         keep_intermediates=True):

    if with_bishengcpp and (BISHENG_CPP_HOME is None or ASCEND_HOME_PATH is None):
        raise RuntimeError("BISHENG_CPP_HOME or ASCEND_HOME_PATH not exist, \
            Place make sure that you have installed BiShengCpp and run 'source set_env.sh' in the install path.")

    if BISHENG_CPP_HOME:
        os.environ["CC"] = f"clang"
        os.environ["CXX"] = f"clang++"

        extra_cflags = extra_cflags or []
        if not isinstance(extra_cflags, list):
            raise RuntimeError(f"arg extra_cflags should be None or List[str], not {type(extra_cflags)}")
        extra_cflags.append("-fsycl")
        extra_cflags.append(f'-fsycl-targets={SYCL_TARGET}')
        extra_cflags.append('-std=c++17')
        if extra_bishengcpp_cflags:
            extra_cflags.extend(extra_bishengcpp_cflags)

    extra_ldflags = extra_ldflags or []
    if not isinstance(extra_ldflags, list):
        raise RuntimeError(f"arg extra_ldflags should be None or List[str], not {type(extra_ldflags)}")
    if BISHENG_CPP_HOME:
        extra_ldflags.append("-lsycl")
        extra_ldflags.append("-lascendcl")
        extra_ldflags.append("-fsycl")
        extra_ldflags.append(f'-fsycl-targets={SYCL_TARGET}')
        extra_ldflags.append(f"-L{ASCEND_HOME_PATH}/{CANN_ARCH}/lib64")
    extra_ldflags.append("-ltorch_npu")
    extra_ldflags.append(f"-L{PYTORCH_NPU_INSTALL_PATH}/lib")

    extra_include_paths = [f"{PYTORCH_NPU_INSTALL_PATH}/include", f"{ASCEND_HOME_PATH}/{CANN_ARCH}/include"]

    return TorchExtension.load(name,
                        sources,
                        extra_cflags,
                        None,
                        extra_ldflags,
                        extra_include_paths,
                        build_directory,
                        verbose,
                        False,
                        is_python_module,
                        is_standalone,
                        keep_intermediates)
