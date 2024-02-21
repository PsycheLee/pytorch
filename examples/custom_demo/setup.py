import os
import glob
import subprocess
from pathlib import Path
from typing import Union
import torch
from setuptools import setup, find_packages
from torch.utils.cpp_extension import BuildExtension
from utils import extension
import imp

torch_npu_dir = extension.PYTORCH_NPU_INSTALL_PATH

source_file = []
source_file += glob.glob(os.path.join("./custom_demo/ops/csrc/", "*.cpp"))

include_dirs = []
include_dirs.append(torch_npu_dir + "/include/third_party/acl/inc/")

exts = []
ext1 = extension.NpuExtension(
    name="custom_c",
    sources=source_file,
    extra_compile_args=[
      '-D__FILENAME__=\"$$(notdir $$(abspath $$<))\"',
      '-I' + imp.find_module('torch_npu')[1] + "/include/third_party/acl/inc"],
)
exts.append(ext1)

setup(
    name="custom_demo",
    version='1.0',
    description='',
    keywords='custom_demo',
    ext_modules=exts,
    author='',
    cmdclass={"build_ext": BuildExtension},
    packages=find_packages(),
    include_package_data=True,
)
