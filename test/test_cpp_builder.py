import pytest
import torch
import torch_npu
import torch_npu._inductor
from torch.testing._internal.common_utils import run_tests
from testutils import TestUtils
from typing import Any, List, Optional, Sequence, Tuple, Union
from torch_npu._inductor.cpp_builder import get_cpp_torch_device_options

class TestCppBuilder(TestUtils):
    def test_cpp_builder(self):
        (
            definations,
            include_dirs,
            cflags, 
            ldflags, 
            libraries_dirs, 
            libraries, 
            passthough_args,
        ) = get_cpp_torch_device_options(
            device_type="npu",
            aot_mode=False,
            compile_only=False
        )
        print("Definations:", definations)
        print("Include dirs:", include_dirs)
        print("cflags:", cflags)
        print("cflags:", cflags)
        print("ldflags:", ldflags)
        print("libraries_dirs:", libraries_dirs)
        print("Libraries:", libraries)
        print("passthough_args:", passthough_args)
        # get accurate results 
        definations_acc: List[str] = []
        definations_acc.append("USE_NPU")
        libraries_acc: List[str] = []
        libraries_acc += ["torch_npu", "runtime", "ascendcl"]
        passthough_args_acc: List[str] = []
        passthough_args_acc += ["-DBUILD_LIBTORCH=ON -Wno-unused-function"]

        # compare results
        self.assertEqual(definations_acc, definations)
        self.assertEqual(libraries_acc, libraries)
        self.assertEqual(passthough_args_acc, passthough_args)


if __name__ == "__main__":
    run_tests()