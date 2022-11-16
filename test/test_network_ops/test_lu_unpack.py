# Copyright (c) 2022, Huawei Technologies. All rights reserved.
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


from pickle import TRUE
import torch
import numpy as np
import torch_npu

from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.testing.common_utils import create_common_tensor


class TestLuUnpack(TestCase):

    def cpu_op_exec(self, LU_data, LU_pivots, unpack_data, unpack_pivots):
        P, L, U = torch.lu_unpack(LU_data, LU_pivots, unpack_data, unpack_pivots)
        return P,L,U

    def npu_op_exec(self, LU_data, LU_pivots, unpack_data, unpack_pivots):
        P, L, U = torch.lu_unpack(LU_data, LU_pivots, unpack_data, unpack_pivots)
        return P,L,U

    def test_lu_unpack_true_true_shape1(self):
        LU_data_cpu = torch.randn(3,3, dtype=torch.float16)
        LU_pivots_cpu = torch.tensor([2, 1, 1], dtype=torch.int32)
        LU_data_npu = LU_data_cpu.npu()
        LU_pivots_npu = LU_pivots_cpu.npu()
        unpack_data = True
        unpack_pivots = True

        P_CPU, L_CPU, U_CPU = self.cpu_op_exec(LU_data_cpu, LU_pivots_cpu, unpack_data, unpack_pivots)
        P_CPU = P_CPU.numpy()
        L_CPU = L_CPU.numpy()
        U_CPU = U_CPU.numpy()
        P_NPU, L_NPU, U_NPU = self.npu_op_exec(LU_data_npu, LU_pivots_npu, unpack_data, unpack_pivots)
        P_NPU = P_NPU.to("cpu")
        L_NPU = L_NPU.to("cpu")
        U_NPU = U_NPU.to("cpu")
        P_NPU = P_NPU.numpy()
        L_NPU = L_NPU.numpy()
        U_NPU = U_NPU.numpy()
        self.assertRtolEqual(P_CPU,P_NPU)
        self.assertRtolEqual(L_CPU,L_NPU)
        self.assertRtolEqual(U_CPU,U_NPU)

    def test_lu_unpack_true_true_shape2(self):
        LU_data_cpu = torch.randn(3,4, dtype=torch.float32)
        LU_pivots_cpu = torch.tensor([2, 1, 1], dtype=torch.int32)
        LU_data_npu = LU_data_cpu.npu()
        LU_pivots_npu = LU_pivots_cpu.npu()
        unpack_data = True
        unpack_pivots = True

        P_CPU, L_CPU, U_CPU = self.cpu_op_exec(LU_data_cpu, LU_pivots_cpu, unpack_data, unpack_pivots)
        P_CPU = P_CPU.numpy()
        L_CPU = L_CPU.numpy()
        U_CPU = U_CPU.numpy()
        P_NPU, L_NPU, U_NPU = self.npu_op_exec(LU_data_npu, LU_pivots_npu, unpack_data, unpack_pivots)
        P_NPU = P_NPU.to("cpu")
        L_NPU = L_NPU.to("cpu")
        U_NPU = U_NPU.to("cpu")
        P_NPU = P_NPU.numpy()
        L_NPU = L_NPU.numpy()
        U_NPU = U_NPU.numpy()
        self.assertRtolEqual(P_CPU,P_NPU)
        self.assertRtolEqual(L_CPU,L_NPU)
        self.assertRtolEqual(U_CPU,U_NPU)

    def test_lu_unpack_true_true_shape3(self):
        LU_data_cpu = torch.randn(4,3)
        LU_data_cpu = LU_data_cpu.int()
        LU_pivots_cpu = torch.tensor([2, 1, 1], dtype=torch.int32)
        LU_data_npu = LU_data_cpu.npu()
        LU_pivots_npu = LU_pivots_cpu.npu()
        unpack_data = True
        unpack_pivots = True

        P_CPU, L_CPU, U_CPU = self.cpu_op_exec(LU_data_cpu, LU_pivots_cpu, unpack_data, unpack_pivots)
        P_CPU = P_CPU.numpy()
        L_CPU = L_CPU.numpy()
        U_CPU = U_CPU.numpy()
        P_NPU, L_NPU, U_NPU = self.npu_op_exec(LU_data_npu, LU_pivots_npu, unpack_data, unpack_pivots)
        P_NPU = P_NPU.to("cpu")
        L_NPU = L_NPU.to("cpu")
        U_NPU = U_NPU.to("cpu")
        P_NPU = P_NPU.numpy()
        L_NPU = L_NPU.numpy()
        U_NPU = U_NPU.numpy()
        self.assertRtolEqual(P_CPU,P_NPU)
        self.assertRtolEqual(L_CPU,L_NPU)
        self.assertRtolEqual(U_CPU,U_NPU)

    def test_lu_unpack_false_True_shape1(self):
        LU_data_cpu = torch.randn(3,3, dtype=torch.float32)
        LU_pivots_cpu = torch.tensor([2, 1, 1], dtype=torch.int32)
        LU_data_npu = LU_data_cpu.npu()
        LU_pivots_npu = LU_pivots_cpu.npu()
        unpack_data = False
        unpack_pivots = True

        P_CPU, L_CPU, U_CPU = self.cpu_op_exec(LU_data_cpu, LU_pivots_cpu, unpack_data, unpack_pivots)
        P_CPU = P_CPU.numpy()
        P_NPU, L_NPU, U_NPU = self.npu_op_exec(LU_data_npu, LU_pivots_npu, unpack_data, unpack_pivots)
        P_NPU = P_NPU.to("cpu")
        P_NPU = P_NPU.numpy()
        
        self.assertRtolEqual(P_CPU,P_NPU)
        assert (L_CPU is None and L_NPU is None)
        assert (U_CPU is None and U_NPU is None)

    def test_lu_unpack_false_True_shape2(self):
        LU_data_cpu = torch.randn(3,4, dtype=torch.float16)
        LU_pivots_cpu = torch.tensor([2, 1, 1], dtype=torch.int32)
        LU_data_npu = LU_data_cpu.npu()
        LU_pivots_npu = LU_pivots_cpu.npu()
        unpack_data = False
        unpack_pivots = True

        P_CPU, L_CPU, U_CPU = self.cpu_op_exec(LU_data_cpu, LU_pivots_cpu, unpack_data, unpack_pivots)
        P_CPU = P_CPU.numpy()
        P_NPU, L_NPU, U_NPU = self.npu_op_exec(LU_data_npu, LU_pivots_npu, unpack_data, unpack_pivots)
        P_NPU = P_NPU.to("cpu")
        P_NPU = P_NPU.numpy()
        
        self.assertRtolEqual(P_CPU,P_NPU)
        assert (L_CPU is None and L_NPU is None)
        assert (U_CPU is None and U_NPU is None)

    def test_lu_unpack_false_True_shape3(self):
        LU_data_cpu = torch.randn(4,3)
        LU_data_cpu = LU_data_cpu.int()
        LU_pivots_cpu = torch.tensor([2, 1, 1], dtype=torch.int32)
        LU_data_npu = LU_data_cpu.npu()
        LU_pivots_npu = LU_pivots_cpu.npu()
        unpack_data = False
        unpack_pivots = True

        P_CPU, L_CPU, U_CPU = self.cpu_op_exec(LU_data_cpu, LU_pivots_cpu, unpack_data, unpack_pivots)
        P_CPU = P_CPU.numpy()
        P_NPU, L_NPU, U_NPU = self.npu_op_exec(LU_data_npu, LU_pivots_npu, unpack_data, unpack_pivots)
        P_NPU = P_NPU.to("cpu")
        P_NPU = P_NPU.numpy()
        
        self.assertRtolEqual(P_CPU,P_NPU)
        assert (L_CPU is None and L_NPU is None)
        assert (U_CPU is None and U_NPU is None)

    def test_lu_unpack_true_false_shape1(self):
        LU_data_cpu = torch.randn(3,3, dtype=torch.float16)
        LU_pivots_cpu = torch.tensor([2, 1, 1], dtype=torch.int32)
        LU_data_npu = LU_data_cpu.npu()
        LU_pivots_npu = LU_pivots_cpu.npu()
        unpack_data = True
        unpack_pivots = False

        P_CPU, L_CPU, U_CPU = self.cpu_op_exec(LU_data_cpu, LU_pivots_cpu, unpack_data, unpack_pivots)
        L_CPU = L_CPU.numpy()
        U_CPU = U_CPU.numpy()
        P_NPU, L_NPU, U_NPU = self.npu_op_exec(LU_data_npu, LU_pivots_npu, unpack_data, unpack_pivots)
        L_NPU = L_NPU.to("cpu")
        U_NPU = U_NPU.to("cpu")
        L_NPU = L_NPU.numpy()
        U_NPU = U_NPU.numpy()
        
        assert (P_CPU is None and P_NPU is None)
        self.assertRtolEqual(L_CPU,L_NPU)
        self.assertRtolEqual(U_CPU,U_NPU)

    def test_lu_unpack_true_false_shape2(self):
        LU_data_cpu = torch.randn(3,4)
        LU_data_cpu = LU_data_cpu.int()
        LU_pivots_cpu = torch.tensor([2, 1, 1], dtype=torch.int32)
        LU_data_npu = LU_data_cpu.npu()
        LU_pivots_npu = LU_pivots_cpu.npu()
        unpack_data = True
        unpack_pivots = False

        P_CPU, L_CPU, U_CPU = self.cpu_op_exec(LU_data_cpu, LU_pivots_cpu, unpack_data, unpack_pivots)
        L_CPU = L_CPU.numpy()
        U_CPU = U_CPU.numpy()
        P_NPU, L_NPU, U_NPU = self.npu_op_exec(LU_data_npu, LU_pivots_npu, unpack_data, unpack_pivots)
        L_NPU = L_NPU.to("cpu")
        U_NPU = U_NPU.to("cpu")
        L_NPU = L_NPU.numpy()
        U_NPU = U_NPU.numpy()
        
        assert (P_CPU is None and P_NPU is None)
        self.assertRtolEqual(L_CPU,L_NPU)
        self.assertRtolEqual(U_CPU,U_NPU)

    def test_lu_unpack_true_false_shape3(self):
        LU_data_cpu = torch.randn(4,3, dtype=torch.float32)
        LU_pivots_cpu = torch.tensor([2, 1, 1], dtype=torch.int32)
        LU_data_npu = LU_data_cpu.npu()
        LU_pivots_npu = LU_pivots_cpu.npu()
        unpack_data = True
        unpack_pivots = False

        P_CPU, L_CPU, U_CPU = self.cpu_op_exec(LU_data_cpu, LU_pivots_cpu, unpack_data, unpack_pivots)
        L_CPU = L_CPU.numpy()
        U_CPU = U_CPU.numpy()
        P_NPU, L_NPU, U_NPU = self.npu_op_exec(LU_data_npu, LU_pivots_npu, unpack_data, unpack_pivots)
        L_NPU = L_NPU.to("cpu")
        U_NPU = U_NPU.to("cpu")
        L_NPU = L_NPU.numpy()
        U_NPU = U_NPU.numpy()
        
        assert (P_CPU is None and P_NPU is None)
        self.assertRtolEqual(L_CPU,L_NPU)
        self.assertRtolEqual(U_CPU,U_NPU)

    def test_lu_unpack_false_false_shape1(self):
        LU_data_cpu = torch.randn(3,3)
        LU_data_cpu = LU_data_cpu.int()
        LU_pivots_cpu = torch.tensor([2, 1, 1], dtype=torch.int32)
        LU_data_npu = LU_data_cpu.npu()
        LU_pivots_npu = LU_pivots_cpu.npu()
        unpack_data = False
        unpack_pivots = False

        P_CPU, L_CPU, U_CPU = self.cpu_op_exec(LU_data_cpu, LU_pivots_cpu, unpack_data, unpack_pivots)
        P_NPU, L_NPU, U_NPU = self.npu_op_exec(LU_data_npu, LU_pivots_npu, unpack_data, unpack_pivots)

        assert (P_CPU is None and P_NPU is None)
        assert (L_CPU is None and L_NPU is None)
        assert (U_CPU is None and U_NPU is None)

    def test_lu_unpack_false_false_shape2(self):
        LU_data_cpu = torch.randn(3,4, dtype=torch.float32)
        LU_pivots_cpu = torch.tensor([2, 1, 1], dtype=torch.int32)
        LU_data_npu = LU_data_cpu.npu()
        LU_pivots_npu = LU_pivots_cpu.npu()
        unpack_data = False
        unpack_pivots = False

        P_CPU, L_CPU, U_CPU = self.cpu_op_exec(LU_data_cpu, LU_pivots_cpu, unpack_data, unpack_pivots)
        P_NPU, L_NPU, U_NPU = self.npu_op_exec(LU_data_npu, LU_pivots_npu, unpack_data, unpack_pivots)

        assert (P_CPU is None and P_NPU is None)
        assert (L_CPU is None and L_NPU is None)
        assert (U_CPU is None and U_NPU is None)

    def test_lu_unpack_false_false_shape3(self):
        LU_data_cpu = torch.randn(4,3, dtype=torch.float16)
        LU_pivots_cpu = torch.tensor([2, 1, 1], dtype=torch.int32)
        LU_data_npu = LU_data_cpu.npu()
        LU_pivots_npu = LU_pivots_cpu.npu()
        unpack_data = False
        unpack_pivots = False

        P_CPU, L_CPU, U_CPU = self.cpu_op_exec(LU_data_cpu, LU_pivots_cpu, unpack_data, unpack_pivots)
        P_NPU, L_NPU, U_NPU = self.npu_op_exec(LU_data_npu, LU_pivots_npu, unpack_data, unpack_pivots)

        assert (P_CPU is None and P_NPU is None)
        assert (L_CPU is None and L_NPU is None)
        assert (U_CPU is None and U_NPU is None)

    def test_lu_unpack_true_true_2D(self):
        LU_data_cpu = torch.randn(4,3)
        LU_pivots_cpu = torch.tensor([2, 1, 1], dtype=torch.int32)
        LU_data_npu = LU_data_cpu.npu()
        LU_pivots_npu = LU_pivots_cpu.npu()
        unpack_data = True
        unpack_pivots = True

        P_CPU, L_CPU, U_CPU = self.cpu_op_exec(LU_data_cpu, LU_pivots_cpu, unpack_data, unpack_pivots)
        P_CPU = P_CPU.numpy()
        L_CPU = L_CPU.numpy()
        U_CPU = U_CPU.numpy()
        P_NPU, L_NPU, U_NPU = self.npu_op_exec(LU_data_npu, LU_pivots_npu, unpack_data, unpack_pivots)
        P_NPU = P_NPU.to("cpu")
        L_NPU = L_NPU.to("cpu")
        U_NPU = U_NPU.to("cpu")
        P_NPU = P_NPU.numpy()
        L_NPU = L_NPU.numpy()
        U_NPU = U_NPU.numpy()
        self.assertRtolEqual(P_CPU,P_NPU)
        self.assertRtolEqual(L_CPU,L_NPU)
        self.assertRtolEqual(U_CPU,U_NPU)

    def test_lu_unpack_true_true_3D(self):
        LU_data_cpu = torch.randn(2,4,3)
        LU_pivots_cpu = torch.tensor([[2, 1, 1],[1, 3, 2]], dtype=torch.int32)
        LU_data_npu = LU_data_cpu.npu()
        LU_pivots_npu = LU_pivots_cpu.npu()
        unpack_data = True
        unpack_pivots = True

        P_CPU, L_CPU, U_CPU = self.cpu_op_exec(LU_data_cpu, LU_pivots_cpu, unpack_data, unpack_pivots)
        P_CPU = P_CPU.numpy()
        L_CPU = L_CPU.numpy()
        U_CPU = U_CPU.numpy()
        P_NPU, L_NPU, U_NPU = self.npu_op_exec(LU_data_npu, LU_pivots_npu, unpack_data, unpack_pivots)
        P_NPU = P_NPU.to("cpu")
        L_NPU = L_NPU.to("cpu")
        U_NPU = U_NPU.to("cpu")
        P_NPU = P_NPU.numpy()
        L_NPU = L_NPU.numpy()
        U_NPU = U_NPU.numpy()
        self.assertRtolEqual(P_CPU,P_NPU)
        self.assertRtolEqual(L_CPU,L_NPU)
        self.assertRtolEqual(U_CPU,U_NPU)

    def test_lu_unpack_true_true_4D(self):
        LU_data_cpu = torch.randn(2,2,4,3)
        LU_pivots_cpu = torch.tensor([[[2, 1, 1],[1, 3, 2]],
                                      [[2, 1, 1],[1, 3, 2]]], dtype=torch.int32)
        LU_data_npu = LU_data_cpu.npu()
        LU_pivots_npu = LU_pivots_cpu.npu()
        unpack_data = True
        unpack_pivots = True

        P_CPU, L_CPU, U_CPU = self.cpu_op_exec(LU_data_cpu, LU_pivots_cpu, unpack_data, unpack_pivots)
        P_CPU = P_CPU.numpy()
        L_CPU = L_CPU.numpy()
        U_CPU = U_CPU.numpy()
        P_NPU, L_NPU, U_NPU = self.npu_op_exec(LU_data_npu, LU_pivots_npu, unpack_data, unpack_pivots)
        P_NPU = P_NPU.to("cpu")
        L_NPU = L_NPU.to("cpu")
        U_NPU = U_NPU.to("cpu")
        P_NPU = P_NPU.numpy()
        L_NPU = L_NPU.numpy()
        U_NPU = U_NPU.numpy()
        self.assertRtolEqual(P_CPU,P_NPU)
        self.assertRtolEqual(L_CPU,L_NPU)
        self.assertRtolEqual(U_CPU,U_NPU)

    def test_lu_unpack_true_true_5D(self):
        LU_data_cpu = torch.randn(3,2,2,4,3)
        LU_pivots_cpu = torch.tensor([[[[2, 1, 1],[1, 3, 2]],
                                       [[2, 1, 1],[1, 3, 2]]],
                                      [[[2, 1, 1],[1, 3, 2]],
                                       [[2, 1, 1],[1, 3, 2]]],
                                      [[[2, 1, 1],[1, 3, 2]],
                                       [[2, 1, 1],[1, 3, 2]]]], dtype=torch.int32)
        LU_data_npu = LU_data_cpu.npu()
        LU_pivots_npu = LU_pivots_cpu.npu()
        unpack_data = True
        unpack_pivots = True

        P_CPU, L_CPU, U_CPU = self.cpu_op_exec(LU_data_cpu, LU_pivots_cpu, unpack_data, unpack_pivots)
        P_CPU = P_CPU.numpy()
        L_CPU = L_CPU.numpy()
        U_CPU = U_CPU.numpy()
        P_NPU, L_NPU, U_NPU = self.npu_op_exec(LU_data_npu, LU_pivots_npu, unpack_data, unpack_pivots)
        P_NPU = P_NPU.to("cpu")
        L_NPU = L_NPU.to("cpu")
        U_NPU = U_NPU.to("cpu")
        P_NPU = P_NPU.numpy()
        L_NPU = L_NPU.numpy()
        U_NPU = U_NPU.numpy()
        self.assertRtolEqual(P_CPU,P_NPU)
        self.assertRtolEqual(L_CPU,L_NPU)
        self.assertRtolEqual(U_CPU,U_NPU)


if __name__ == "__main__":
    run_tests()
