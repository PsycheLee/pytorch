/**
 * Copyright (C)  2022-2022. Huawei Technologies Co., Ltd. All rights reserved.

 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the Apache License Version 2.0.You may not use this file except in compliance with the License.

 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 * Apache License for more details at
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * @brief
 *
 * @version 1.0
 *
 */

import torch
import numpy as np
import torch_npu

from torch_npu.testing.testcase import TestCase, run_tests

class TestUniqueWithCountsExt2(TestCase):
    def test_unique_with_counts_ext2(self, device="npu"):
        shape_format = [
                        [[torch.int32, (2, 3)], 0],
                        [[torch.long, (2, 3)], 1],
                        [[torch.float32, (2, 3)], 0],
                        [[torch.float16, (2, 3)], 1],
                        [[torch.int32, (2, 3)], None],
                        [[torch.long, (2, 3)], None],
                        [[torch.float32, (2, 3)], None],
                        [[torch.float16, (2, 3)], None]
        ]

        for item in shape_format:
            cpu_input = torch.rand(item[0][1]).random_(0, 3).to(item[0][0])
            npu_input = cpu_input.npu()
            if item[0][0] == torch.float16:
                cpu_input = cpu_input.float()
            cpu_output, cpu_idx,cpu_residx, cpu_counts = torch.unique_WithCountsExt2(cpu_input, sorted=True,
                                                                       return_inverse=True, dim=item[1])
            npu_output, npu_idx,cpu_residx, npu_counts = torch.unique_WithCountsExt2(npu_input, sorted=True,
                                                                       return_inverse=True, dim=item[1])
            if item[0][0] == torch.float16:
                cpu_output = cpu_output.half()
            self.assertRtolEqual(cpu_output.numpy(), npu_output.cpu().numpy())
            self.assertRtolEqual(cpu_idx.numpy(), npu_idx.cpu().numpy())
            self.assertRtolEqual(cpu_residx.numpy(), cpu_residx.cpu().numpy())
            self.assertRtolEqual(cpu_counts.numpy(), npu_counts.cpu().numpy())

    def test_unique_with_counts_ext2_case_in_dino(self, device="npu"):
        input_list = [
            torch.tensor([224, 224, 96, 96, 96, 96, 96, 96, 96, 96]),
            torch.tensor([224, 224])
        ]
        for i in input_list:
            cpu_output, cpu_counts = torch.unique_WithCountsExt2(i, sorted=True, return_inverse=True)
            npu_output, npu_counts = torch.unique_WithCountsExt2(i.npu(), sorted=True, return_inverse=True)
            self.assertRtolEqual(cpu_output.numpy(), npu_output.cpu().numpy())
            self.assertRtolEqual(cpu_counts.numpy(), npu_counts.cpu().numpy())

if __name__ == "__main__":
    run_tests() 