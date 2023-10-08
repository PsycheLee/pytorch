# Copyright (c) 2022, Huawei Technologies.All rights reserved.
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


import torch
import numpy as np
import torch_npu

from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.testing.common_utils import create_common_tensor


class TestISTFT(TestCase):

    def cpu_op_exec(self, y, n_fft, window, win_length, hop_length, length, onesided,
                    normalized, return_complex, center):
        output = torch.istft(y, n_fft, window=window, win_length=win_length, hop_length=hop_length, length=length,
                             onesided=onesided, normalized=normalized, return_complex=return_complex, center=center)
        output = output.numpy()
        return output

    def npu_op_exec(self, y, n_fft, window, win_length, hop_length, length, onesided,
                    normalized, return_complex, center):
        output = torch.istft(y, n_fft, window=window, win_length=win_length, hop_length=hop_length, length=length,
                             onesided=onesided, normalized=normalized, return_complex=return_complex, center=center)
        output = output.to("cpu")
        output = output.numpy()
        return output

    def istft_result(self, x, n_fft, window_shape_format, win_length, hop_length,
                     length, onesided, normalized, return_complex, center):
        if window_shape_format is None:
            format_list = [0, 2]
            for npu_format in format_list:
                cpu_input, npu_input = self.gen_istft_data(x, n_fft, None, win_length, hop_length, onesided,
                                                           normalized, return_complex, center)
                npu_input = torch_npu.npu_format_cast(npu_input, npu_format)
                cpu_output = self.cpu_op_exec(cpu_input, n_fft, window_shape_format, win_length, hop_length,
                                              length, onesided, normalized, return_complex, center)
                npu_output = self.npu_op_exec(npu_input, n_fft, window_shape_format, win_length, hop_length,
                                              length, onesided, normalized, return_complex, center)
                cpu_output = cpu_output.astype(npu_output.dtype)
                self.assertRtolEqual(cpu_output, npu_output)
        else:
            for item in window_shape_format:
                cpu_window, npu_window = create_common_tensor(item, 1, 100)
                cpu_input, npu_input = self.gen_istft_data(x, n_fft, cpu_window, win_length, hop_length, onesided,
                                                           normalized, return_complex, center)
                npu_format = item[1]
                npu_input = torch_npu.npu_format_cast(npu_input, npu_format)
                cpu_output = self.cpu_op_exec(cpu_input, n_fft, cpu_window, win_length, hop_length,
                                              length, onesided, normalized, return_complex, center)
                npu_output = self.npu_op_exec(npu_input, n_fft, npu_window, win_length, hop_length,
                                              length, onesided, normalized, return_complex, center)
                cpu_output = cpu_output.astype(npu_output.dtype)
                self.assertRtolEqual(cpu_output, npu_output)

    def test_istft_float_1d_without_window_case1(self):
        x = torch.tensor(np.random.uniform(0, 100, size=[10]).astype(np.float32))
        n_fft = np.random.randint(4, 10)
        window_shape_format = None
        win_length = None
        hop_length = None
        length = None
        onesided = False
        normalized = False
        return_complex = False
        center = False
        self.istft_result(x, n_fft, window_shape_format, win_length, hop_length,
                          length, onesided, normalized, return_complex, center)

    def test_istft_float_1d_without_window_case2(self):
        x = torch.tensor(np.random.uniform(0, 100, size=[10]).astype(np.float32))
        n_fft = np.random.randint(4, 10)
        window_shape_format = None
        win_length = n_fft
        hop_length = n_fft
        length = 5
        onesided = True
        normalized = True
        return_complex = False
        center = True
        self.istft_result(x, n_fft, window_shape_format, win_length, hop_length,
                          length, onesided, normalized, return_complex, center)

    def test_istft_float_1d_without_window_case3(self):
        x = torch.tensor(np.random.uniform(0, 100, size=[20]).astype(np.float32))
        n_fft = np.random.randint(5, 15)
        window_shape_format = None
        win_length = n_fft
        hop_length = int(n_fft / 2)
        length = 10
        onesided = True
        normalized = False
        return_complex = False
        center = False
        self.istft_result(x, n_fft, window_shape_format, win_length, hop_length,
                          length, onesided, normalized, return_complex, center)

    def test_istft_float_2d_without_window_case1(self):
        x = torch.tensor(np.random.uniform(0, 100, size=[10, 10]).astype(np.float32))
        n_fft = np.random.randint(4, 10)
        window_shape_format = None
        win_length = None
        hop_length = None
        length = None
        onesided = False
        normalized = False
        return_complex = False
        center = False
        self.istft_result(x, n_fft, window_shape_format, win_length, hop_length,
                          length, onesided, normalized, return_complex, center)

    def test_istft_float_2d_without_window_case2(self):
        x = torch.tensor(np.random.uniform(0, 100, size=[10, 10]).astype(np.float32))
        n_fft = np.random.randint(4, 10)
        window_shape_format = None
        win_length = n_fft
        hop_length = n_fft
        length = 5
        onesided = True
        normalized = True
        return_complex = False
        center = True
        self.istft_result(x, n_fft, window_shape_format, win_length, hop_length,
                          length, onesided, normalized, return_complex, center)

    def test_istft_float_2d_without_window_case3(self):
        x = torch.tensor(np.random.uniform(0, 100, size=[20, 20]).astype(np.float32))
        n_fft = np.random.randint(5, 15)
        window_shape_format = None
        win_length = n_fft
        hop_length = int(n_fft / 2)
        length = 10
        onesided = True
        normalized = False
        return_complex = False
        center = False
        self.istft_result(x, n_fft, window_shape_format, win_length, hop_length,
                          length, onesided, normalized, return_complex, center)

    def test_istft_float_1d_with_window_case1(self):
        x = torch.tensor(np.random.uniform(0, 100, size=[10]).astype(np.float32))
        n_fft = np.random.randint(4, 10)
        win_length = None
        format_list = [0, 2]
        window_shape_format = [[np.float32(), i, [n_fft]] for i in format_list]  # 'win_length' default to 'n_fft'
        hop_length = None
        length = None
        onesided = False
        normalized = False
        return_complex = False
        center = False
        self.istft_result(x, n_fft, window_shape_format, win_length, hop_length,
                          length, onesided, normalized, return_complex, center)

    def test_istft_float_1d_with_window_case2(self):
        x = torch.tensor(np.random.uniform(0, 100, size=[10]).astype(np.float32))
        n_fft = np.random.randint(4, 10)
        win_length = n_fft
        format_list = [0, 2]
        window_shape_format = [[np.float32(), i, [win_length]] for i in format_list]        
        hop_length = n_fft
        length = 5
        onesided = True
        normalized = True
        return_complex = False
        center = True
        self.istft_result(x, n_fft, window_shape_format, win_length, hop_length,
                          length, onesided, normalized, return_complex, center)

    def test_istft_float_1d_with_window_case3(self):
        x = torch.tensor(np.random.uniform(0, 100, size=[20]).astype(np.float32))
        n_fft = np.random.randint(5, 15)
        win_length = int(n_fft / 2)
        format_list = [0, 2]
        window_shape_format = [[np.float32(), i, [win_length]] for i in format_list]
        hop_length = int(n_fft / 2)
        length = 10
        onesided = True
        normalized = False
        return_complex = False
        center = True
        self.istft_result(x, n_fft, window_shape_format, win_length, hop_length,
                          length, onesided, normalized, return_complex, center)

    def test_istft_float_2d_with_window_case1(self):
        x = torch.tensor(np.random.uniform(0, 100, size=[10, 10]).astype(np.float32))
        n_fft = np.random.randint(4, 10)
        win_length = None
        format_list = [0, 2]
        window_shape_format = [[np.float32(), i, [n_fft]] for i in format_list]  # 'win_length' default to 'n_fft'
        hop_length = None
        length = None
        onesided = False
        normalized = False
        return_complex = False
        center = False
        self.istft_result(x, n_fft, window_shape_format, win_length, hop_length,
                          length, onesided, normalized, return_complex, center)

    def test_istft_float_2d_with_window_case2(self):
        x = torch.tensor(np.random.uniform(0, 100, size=[10, 10]).astype(np.float32))
        n_fft = np.random.randint(4, 10)
        win_length = n_fft
        format_list = [0, 2]
        window_shape_format = [[np.float32(), i, [win_length]] for i in format_list]
        hop_length = n_fft
        length = 5
        onesided = True
        normalized = True
        return_complex = False
        center = True
        self.istft_result(x, n_fft, window_shape_format, win_length, hop_length,
                          length, onesided, normalized, return_complex, center)

    def test_istft_float_2d_with_window_case3(self):
        x = torch.tensor(np.random.uniform(0, 100, size=[20, 20]).astype(np.float32))
        n_fft = np.random.randint(5, 15)
        win_length = int(n_fft / 2)
        format_list = [0, 2]
        window_shape_format = [[np.float32(), i, [win_length]] for i in format_list]
        hop_length = int(n_fft / 2)
        length = 10
        onesided = True
        normalized = False
        return_complex = False
        center = True
        self.istft_result(x, n_fft, window_shape_format, win_length, hop_length,
                          length, onesided, normalized, return_complex, center)

    def test_istft_double_1d_without_window_case1(self):
        x = torch.tensor(np.random.uniform(0, 100, size=[10]).astype(np.float64))
        n_fft = np.random.randint(4, 10)
        window_shape_format = None
        win_length = None
        hop_length = None
        length = None
        onesided = False
        normalized = False
        return_complex = False
        center = False
        self.istft_result(x, n_fft, window_shape_format, win_length, hop_length,
                          length, onesided, normalized, return_complex, center)

    def test_istft_double_1d_without_window_case2(self):
        x = torch.tensor(np.random.uniform(0, 100, size=[10]).astype(np.float64))
        n_fft = np.random.randint(4, 10)
        window_shape_format = None
        win_length = n_fft
        hop_length = n_fft
        length = 5
        onesided = True
        normalized = True
        return_complex = False
        center = True
        self.istft_result(x, n_fft, window_shape_format, win_length, hop_length,
                          length, onesided, normalized, return_complex, center)

    def test_istft_double_1d_without_window_case3(self):
        x = torch.tensor(np.random.uniform(0, 100, size=[20]).astype(np.float64))
        n_fft = np.random.randint(5, 15)
        window_shape_format = None
        win_length = n_fft
        hop_length = int(n_fft / 2)
        length = 10
        onesided = True
        normalized = False
        return_complex = False
        center = False
        self.istft_result(x, n_fft, window_shape_format, win_length, hop_length,
                          length, onesided, normalized, return_complex, center)

    def test_istft_double_2d_without_window_case1(self):
        x = torch.tensor(np.random.uniform(0, 100, size=[10, 10]).astype(np.float64))
        n_fft = np.random.randint(4, 10)
        window_shape_format = None
        win_length = None
        hop_length = None
        length = None
        onesided = False
        normalized = False
        return_complex = False
        center = False
        self.istft_result(x, n_fft, window_shape_format, win_length, hop_length,
                          length, onesided, normalized, return_complex, center)

    def test_istft_double_2d_without_window_case2(self):
        x = torch.tensor(np.random.uniform(0, 100, size=[10, 10]).astype(np.float64))
        n_fft = np.random.randint(4, 10)
        window_shape_format = None
        win_length = n_fft
        hop_length = n_fft
        length = 5
        onesided = True
        normalized = True
        return_complex = False
        center = True
        self.istft_result(x, n_fft, window_shape_format, win_length, hop_length,
                          length, onesided, normalized, return_complex, center)

    def test_istft_double_2d_without_window_case3(self):
        x = torch.tensor(np.random.uniform(0, 100, size=[20, 20]).astype(np.float64))
        n_fft = np.random.randint(5, 15)
        window_shape_format = None
        win_length = n_fft
        hop_length = int(n_fft / 2)
        length = 10
        onesided = True
        normalized = False
        return_complex = False
        center = False
        self.istft_result(x, n_fft, window_shape_format, win_length, hop_length,
                          length, onesided, normalized, return_complex, center)

    def test_istft_double_1d_with_window_case1(self):
        x = torch.tensor(np.random.uniform(0, 100, size=[10]).astype(np.float64))
        n_fft = np.random.randint(4, 10)
        win_length = None
        format_list = [0, 2]
        window_shape_format = [[np.float64(), i, [n_fft]] for i in format_list]  # 'win_length' default to 'n_fft'
        hop_length = None
        length = None
        onesided = False
        normalized = False
        return_complex = False
        center = False
        self.istft_result(x, n_fft, window_shape_format, win_length, hop_length,
                          length, onesided, normalized, return_complex, center)

    def test_istft_double_1d_with_window_case2(self):
        x = torch.tensor(np.random.uniform(0, 100, size=[10]).astype(np.float64))
        n_fft = np.random.randint(4, 10)
        win_length = n_fft
        format_list = [0, 2]
        window_shape_format = [[np.float64(), i, [win_length]] for i in format_list]        
        hop_length = n_fft
        length = 5
        onesided = True
        normalized = True
        return_complex = False
        center = True
        self.istft_result(x, n_fft, window_shape_format, win_length, hop_length,
                          length, onesided, normalized, return_complex, center)

    def test_istft_double_1d_with_window_case3(self):
        x = torch.tensor(np.random.uniform(0, 100, size=[20]).astype(np.float64))
        n_fft = np.random.randint(5, 15)
        win_length = int(n_fft / 2)
        format_list = [0, 2]
        window_shape_format = [[np.float64(), i, [win_length]] for i in format_list]
        hop_length = int(n_fft / 2)
        length = 10
        onesided = True
        normalized = False
        return_complex = False
        center = True
        self.istft_result(x, n_fft, window_shape_format, win_length, hop_length,
                          length, onesided, normalized, return_complex, center)

    def test_istft_double_2d_with_window_case1(self):
        x = torch.tensor(np.random.uniform(0, 100, size=[10, 10]).astype(np.float64))
        n_fft = np.random.randint(4, 10)
        win_length = None
        format_list = [0, 2]
        window_shape_format = [[np.float64(), i, [n_fft]] for i in format_list]  # 'win_length' default to 'n_fft'
        hop_length = None
        length = None
        onesided = False
        normalized = False
        return_complex = False
        center = False
        self.istft_result(x, n_fft, window_shape_format, win_length, hop_length,
                          length, onesided, normalized, return_complex, center)

    def test_istft_double_2d_with_window_case2(self):
        x = torch.tensor(np.random.uniform(0, 100, size=[10, 10]).astype(np.float64))
        n_fft = np.random.randint(4, 10)
        win_length = n_fft
        format_list = [0, 2]
        window_shape_format = [[np.float64(), i, [win_length]] for i in format_list]
        hop_length = n_fft
        length = 5
        onesided = True
        normalized = True
        return_complex = False
        center = True
        self.istft_result(x, n_fft, window_shape_format, win_length, hop_length,
                          length, onesided, normalized, return_complex, center)

    def test_istft_double_2d_with_window_case3(self):
        x = torch.tensor(np.random.uniform(0, 100, size=[20, 20]).astype(np.float64))
        n_fft = np.random.randint(5, 15)
        win_length = int(n_fft / 2)
        format_list = [0, 2]
        window_shape_format = [[np.float64(), i, [win_length]] for i in format_list]
        hop_length = int(n_fft / 2)
        length = 10
        onesided = True
        normalized = False
        return_complex = False
        center = True
        self.istft_result(x, n_fft, window_shape_format, win_length, hop_length,
                          length, onesided, normalized, return_complex, center)

    def gen_istft_data(self, x, n_fft, window, win_length, hop_length, onesided, normalized, return_complex, center):
        if window is None:
            y = torch.stft(input=x, n_fft=n_fft, win_length=win_length, hop_length=hop_length,
                           onesided=onesided, normalized=normalized, return_complex=return_complex, center=center)
        else:
            y = torch.stft(input=x, n_fft=n_fft, window=window, win_length=win_length, hop_length=hop_length,
                           onesided=onesided, normalized=normalized, return_complex=return_complex, center=center)
        return y, y.npu()


if __name__ == "__main__":
    run_tests()
