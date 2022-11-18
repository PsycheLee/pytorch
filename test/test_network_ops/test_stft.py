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


class TestSTFT(TestCase):

    def cpu_op_exec(self, input1, n_fft, hop_length, win_length, onesided,
                    return_complex, window, normalized=False):
        output = torch.stft(input1, n_fft, hop_length=hop_length, win_length=win_length,
                            normalized=normalized, onesided=onesided, return_complex=return_complex, window=window)
        output = output.numpy()
        return output

    def npu_op_exec(self, input1, n_fft, hop_length, win_length, onesided,
                    return_complex, window, normalized=False):
        output = torch.stft(input1, n_fft, hop_length=hop_length, win_length=win_length,
                            normalized=normalized, onesided=onesided, return_complex=return_complex, window=window)
        output = output.to("cpu")
        output = output.numpy()
        return output

    def stft_result(self, input_shape_format, window_shape_format, n_fft, hop_length,
                    win_length, normalized, onesided, return_complex):
        if window_shape_format is None:
            for item in input_shape_format:
                cpu_input, npu_input = create_common_tensor(item, 0, 100)
                cpu_output = self.cpu_op_exec(cpu_input, n_fft, hop_length, win_length, onesided,
                                              return_complex, None, normalized)
                npu_output = self.npu_op_exec(npu_input, n_fft, hop_length, win_length, onesided,
                                              return_complex, None, normalized)
                cpu_output = cpu_output.astype(npu_output.dtype)
                self.assertRtolEqual(cpu_output, npu_output)
        else:
            for item in input_shape_format:
                cpu_input, npu_input = create_common_tensor(item, 0, 100)
            for item1 in window_shape_format:    
                cpu_window, npu_window = create_common_tensor(item1, 0, 100)
                cpu_output = self.cpu_op_exec(cpu_input, n_fft, hop_length, win_length, onesided,
                                              return_complex, cpu_window, normalized)
                npu_output = self.npu_op_exec(npu_input, n_fft, hop_length, win_length, onesided,
                                              return_complex, npu_window, normalized)
                cpu_output = cpu_output.astype(npu_output.dtype)
                self.assertRtolEqual(cpu_output, npu_output)

    def test_stft_shape_format_float_1d_without_window_case1(self):
        format_list = [0, 2, 3, 29]
        input_shape_format = [[np.float32(), i, [10]] for i in format_list]
        window_shape_format = None
        n_fft = np.random.randint(4, 10)
        hop_length = None
        win_length = None
        normalized = False
        onesided = False
        return_complex = False
        self.stft_result(input_shape_format, window_shape_format, n_fft, hop_length,
                         win_length, normalized, onesided, return_complex)

    def test_stft_shape_format_float_1d_without_window_case2(self):
        format_list = [0, 2, 3, 29]
        input_shape_format = [[np.float32(), i, [10]] for i in format_list]
        window_shape_format = None
        n_fft = np.random.randint(4, 10)
        hop_length = None
        win_length = None
        normalized = True
        onesided = True
        return_complex = False
        self.stft_result(input_shape_format, window_shape_format, n_fft, hop_length,
                         win_length, normalized, onesided, return_complex)

    def test_stft_shape_format_float_1d_without_window_case3(self):
        format_list = [0, 2, 3, 29]
        input_shape_format = [[np.float32(), i, [20]] for i in format_list]
        window_shape_format = None
        n_fft = np.random.randint(2, 10)
        hop_length = int(n_fft / 2)
        win_length = n_fft
        normalized = False
        onesided = True
        return_complex = False
        self.stft_result(input_shape_format, window_shape_format, n_fft, hop_length,
                         win_length, normalized, onesided, return_complex)

    def test_stft_shape_format_float_1d_without_window_case4(self):
        format_list = [0, 2, 3, 29]
        input_shape_format = [[np.float32(), i, [20]] for i in format_list]
        window_shape_format = None
        n_fft = np.random.randint(2, 10)
        hop_length = n_fft
        win_length = n_fft
        normalized = True
        onesided = False
        return_complex = False
        self.stft_result(input_shape_format, window_shape_format, n_fft, hop_length,
                         win_length, normalized, onesided, return_complex)

    def test_stft_shape_format_float_2d_without_window_case1(self):
        format_list = [0, 2, 3, 29]
        input_shape_format = [[np.float32(), i, [10, 10]] for i in format_list]
        window_shape_format = None
        n_fft = np.random.randint(4, 10)
        hop_length = None
        win_length = None
        normalized = False
        onesided = False
        return_complex = False
        self.stft_result(input_shape_format, window_shape_format, n_fft, hop_length,
                         win_length, normalized, onesided, return_complex)

    def test_stft_shape_format_float_2d_without_window_case2(self):
        format_list = [0, 2, 3, 29]
        input_shape_format = [[np.float32(), i, [10, 10]] for i in format_list]
        window_shape_format = None
        n_fft = np.random.randint(4, 10)
        hop_length = None
        win_length = None
        normalized = True
        onesided = True
        return_complex = False
        self.stft_result(input_shape_format, window_shape_format, n_fft, hop_length,
                         win_length, normalized, onesided, return_complex)

    def test_stft_shape_format_float_2d_without_window_case3(self):
        format_list = [0, 2, 3, 29]
        input_shape_format = [[np.float32(), i, [10, 20]] for i in format_list]
        window_shape_format = None
        n_fft = np.random.randint(2, 10)
        hop_length = int(n_fft / 2)
        win_length = n_fft
        normalized = False
        onesided = True
        return_complex = False
        self.stft_result(input_shape_format, window_shape_format, n_fft, hop_length,
                         win_length, normalized, onesided, return_complex)

    def test_stft_shape_format_float_2d_without_window_case4(self):
        format_list = [0, 2, 3, 29]
        input_shape_format = [[np.float32(), i, [10, 20]] for i in format_list]
        window_shape_format = None
        n_fft = np.random.randint(2, 10)
        hop_length = n_fft
        win_length = n_fft
        normalized = True
        onesided = False
        return_complex = False
        self.stft_result(input_shape_format, window_shape_format, n_fft, hop_length,
                         win_length, normalized, onesided, return_complex)

    def test_stft_shape_format_float_1d_with_window_case1(self):
        format_list = [0, 2, 3, 29]
        input_shape_format = [[np.float32(), i, [10]] for i in format_list]
        n_fft = np.random.randint(4, 10)
        hop_length = None
        win_length = n_fft
        window_shape_format = [[np.float32(), i, [n_fft]] for i in format_list]
        normalized = False
        onesided = False
        return_complex = False
        self.stft_result(input_shape_format, window_shape_format, n_fft, hop_length,
                         win_length, normalized, onesided, return_complex)

    def test_stft_shape_format_float_1d_with_window_case2(self):
        format_list = [0, 2, 3, 29]
        input_shape_format = [[np.float32(), i, [10]] for i in format_list]
        n_fft = np.random.randint(4, 10)
        hop_length = None
        win_length = n_fft
        window_shape_format = [[np.float32(), i, [n_fft]] for i in format_list]
        normalized = True
        onesided = True
        return_complex = False
        self.stft_result(input_shape_format, window_shape_format, n_fft, hop_length,
                         win_length, normalized, onesided, return_complex)

    def test_stft_shape_format_float_1d_with_window_case3(self):
        format_list = [0, 2, 3, 29]
        input_shape_format = [[np.float32(), i, [20]] for i in format_list]
        n_fft = np.random.randint(2, 10)
        hop_length = int(n_fft / 2)
        win_length = n_fft
        window_shape_format = [[np.float32(), i, [win_length]] for i in format_list]
        normalized = False
        onesided = True
        return_complex = False
        self.stft_result(input_shape_format, window_shape_format, n_fft, hop_length,
                         win_length, normalized, onesided, return_complex)

    def test_stft_shape_format_float_1d_with_window_case4(self):
        format_list = [0, 2, 3, 29]
        input_shape_format = [[np.float32(), i, [20]] for i in format_list]
        n_fft = np.random.randint(2, 10)
        hop_length = n_fft
        win_length = n_fft
        window_shape_format = [[np.float32(), i, [win_length]] for i in format_list]
        normalized = True
        onesided = False
        return_complex = False
        self.stft_result(input_shape_format, window_shape_format, n_fft, hop_length,
                         win_length, normalized, onesided, return_complex)

    def test_stft_shape_format_float_2d_with_window_case1(self):
        format_list = [0, 2, 3, 29]
        input_shape_format = [[np.float32(), i, [10, 10]] for i in format_list]
        n_fft = np.random.randint(4, 10)
        hop_length = None
        win_length = None
        window_shape_format = [[np.float32(), i, [n_fft]] for i in format_list]
        normalized = False
        onesided = False
        return_complex = False
        self.stft_result(input_shape_format, window_shape_format, n_fft, hop_length,
                         win_length, normalized, onesided, return_complex)

    def test_stft_shape_format_float_2d_with_window_case2(self):
        format_list = [0, 2, 3, 29]
        input_shape_format = [[np.float32(), i, [10, 10]] for i in format_list]
        n_fft = np.random.randint(4, 10)
        hop_length = None
        win_length = None
        window_shape_format = [[np.float32(), i, [n_fft]] for i in format_list]
        normalized = True
        onesided = True
        return_complex = False
        self.stft_result(input_shape_format, window_shape_format, n_fft, hop_length,
                         win_length, normalized, onesided, return_complex)

    def test_stft_shape_format_float_2d_with_window_case3(self):
        format_list = [0, 2, 3, 29]
        input_shape_format = [[np.float32(), i, [10, 20]] for i in format_list]
        n_fft = np.random.randint(2, 10)
        hop_length = int(n_fft / 2)
        win_length = n_fft
        window_shape_format = [[np.float32(), i, [win_length]] for i in format_list]
        normalized = False
        onesided = True
        return_complex = False
        self.stft_result(input_shape_format, window_shape_format, n_fft, hop_length,
                         win_length, normalized, onesided, return_complex)

    def test_stft_shape_format_float_2d_with_window_case4(self):
        format_list = [0, 2, 3, 29]
        input_shape_format = [[np.float32(), i, [10, 20]] for i in format_list]
        n_fft = np.random.randint(2, 10)
        hop_length = n_fft
        win_length = n_fft
        window_shape_format = [[np.float32(), i, [win_length]] for i in format_list]
        normalized = True
        onesided = False
        return_complex = False
        self.stft_result(input_shape_format, window_shape_format, n_fft, hop_length,
                         win_length, normalized, onesided, return_complex)

    def test_stft_return_complex_error(self):
        npu_input = torch.randn(10, 10).npu()
        n_fft = np.random.randint(4, 10)
        return_complex = True
        try:
            torch.stft(npu_input, n_fft, return_complex=return_complex)
        except RuntimeError as e:
            self.assertRegex(str(e),
                             "for stft npu kernel, the current version does not support outputting complex numbers.")


if __name__ == "__main__":
    run_tests()
