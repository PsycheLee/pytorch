# Copyright (c) 2020 Huawei Technologies Co., Ltd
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
# -*- coding: UTF-8 -*-

import os


BASE_DIR = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
SRC_CPP_DIR = os.path.join(BASE_DIR, 'torch_npu/csrc/aten/ops')
SRC_TEST_DIR = os.path.join(BASE_DIR, 'test/test_network_ops')

def get_npu_ops(dst_dir):
    filelist = []
    for root, folder_names, filenames in os.walk(dst_dir):
        filelist = filelist + filenames
    npu_oplist = []
    for file in filelist:
        if file == 'LossKernelNpu.cpp':
            continue
        if file.find('KernelNpu')== -1:
            continue
        npu_oplist.append(file[:-13].lower().replace('_',''))
    return sorted(npu_oplist)

def get_op_testcases(dst_dir):
    filelist = []
    for root, folder_names, filenames in os.walk(dst_dir):
        filelist = filelist + filenames
    op_testlist = []
    for file in filelist:
        op_testlist.append(file[5:-3].lower().replace('_',''))
    return sorted(op_testlist)

if '__main__' == __name__ :
    test_cases = get_op_testcases(SRC_TEST_DIR)
    npu_oplist = get_npu_ops(SRC_CPP_DIR)
    ops_no_cases = []
    num = 0
    for op in npu_oplist:
        if op not in test_cases:
            # print(op)
            if op == 'neg' and 'negative' in test_cases:
                continue
            if op == 'atan' and 'arctan' in test_cases:
                continue
            if op + 'backward' in test_cases:
                continue
            ops_no_cases.append(op)
            print("================== op without testcase: ", op)
    num = len(ops_no_cases)
    print("================== total ops without testcase num: ",num)
    coverage_percent = (len(npu_oplist)-num)/ len(npu_oplist) * 100
    print("================== coverage:", '%.2f'%coverage_percent+'%')

