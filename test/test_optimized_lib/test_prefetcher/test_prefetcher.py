# Copyright (c) 2019, NVIDIA CORPORATION. All rights reserved.
# Copyright 2020 Huawei Technologies Co., Ltd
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
import torch
import torch_npu
import torchvision
import torch.multiprocessing as mp
import torch.distributed as dist
from loader import create_loader

rankid = 0
world_size = 1
epoch_num = 5
loc = 'npu:{}'.format(rankid)
torch.npu.set_device(loc)
print("RANKID {}/{} done.".format(rankid, world_size))

dataset_train = torchvision.datasets.ImageFolder('/home/imagenet/train')

loader_train = create_loader(
        dataset_train,
        input_size=(224,224),
        batch_size=1280,
        is_training=True,
        use_prefetcher=True,
        num_workers=8,
        distributed=False,
        use_multi_epochs_loader=False
    )
    
# Execute the test script for 1p prefetcher testing
# Due to the ci time limit, this case runs 5 epochs, and in actual testing, it is better to use 100 epochs
for epoch in range(epoch_num):
    len_loader_train = len(loader_train)
    for batch_idx, (input1, target) in enumerate(loader_train):
        print("RANKID[{}] EPOCH[{}] {}/{} ".format(rankid, epoch, batch_idx, len_loader_train))
        print(input1.shape)
        x = input1 + 1.0
        torch.npu.synchronize()
        if batch_idx > 10:
            break
    torch.npu.empty_cache()
