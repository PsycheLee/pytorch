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

import datetime
import logging
import json
import os
import stat

import torch
import torch_npu


def get_time_stamp():
    time_stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S.%f")
    return time_stamp


def set_dump_path(fpath=None):
    if fpath is not None:
        dump_path = os.path.realpath(fpath)
        if os.path.isdir(dump_path):
            dirname = dump_path
            filename = get_time_stamp() + '.pkl'
        else:
            dirname = os.path.dirname(dump_path)
            if not dirname and not os.path.isdir(dirname):
                raise RuntimeError("dump path error , the directory '{}' does not exist.".format(dirname))
            filename = os.path.basename(dump_path)
            if not filename.endswitch(".pkl"):
                raise RuntimeError("dump path error,filename '{}' shoule be end with .pkl".format(filename))
            if os.path.exists(dump_path):
                os.remove(dump_path)
        new_dump_path = os.path.join(dirname, filename)
        os.environ["DUMP_PATH"] = new_dump_path
    else:
        os.environ["DUMP_PATH"] = get_time_stamp() + '.pkl'


def get_dump_path():
    assert "DUMP_PATH" in os.environ, "Please set dump path for hook tools."
    return os.environ.get("DUMP_PATH")


def dump_tensor(x, prefix=""):
    if "DUMP_PATH" not in os.environ:
        return

    f = os.fdopen(os.open(get_dump_path(), os.O_RDWR | os.O_CREAT, stat.S_IWUSR | stat.S_IRUSR), "a")
    if isinstance(x, (tuple, list)) and x:
        for i, item in enumerate(x):
            dump_tensor(item, prefix="{}.{}".format(prefix, i))
    elif isinstance(x, torch.Tensor):
        list_tensor = x.contiguous().view(-1).cpu().detach().float().numpy().tolist()
        json.dump([prefix, list_tensor, str(x.dtype), tuple(x.shape)], f)
        f.write('\n')
    f.close()


def warp_acc_cmp_hook(name):

    def acc_cmp_hook(module, in_feat, out_feat):
        name_template = f"{name}" + "_{}"
        dump_tensor(in_feat, name_template.format("input"))
        dump_tensor(out_feat, name_template.format("output"))

    return acc_cmp_hook


def warp_checkoverflow_hook(name):

    def checkoverflow_hook(module, in_feat, out_feat):
        module_name = name
        has_overflow = False
        has_overflow = torch_npu._C._check_overflow_npu()
        if has_overflow:
            logging.error("[check overflow]:module name :%s is overflow!", module_name)

    return checkoverflow_hook