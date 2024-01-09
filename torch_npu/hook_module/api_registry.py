#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
# Copyright (C) 2022-2023. Huawei Technologies Co., Ltd. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
import torch
from . import wrap_functional
from .wrap_functional import get_functional_ops

class ApiRegistry:
    def __init__(self):
        self.functional_ori_attr = {}
        self.functional_hook_attr = {}

    @staticmethod
    def store_ori_attr(ori_api_group, api_list, api_ori_attr):
        for api in api_list:
            api_ori_attr[api] = getattr(ori_api_group, api)

    @staticmethod
    def set_api_attr(api_group, attr_dict):
        for api, api_attr in attr_dict.items():
            setattr(api_group, api, api_attr)

    def api_modularity(self):
        self.set_api_attr(torch.nn.functional, self.functional_hook_attr)

    def initialize_hook(self):
        self.store_ori_attr(torch.nn.functional, get_functional_ops(), self.functional_ori_attr)
        wrap_functional.wrap_functional_ops_and_bind()
        for attr_name in dir(wrap_functional.HOOKFunctionalOP):
            if attr_name.startswith("wrap_"):
                self.functional_hook_attr[attr_name[5:]] = getattr(wrap_functional.HOOKFunctionalOP, attr_name)


api_register = ApiRegistry()
