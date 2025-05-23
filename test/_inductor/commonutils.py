# -*- coding: utf-8 -*-
# Copyright (c) Huawei Technologies Co., Ltd. 2024-2024. All rights reserved.

import subprocess
from io import StringIO
from typing import List


"""
对外统一调用接口
"""
def get_available_npu_device_ids():
    npu_ids = _get_all_npu_device_ids()
    sorted_npu_dict = _sort_npu_by_usage_cap(npu_ids)
    return list(sorted_npu_dict.keys())


"""
通过ls /dev/davinci*获取所有的npu的id
"""
def _get_all_npu_device_ids():
    ## ls /dev/davinci*
    buffer = StringIO()
    try:
        result = subprocess.run(
            ["ls /dev/davinci*"],
            capture_output=True,
            shell=True,
            text=True,
            check=True
        )
        output = result.stdout
        buffer.write(output)
    except subprocess.CalledProcessError as e:
        print(f"Error running command: {e}")
    finally:
        content = buffer.getvalue()
        buffer.close()

    npu_ids = []
    if content is None:
        return npu_ids
    for line in content.splitlines():
        if not line[-1].isdigit():
            continue
        idx = -1
        while line[idx].isdigit():
            idx -= 1
        id = line[idx + 1:]
        npu_ids.append(id)
    return npu_ids


"""
通过npu-smi info -t usages -i %id 获取每个卡的使用率并升序排序
返回字典{id:[HBM Capacity(MB), HBM Usage Rate(%)]},按使用率升序，使用率相同按容量降序
"""
def _sort_npu_by_usage_cap(npu_ids: List[str]) -> List[int]:
    npu_dict = dict()
    try:
        for id in npu_ids:
            result = subprocess.run(["npu-smi info -t usages -i " + id],
                                    capture_output=True,
                                    text=True,
                                    shell=True,
                                    check=True)
            ss = result.stdout
            ## [HBM Capacity(MB), HBM Usage Rate(%)]
            tmp = []
            for line in ss.splitlines():
                if ":" not in line:
                    continue
                key, val = line.split(":")
                key, val = key.strip(), val.strip()
                if key == "HBM Usage Rate(%)":
                    tmp.append(val)
                if key == "HBM Capacity(MB)":
                    tmp.append(val)
            if tmp is not None:
                npu_dict[int(id)] = tmp
        sorted_npu_dict = dict(sorted(npu_dict.items(), key=lambda x: (int(x[1][1]), -int(x[1][0]))))
        return sorted_npu_dict
    except subprocess.CalledProcessError as e:
        print(f"Error running command: {e}")


if __name__ == '__main__':
    res = get_available_npu_device_ids()
    print(res)