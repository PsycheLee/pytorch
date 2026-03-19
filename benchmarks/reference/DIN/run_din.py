# -*- coding: utf-8 -*-

import os
os.environ["TORCHINDUCTOR_MAX_AUTOTUNE"] = '1'

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as Data
import torch.nn.functional as F
import torch_npu
import torch_npu._inductor
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
import time
import argparse
# python din_for_npu.py

import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from pytorch.model import DIN
from data.AmazonDataPreprocess import AmazonBookPreprocess

data = pd.read_csv('data/amazon-books-100k.txt')

# AmazonBookPreprocess Function comes from ../data/AmazonDataPreprocess.py
data = AmazonBookPreprocess(data)
fields = data.max().max()

data_X = data.iloc[:,:-1]
data_y = data.label.values

#train, validation, test 集合
tmp_X, test_X, tmp_y, test_y = train_test_split(data_X, data_y, test_size = 0.2, random_state=42, stratify=data_y)
train_X, val_X, train_y, val_y = train_test_split(tmp_X, tmp_y, test_size = 0.25, random_state=42, stratify=tmp_y)

# 数据量小, 可以直接读
train_X = torch.from_numpy(train_X.values).long()
val_X = torch.from_numpy(val_X.values).long()
test_X = torch.from_numpy(test_X.values).long()

train_y = torch.from_numpy(train_y).long()
val_y = torch.from_numpy(val_y).long()
test_y = torch.from_numpy(test_y).long()

train_set = Data.TensorDataset(train_X, train_y)
val_set = Data.TensorDataset(val_X, val_y)
train_loader = Data.DataLoader(dataset=train_set,
                               batch_size=32,
                               shuffle=True)
val_loader = Data.DataLoader(dataset=val_set,
                             batch_size=32,
                             shuffle=False)


device_type = 'npu:7'
device = torch.device(device_type)
torch_npu.npu.set_device(device)

def eval_op_prof_eager(model: nn.Module):
    dl = iter(val_loader)
    x, _ = next(dl)
    x = x.to(device)
    res = []
    # 切换为评估模式
    model.eval()
    with torch.no_grad():
        res = model(x) # 提前跑一次，确保模型能正常执行，否则导致profiler异常
        torch.save(res, './eager_result.pt')
        if torch.npu.is_available():
            torch.npu.synchronize()
    # torch.save(res.detach().cpu(), "./mlir_output.pt")
    warmup_step_num = 10
    exec_step_num = 200
    all_step_num = warmup_step_num + exec_step_num
    execution_times = []
    with torch.no_grad():
        for i in range(all_step_num):
            start_time = time.time()
            model(x)
            if torch.npu.is_available():
                torch.npu.synchronize()
            end_time = time.time()
            if i >= (warmup_step_num + 100):
                step_time_ms = (end_time - start_time) * 1000
                print(f"[Eager]: Step {i-10}: {step_time_ms:.4f} ms")
                execution_times.append(step_time_ms)
    if execution_times:
        avg_ms = sum(execution_times) / len(execution_times)
        print(f"[Eager]: Avg over {len(execution_times)} steps: {avg_ms:.4f} ms")
    else:
        print("[Eager]: execution_times is empty")

def eval_op_prof_mlir(model: nn.Module):
    dl = iter(val_loader)
    x, _ = next(dl)
    x = x.to(device)
    res = []
    # 切换为评估模式
    model.eval()
    with torch.no_grad():
        res = model(x) # 提前跑一次，确保模型能正常执行，否则导致profiler异常
        torch.save(res, './mlir_result.pt')
        if torch.npu.is_available():
            torch.npu.synchronize()
    # torch.save(res.detach().cpu(), "./mlir_output.pt")
    warmup_step_num = 10
    exec_step_num = 200
    all_step_num = warmup_step_num + exec_step_num
    execution_times = []
    with torch.no_grad():
        for i in range(all_step_num):
            start_time = time.time()
            model(x)
            if torch.npu.is_available():
                torch.npu.synchronize()
            end_time = time.time()
            if i >= (warmup_step_num + 100):
                step_time_ms = (end_time - start_time) * 1000
                print(f"[Compile]: Step {i-10}: {step_time_ms:.4f} ms")
                execution_times.append(step_time_ms)
    if execution_times:
        avg_ms = sum(execution_times) / len(execution_times)
        print(f"[Compile]: Avg over {len(execution_times)} steps: {avg_ms:.4f} ms")
    else:
        print("[Compile]: execution_times is empty")

parser = argparse.ArgumentParser(description="Train DIN model")
parser.add_argument("--enable_compile", action="store_true",
                        help="Enable torch.compile and Inductor backend")
args = parser.parse_args()

model = DIN.DeepInterestNet(feature_dim=fields, embed_dim=8, mlp_dims=[64,32], dropout=float(0.2))
model.to(device)
if args.enable_compile:
    model = torch.compile(model, mode="max-autotune", dynamic=False)
    reslist2 = eval_op_prof_mlir(model)
else:
    reslist2 = eval_op_prof_eager(model)