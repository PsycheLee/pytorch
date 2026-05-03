#!/usr/bin/env python3
# BSD 3-Clause License

# Copyright (c) 2019, pytorch
# All rights reserved.

# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:

# 1. Redistributions of source code must retain the above copyright notice, this
#    list of conditions and the following disclaimer.

# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.

# 3. Neither the name of the copyright holder nor the names of its
#    contributors may be used to endorse or promote products derived from
#    this software without specific prior written permission.

# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

import gc
import importlib
import logging
import os
import sys
import warnings
from os.path import abspath, exists
import torch
from common import BenchmarkRunner, main
from torch._dynamo.testing import collect_results, reduce_to_scalar_loss
from torch._dynamo.utils import clone_inputs
try:
    import torch_npu
except ImportError:
    pass
try:
    import timm
    from timm.models import create_model
    from timm.data import resolve_data_config
except ImportError:
    raise ImportError("timm library is required. Please install it with: pip install timm")

# We are primarily interested in tf32 datatype
torch.backends.cuda.matmul.allow_tf32 = True
torch.npu.config.allow_internal_format = False


def setup_timm_cwd():
    original_dir = abspath(os.getcwd())

    os.environ["KALDI_ROOT"] = "/tmp"  # avoids some spam
    search_dirs = [
        "./benchmark",
        "./torchbenchmark",
        "../torchbenchmark",
        "../torchbench",
        "../benchmark",
        "../../torchbenchmark",
        "../../torchbench",
        "../../benchmark",
    ]
    torchbench_dir = None
    for path in search_dirs:
        if exists(path):
            torchbench_dir = abspath(path)
            break

    if torchbench_dir:
        os.chdir(torchbench_dir)
        sys.path.append(torchbench_dir)

    return original_dir


# Default skip models (known issues or too slow)
SKIP = {
    # Add models to skip here if needed
}


DTYPE_MAP = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


NPU_REQUIRE_HIGHER_TOLERANCE = {
    # Models requiring higher tolerance on NPU
}


NPU_REQUIRE_HIGHER_FP16_TOLERANCE = {
    # Models requiring higher fp16 tolerance on NPU
}


NPU_REQUIRE_LEARNING_RATE = {
    # Models requiring specific learning rate
}


NPU_REQUIRE_LOWER_LEARNING_RATE = {
    # Models requiring lower learning rate
}


NPU_REUQIRE_EVEN_LOWER_LEARNING_RATE = {
    # Models requiring even lower learning rate
}


class TimmBenchmarkRunner(BenchmarkRunner):
    def __init__(self):
        super().__init__()
        self.suite_name = "timm_models"
        self.optimizer = None

    @property
    def skip_models(self):
        return SKIP

    @property
    def slow_models(self):
        return set()

    @property
    def very_slow_models(self):
        return set()

    @property
    def non_deterministic_models(self):
        return set()

    @property
    def force_amp_for_fp16_bf16_models(self):
        return set()

    def load_model(
        self,
        device,
        model_name,
        batch_size=None,
        part=None,
    ):
        is_training = self.args.training

        # Handle device parameter - convert numeric device ID to proper format
        if device.isdigit():
            device = f"npu:{device}"

        # Create timm model
        try:
            model = create_model(model_name, pretrained=False, num_classes=1000, in_chans=3)
        except Exception as e:
            raise ImportError(f"Could not create timm model '{model_name}': {e}")

        # Apply dtype conversion if needed
        if self.args.float32:
            model = model.to(torch.float32)
        elif self.args.float16:
            model = model.to(torch.float16)
        elif self.args.bfloat16:
            model = model.to(torch.bfloat16)

        # Move model to device
        model = model.to(device)

        # Get data config and create example inputs
        data_config = resolve_data_config(
            {"model": model_name}, model=model, use_test_size=not is_training
        )
        input_size = data_config["input_size"]  # (C, H, W)

        # Set batch size
        if batch_size is None:
            batch_size = 8 if self.args.accuracy else 1

        # Create input tensor with shape (batch_size, C, H, W)
        # Handle device parameter for tensor creation
        tensor_device = device if not device.isdigit() else f"npu:{device}"
        dtype = next(model.parameters()).dtype
        example_inputs = (torch.randn(batch_size, *input_size, device=tensor_device, dtype=dtype),)

        # Set model mode
        if is_training:
            model.train()
        else:
            model.eval()

        gc.collect()

        self.validate_model(model, example_inputs)
        return device, model_name, model, example_inputs, batch_size

    def _get_models_from_file(self, file_path):
        """Read model names from a file, one per line."""
        if not os.path.exists(file_path):
            return set()

        with open(file_path, 'r') as f:
            models = {line.strip() for line in f if line.strip()}
        return models

    def iter_model_names(self, args):
        """Iterate over available timm model names."""
        # Get models from timm_models_list.txt file
        script_dir = os.path.dirname(os.path.abspath(__file__))
        list_file = os.path.join(script_dir, "timm_models_list.txt")
        file_model_names = self._get_models_from_file(list_file)

        # If no file or empty file, get all pretrained models from timm
        if not file_model_names:
            try:
                all_timm_models = set(timm.list_models(pretrained=True))
            except Exception:
                logging.warning("Could not get model list from timm, using default models")
                all_timm_models = {
                    "resnet50",
                    "efficientnet_b0",
                    "mobilenetv3_small_100",
                    "vit_base_patch16_224",
                }
            file_model_names = all_timm_models

        # Apply skip_models filter
        final_model_names = file_model_names - self.skip_models

        # Sort for consistent ordering
        sorted_models = sorted(final_model_names)

        for model_name in sorted_models:
            yield model_name

    def pick_grad(self, name, is_training):
        if is_training:
            return torch.enable_grad()
        else:
            return torch.no_grad()

    def get_tolerance_and_cosine_flag(self, is_training, current_device, name):
        tolerance = 1e-4
        cosine = self.args.cosine

        if self.args.float16 or self.args.amp:
            if name in NPU_REQUIRE_HIGHER_FP16_TOLERANCE:
                return 1e-2, cosine
            return 1e-3, cosine

        if is_training and current_device == "cuda":
            tolerance = 1e-3

        if is_training and current_device == "npu":
            tolerance = 1e-3
            if name in NPU_REQUIRE_HIGHER_TOLERANCE:
                tolerance = 1e-2

        return tolerance, cosine

    def get_learning_rate(self, is_training, current_device, name):
        learning_rate = 1e-2

        if is_training and current_device == "cuda":
            learning_rate = 1e-2
            if name in NPU_REQUIRE_LEARNING_RATE:
                learning_rate = 1e-3
            elif name in NPU_REQUIRE_LOWER_LEARNING_RATE:
                learning_rate = 1e-4
            elif name in NPU_REUQIRE_EVEN_LOWER_LEARNING_RATE:
                learning_rate = 1e-5

        if is_training and current_device == "npu":
            learning_rate = 1e-2
            if name in NPU_REQUIRE_LEARNING_RATE:
                learning_rate = 1e-3
            elif name in NPU_REQUIRE_LOWER_LEARNING_RATE:
                learning_rate = 1e-4
            elif name in NPU_REUQIRE_EVEN_LOWER_LEARNING_RATE:
                learning_rate = 1e-5

        return learning_rate

    def compute_loss(self, pred):
        return reduce_to_scalar_loss(pred)

    def forward_pass(self, mod, inputs, collect_outputs=True):
        with self.autocast():
            return mod(*inputs)

    def forward_and_backward_pass(self, mod, inputs, collect_outputs=True):
        cloned_inputs = clone_inputs(inputs)
        self.optimizer_zero_grad(mod)
        with self.autocast():
            pred = mod(*cloned_inputs)
            loss = self.compute_loss(pred)
        self.grad_scaler.scale(loss).backward()
        self.optimizer_step()
        if collect_outputs:
            return collect_results(mod, pred, loss, cloned_inputs)
        return loss.item()


def timm_main():
    original_dir = setup_timm_cwd()
    logging.basicConfig(level=logging.WARNING)
    warnings.filterwarnings("ignore")
    main(TimmBenchmarkRunner(), original_dir)


if __name__ == "__main__":
    timm_main()