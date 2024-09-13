import os
import threading
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.utils.data import Dataset

from torch_npu.testing.testcase import TestCase, run_tests


class RandomDataset(Dataset):
    def __init__(self, size, length):
        self.len = length
        self.data = torch.randn(length, size)

    def __len__(self):
        return self.len
    
    def __getitem__(self, index):
        return self.data[index].clone()


class SimpleModel(nn.Module):
    def __init__(self):
        super(SimpleModel, self).__init__()
        self.fc = nn.Linear(1000, 10)

    def forward(self, x):
        return self.fc(x)


def thread_worker(data, device, results, index):
    for _ in range(50):
        data = data.to(device, non_blocking=True)
        results.append(data)


class TestModel:

    def run(self):
        dist.init_process_group(backend="nccl", rank=0, world_size=1)

        torch.npu.set_device(0)
        device = torch.device(f'npu:{0}')

        dataset = RandomDataset(1000, 1000)

        model = SimpleModel().to(device)
        model.train()
        for epoch in range(1):
            results = [None] * len(dataset)

            threads = []
            batch_size = 64
            for i in range(0, len(dataset), batch_size):
                batch = dataset[i:i + batch_size]
                thread = threading.Thread(target=thread_worker, args=(batch, device, results, i))
                threads.append(thread)
                thread.start()

            for thread in threads:
                thread.join()

            for data in results:
                if data is not None:
                    output = model(data)
                    loss = output.sum()
                    loss.backward()

        dist.destroy_process_group()


class AllocatorMultiThreadProf(TestCase):
    test_model = TestModel()

    def test_allocator_multi_thread_with_call_prof_api(self):
        res = True
        try:
            self.test_model.run()
        except Exception as e:
            res = False
        self.assertEqual(res, True)


if __name__ == "__main__":
    run_tests()