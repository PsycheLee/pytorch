import os
import tempfile
import time
from unittest.mock import patch

import torch
import torch_npu
from torch_npu.testing.common_utils import SkipIfNotGteCANNVersion
from torch_npu.testing.testcase import TestCase, run_tests


def wait_until(predicate, timeout=5.0, interval=0.01):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return predicate()


class TestAclgraphDfx(TestCase):

    @SkipIfNotGteCANNVersion("8.5.0")
    def test_print_npugraph_tensor(self):
        torch.npu.set_device(0)
        g = torch.npu.NPUGraph()
        x = torch.arange(6, dtype=torch.float32, device='npu').reshape(2, 3)

        with patch("builtins.print") as mock_print:
            with torch.npu.graph(g):
                torch.ops.npu.print_npugraph_tensor("tensor=", x, True)
            g.replay()
            torch.npu.synchronize()
            self.assertTrue(wait_until(lambda: mock_print.call_count > 0))

        printed_messages = [call.args[0] for call in mock_print.call_args_list if call.args]
        self.assertTrue(any("tensor=tensor(" in msg for msg in printed_messages))
        self.assertTrue(any("shape=(2, 3)" in msg for msg in printed_messages))
        self.assertTrue(any("dtype=torch.float32" in msg for msg in printed_messages))

    @SkipIfNotGteCANNVersion("8.5.0")
    def test_save_npugraph_tensor_v2(self):
        torch.npu.set_device(0)
        first_graph = torch.npu.NPUGraph()
        second_graph = torch.npu.NPUGraph()
        x = torch.arange(6, dtype=torch.float32, device='npu').reshape(2, 3)
        device_index = x.device.index

        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = os.path.join(tmpdir, "tensor.pt")
            expected_counter_path = os.path.join(tmpdir, f"tensor_device_{device_index}_0.pt")
            expected_overwrite_path = os.path.join(tmpdir, f"tensor_device_{device_index}.pt")

            with torch.npu.graph(first_graph):
                torch.ops.npu.save_npugraph_tensor_v2(x, save_path)
            first_graph.replay()
            torch.npu.synchronize()
            import pathlib
            print(list(pathlib.Path(tmpdir).glob("*")))
            self.assertTrue(wait_until(lambda: os.path.exists(expected_counter_path)))
            self.assertEqual(torch.load(expected_counter_path), x.cpu())

            with torch.npu.graph(second_graph):
                torch.ops.npu.save_npugraph_tensor_v2(x, save_path, True)
            second_graph.replay()
            torch.npu.synchronize()
            self.assertTrue(wait_until(lambda: os.path.exists(expected_overwrite_path)))
            self.assertEqual(torch.load(expected_overwrite_path), x.cpu())

    @SkipIfNotGteCANNVersion("8.5.0")
    def test_save_npugraph_tensor_v2_tensor_list(self):
        torch.npu.set_device(0)
        g = torch.npu.NPUGraph()
        x = torch.arange(6, dtype=torch.float32, device='npu').reshape(2, 3)
        y = torch.arange(4, dtype=torch.float16, device='npu').reshape(2, 2)
        device_index = x.device.index

        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = os.path.join(tmpdir, "tensor_list.pt")
            expected_path = os.path.join(tmpdir, f"tensor_list_device_{device_index}_0.pt")

            with torch.npu.graph(g):
                torch.ops.npu.save_npugraph_tensor_v2.tensor_list([x, y], save_path)
            g.replay()
            torch.npu.synchronize()
            self.assertTrue(wait_until(lambda: os.path.exists(expected_path)))

            saved = torch.load(expected_path)
            self.assertEqual(len(saved), 2)
            self.assertEqual(saved[0], x.cpu())
            self.assertEqual(saved[1], y.cpu())

    @SkipIfNotGteCANNVersion("8.5.0")
    def test_save_npugraph_tensor_v2_with_torch_compile(self):
        torch.npu.set_device(0)

        class Model(torch.nn.Module):
            def __init__(self, x0_path, x1_path):
                super().__init__()
                self.x0_path = x0_path
                self.x1_path = x1_path

            def forward(self, x0, x1):
                torch_npu.save_npugraph_tensor_v2(x0, self.x0_path)
                torch_npu.save_npugraph_tensor_v2(x1, self.x1_path)
                sq1 = torch.square(x0)
                add1 = torch.add(x1, sq1)
                return add1

        x0 = torch.randn([6, 6], device='npu')
        x1 = torch.randn([6, 6], device='npu')
        expected = torch.add(x1, torch.square(x0))

        with tempfile.TemporaryDirectory() as tmpdir:
            x0_prefix = "x0_device_"
            x1_prefix = "x1_device_"
            x0_path = os.path.join(tmpdir, "x0.pt")
            x1_path = os.path.join(tmpdir, "x1.pt")

            def find_saved_path(prefix):
                matches = [
                    os.path.join(tmpdir, name)
                    for name in os.listdir(tmpdir)
                    if name.startswith(prefix) and name.endswith(".pt")
                ]
                return matches[0] if len(matches) == 1 else None

            model = Model(x0_path, x1_path)
            model = torch.compile(model, backend="npugraph_ex", dynamic=False, fullgraph=True)
            output = model(x0, x1)
            torch.npu.synchronize()

            self.assertEqual(output, expected)
            self.assertTrue(
                wait_until(lambda: find_saved_path(x0_prefix) is not None),
                msg=f"saved files: {os.listdir(tmpdir)}",
            )
            self.assertTrue(
                wait_until(lambda: find_saved_path(x1_prefix) is not None),
                msg=f"saved files: {os.listdir(tmpdir)}",
            )
            self.assertEqual(torch.load(find_saved_path(x0_prefix)), x0.cpu())
            self.assertEqual(torch.load(find_saved_path(x1_prefix)), x1.cpu())

    @SkipIfNotGteCANNVersion("8.5.0")
    def test_print_npugraph_tensor_with_torch_compile(self):
        torch.npu.set_device(0)

        class Model(torch.nn.Module):
            def forward(self, x0, x1):
                torch_npu.print_npugraph_tensor("x0=", x0, True)
                torch_npu.print_npugraph_tensor("x1=", x1, True)
                return torch.add(x1, torch.square(x0))

        x0 = torch.randn([6, 6], device='npu')
        x1 = torch.randn([6, 6], device='npu')
        expected = torch.add(x1, torch.square(x0))

        with patch("builtins.print") as mock_print:
            model = Model()
            model = torch.compile(model, backend="npugraph_ex", dynamic=False, fullgraph=True)
            output = model(x0, x1)
            torch.npu.synchronize()

            self.assertEqual(output, expected)
            self.assertTrue(
                wait_until(lambda: mock_print.call_count >= 2),
                msg=f"print calls: {[call.args for call in mock_print.call_args_list]}",
            )

        printed_messages = [call.args[0] for call in mock_print.call_args_list if call.args]
        self.assertTrue(any("x0=tensor(" in msg for msg in printed_messages))
        self.assertTrue(any("x1=tensor(" in msg for msg in printed_messages))
        self.assertTrue(any("shape=(6, 6)" in msg for msg in printed_messages))
        self.assertTrue(any("dtype=torch.float32" in msg for msg in printed_messages))

    @SkipIfNotGteCANNVersion("8.5.0")
    def test_multiple_print_callbacks_with_torch_compile(self):
        torch.npu.set_device(0)

        class Model(torch.nn.Module):
            def forward(self, x):
                current = x
                for index in range(callback_count):
                    current = torch.add(current, 1)
                    torch_npu.print_npugraph_tensor(f"step_{index}=", current)
                return current

        x = torch.arange(6, dtype=torch.float32, device='npu').reshape(2, 3)
        callback_count = 1000
        expected = x + callback_count

        with patch("builtins.print") as mock_print:
            model = Model()
            model = torch.compile(model, backend="npugraph_ex", dynamic=False, fullgraph=True)
            output = model(x)
            torch.npu.synchronize()

            self.assertEqual(output, expected)
            self.assertTrue(
                wait_until(lambda: mock_print.call_count >= callback_count),
                msg=f"print calls: {[call.args for call in mock_print.call_args_list]}",
            )

        printed_messages = [call.args[0] for call in mock_print.call_args_list if call.args]
        self.assertTrue(any("step_0=tensor(" in msg for msg in printed_messages))
        self.assertTrue(any(f"step_{callback_count - 1}=tensor(" in msg for msg in printed_messages))

    @SkipIfNotGteCANNVersion("8.5.0")
    def test_save_intermediate_tensors_no_oom(self):
        torch.npu.set_device(0)
        graph = torch.npu.NPUGraph()
        replay_count = 2
        step_count = 8
        x = torch.randn([1024, 1024], dtype=torch.float32, device='npu')
        device_index = x.device.index

        expected_intermediates = []
        expected_x = x.cpu()
        for _ in range(step_count):
            expected_x = torch.add(expected_x, 1)
            expected_intermediates.append(expected_x.clone())

        with tempfile.TemporaryDirectory() as tmpdir:
            list_path = os.path.join(tmpdir, "x_list.pt")

            def collect_saved_paths(file_stem):
                prefix = f"{file_stem}_device_{device_index}"
                return sorted(
                    os.path.join(tmpdir, name)
                    for name in os.listdir(tmpdir)
                    if name.startswith(prefix) and name.endswith(".pt")
                )

            torch_npu.save_npugraph_tensor_v2.tensor_list([x, x, x, x], list_path)

            with torch.npu.graph(graph):
                current = x
                for i in range(step_count):
                    current = torch.add(current, 1)
                    torch_npu.save_npugraph_tensor_v2(current, os.path.join(tmpdir, f"step_{i}.pt"))

            for _ in range(replay_count):
                graph.replay()
            torch.npu.synchronize()

            self.assertTrue(
                wait_until(lambda: len(collect_saved_paths("x_list")) == 1),
                msg=f"saved files: {os.listdir(tmpdir)}",
            )
            for i in range(step_count):
                self.assertTrue(
                    wait_until(lambda i=i: len(collect_saved_paths(f"step_{i}")) == 1),
                    msg=f"saved files: {os.listdir(tmpdir)}",
                )

            saved_list = torch.load(collect_saved_paths("x_list")[0])
            self.assertEqual(len(saved_list), 4)
            for saved_tensor in saved_list:
                self.assertEqual(saved_tensor, x.cpu())

            for i, expected in enumerate(expected_intermediates):
                for saved_path in collect_saved_paths(f"step_{i}"):
                    self.assertEqual(torch.load(saved_path), expected)


if __name__ == '__main__':
    run_tests()