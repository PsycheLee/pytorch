import ast
import os
import unittest

import torch


def _load_wrapper_cuda_namespace():
    repo_root = os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    )
    source_path = os.path.join(repo_root, "torch_npu", "contrib", "transfer_to_npu.py")
    with open(source_path, "r", encoding="utf-8") as source_file:
        tree = ast.parse(source_file.read(), filename=source_path)

    selected_nodes = []
    target_assignments = {"device_kwargs_list"}
    target_functions = {
        "_wrapper_cuda",
        "_replace_cuda_to_npu_in_kwargs",
        "_replace_cuda_to_npu_in_list",
        "_replace_cuda_to_npu_in_dict",
    }
    for node in tree.body:
        if isinstance(node, ast.Assign):
            assignment_targets = {
                target.id for target in node.targets if isinstance(target, ast.Name)
            }
            if assignment_targets & target_assignments:
                selected_nodes.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in target_functions:
            selected_nodes.append(node)

    module = ast.Module(body=selected_nodes, type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {"torch": torch, "wraps": __import__("functools").wraps}
    exec(compile(module, source_path, "exec"), namespace)
    return namespace


class TestTransferToNpuWrapperCuda(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.transfer_to_npu = _load_wrapper_cuda_namespace()

    def test_wrapper_cuda_rewrites_list_device_ids_in_kwargs(self):
        @self.transfer_to_npu["_wrapper_cuda"]
        def mock_function(*args, **kwargs):
            return kwargs

        result = mock_function(device_ids=[0, 1])

        self.assertEqual(result["device_ids"], ["npu:0", "npu:1"])

    def test_wrapper_cuda_rewrites_tuple_device_ids_in_kwargs(self):
        @self.transfer_to_npu["_wrapper_cuda"]
        def mock_function(*args, **kwargs):
            return kwargs

        result = mock_function(device_ids=(0, 1))

        self.assertEqual(result["device_ids"], ("npu:0", "npu:1"))


if __name__ == "__main__":
    unittest.main()
