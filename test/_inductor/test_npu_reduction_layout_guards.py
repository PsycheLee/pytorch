import ast
from pathlib import Path
import sympy
import textwrap
import unittest
from types import SimpleNamespace
from typing import List


REPO_ROOT = Path(__file__).resolve().parents[2]


def load_class_method(file_path, class_name, method_name, global_vars=None):
    source = file_path.read_text(encoding="utf-8")
    module = ast.parse(source)
    for node in module.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for sub_node in node.body:
                if isinstance(sub_node, ast.FunctionDef) and sub_node.name == method_name:
                    namespace = dict(global_vars or {})
                    exec(textwrap.dedent(ast.get_source_segment(source, sub_node)), namespace)
                    return namespace[method_name]
    raise AssertionError(f"Method {class_name}.{method_name} not found in {file_path}")


class TestNPUReductionLayoutGuards(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kernel_analysis_file = REPO_ROOT / "torch_npu" / "_inductor" / "codegen" / "kernel_analysis.py"
        cls.dense_size_list = load_class_method(
            cls.kernel_analysis_file,
            "ReductionAnalysis",
            "dense_size_list",
            {"List": List},
        )
        cls.analyze_reduction_dim = load_class_method(
            cls.kernel_analysis_file,
            "ReductionAnalysis",
            "analyze_reduction_dim",
        )

    def make_reduction_analysis(self):
        x1, y0, r3, r4 = sympy.symbols("x1 y0 r3 r4")
        kernel = SimpleNamespace(
            golden_var_list=(r3, y0, x1, r4),
            parse_golden_from_load_store_index=lambda: [r3, r4, y0, x1],
            get_reduction_layout_var_list=lambda: (r3, r4, y0, x1),
            select_golden_varlist=lambda: None,
        )
        return SimpleNamespace(
            kernel=kernel,
            contiguous_reduction=True,
            numof_reduction_axis=lambda: 2,
        )

    def make_single_reduction_analysis(self):
        x0, r1 = sympy.symbols("x0 r1")
        kernel = SimpleNamespace(
            golden_var_list=(x0, r1),
            parse_golden_from_load_store_index=lambda: [x0],
            select_golden_varlist=lambda: None,
        )
        return SimpleNamespace(
            kernel=kernel,
            contiguous_reduction=False,
            numof_reduction_axis=lambda: 1,
        )

    def test_contiguous_multi_reduction_uses_stride_sorted_dense_layout(self):
        analysis = self.make_reduction_analysis()

        sizes = self.dense_size_list(analysis)

        self.assertEqual(
            sizes,
            ["X1BLOCK_SUB", "Y0BLOCK_SUB", "R4BLOCK_SUB", "R3BLOCK_SUB"],
        )

    def test_contiguous_multi_reduction_dim_points_to_reduction_axis(self):
        analysis = self.make_reduction_analysis()

        sizes = self.dense_size_list(analysis)
        reduced_dim = self.analyze_reduction_dim(analysis)

        self.assertEqual(reduced_dim, 2)
        self.assertTrue(sizes[reduced_dim].startswith("R"))

    def test_single_reduction_falls_back_when_stride_list_has_no_r_axis(self):
        analysis = self.make_single_reduction_analysis()

        reduced_dim = self.analyze_reduction_dim(analysis)

        self.assertEqual(reduced_dim, 0)


if __name__ == "__main__":
    unittest.main()
