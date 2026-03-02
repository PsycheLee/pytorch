#!/usr/bin/env python3
"""
ACLGraph 原生算子测试 — official + aten_composite
（自动生成，不要手动编辑）
由 gen_tests.py 从 aclgraph_ops.yaml 生成。
"""

import gc
import os
import sys
import traceback
import torch
import torch_npu
from torch.testing._internal.common_utils import run_tests, TestCase

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_report import AclgraphTestReport

_report = AclgraphTestReport()


def _npu_op(name):
    """根据算子名获取可调用函数。"""
    if hasattr(torch, name):
        return getattr(torch, name)
    if hasattr(torch.nn.functional, name):
        return getattr(torch.nn.functional, name)
    if hasattr(torch_npu, name):
        return getattr(torch_npu, name)
    if hasattr(torch.ops.aten, name):
        return getattr(torch.ops.aten, name)
    if hasattr(torch.ops.npu, name):
        return getattr(torch.ops.npu, name)
    raise RuntimeError(f"Cannot find op: {name}")


class TestAclgraphNativeOps(TestCase):
    """ACLGraph 原生算子测试（official + aten_composite）"""

    @classmethod
    def tearDownClass(cls):
        super().tearDownClass()
        _report.print_summary()
        _report.export_all()

    def test_aclgraph_aten__adaptive_avg_pool2d_fwd_bwd(self):
        """[graph_capture_bwd] aten::_adaptive_avg_pool2d"""
        op_name = "aten::_adaptive_avg_pool2d"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("_adaptive_avg_pool2d")

            for trial in range(3):
                t_self = torch.randn([1, 3, 32, 32], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, [4] * 2)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, [4] * 2)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, [4] * 2)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten__adaptive_avg_pool3d_fwd_bwd(self):
        """[graph_capture_bwd] aten::_adaptive_avg_pool3d"""
        op_name = "aten::_adaptive_avg_pool3d"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("_adaptive_avg_pool3d")

            for trial in range(3):
                t_self = torch.randn([1, 3, 8, 8, 8], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, [4] * 3)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, [4] * 3)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, [4] * 3)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten__add_relu_Tensor_fwd(self):
        """[graph_capture] aten::_add_relu.Tensor"""
        op_name = "aten::_add_relu.Tensor"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("_add_relu")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                other = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, other, alpha=1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, other, alpha=1)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                other_st = other.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, other_st, alpha=1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten__aminmax_fwd(self):
        """[graph_capture] aten::_aminmax"""
        op_name = "aten::_aminmax"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("_aminmax")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten__aminmax_dim_fwd(self):
        """[graph_capture] aten::_aminmax.dim"""
        op_name = "aten::_aminmax.dim"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("_aminmax")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, 0, False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 0, False)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 0, False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten__fft_r2c_fwd_bwd(self):
        """[graph_capture_bwd] aten::_fft_r2c"""
        op_name = "aten::_fft_r2c"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("_fft_r2c")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, [0], 0, False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, [0], 0, False)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, [0], 0, False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten__linalg_svd_U_fwd_bwd(self):
        """[graph_capture_bwd] aten::_linalg_svd.U"""
        op_name = "aten::_linalg_svd.U"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("_linalg_svd")

            for trial in range(3):
                A = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(A, False, True, driver=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(A, False, True, driver=None)
                torch.npu.synchronize()
                A_st = A.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(A_st, False, True, driver=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if A.grad is not None and A_st.grad is not None:
                    self.assertEqual(A_st.grad.cpu(), A.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten__log_softmax_fwd_bwd(self):
        """[graph_capture_bwd] aten::_log_softmax"""
        op_name = "aten::_log_softmax"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("_log_softmax")

            for trial in range(3):
                t_self = torch.randn([4, 16, 32], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, 0, False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 0, False)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 0, False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten__pdist_forward_fwd_bwd(self):
        """[graph_capture_bwd] aten::_pdist_forward"""
        op_name = "aten::_pdist_forward"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("_pdist_forward")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, 2)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 2)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 2)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten__softmax_fwd_bwd(self):
        """[graph_capture_bwd] aten::_softmax"""
        op_name = "aten::_softmax"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("_softmax")

            for trial in range(3):
                t_self = torch.randn([4, 16, 32], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, 0, False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 0, False)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 0, False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten__prelu_kernel_fwd(self):
        """[graph_capture] aten::_prelu_kernel"""
        op_name = "aten::_prelu_kernel"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("_prelu_kernel")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                weight = torch.randn([1], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, weight)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, weight)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                weight_st = weight.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, weight_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten__unique_fwd(self):
        """[graph_capture] aten::_unique"""
        op_name = "aten::_unique"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("_unique")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, True, False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, True, False)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, True, False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten__unique2_fwd(self):
        """[graph_capture] aten::_unique2"""
        op_name = "aten::_unique2"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("_unique2")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, True, False, False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, True, False, False)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, True, False, False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten__weight_norm_fwd(self):
        """[graph_capture] aten::_weight_norm"""
        op_name = "aten::_weight_norm"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("_weight_norm")

            for trial in range(3):
                v = torch.randn([4, 16], dtype=torch.float16, device="npu")
                g = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(v, g, 0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(v, g, 0)
                torch.npu.synchronize()
                v_st = v.clone()
                g_st = g.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(v_st, g_st, 0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_abs_fwd_bwd(self):
        """[make_graphed] aten::abs"""
        op_name = "aten::abs"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("abs")

            def fn(t_self):
                return op_fn(t_self)

            t_self_s = torch.randn([20, 20], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s,))

            for _ in range(3):
                t_self_data = torch.randn([20, 20], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_acos_fwd_bwd(self):
        """[make_graphed] aten::acos"""
        op_name = "aten::acos"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("acos")

            def fn(t_self):
                return op_fn(t_self)

            t_self_s = torch.randn([20], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s,))

            for _ in range(3):
                t_self_data = torch.randn([20], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_acosh_fwd_bwd(self):
        """[make_graphed] aten::acosh"""
        op_name = "aten::acosh"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("acosh")

            def fn(t_self):
                return op_fn(t_self)

            t_self_s = torch.randn([20], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s,))

            for _ in range(3):
                t_self_data = torch.randn([20], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_adaptive_avg_pool2d_fwd(self):
        """[graph_capture] aten::adaptive_avg_pool2d"""
        op_name = "aten::adaptive_avg_pool2d"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("adaptive_avg_pool2d")

            for trial in range(3):
                t_self = torch.randn([1, 3, 32, 32], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, [4] * 2)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, [4] * 2)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, [4] * 2)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_adaptive_max_pool2d_fwd_bwd(self):
        """[graph_capture_bwd] aten::adaptive_max_pool2d"""
        op_name = "aten::adaptive_max_pool2d"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("adaptive_max_pool2d")

            for trial in range(3):
                t_self = torch.randn([1, 3, 32, 32], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, [4] * 2)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, [4] * 2)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, [4] * 2)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_adaptive_max_pool3d_fwd_bwd(self):
        """[graph_capture_bwd] aten::adaptive_max_pool3d"""
        op_name = "aten::adaptive_max_pool3d"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("adaptive_max_pool3d")

            for trial in range(3):
                t_self = torch.randn([1, 3, 8, 8, 8], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, [4] * 3)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, [4] * 3)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, [4] * 3)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_add_Scalar_fwd_bwd(self):
        """[graph_capture_bwd] aten::add.Scalar"""
        op_name = "aten::add.Scalar"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("add")

            for trial in range(3):
                t_self = torch.randn([5, 1], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, 1, 1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 1, 1)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 1, 1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_add_Tensor_fwd_bwd(self):
        """[graph_capture_bwd] aten::add.Tensor"""
        op_name = "aten::add.Tensor"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("add")

            for trial in range(3):
                t_self = torch.randn([5, 1], dtype=torch.float16, device="npu", requires_grad=True)
                other = torch.randn([5], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, other, alpha=1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, other, alpha=1)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                other_st = other.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, other_st, alpha=1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)
                if other.grad is not None and other_st.grad is not None:
                    self.assertEqual(other_st.grad.cpu(), other.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_addbmm_fwd_bwd(self):
        """[graph_capture_bwd] aten::addbmm"""
        op_name = "aten::addbmm"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("addbmm")

            for trial in range(3):
                t_self = torch.randn([5, 10], dtype=torch.float16, device="npu", requires_grad=True)
                batch1 = torch.randn([5, 5, 5], dtype=torch.float16, device="npu", requires_grad=True)
                batch2 = torch.randn([5, 5, 10], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, batch1, batch2, beta=1, alpha=1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, batch1, batch2, beta=1, alpha=1)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                batch1_st = batch1.clone().requires_grad_(True)
                batch2_st = batch2.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, batch1_st, batch2_st, beta=1, alpha=1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)
                if batch1.grad is not None and batch1_st.grad is not None:
                    self.assertEqual(batch1_st.grad.cpu(), batch1.grad.cpu(), atol=1e-3, rtol=1e-3)
                if batch2.grad is not None and batch2_st.grad is not None:
                    self.assertEqual(batch2_st.grad.cpu(), batch2.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_addcdiv_fwd_bwd(self):
        """[graph_capture_bwd] aten::addcdiv"""
        op_name = "aten::addcdiv"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("addcdiv")

            for trial in range(3):
                t_self = torch.randn([5, 5], dtype=torch.float16, device="npu", requires_grad=True)
                tensor1 = torch.randn([5, 5], dtype=torch.float16, device="npu", requires_grad=True)
                tensor2 = torch.randn([5, 5], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, tensor1, tensor2, value=1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, tensor1, tensor2, value=1)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                tensor1_st = tensor1.clone().requires_grad_(True)
                tensor2_st = tensor2.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, tensor1_st, tensor2_st, value=1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)
                if tensor1.grad is not None and tensor1_st.grad is not None:
                    self.assertEqual(tensor1_st.grad.cpu(), tensor1.grad.cpu(), atol=1e-3, rtol=1e-3)
                if tensor2.grad is not None and tensor2_st.grad is not None:
                    self.assertEqual(tensor2_st.grad.cpu(), tensor2.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_addcmul_fwd_bwd(self):
        """[graph_capture_bwd] aten::addcmul"""
        op_name = "aten::addcmul"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("addcmul")

            for trial in range(3):
                t_self = torch.randn([5, 5], dtype=torch.float16, device="npu", requires_grad=True)
                tensor1 = torch.randn([5, 5], dtype=torch.float16, device="npu", requires_grad=True)
                tensor2 = torch.randn([5, 5], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, tensor1, tensor2, value=1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, tensor1, tensor2, value=1)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                tensor1_st = tensor1.clone().requires_grad_(True)
                tensor2_st = tensor2.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, tensor1_st, tensor2_st, value=1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)
                if tensor1.grad is not None and tensor1_st.grad is not None:
                    self.assertEqual(tensor1_st.grad.cpu(), tensor1.grad.cpu(), atol=1e-3, rtol=1e-3)
                if tensor2.grad is not None and tensor2_st.grad is not None:
                    self.assertEqual(tensor2_st.grad.cpu(), tensor2.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_addmm_fwd_bwd(self):
        """[graph_capture_bwd] aten::addmm"""
        op_name = "aten::addmm"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("addmm")

            for trial in range(3):
                t_self = torch.randn([2, 3], dtype=torch.float16, device="npu", requires_grad=True)
                mat1 = torch.randn([2, 2], dtype=torch.float16, device="npu", requires_grad=True)
                mat2 = torch.randn([2, 3], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, mat1, mat2, beta=1, alpha=1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, mat1, mat2, beta=1, alpha=1)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                mat1_st = mat1.clone().requires_grad_(True)
                mat2_st = mat2.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, mat1_st, mat2_st, beta=1, alpha=1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)
                if mat1.grad is not None and mat1_st.grad is not None:
                    self.assertEqual(mat1_st.grad.cpu(), mat1.grad.cpu(), atol=1e-3, rtol=1e-3)
                if mat2.grad is not None and mat2_st.grad is not None:
                    self.assertEqual(mat2_st.grad.cpu(), mat2.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_addmv_fwd_bwd(self):
        """[graph_capture_bwd] aten::addmv"""
        op_name = "aten::addmv"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("addmv")

            for trial in range(3):
                t_self = torch.randn([5], dtype=torch.float16, device="npu", requires_grad=True)
                mat = torch.randn([5, 10], dtype=torch.float16, device="npu", requires_grad=True)
                vec = torch.randn([10], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, mat, vec, beta=1, alpha=1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, mat, vec, beta=1, alpha=1)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                mat_st = mat.clone().requires_grad_(True)
                vec_st = vec.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, mat_st, vec_st, beta=1, alpha=1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)
                if mat.grad is not None and mat_st.grad is not None:
                    self.assertEqual(mat_st.grad.cpu(), mat.grad.cpu(), atol=1e-3, rtol=1e-3)
                if vec.grad is not None and vec_st.grad is not None:
                    self.assertEqual(vec_st.grad.cpu(), vec.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_addr_fwd_bwd(self):
        """[graph_capture_bwd] aten::addr"""
        op_name = "aten::addr"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("addr")

            for trial in range(3):
                t_self = torch.randn([5, 10], dtype=torch.float16, device="npu", requires_grad=True)
                vec1 = torch.randn([5], dtype=torch.float16, device="npu", requires_grad=True)
                vec2 = torch.randn([10], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, vec1, vec2, beta=1, alpha=1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, vec1, vec2, beta=1, alpha=1)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                vec1_st = vec1.clone().requires_grad_(True)
                vec2_st = vec2.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, vec1_st, vec2_st, beta=1, alpha=1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)
                if vec1.grad is not None and vec1_st.grad is not None:
                    self.assertEqual(vec1_st.grad.cpu(), vec1.grad.cpu(), atol=1e-3, rtol=1e-3)
                if vec2.grad is not None and vec2_st.grad is not None:
                    self.assertEqual(vec2_st.grad.cpu(), vec2.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_all_fwd(self):
        """[graph_capture] aten::all"""
        op_name = "aten::all"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("all")

            for trial in range(3):
                t_self = torch.randn([2], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_all_dim_fwd(self):
        """[graph_capture] aten::all.dim"""
        op_name = "aten::all.dim"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("all")

            for trial in range(3):
                t_self = torch.randn([2], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, 0, False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 0, False)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 0, False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_amax_fwd_bwd(self):
        """[graph_capture_bwd] aten::amax"""
        op_name = "aten::amax"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("amax")

            for trial in range(3):
                t_self = torch.randn([2], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, [], False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, [], False)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, [], False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_amin_fwd_bwd(self):
        """[graph_capture_bwd] aten::amin"""
        op_name = "aten::amin"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("amin")

            for trial in range(3):
                t_self = torch.randn([2], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, [], False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, [], False)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, [], False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_aminmax_fwd(self):
        """[graph_capture] aten::aminmax"""
        op_name = "aten::aminmax"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("aminmax")

            for trial in range(3):
                t_self = torch.randn([5, 5, 5], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, dim=None, keepdim=False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, dim=None, keepdim=False)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, dim=None, keepdim=False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_angle_fwd_bwd(self):
        """[make_graphed] aten::angle"""
        op_name = "aten::angle"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("angle")

            def fn(t_self):
                return op_fn(t_self)

            t_self_s = torch.randn([20, 20], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s,))

            for _ in range(3):
                t_self_data = torch.randn([20, 20], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_any_fwd(self):
        """[graph_capture] aten::any"""
        op_name = "aten::any"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("any")

            for trial in range(3):
                t_self = torch.randn([2], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_any_dim_fwd(self):
        """[graph_capture] aten::any.dim"""
        op_name = "aten::any.dim"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("any")

            for trial in range(3):
                t_self = torch.randn([2], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, 0, False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 0, False)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 0, False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_argmin_fwd(self):
        """[graph_capture] aten::argmin"""
        op_name = "aten::argmin"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("argmin")

            for trial in range(3):
                t_self = torch.randn([2], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, None, False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, None, False)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, None, False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_argsort_fwd(self):
        """[graph_capture] aten::argsort"""
        op_name = "aten::argsort"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("argsort")

            for trial in range(3):
                t_self = torch.randn([8000], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, -1, False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, -1, False)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, -1, False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_argsort_stable_fwd(self):
        """[graph_capture] aten::argsort.stable"""
        op_name = "aten::argsort.stable"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("argsort")

            for trial in range(3):
                t_self = torch.randn([8000], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, stable=False, dim=-1, descending=False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, stable=False, dim=-1, descending=False)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, stable=False, dim=-1, descending=False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_asin_fwd_bwd(self):
        """[make_graphed] aten::asin"""
        op_name = "aten::asin"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("asin")

            def fn(t_self):
                return op_fn(t_self)

            t_self_s = torch.randn([20, 20], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s,))

            for _ in range(3):
                t_self_data = torch.randn([20, 20], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_asinh_fwd_bwd(self):
        """[make_graphed] aten::asinh"""
        op_name = "aten::asinh"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("asinh")

            def fn(t_self):
                return op_fn(t_self)

            t_self_s = torch.randn([20, 20], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s,))

            for _ in range(3):
                t_self_data = torch.randn([20, 20], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_atan_fwd_bwd(self):
        """[make_graphed] aten::atan"""
        op_name = "aten::atan"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("atan")

            def fn(t_self):
                return op_fn(t_self)

            t_self_s = torch.randn([20, 20], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s,))

            for _ in range(3):
                t_self_data = torch.randn([20, 20], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_atan2_fwd_bwd(self):
        """[make_graphed] aten::atan2"""
        op_name = "aten::atan2"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("atan2")

            def fn(t_self, other):
                return op_fn(t_self, other)

            t_self_s = torch.randn([5, 1], dtype=torch.float16, device="npu", requires_grad=True)
            other_s = torch.randn([5], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s, other_s,))

            for _ in range(3):
                t_self_data = torch.randn([5, 1], dtype=torch.float16, device="npu")
                other_data = torch.randn([5], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                other_e = other_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e, other_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                other_g = other_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g, other_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)
                if other_e.grad is not None and other_g.grad is not None:
                    self.assertEqual(other_g.grad.cpu(), other_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            other_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_atanh_fwd_bwd(self):
        """[make_graphed] aten::atanh"""
        op_name = "aten::atanh"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("atanh")

            def fn(t_self):
                return op_fn(t_self)

            t_self_s = torch.randn([20, 20], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s,))

            for _ in range(3):
                t_self_data = torch.randn([20, 20], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_avg_pool2d_fwd_bwd(self):
        """[graph_capture_bwd] aten::avg_pool2d"""
        op_name = "aten::avg_pool2d"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("avg_pool2d")

            for trial in range(3):
                t_self = torch.randn([1, 3, 9, 9], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, 3, 1, 1, False, True, 2)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 3, 1, 1, False, True, 2)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 3, 1, 1, False, True, 2)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_avg_pool3d_fwd_bwd(self):
        """[graph_capture_bwd] aten::avg_pool3d"""
        op_name = "aten::avg_pool3d"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("avg_pool3d")

            for trial in range(3):
                t_self = torch.randn([2, 3, 3, 4, 4], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, [2, 2, 2], [], 0, False, True, None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, [2, 2, 2], [], 0, False, True, None)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, [2, 2, 2], [], 0, False, True, None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_baddbmm_fwd_bwd(self):
        """[graph_capture_bwd] aten::baddbmm"""
        op_name = "aten::baddbmm"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("baddbmm")

            for trial in range(3):
                t_self = torch.randn([5, 5, 10], dtype=torch.float16, device="npu", requires_grad=True)
                batch1 = torch.randn([5, 5, 5], dtype=torch.float16, device="npu", requires_grad=True)
                batch2 = torch.randn([5, 5, 10], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, batch1, batch2, beta=1, alpha=1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, batch1, batch2, beta=1, alpha=1)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                batch1_st = batch1.clone().requires_grad_(True)
                batch2_st = batch2.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, batch1_st, batch2_st, beta=1, alpha=1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)
                if batch1.grad is not None and batch1_st.grad is not None:
                    self.assertEqual(batch1_st.grad.cpu(), batch1.grad.cpu(), atol=1e-3, rtol=1e-3)
                if batch2.grad is not None and batch2_st.grad is not None:
                    self.assertEqual(batch2_st.grad.cpu(), batch2.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_binary_cross_entropy_with_logits_fwd_bwd(self):
        """[graph_capture_bwd] aten::binary_cross_entropy_with_logits"""
        op_name = "aten::binary_cross_entropy_with_logits"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("binary_cross_entropy_with_logits")

            for trial in range(3):
                t_self = torch.randn([1], dtype=torch.float16, device="npu", requires_grad=True)
                target = torch.randn([1], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, target, None, None, 1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, target, None, None, 1)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                target_st = target.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, target_st, None, None, 1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)
                if target.grad is not None and target_st.grad is not None:
                    self.assertEqual(target_st.grad.cpu(), target.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_bincount_fwd(self):
        """[graph_capture] aten::bincount"""
        op_name = "aten::bincount"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("bincount")

            for trial in range(3):
                t_self = torch.randint(0, 10, [5], dtype=torch.int64, device="npu")
                out_e = op_fn(t_self, weights=None, minlength=0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, weights=None, minlength=0)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, weights=None, minlength=0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_bitwise_and_Scalar_fwd(self):
        """[graph_capture] aten::bitwise_and.Scalar"""
        op_name = "aten::bitwise_and.Scalar"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("bitwise_and")

            for trial in range(3):
                t_self = torch.randint(0, 10, [5, 1], dtype=torch.int32, device="npu")
                out_e = op_fn(t_self, 1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 1)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_bitwise_and_Tensor_fwd(self):
        """[graph_capture] aten::bitwise_and.Tensor"""
        op_name = "aten::bitwise_and.Tensor"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("bitwise_and")

            for trial in range(3):
                t_self = torch.randint(0, 10, [5, 1], dtype=torch.int32, device="npu")
                other = torch.randint(0, 10, [5], dtype=torch.int32, device="npu")
                out_e = op_fn(t_self, other)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, other)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                other_st = other.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, other_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_bitwise_not_fwd(self):
        """[graph_capture] aten::bitwise_not"""
        op_name = "aten::bitwise_not"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("bitwise_not")

            for trial in range(3):
                t_self = torch.randint(0, 10, [20], dtype=torch.int32, device="npu")
                out_e = op_fn(t_self)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_bitwise_or_Scalar_fwd(self):
        """[graph_capture] aten::bitwise_or.Scalar"""
        op_name = "aten::bitwise_or.Scalar"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("bitwise_or")

            for trial in range(3):
                t_self = torch.randint(0, 10, [5, 1], dtype=torch.int32, device="npu")
                out_e = op_fn(t_self, 1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 1)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_bitwise_or_Tensor_fwd(self):
        """[graph_capture] aten::bitwise_or.Tensor"""
        op_name = "aten::bitwise_or.Tensor"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("bitwise_or")

            for trial in range(3):
                t_self = torch.randint(0, 10, [5, 1], dtype=torch.int32, device="npu")
                other = torch.randint(0, 10, [5], dtype=torch.int32, device="npu")
                out_e = op_fn(t_self, other)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, other)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                other_st = other.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, other_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_bitwise_xor_Scalar_fwd(self):
        """[graph_capture] aten::bitwise_xor.Scalar"""
        op_name = "aten::bitwise_xor.Scalar"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("bitwise_xor")

            for trial in range(3):
                t_self = torch.randint(0, 10, [5, 1], dtype=torch.int32, device="npu")
                out_e = op_fn(t_self, 1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 1)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_bitwise_xor_Tensor_fwd(self):
        """[graph_capture] aten::bitwise_xor.Tensor"""
        op_name = "aten::bitwise_xor.Tensor"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("bitwise_xor")

            for trial in range(3):
                t_self = torch.randint(0, 10, [5, 1], dtype=torch.int32, device="npu")
                other = torch.randint(0, 10, [5], dtype=torch.int32, device="npu")
                out_e = op_fn(t_self, other)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, other)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                other_st = other.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, other_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_bmm_fwd_bwd(self):
        """[make_graphed] aten::bmm"""
        op_name = "aten::bmm"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("bmm")

            def fn(t_self, mat2):
                return op_fn(t_self, mat2)

            t_self_s = torch.randn([10, 5, 10], dtype=torch.float16, device="npu", requires_grad=True)
            mat2_s = torch.randn([10, 10, 5], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s, mat2_s,))

            for _ in range(3):
                t_self_data = torch.randn([10, 5, 10], dtype=torch.float16, device="npu")
                mat2_data = torch.randn([10, 10, 5], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                mat2_e = mat2_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e, mat2_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                mat2_g = mat2_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g, mat2_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)
                if mat2_e.grad is not None and mat2_g.grad is not None:
                    self.assertEqual(mat2_g.grad.cpu(), mat2_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            mat2_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_bucketize_Scalar_fwd(self):
        """[graph_capture] aten::bucketize.Scalar"""
        op_name = "aten::bucketize.Scalar"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("bucketize")

            for trial in range(3):
                boundaries = torch.randn([5], dtype=torch.float16, device="npu")
                out_e = op_fn(1, boundaries, out_int32=False, right=False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(1, boundaries, out_int32=False, right=False)
                torch.npu.synchronize()
                boundaries_st = boundaries.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(1, boundaries_st, out_int32=False, right=False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_bucketize_Tensor_fwd(self):
        """[graph_capture] aten::bucketize.Tensor"""
        op_name = "aten::bucketize.Tensor"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("bucketize")

            for trial in range(3):
                t_self = torch.randn([5], dtype=torch.float16, device="npu")
                boundaries = torch.randn([5], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, boundaries, out_int32=False, right=False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, boundaries, out_int32=False, right=False)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                boundaries_st = boundaries.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, boundaries_st, out_int32=False, right=False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_cat_fwd_bwd(self):
        """[graph_capture_bwd] aten::cat"""
        op_name = "aten::cat"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("cat")

            for trial in range(3):
                tensors = [torch.randn([5, 5], dtype=torch.float16, device="npu", requires_grad=True), torch.randn([5, 5], dtype=torch.float16, device="npu", requires_grad=True)]
                out_e = op_fn(tensors, dim=-1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(tensors, dim=-1)
                torch.npu.synchronize()
                tensors_st = [t.clone().requires_grad_(True) for t in tensors]
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(tensors_st, dim=-1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_cat_names_fwd_bwd(self):
        """[graph_capture_bwd] aten::cat.names"""
        op_name = "aten::cat.names"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("cat")

            for trial in range(3):
                tensors = [torch.randn([5, 5], dtype=torch.float16, device="npu", requires_grad=True), torch.randn([5, 5], dtype=torch.float16, device="npu", requires_grad=True)]
                out_e = op_fn(tensors, dim=-1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(tensors, dim=-1)
                torch.npu.synchronize()
                tensors_st = [t.clone().requires_grad_(True) for t in tensors]
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(tensors_st, dim=-1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_cdist_fwd_bwd(self):
        """[graph_capture_bwd] aten::cdist"""
        op_name = "aten::cdist"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("cdist")

            for trial in range(3):
                x1 = torch.randn([5, 5, 2], dtype=torch.float16, device="npu", requires_grad=True)
                x2 = torch.randn([5, 6, 2], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(x1, x2, 0.0, 'use_mm_for_euclid_dist')
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x1, x2, 0.0, 'use_mm_for_euclid_dist')
                torch.npu.synchronize()
                x1_st = x1.clone().requires_grad_(True)
                x2_st = x2.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x1_st, x2_st, 0.0, 'use_mm_for_euclid_dist')
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if x1.grad is not None and x1_st.grad is not None:
                    self.assertEqual(x1_st.grad.cpu(), x1.grad.cpu(), atol=1e-3, rtol=1e-3)
                if x2.grad is not None and x2_st.grad is not None:
                    self.assertEqual(x2_st.grad.cpu(), x2.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_ceil_fwd_bwd(self):
        """[make_graphed] aten::ceil"""
        op_name = "aten::ceil"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("ceil")

            def fn(t_self):
                return op_fn(t_self)

            t_self_s = torch.randn([20, 20], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s,))

            for _ in range(3):
                t_self_data = torch.randn([20, 20], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_celu_fwd_bwd(self):
        """[graph_capture_bwd] aten::celu"""
        op_name = "aten::celu"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("celu")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, 1.0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 1.0)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 1.0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_channel_shuffle_fwd(self):
        """[graph_capture] aten::channel_shuffle"""
        op_name = "aten::channel_shuffle"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("channel_shuffle")

            for trial in range(3):
                t_self = torch.randn([1, 4, 4, 4], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, 4)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 4)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 4)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_clamp_fwd_bwd(self):
        """[graph_capture_bwd] aten::clamp"""
        op_name = "aten::clamp"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("clamp")

            for trial in range(3):
                t_self = torch.randn([5, 10, 5], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, min=-1.0, max=1.0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, min=-1.0, max=1.0)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, min=-1.0, max=1.0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_clamp_max_fwd_bwd(self):
        """[graph_capture_bwd] aten::clamp_max"""
        op_name = "aten::clamp_max"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("clamp_max")

            for trial in range(3):
                t_self = torch.randn([5, 1], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, 1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 1)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_clamp_max_Tensor_fwd_bwd(self):
        """[make_graphed] aten::clamp_max.Tensor"""
        op_name = "aten::clamp_max.Tensor"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("clamp_max")

            def fn(t_self, max):
                return op_fn(t_self, max)

            t_self_s = torch.randn([5, 1], dtype=torch.float16, device="npu", requires_grad=True)
            max_s = torch.randn([5], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s, max_s,))

            for _ in range(3):
                t_self_data = torch.randn([5, 1], dtype=torch.float16, device="npu")
                max_data = torch.randn([5], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                max_e = max_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e, max_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                max_g = max_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g, max_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)
                if max_e.grad is not None and max_g.grad is not None:
                    self.assertEqual(max_g.grad.cpu(), max_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            max_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_clamp_min_fwd_bwd(self):
        """[graph_capture_bwd] aten::clamp_min"""
        op_name = "aten::clamp_min"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("clamp_min")

            for trial in range(3):
                t_self = torch.randn([5, 1], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, 1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 1)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_clamp_min_Tensor_fwd_bwd(self):
        """[make_graphed] aten::clamp_min.Tensor"""
        op_name = "aten::clamp_min.Tensor"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("clamp_min")

            def fn(t_self, min):
                return op_fn(t_self, min)

            t_self_s = torch.randn([5, 1], dtype=torch.float16, device="npu", requires_grad=True)
            min_s = torch.randn([5], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s, min_s,))

            for _ in range(3):
                t_self_data = torch.randn([5, 1], dtype=torch.float16, device="npu")
                min_data = torch.randn([5], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                min_e = min_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e, min_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                min_g = min_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g, min_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)
                if min_e.grad is not None and min_g.grad is not None:
                    self.assertEqual(min_g.grad.cpu(), min_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            min_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_complex_fwd_bwd(self):
        """[make_graphed] aten::complex"""
        op_name = "aten::complex"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("complex")

            def fn(real, imag):
                return op_fn(real, imag)

            real_s = torch.randn([5, 1], dtype=torch.float16, device="npu", requires_grad=True)
            imag_s = torch.randn([5], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (real_s, imag_s,))

            for _ in range(3):
                real_data = torch.randn([5, 1], dtype=torch.float16, device="npu")
                imag_data = torch.randn([5], dtype=torch.float16, device="npu")
                real_e = real_data.clone().requires_grad_(True)
                imag_e = imag_data.clone().requires_grad_(True)
                out_e = op_fn(real_e, imag_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                real_g = real_data.clone().requires_grad_(True)
                imag_g = imag_data.clone().requires_grad_(True)
                out_g = graphed_fn(real_g, imag_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if real_e.grad is not None and real_g.grad is not None:
                    self.assertEqual(real_g.grad.cpu(), real_e.grad.cpu(), atol=1e-3, rtol=1e-3)
                if imag_e.grad is not None and imag_g.grad is not None:
                    self.assertEqual(imag_g.grad.cpu(), imag_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            real_s = None
            imag_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_constant_pad_nd_fwd_bwd(self):
        """[graph_capture_bwd] aten::constant_pad_nd"""
        op_name = "aten::constant_pad_nd"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("constant_pad_nd")

            for trial in range(3):
                t_self = torch.randn([1, 3, 3], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, [2, 2], 0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, [2, 2], 0)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, [2, 2], 0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_cos_fwd_bwd(self):
        """[make_graphed] aten::cos"""
        op_name = "aten::cos"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("cos")

            def fn(t_self):
                return op_fn(t_self)

            t_self_s = torch.randn([20], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s,))

            for _ in range(3):
                t_self_data = torch.randn([20], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_cosh_fwd_bwd(self):
        """[make_graphed] aten::cosh"""
        op_name = "aten::cosh"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("cosh")

            def fn(t_self):
                return op_fn(t_self)

            t_self_s = torch.randn([20], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s,))

            for _ in range(3):
                t_self_data = torch.randn([20], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_count_nonzero_fwd(self):
        """[graph_capture] aten::count_nonzero"""
        op_name = "aten::count_nonzero"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("count_nonzero")

            for trial in range(3):
                t_self = torch.randn([2], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, None)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_count_nonzero_dim_IntList_fwd(self):
        """[graph_capture] aten::count_nonzero.dim_IntList"""
        op_name = "aten::count_nonzero.dim_IntList"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("count_nonzero")

            for trial in range(3):
                t_self = torch.randn([2], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, [0])
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, [0])
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, [0])
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_cumsum_fwd_bwd(self):
        """[graph_capture_bwd] aten::cumsum"""
        op_name = "aten::cumsum"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("cumsum")

            for trial in range(3):
                t_self = torch.randn([5, 5, 5], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, 0, dtype=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 0, dtype=None)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 0, dtype=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_div_Scalar_fwd_bwd(self):
        """[graph_capture_bwd] aten::div.Scalar"""
        op_name = "aten::div.Scalar"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("div")

            for trial in range(3):
                t_self = torch.randn([5, 1], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, rounding_mode='floor', other=1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, rounding_mode='floor', other=1)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, rounding_mode='floor', other=1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_div_Scalar_mode_fwd_bwd(self):
        """[graph_capture_bwd] aten::div.Scalar_mode"""
        op_name = "aten::div.Scalar_mode"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("div")

            for trial in range(3):
                t_self = torch.randn([5, 1], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, rounding_mode='floor', other=1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, rounding_mode='floor', other=1)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, rounding_mode='floor', other=1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_div_Tensor_fwd_bwd(self):
        """[make_graphed] aten::div.Tensor"""
        op_name = "aten::div.Tensor"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("div")

            def fn(t_self, other):
                return op_fn(t_self, other)

            t_self_s = torch.randn([5, 1], dtype=torch.float16, device="npu", requires_grad=True)
            other_s = torch.randn([5], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s, other_s,))

            for _ in range(3):
                t_self_data = torch.randn([5, 1], dtype=torch.float16, device="npu")
                other_data = torch.randn([5], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                other_e = other_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e, other_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                other_g = other_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g, other_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)
                if other_e.grad is not None and other_g.grad is not None:
                    self.assertEqual(other_g.grad.cpu(), other_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            other_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_div_Tensor_mode_fwd_bwd(self):
        """[graph_capture_bwd] aten::div.Tensor_mode"""
        op_name = "aten::div.Tensor_mode"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("div")

            for trial in range(3):
                t_self = torch.randn([5, 1], dtype=torch.float16, device="npu", requires_grad=True)
                other = torch.randn([5], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, other, rounding_mode='floor')
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, other, rounding_mode='floor')
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                other_st = other.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, other_st, rounding_mode='floor')
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)
                if other.grad is not None and other_st.grad is not None:
                    self.assertEqual(other_st.grad.cpu(), other.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_dot_fwd_bwd(self):
        """[make_graphed] aten::dot"""
        op_name = "aten::dot"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("dot")

            def fn(t_self, tensor):
                return op_fn(t_self, tensor)

            t_self_s = torch.randn([5], dtype=torch.float16, device="npu", requires_grad=True)
            tensor_s = torch.randn([5], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s, tensor_s,))

            for _ in range(3):
                t_self_data = torch.randn([5], dtype=torch.float16, device="npu")
                tensor_data = torch.randn([5], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                tensor_e = tensor_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e, tensor_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                tensor_g = tensor_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g, tensor_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)
                if tensor_e.grad is not None and tensor_g.grad is not None:
                    self.assertEqual(tensor_g.grad.cpu(), tensor_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            tensor_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_embedding_fwd_bwd(self):
        """[graph_capture_bwd] aten::embedding"""
        op_name = "aten::embedding"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("embedding")

            for trial in range(3):
                weight = torch.randn([32, 16], dtype=torch.float16, device="npu", requires_grad=True)
                indices = torch.randint(0, 10, [4, 16], dtype=torch.int64, device="npu")
                out_e = op_fn(weight, indices, -1, False, False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(weight, indices, -1, False, False)
                torch.npu.synchronize()
                weight_st = weight.clone().requires_grad_(True)
                indices_st = indices.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(weight_st, indices_st, -1, False, False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if weight.grad is not None and weight_st.grad is not None:
                    self.assertEqual(weight_st.grad.cpu(), weight.grad.cpu(), atol=1e-3, rtol=1e-3)
                if indices.grad is not None and indices_st.grad is not None:
                    self.assertEqual(indices_st.grad.cpu(), indices.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_eq_Scalar_fwd(self):
        """[graph_capture] aten::eq.Scalar"""
        op_name = "aten::eq.Scalar"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("eq")

            for trial in range(3):
                t_self = torch.randn([5, 1], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, 1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 1)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_eq_Tensor_fwd(self):
        """[graph_capture] aten::eq.Tensor"""
        op_name = "aten::eq.Tensor"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("eq")

            for trial in range(3):
                t_self = torch.randn([5, 1], dtype=torch.float16, device="npu")
                other = torch.randn([5], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, other)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, other)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                other_st = other.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, other_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_erf_fwd_bwd(self):
        """[make_graphed] aten::erf"""
        op_name = "aten::erf"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("erf")

            def fn(t_self):
                return op_fn(t_self)

            t_self_s = torch.randn([20, 20], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s,))

            for _ in range(3):
                t_self_data = torch.randn([20, 20], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_erfc_fwd_bwd(self):
        """[make_graphed] aten::erfc"""
        op_name = "aten::erfc"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("erfc")

            def fn(t_self):
                return op_fn(t_self)

            t_self_s = torch.randn([20], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s,))

            for _ in range(3):
                t_self_data = torch.randn([20], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_erfinv_fwd_bwd(self):
        """[make_graphed] aten::erfinv"""
        op_name = "aten::erfinv"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("erfinv")

            def fn(t_self):
                return op_fn(t_self)

            t_self_s = torch.randn([20, 20], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s,))

            for _ in range(3):
                t_self_data = torch.randn([20, 20], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_exp_fwd_bwd(self):
        """[make_graphed] aten::exp"""
        op_name = "aten::exp"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("exp")

            def fn(t_self):
                return op_fn(t_self)

            t_self_s = torch.randn([20], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s,))

            for _ in range(3):
                t_self_data = torch.randn([20], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_exp2_fwd_bwd(self):
        """[make_graphed] aten::exp2"""
        op_name = "aten::exp2"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("exp2")

            def fn(t_self):
                return op_fn(t_self)

            t_self_s = torch.randn([20], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s,))

            for _ in range(3):
                t_self_data = torch.randn([20], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_expm1_fwd_bwd(self):
        """[make_graphed] aten::expm1"""
        op_name = "aten::expm1"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("expm1")

            def fn(t_self):
                return op_fn(t_self)

            t_self_s = torch.randn([20, 20], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s,))

            for _ in range(3):
                t_self_data = torch.randn([20, 20], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_fft_fftshift_fwd(self):
        """[graph_capture] aten::fft_fftshift"""
        op_name = "aten::fft_fftshift"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("fft_fftshift")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, None)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_fft_ifftshift_fwd(self):
        """[graph_capture] aten::fft_ifftshift"""
        op_name = "aten::fft_ifftshift"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("fft_ifftshift")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, None)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_flip_fwd_bwd(self):
        """[graph_capture_bwd] aten::flip"""
        op_name = "aten::flip"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("flip")

            for trial in range(3):
                t_self = torch.randn([5, 10, 5], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, dims=[0, 1, 2])
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, dims=[0, 1, 2])
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, dims=[0, 1, 2])
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_floor_fwd_bwd(self):
        """[make_graphed] aten::floor"""
        op_name = "aten::floor"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("floor")

            def fn(t_self):
                return op_fn(t_self)

            t_self_s = torch.randn([20, 20], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s,))

            for _ in range(3):
                t_self_data = torch.randn([20, 20], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_floor_divide_fwd(self):
        """[graph_capture] aten::floor_divide"""
        op_name = "aten::floor_divide"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("floor_divide")

            for trial in range(3):
                t_self = torch.randn([5, 1], dtype=torch.float16, device="npu")
                other = torch.randn([5], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, other)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, other)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                other_st = other.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, other_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_floor_divide_Scalar_fwd(self):
        """[graph_capture] aten::floor_divide.Scalar"""
        op_name = "aten::floor_divide.Scalar"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("floor_divide")

            for trial in range(3):
                t_self = torch.randn([5, 1], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, 1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 1)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_fmod_Scalar_fwd_bwd(self):
        """[graph_capture_bwd] aten::fmod.Scalar"""
        op_name = "aten::fmod.Scalar"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("fmod")

            for trial in range(3):
                t_self = torch.randn([5, 1], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, 1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 1)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_fmod_Tensor_fwd_bwd(self):
        """[make_graphed] aten::fmod.Tensor"""
        op_name = "aten::fmod.Tensor"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("fmod")

            def fn(t_self, other):
                return op_fn(t_self, other)

            t_self_s = torch.randn([5, 1], dtype=torch.float16, device="npu", requires_grad=True)
            other_s = torch.randn([5], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s, other_s,))

            for _ in range(3):
                t_self_data = torch.randn([5, 1], dtype=torch.float16, device="npu")
                other_data = torch.randn([5], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                other_e = other_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e, other_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                other_g = other_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g, other_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)
                if other_e.grad is not None and other_g.grad is not None:
                    self.assertEqual(other_g.grad.cpu(), other_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            other_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_frac_fwd_bwd(self):
        """[make_graphed] aten::frac"""
        op_name = "aten::frac"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("frac")

            def fn(t_self):
                return op_fn(t_self)

            t_self_s = torch.randn([20, 20], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s,))

            for _ in range(3):
                t_self_data = torch.randn([20, 20], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_gather_fwd_bwd(self):
        """[graph_capture_bwd] aten::gather"""
        op_name = "aten::gather"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("gather")

            for trial in range(3):
                t_self = torch.randn([10, 5], dtype=torch.float16, device="npu", requires_grad=True)
                index = torch.randint(0, 10, [5, 5], dtype=torch.int64, device="npu")
                out_e = op_fn(t_self, 0, index, sparse_grad=False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 0, index, sparse_grad=False)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                index_st = index.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 0, index_st, sparse_grad=False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)
                if index.grad is not None and index_st.grad is not None:
                    self.assertEqual(index_st.grad.cpu(), index.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_ge_Scalar_fwd(self):
        """[graph_capture] aten::ge.Scalar"""
        op_name = "aten::ge.Scalar"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("ge")

            for trial in range(3):
                t_self = torch.randn([5, 1], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, 1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 1)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_ge_Tensor_fwd(self):
        """[graph_capture] aten::ge.Tensor"""
        op_name = "aten::ge.Tensor"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("ge")

            for trial in range(3):
                t_self = torch.randn([5, 1], dtype=torch.float16, device="npu")
                other = torch.randn([5], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, other)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, other)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                other_st = other.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, other_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_gelu_fwd_bwd(self):
        """[graph_capture_bwd] aten::gelu"""
        op_name = "aten::gelu"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("gelu")

            for trial in range(3):
                t_self = torch.randn([10, 10], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, approximate='none')
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, approximate='none')
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, approximate='none')
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_glu_fwd_bwd(self):
        """[graph_capture_bwd] aten::glu"""
        op_name = "aten::glu"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("glu")

            for trial in range(3):
                t_self = torch.randn([2], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, 0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 0)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_grid_sampler_2d_fwd_bwd(self):
        """[graph_capture_bwd] aten::grid_sampler_2d"""
        op_name = "aten::grid_sampler_2d"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("grid_sampler_2d")

            for trial in range(3):
                t_input = torch.randn([2, 3, 5, 20], dtype=torch.float16, device="npu", requires_grad=True)
                grid = torch.randn([2, 13, 10, 2], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_input, grid, 0, 0, False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_input, grid, 0, 0, False)
                torch.npu.synchronize()
                t_input_st = t_input.clone().requires_grad_(True)
                grid_st = grid.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_input_st, grid_st, 0, 0, False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_input.grad is not None and t_input_st.grad is not None:
                    self.assertEqual(t_input_st.grad.cpu(), t_input.grad.cpu(), atol=1e-3, rtol=1e-3)
                if grid.grad is not None and grid_st.grad is not None:
                    self.assertEqual(grid_st.grad.cpu(), grid.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_grid_sampler_3d_fwd_bwd(self):
        """[graph_capture_bwd] aten::grid_sampler_3d"""
        op_name = "aten::grid_sampler_3d"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("grid_sampler_3d")

            for trial in range(3):
                t_input = torch.randn([1, 1, 2, 2, 2], dtype=torch.float16, device="npu", requires_grad=True)
                grid = torch.randn([1, 1, 1, 1, 3], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_input, grid, 0, 0, False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_input, grid, 0, 0, False)
                torch.npu.synchronize()
                t_input_st = t_input.clone().requires_grad_(True)
                grid_st = grid.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_input_st, grid_st, 0, 0, False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_input.grad is not None and t_input_st.grad is not None:
                    self.assertEqual(t_input_st.grad.cpu(), t_input.grad.cpu(), atol=1e-3, rtol=1e-3)
                if grid.grad is not None and grid_st.grad is not None:
                    self.assertEqual(grid_st.grad.cpu(), grid.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_gt_Scalar_fwd(self):
        """[graph_capture] aten::gt.Scalar"""
        op_name = "aten::gt.Scalar"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("gt")

            for trial in range(3):
                t_self = torch.randn([5, 1], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, 1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 1)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_gt_Tensor_fwd(self):
        """[graph_capture] aten::gt.Tensor"""
        op_name = "aten::gt.Tensor"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("gt")

            for trial in range(3):
                t_self = torch.randn([5, 1], dtype=torch.float16, device="npu")
                other = torch.randn([5], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, other)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, other)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                other_st = other.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, other_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_hardshrink_fwd_bwd(self):
        """[graph_capture_bwd] aten::hardshrink"""
        op_name = "aten::hardshrink"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("hardshrink")

            for trial in range(3):
                t_self = torch.randn([5, 5], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, lambd=-0.5)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, lambd=-0.5)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, lambd=-0.5)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_hardsigmoid_fwd_bwd(self):
        """[make_graphed] aten::hardsigmoid"""
        op_name = "aten::hardsigmoid"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("hardsigmoid")

            def fn(t_self):
                return op_fn(t_self)

            t_self_s = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s,))

            for _ in range(3):
                t_self_data = torch.randn([4, 16], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_hardswish_fwd_bwd(self):
        """[make_graphed] aten::hardswish"""
        op_name = "aten::hardswish"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("hardswish")

            def fn(t_self):
                return op_fn(t_self)

            t_self_s = torch.randn([10, 10], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s,))

            for _ in range(3):
                t_self_data = torch.randn([10, 10], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_hardtanh_fwd_bwd(self):
        """[graph_capture_bwd] aten::hardtanh"""
        op_name = "aten::hardtanh"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("hardtanh")

            for trial in range(3):
                t_self = torch.randn([5, 5], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, min_val=-0.5, max_val=0.5)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, min_val=-0.5, max_val=0.5)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, min_val=-0.5, max_val=0.5)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_histc_fwd(self):
        """[graph_capture] aten::histc"""
        op_name = "aten::histc"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("histc")

            for trial in range(3):
                t_self = torch.randn([5], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, min=0, max=0, bins=100)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, min=0, max=0, bins=100)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, min=0, max=0, bins=100)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_index_add_fwd_bwd(self):
        """[graph_capture_bwd] aten::index_add"""
        op_name = "aten::index_add"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("index_add")

            for trial in range(3):
                t_self = torch.randn([10, 5], dtype=torch.float16, device="npu", requires_grad=True)
                index = torch.randint(0, 10, [3], dtype=torch.int64, device="npu")
                source = torch.randn([3, 5], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, 0, index, source, alpha=1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 0, index, source, alpha=1)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                index_st = index.clone()
                source_st = source.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 0, index_st, source_st, alpha=1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)
                if index.grad is not None and index_st.grad is not None:
                    self.assertEqual(index_st.grad.cpu(), index.grad.cpu(), atol=1e-3, rtol=1e-3)
                if source.grad is not None and source_st.grad is not None:
                    self.assertEqual(source_st.grad.cpu(), source.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_index_copy_fwd_bwd(self):
        """[graph_capture_bwd] aten::index_copy"""
        op_name = "aten::index_copy"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("index_copy")

            for trial in range(3):
                t_self = torch.randn([10, 5], dtype=torch.float16, device="npu", requires_grad=True)
                index = torch.randint(0, 10, [3], dtype=torch.int64, device="npu")
                source = torch.randn([3, 5], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, 0, index, source)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 0, index, source)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                index_st = index.clone()
                source_st = source.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 0, index_st, source_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)
                if index.grad is not None and index_st.grad is not None:
                    self.assertEqual(index_st.grad.cpu(), index.grad.cpu(), atol=1e-3, rtol=1e-3)
                if source.grad is not None and source_st.grad is not None:
                    self.assertEqual(source_st.grad.cpu(), source.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_index_fill_int_Scalar_fwd_bwd(self):
        """[graph_capture_bwd] aten::index_fill.int_Scalar"""
        op_name = "aten::index_fill.int_Scalar"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("index_fill")

            for trial in range(3):
                t_self = torch.randn([10, 5], dtype=torch.float16, device="npu", requires_grad=True)
                index = torch.randint(0, 10, [3], dtype=torch.int64, device="npu")
                out_e = op_fn(t_self, 0, index, -1.0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 0, index, -1.0)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                index_st = index.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 0, index_st, -1.0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)
                if index.grad is not None and index_st.grad is not None:
                    self.assertEqual(index_st.grad.cpu(), index.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_index_fill_int_Tensor_fwd_bwd(self):
        """[graph_capture_bwd] aten::index_fill.int_Tensor"""
        op_name = "aten::index_fill.int_Tensor"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("index_fill")

            for trial in range(3):
                t_self = torch.randn([10, 5], dtype=torch.float16, device="npu", requires_grad=True)
                index = torch.randint(0, 10, [3], dtype=torch.int64, device="npu")
                value = torch.randn([], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, 0, index, value)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 0, index, value)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                index_st = index.clone()
                value_st = value.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 0, index_st, value_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)
                if index.grad is not None and index_st.grad is not None:
                    self.assertEqual(index_st.grad.cpu(), index.grad.cpu(), atol=1e-3, rtol=1e-3)
                if value.grad is not None and value_st.grad is not None:
                    self.assertEqual(value_st.grad.cpu(), value.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_index_select_fwd_bwd(self):
        """[graph_capture_bwd] aten::index_select"""
        op_name = "aten::index_select"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("index_select")

            for trial in range(3):
                t_self = torch.randn([10, 5], dtype=torch.float16, device="npu", requires_grad=True)
                index = torch.randint(0, 10, [3], dtype=torch.int64, device="npu")
                out_e = op_fn(t_self, 0, index)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 0, index)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                index_st = index.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 0, index_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)
                if index.grad is not None and index_st.grad is not None:
                    self.assertEqual(index_st.grad.cpu(), index.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_inverse_fwd_bwd(self):
        """[make_graphed] aten::inverse"""
        op_name = "aten::inverse"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("inverse")

            def fn(t_self):
                return op_fn(t_self)

            t_self_s = torch.randn([5, 5], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s,))

            for _ in range(3):
                t_self_data = torch.randn([5, 5], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_isclose_fwd(self):
        """[graph_capture] aten::isclose"""
        op_name = "aten::isclose"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("isclose")

            for trial in range(3):
                t_self = torch.randn([5, 1], dtype=torch.float16, device="npu")
                other = torch.randn([5], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, other, 1e-05, 1e-08, False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, other, 1e-05, 1e-08, False)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                other_st = other.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, other_st, 1e-05, 1e-08, False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_isfinite_fwd(self):
        """[graph_capture] aten::isfinite"""
        op_name = "aten::isfinite"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("isfinite")

            for trial in range(3):
                t_self = torch.randn([20], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_isin_Tensor_Scalar_fwd(self):
        """[graph_capture] aten::isin.Tensor_Scalar"""
        op_name = "aten::isin.Tensor_Scalar"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("isin")

            for trial in range(3):
                element = torch.randn([20], dtype=torch.float16, device="npu")
                out_e = op_fn(element, 1, assume_unique=False, invert=False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(element, 1, assume_unique=False, invert=False)
                torch.npu.synchronize()
                element_st = element.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(element_st, 1, assume_unique=False, invert=False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_im2col_fwd_bwd(self):
        """[graph_capture_bwd] aten::im2col"""
        op_name = "aten::im2col"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("im2col")

            for trial in range(3):
                t_self = torch.randn([2, 3, 5, 5], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, 2, 1, 0, 1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 2, 1, 0, 1)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 2, 1, 0, 1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_kthvalue_fwd_bwd(self):
        """[graph_capture_bwd] aten::kthvalue"""
        op_name = "aten::kthvalue"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("kthvalue")

            for trial in range(3):
                t_self = torch.randn([5, 5, 5], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, 2, -1, False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 2, -1, False)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 2, -1, False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_kthvalue_values_fwd_bwd(self):
        """[graph_capture_bwd] aten::kthvalue.values"""
        op_name = "aten::kthvalue.values"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("kthvalue")

            for trial in range(3):
                t_self = torch.randn([5, 5, 5], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, 2, -1, False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 2, -1, False)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 2, -1, False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_l1_loss_fwd_bwd(self):
        """[graph_capture_bwd] aten::l1_loss"""
        op_name = "aten::l1_loss"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("l1_loss")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                target = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, target, 1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, target, 1)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                target_st = target.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, target_st, 1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)
                if target.grad is not None and target_st.grad is not None:
                    self.assertEqual(target_st.grad.cpu(), target.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_le_Scalar_fwd(self):
        """[graph_capture] aten::le.Scalar"""
        op_name = "aten::le.Scalar"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("le")

            for trial in range(3):
                t_self = torch.randn([5, 1], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, 1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 1)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_le_Tensor_fwd(self):
        """[graph_capture] aten::le.Tensor"""
        op_name = "aten::le.Tensor"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("le")

            for trial in range(3):
                t_self = torch.randn([5, 1], dtype=torch.float16, device="npu")
                other = torch.randn([5], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, other)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, other)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                other_st = other.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, other_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_leaky_relu_fwd_bwd(self):
        """[graph_capture_bwd] aten::leaky_relu"""
        op_name = "aten::leaky_relu"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("leaky_relu")

            for trial in range(3):
                t_self = torch.randn([10, 10], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, 0.01)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 0.01)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 0.01)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_lerp_Scalar_fwd_bwd(self):
        """[graph_capture_bwd] aten::lerp.Scalar"""
        op_name = "aten::lerp.Scalar"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("lerp")

            for trial in range(3):
                t_self = torch.randn([5, 5], dtype=torch.float16, device="npu", requires_grad=True)
                end = torch.randn([5, 5], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, end, 0.4)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, end, 0.4)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                end_st = end.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, end_st, 0.4)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)
                if end.grad is not None and end_st.grad is not None:
                    self.assertEqual(end_st.grad.cpu(), end.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_lerp_Tensor_fwd_bwd(self):
        """[make_graphed] aten::lerp.Tensor"""
        op_name = "aten::lerp.Tensor"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("lerp")

            def fn(t_self, end, weight):
                return op_fn(t_self, end, weight)

            t_self_s = torch.randn([5, 5], dtype=torch.float16, device="npu", requires_grad=True)
            end_s = torch.randn([5, 5], dtype=torch.float16, device="npu", requires_grad=True)
            weight_s = torch.randn([5, 5], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s, end_s, weight_s,))

            for _ in range(3):
                t_self_data = torch.randn([5, 5], dtype=torch.float16, device="npu")
                end_data = torch.randn([5, 5], dtype=torch.float16, device="npu")
                weight_data = torch.randn([5, 5], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                end_e = end_data.clone().requires_grad_(True)
                weight_e = weight_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e, end_e, weight_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                end_g = end_data.clone().requires_grad_(True)
                weight_g = weight_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g, end_g, weight_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)
                if end_e.grad is not None and end_g.grad is not None:
                    self.assertEqual(end_g.grad.cpu(), end_e.grad.cpu(), atol=1e-3, rtol=1e-3)
                if weight_e.grad is not None and weight_g.grad is not None:
                    self.assertEqual(weight_g.grad.cpu(), weight_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            end_s = None
            weight_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_linalg_cross_fwd_bwd(self):
        """[graph_capture_bwd] aten::linalg_cross"""
        op_name = "aten::linalg_cross"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("linalg_cross")

            for trial in range(3):
                t_self = torch.randn([5, 3], dtype=torch.float16, device="npu", requires_grad=True)
                other = torch.randn([5, 3], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, other, dim=-1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, other, dim=-1)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                other_st = other.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, other_st, dim=-1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)
                if other.grad is not None and other_st.grad is not None:
                    self.assertEqual(other_st.grad.cpu(), other.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_linalg_qr_fwd_bwd(self):
        """[graph_capture_bwd] aten::linalg_qr"""
        op_name = "aten::linalg_qr"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("linalg_qr")

            for trial in range(3):
                t_self = torch.randn([5, 5], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, 'reduced')
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 'reduced')
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 'reduced')
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_linalg_solve_triangular_fwd_bwd(self):
        """[graph_capture_bwd] aten::linalg_solve_triangular"""
        op_name = "aten::linalg_solve_triangular"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("linalg_solve_triangular")

            for trial in range(3):
                t_self = torch.randn([3, 3], dtype=torch.float16, device="npu", requires_grad=True)
                B = torch.randn([3, 1], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, B, upper=False, left=True, unitriangular=False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, B, upper=False, left=True, unitriangular=False)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                B_st = B.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, B_st, upper=False, left=True, unitriangular=False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)
                if B.grad is not None and B_st.grad is not None:
                    self.assertEqual(B_st.grad.cpu(), B.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_linalg_vector_norm_fwd_bwd(self):
        """[graph_capture_bwd] aten::linalg_vector_norm"""
        op_name = "aten::linalg_vector_norm"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("linalg_vector_norm")

            for trial in range(3):
                t_self = torch.randn([2], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, 2, None, False, dtype=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 2, None, False, dtype=None)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 2, None, False, dtype=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_log_fwd_bwd(self):
        """[make_graphed] aten::log"""
        op_name = "aten::log"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("log")

            def fn(t_self):
                return op_fn(t_self)

            t_self_s = torch.randn([20], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s,))

            for _ in range(3):
                t_self_data = torch.randn([20], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_log10_fwd_bwd(self):
        """[make_graphed] aten::log10"""
        op_name = "aten::log10"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("log10")

            def fn(t_self):
                return op_fn(t_self)

            t_self_s = torch.randn([20], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s,))

            for _ in range(3):
                t_self_data = torch.randn([20], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_log1p_fwd_bwd(self):
        """[make_graphed] aten::log1p"""
        op_name = "aten::log1p"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("log1p")

            def fn(t_self):
                return op_fn(t_self)

            t_self_s = torch.randn([20, 20], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s,))

            for _ in range(3):
                t_self_data = torch.randn([20, 20], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_log2_fwd_bwd(self):
        """[make_graphed] aten::log2"""
        op_name = "aten::log2"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("log2")

            def fn(t_self):
                return op_fn(t_self)

            t_self_s = torch.randn([20], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s,))

            for _ in range(3):
                t_self_data = torch.randn([20], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_log_sigmoid_fwd_bwd(self):
        """[make_graphed] aten::log_sigmoid"""
        op_name = "aten::log_sigmoid"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("log_sigmoid")

            def fn(t_self):
                return op_fn(t_self)

            t_self_s = torch.randn([20], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s,))

            for _ in range(3):
                t_self_data = torch.randn([20], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_log_sigmoid_forward_fwd_bwd(self):
        """[make_graphed] aten::log_sigmoid_forward"""
        op_name = "aten::log_sigmoid_forward"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("log_sigmoid_forward")

            def fn(t_self):
                return op_fn(t_self)

            t_self_s = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s,))

            for _ in range(3):
                t_self_data = torch.randn([4, 16], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_logaddexp_fwd_bwd(self):
        """[make_graphed] aten::logaddexp"""
        op_name = "aten::logaddexp"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("logaddexp")

            def fn(t_self, other):
                return op_fn(t_self, other)

            t_self_s = torch.randn([5, 1], dtype=torch.float16, device="npu", requires_grad=True)
            other_s = torch.randn([5], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s, other_s,))

            for _ in range(3):
                t_self_data = torch.randn([5, 1], dtype=torch.float16, device="npu")
                other_data = torch.randn([5], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                other_e = other_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e, other_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                other_g = other_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g, other_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)
                if other_e.grad is not None and other_g.grad is not None:
                    self.assertEqual(other_g.grad.cpu(), other_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            other_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_logaddexp2_fwd_bwd(self):
        """[make_graphed] aten::logaddexp2"""
        op_name = "aten::logaddexp2"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("logaddexp2")

            def fn(t_self, other):
                return op_fn(t_self, other)

            t_self_s = torch.randn([5, 5], dtype=torch.float16, device="npu", requires_grad=True)
            other_s = torch.randn([5, 5], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s, other_s,))

            for _ in range(3):
                t_self_data = torch.randn([5, 5], dtype=torch.float16, device="npu")
                other_data = torch.randn([5, 5], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                other_e = other_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e, other_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                other_g = other_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g, other_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)
                if other_e.grad is not None and other_g.grad is not None:
                    self.assertEqual(other_g.grad.cpu(), other_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            other_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_logical_and_fwd(self):
        """[graph_capture] aten::logical_and"""
        op_name = "aten::logical_and"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("logical_and")

            for trial in range(3):
                t_self = torch.randn([5, 1], dtype=torch.float16, device="npu")
                other = torch.randn([5], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, other)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, other)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                other_st = other.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, other_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_logical_not_fwd(self):
        """[graph_capture] aten::logical_not"""
        op_name = "aten::logical_not"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("logical_not")

            for trial in range(3):
                t_self = torch.randn([20], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_logical_or_fwd(self):
        """[graph_capture] aten::logical_or"""
        op_name = "aten::logical_or"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("logical_or")

            for trial in range(3):
                t_self = torch.randn([5, 1], dtype=torch.float16, device="npu")
                other = torch.randn([5], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, other)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, other)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                other_st = other.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, other_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_logical_xor_fwd(self):
        """[graph_capture] aten::logical_xor"""
        op_name = "aten::logical_xor"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("logical_xor")

            for trial in range(3):
                t_self = torch.randn([5, 1], dtype=torch.float16, device="npu")
                other = torch.randn([5], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, other)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, other)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                other_st = other.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, other_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_logsumexp_fwd_bwd(self):
        """[graph_capture_bwd] aten::logsumexp"""
        op_name = "aten::logsumexp"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("logsumexp")

            for trial in range(3):
                t_self = torch.randn([5, 5], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, [1], False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, [1], False)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, [1], False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_logsumexp_names_fwd_bwd(self):
        """[graph_capture_bwd] aten::logsumexp.names"""
        op_name = "aten::logsumexp.names"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("logsumexp")

            for trial in range(3):
                t_self = torch.randn([5, 5], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, [1])
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, [1])
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, [1])
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_lstm_cell_fwd(self):
        """[graph_capture] aten::lstm_cell"""
        op_name = "aten::lstm_cell"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("lstm_cell")

            for trial in range(3):
                t_input = torch.randn([4, 16], dtype=torch.float16, device="npu")
                hx = [torch.randn([4, 16], dtype=torch.float16, device="npu"), torch.randn([4, 16], dtype=torch.float16, device="npu")]
                w_ih = torch.randn([4, 16], dtype=torch.float16, device="npu")
                w_hh = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_input, hx, w_ih, w_hh, None, None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_input, hx, w_ih, w_hh, None, None)
                torch.npu.synchronize()
                t_input_st = t_input.clone()
                hx_st = [t.clone() for t in hx]
                w_ih_st = w_ih.clone()
                w_hh_st = w_hh.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_input_st, hx_st, w_ih_st, w_hh_st, None, None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_lt_Scalar_fwd(self):
        """[graph_capture] aten::lt.Scalar"""
        op_name = "aten::lt.Scalar"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("lt")

            for trial in range(3):
                t_self = torch.randn([5, 1], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, 1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 1)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_lt_Tensor_fwd(self):
        """[graph_capture] aten::lt.Tensor"""
        op_name = "aten::lt.Tensor"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("lt")

            for trial in range(3):
                t_self = torch.randn([5, 1], dtype=torch.float16, device="npu")
                other = torch.randn([5], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, other)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, other)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                other_st = other.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, other_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_masked_select_fwd_bwd(self):
        """[make_graphed] aten::masked_select"""
        op_name = "aten::masked_select"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("masked_select")

            def fn(t_self, mask):
                return op_fn(t_self, mask)

            t_self_s = torch.randn([10, 10], dtype=torch.float16, device="npu", requires_grad=True)
            mask_s = torch.randint(0, 2, [10, 10], device="npu").bool()
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s, mask_s,))

            for _ in range(3):
                t_self_data = torch.randn([10, 10], dtype=torch.float16, device="npu")
                mask_data = torch.randint(0, 2, [10, 10], device="npu").bool()
                t_self_e = t_self_data.clone().requires_grad_(True)
                mask_e = mask_data.clone()
                out_e = op_fn(t_self_e, mask_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                mask_g = mask_data.clone()
                out_g = graphed_fn(t_self_g, mask_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)
                if mask_e.grad is not None and mask_g.grad is not None:
                    self.assertEqual(mask_g.grad.cpu(), mask_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            mask_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_max_fwd_bwd(self):
        """[make_graphed] aten::max"""
        op_name = "aten::max"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("max")

            def fn(t_self):
                return op_fn(t_self)

            t_self_s = torch.randn([5, 1], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s,))

            for _ in range(3):
                t_self_data = torch.randn([5, 1], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_max_dim_fwd_bwd(self):
        """[graph_capture_bwd] aten::max.dim"""
        op_name = "aten::max.dim"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("max")

            for trial in range(3):
                t_self = torch.randn([5, 1], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, 0, False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 0, False)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 0, False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_max_dim_max_fwd_bwd(self):
        """[graph_capture_bwd] aten::max.dim_max"""
        op_name = "aten::max.dim_max"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("max")

            for trial in range(3):
                t_self = torch.randn([5, 1], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, 0, False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 0, False)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 0, False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_max_unpool2d_fwd_bwd(self):
        """[graph_capture_bwd] aten::max_unpool2d"""
        op_name = "aten::max_unpool2d"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("max_unpool2d")

            for trial in range(3):
                t_self = torch.randn([1, 2, 1, 3], dtype=torch.float16, device="npu", requires_grad=True)
                indices = torch.randint(0, 10, [1, 2, 1, 3], dtype=torch.int64, device="npu")
                out_e = op_fn(t_self, indices, kernel_size=3, stride=2, padding=0, output_size=[1, 2, 3, 6])
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, indices, kernel_size=3, stride=2, padding=0, output_size=[1, 2, 3, 6])
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                indices_st = indices.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, indices_st, kernel_size=3, stride=2, padding=0, output_size=[1, 2, 3, 6])
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)
                if indices.grad is not None and indices_st.grad is not None:
                    self.assertEqual(indices_st.grad.cpu(), indices.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_max_unpool3d_fwd_bwd(self):
        """[graph_capture_bwd] aten::max_unpool3d"""
        op_name = "aten::max_unpool3d"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("max_unpool3d")

            for trial in range(3):
                t_self = torch.randn([1, 2, 1, 3, 2], dtype=torch.float16, device="npu", requires_grad=True)
                indices = torch.randint(0, 10, [1, 2, 1, 3, 2], dtype=torch.int64, device="npu")
                out_e = op_fn(t_self, indices, kernel_size=3, stride=2, padding=0, output_size=[1, 2, 3, 6, 5])
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, indices, kernel_size=3, stride=2, padding=0, output_size=[1, 2, 3, 6, 5])
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                indices_st = indices.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, indices_st, kernel_size=3, stride=2, padding=0, output_size=[1, 2, 3, 6, 5])
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)
                if indices.grad is not None and indices_st.grad is not None:
                    self.assertEqual(indices_st.grad.cpu(), indices.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_max_pool2d_with_indices_fwd_bwd(self):
        """[graph_capture_bwd] aten::max_pool2d_with_indices"""
        op_name = "aten::max_pool2d_with_indices"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("max_pool2d_with_indices")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, [4] * 2, [], 0, 1, False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, [4] * 2, [], 0, 1, False)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, [4] * 2, [], 0, 1, False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_max_pool3d_with_indices_fwd_bwd(self):
        """[graph_capture_bwd] aten::max_pool3d_with_indices"""
        op_name = "aten::max_pool3d_with_indices"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("max_pool3d_with_indices")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, [4] * 3, [], 0, 1, False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, [4] * 3, [], 0, 1, False)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, [4] * 3, [], 0, 1, False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_maximum_fwd_bwd(self):
        """[make_graphed] aten::maximum"""
        op_name = "aten::maximum"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("maximum")

            def fn(t_self, other):
                return op_fn(t_self, other)

            t_self_s = torch.randn([5, 1], dtype=torch.float16, device="npu", requires_grad=True)
            other_s = torch.randn([5], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s, other_s,))

            for _ in range(3):
                t_self_data = torch.randn([5, 1], dtype=torch.float16, device="npu")
                other_data = torch.randn([5], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                other_e = other_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e, other_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                other_g = other_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g, other_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)
                if other_e.grad is not None and other_g.grad is not None:
                    self.assertEqual(other_g.grad.cpu(), other_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            other_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_mean_fwd_bwd(self):
        """[graph_capture_bwd] aten::mean"""
        op_name = "aten::mean"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("mean")

            for trial in range(3):
                t_self = torch.randn([2], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, dtype=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, dtype=None)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, dtype=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_mean_dim_fwd_bwd(self):
        """[graph_capture_bwd] aten::mean.dim"""
        op_name = "aten::mean.dim"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("mean")

            for trial in range(3):
                t_self = torch.randn([2], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, [0] * 1, False, dtype=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, [0] * 1, False, dtype=None)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, [0] * 1, False, dtype=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_median_fwd_bwd(self):
        """[make_graphed] aten::median"""
        op_name = "aten::median"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("median")

            def fn(t_self):
                return op_fn(t_self)

            t_self_s = torch.randn([2], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s,))

            for _ in range(3):
                t_self_data = torch.randn([2], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_median_dim_fwd_bwd(self):
        """[graph_capture_bwd] aten::median.dim"""
        op_name = "aten::median.dim"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("median")

            for trial in range(3):
                t_self = torch.randn([2], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, 0, False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 0, False)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 0, False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_median_dim_values_fwd_bwd(self):
        """[graph_capture_bwd] aten::median.dim_values"""
        op_name = "aten::median.dim_values"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("median")

            for trial in range(3):
                t_self = torch.randn([2], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, 0, False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 0, False)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 0, False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_min_fwd_bwd(self):
        """[make_graphed] aten::min"""
        op_name = "aten::min"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("min")

            def fn(t_self):
                return op_fn(t_self)

            t_self_s = torch.randn([5, 1], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s,))

            for _ in range(3):
                t_self_data = torch.randn([5, 1], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_min_dim_fwd_bwd(self):
        """[graph_capture_bwd] aten::min.dim"""
        op_name = "aten::min.dim"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("min")

            for trial in range(3):
                t_self = torch.randn([5, 1], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, 0, False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 0, False)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 0, False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_min_dim_min_fwd_bwd(self):
        """[graph_capture_bwd] aten::min.dim_min"""
        op_name = "aten::min.dim_min"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("min")

            for trial in range(3):
                t_self = torch.randn([5, 1], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, 0, False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 0, False)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 0, False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_minimum_fwd_bwd(self):
        """[make_graphed] aten::minimum"""
        op_name = "aten::minimum"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("minimum")

            def fn(t_self, other):
                return op_fn(t_self, other)

            t_self_s = torch.randn([5, 1], dtype=torch.float16, device="npu", requires_grad=True)
            other_s = torch.randn([5], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s, other_s,))

            for _ in range(3):
                t_self_data = torch.randn([5, 1], dtype=torch.float16, device="npu")
                other_data = torch.randn([5], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                other_e = other_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e, other_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                other_g = other_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g, other_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)
                if other_e.grad is not None and other_g.grad is not None:
                    self.assertEqual(other_g.grad.cpu(), other_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            other_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_mish_fwd_bwd(self):
        """[make_graphed] aten::mish"""
        op_name = "aten::mish"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("mish")

            def fn(t_self):
                return op_fn(t_self)

            t_self_s = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s,))

            for _ in range(3):
                t_self_data = torch.randn([4, 16], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_mm_fwd_bwd(self):
        """[make_graphed] aten::mm"""
        op_name = "aten::mm"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("mm")

            def fn(t_self, mat2):
                return op_fn(t_self, mat2)

            t_self_s = torch.randn([5, 10], dtype=torch.float16, device="npu", requires_grad=True)
            mat2_s = torch.randn([10, 5], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s, mat2_s,))

            for _ in range(3):
                t_self_data = torch.randn([5, 10], dtype=torch.float16, device="npu")
                mat2_data = torch.randn([10, 5], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                mat2_e = mat2_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e, mat2_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                mat2_g = mat2_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g, mat2_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)
                if mat2_e.grad is not None and mat2_g.grad is not None:
                    self.assertEqual(mat2_g.grad.cpu(), mat2_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            mat2_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_mse_loss_fwd_bwd(self):
        """[graph_capture_bwd] aten::mse_loss"""
        op_name = "aten::mse_loss"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("mse_loss")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                target = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, target, 1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, target, 1)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                target_st = target.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, target_st, 1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)
                if target.grad is not None and target_st.grad is not None:
                    self.assertEqual(target_st.grad.cpu(), target.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_mul_Scalar_fwd_bwd(self):
        """[graph_capture_bwd] aten::mul.Scalar"""
        op_name = "aten::mul.Scalar"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("mul")

            for trial in range(3):
                t_self = torch.randn([5, 1], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, 1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 1)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_mul_Tensor_fwd_bwd(self):
        """[make_graphed] aten::mul.Tensor"""
        op_name = "aten::mul.Tensor"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("mul")

            def fn(t_self, other):
                return op_fn(t_self, other)

            t_self_s = torch.randn([5, 1], dtype=torch.float16, device="npu", requires_grad=True)
            other_s = torch.randn([5], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s, other_s,))

            for _ in range(3):
                t_self_data = torch.randn([5, 1], dtype=torch.float16, device="npu")
                other_data = torch.randn([5], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                other_e = other_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e, other_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                other_g = other_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g, other_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)
                if other_e.grad is not None and other_g.grad is not None:
                    self.assertEqual(other_g.grad.cpu(), other_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            other_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_mv_fwd_bwd(self):
        """[make_graphed] aten::mv"""
        op_name = "aten::mv"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("mv")

            def fn(t_self, vec):
                return op_fn(t_self, vec)

            t_self_s = torch.randn([5, 10], dtype=torch.float16, device="npu", requires_grad=True)
            vec_s = torch.randn([10], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s, vec_s,))

            for _ in range(3):
                t_self_data = torch.randn([5, 10], dtype=torch.float16, device="npu")
                vec_data = torch.randn([10], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                vec_e = vec_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e, vec_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                vec_g = vec_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g, vec_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)
                if vec_e.grad is not None and vec_g.grad is not None:
                    self.assertEqual(vec_g.grad.cpu(), vec_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            vec_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_nan_to_num_fwd_bwd(self):
        """[graph_capture_bwd] aten::nan_to_num"""
        op_name = "aten::nan_to_num"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("nan_to_num")

            for trial in range(3):
                t_self = torch.randn([20], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, None, None, None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, None, None, None)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, None, None, None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_nanmedian_fwd_bwd(self):
        """[make_graphed] aten::nanmedian"""
        op_name = "aten::nanmedian"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("nanmedian")

            def fn(t_self):
                return op_fn(t_self)

            t_self_s = torch.randn([2], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s,))

            for _ in range(3):
                t_self_data = torch.randn([2], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_nanmedian_dim_fwd_bwd(self):
        """[graph_capture_bwd] aten::nanmedian.dim"""
        op_name = "aten::nanmedian.dim"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("nanmedian")

            for trial in range(3):
                t_self = torch.randn([2], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, 0, False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 0, False)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 0, False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_nansum_fwd_bwd(self):
        """[graph_capture_bwd] aten::nansum"""
        op_name = "aten::nansum"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("nansum")

            for trial in range(3):
                t_self = torch.randn([2], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, [0] * 1, False, dtype=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, [0] * 1, False, dtype=None)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, [0] * 1, False, dtype=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_native_batch_norm_fwd_bwd(self):
        """[graph_capture_bwd] aten::native_batch_norm"""
        op_name = "aten::native_batch_norm"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("native_batch_norm")

            for trial in range(3):
                t_input = torch.randn([5, 5, 5], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_input, training=True, weight=None, bias=None, running_mean=None, running_var=None, momentum=0.5, eps=0.6)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_input, training=True, weight=None, bias=None, running_mean=None, running_var=None, momentum=0.5, eps=0.6)
                torch.npu.synchronize()
                t_input_st = t_input.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_input_st, training=True, weight=None, bias=None, running_mean=None, running_var=None, momentum=0.5, eps=0.6)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_input.grad is not None and t_input_st.grad is not None:
                    self.assertEqual(t_input_st.grad.cpu(), t_input.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_native_dropout_fwd_bwd(self):
        """[graph_capture_bwd] aten::native_dropout"""
        op_name = "aten::native_dropout"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("native_dropout")

            for trial in range(3):
                t_input = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_input, p=0.5, train=False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_input, p=0.5, train=False)
                torch.npu.synchronize()
                t_input_st = t_input.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_input_st, p=0.5, train=False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_input.grad is not None and t_input_st.grad is not None:
                    self.assertEqual(t_input_st.grad.cpu(), t_input.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_native_group_norm_fwd(self):
        """[graph_capture] aten::native_group_norm"""
        op_name = "aten::native_group_norm"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("native_group_norm")

            for trial in range(3):
                t_input = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_input, N=4, C=16, HxW=1, group=4, eps=1e-05, weight=None, bias=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_input, N=4, C=16, HxW=1, group=4, eps=1e-05, weight=None, bias=None)
                torch.npu.synchronize()
                t_input_st = t_input.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_input_st, N=4, C=16, HxW=1, group=4, eps=1e-05, weight=None, bias=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_native_layer_norm_fwd_bwd(self):
        """[graph_capture_bwd] aten::native_layer_norm"""
        op_name = "aten::native_layer_norm"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("native_layer_norm")

            for trial in range(3):
                t_input = torch.randn([1, 2, 3], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_input, [1, 2, 3], None, None, 0.5)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_input, [1, 2, 3], None, None, 0.5)
                torch.npu.synchronize()
                t_input_st = t_input.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_input_st, [1, 2, 3], None, None, 0.5)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_input.grad is not None and t_input_st.grad is not None:
                    self.assertEqual(t_input_st.grad.cpu(), t_input.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_ne_Scalar_fwd(self):
        """[graph_capture] aten::ne.Scalar"""
        op_name = "aten::ne.Scalar"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("ne")

            for trial in range(3):
                t_self = torch.randn([5, 1], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, 1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 1)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_ne_Tensor_fwd(self):
        """[graph_capture] aten::ne.Tensor"""
        op_name = "aten::ne.Tensor"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("ne")

            for trial in range(3):
                t_self = torch.randn([5, 1], dtype=torch.float16, device="npu")
                other = torch.randn([5], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, other)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, other)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                other_st = other.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, other_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_neg_fwd_bwd(self):
        """[make_graphed] aten::neg"""
        op_name = "aten::neg"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("neg")

            def fn(t_self):
                return op_fn(t_self)

            t_self_s = torch.randn([20, 20], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s,))

            for _ in range(3):
                t_self_data = torch.randn([20, 20], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_nonzero_fwd(self):
        """[graph_capture] aten::nonzero"""
        op_name = "aten::nonzero"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("nonzero")

            for trial in range(3):
                t_self = torch.randn([5], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, as_tuple=False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, as_tuple=False)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, as_tuple=False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_norm_ScalarOpt_dtype_fwd_bwd(self):
        """[graph_capture_bwd] aten::norm.ScalarOpt_dtype"""
        op_name = "aten::norm.ScalarOpt_dtype"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("norm")

            for trial in range(3):
                t_self = torch.randn([5, 5], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_normal_Tensor_float_fwd_bwd(self):
        """[graph_capture_bwd] aten::normal.Tensor_float"""
        op_name = "aten::normal.Tensor_float"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("normal")

            for trial in range(3):
                mean = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(mean, 1, generator=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(mean, 1, generator=None)
                torch.npu.synchronize()
                mean_st = mean.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(mean_st, 1, generator=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if mean.grad is not None and mean_st.grad is not None:
                    self.assertEqual(mean_st.grad.cpu(), mean.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_one_hot_fwd(self):
        """[graph_capture] aten::one_hot"""
        op_name = "aten::one_hot"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("one_hot")

            for trial in range(3):
                t_self = torch.randint(0, 10, [4], dtype=torch.int64, device="npu")
                out_e = op_fn(t_self, num_classes=10)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, num_classes=10)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, num_classes=10)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_pdist_fwd(self):
        """[graph_capture] aten::pdist"""
        op_name = "aten::pdist"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("pdist")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, 2)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 2)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 2)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_pow_Scalar_fwd_bwd(self):
        """[graph_capture_bwd] aten::pow.Scalar"""
        op_name = "aten::pow.Scalar"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("pow")

            for trial in range(3):
                exponent = torch.randn([5, 1], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(1, exponent)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(1, exponent)
                torch.npu.synchronize()
                exponent_st = exponent.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(1, exponent_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if exponent.grad is not None and exponent_st.grad is not None:
                    self.assertEqual(exponent_st.grad.cpu(), exponent.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_pow_Tensor_Scalar_fwd_bwd(self):
        """[graph_capture_bwd] aten::pow.Tensor_Scalar"""
        op_name = "aten::pow.Tensor_Scalar"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("pow")

            for trial in range(3):
                t_self = torch.randn([5, 1], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, 1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 1)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_pow_Tensor_Tensor_fwd_bwd(self):
        """[make_graphed] aten::pow.Tensor_Tensor"""
        op_name = "aten::pow.Tensor_Tensor"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("pow")

            def fn(t_self, exponent):
                return op_fn(t_self, exponent)

            t_self_s = torch.rand([5, 1], dtype=torch.float16, device="npu", requires_grad=True)
            exponent_s = torch.randn([5], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s, exponent_s,))

            for _ in range(3):
                t_self_data = torch.rand([5, 1], dtype=torch.float16, device="npu")
                exponent_data = torch.randn([5], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                exponent_e = exponent_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e, exponent_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                exponent_g = exponent_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g, exponent_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)
                if exponent_e.grad is not None and exponent_g.grad is not None:
                    self.assertEqual(exponent_g.grad.cpu(), exponent_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            exponent_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_polar_fwd_bwd(self):
        """[make_graphed] aten::polar"""
        op_name = "aten::polar"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("polar")

            def fn(abs, angle):
                return op_fn(abs, angle)

            abs_s = torch.randn([5, 1], dtype=torch.float16, device="npu", requires_grad=True)
            angle_s = torch.randn([5], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (abs_s, angle_s,))

            for _ in range(3):
                abs_data = torch.randn([5, 1], dtype=torch.float16, device="npu")
                angle_data = torch.randn([5], dtype=torch.float16, device="npu")
                abs_e = abs_data.clone().requires_grad_(True)
                angle_e = angle_data.clone().requires_grad_(True)
                out_e = op_fn(abs_e, angle_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                abs_g = abs_data.clone().requires_grad_(True)
                angle_g = angle_data.clone().requires_grad_(True)
                out_g = graphed_fn(abs_g, angle_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if abs_e.grad is not None and abs_g.grad is not None:
                    self.assertEqual(abs_g.grad.cpu(), abs_e.grad.cpu(), atol=1e-3, rtol=1e-3)
                if angle_e.grad is not None and angle_g.grad is not None:
                    self.assertEqual(angle_g.grad.cpu(), angle_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            abs_s = None
            angle_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_prod_fwd_bwd(self):
        """[graph_capture_bwd] aten::prod"""
        op_name = "aten::prod"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("prod")

            for trial in range(3):
                t_self = torch.randn([5, 5, 5], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, dtype=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, dtype=None)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, dtype=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_prod_dim_int_fwd_bwd(self):
        """[graph_capture_bwd] aten::prod.dim_int"""
        op_name = "aten::prod.dim_int"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("prod")

            for trial in range(3):
                t_self = torch.randn([5, 5, 5], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, 0, False, dtype=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 0, False, dtype=None)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 0, False, dtype=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_reciprocal_fwd_bwd(self):
        """[make_graphed] aten::reciprocal"""
        op_name = "aten::reciprocal"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("reciprocal")

            def fn(t_self):
                return op_fn(t_self)

            t_self_s = torch.randn([20], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s,))

            for _ in range(3):
                t_self_data = torch.randn([20], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_reflection_pad1d_fwd_bwd(self):
        """[graph_capture_bwd] aten::reflection_pad1d"""
        op_name = "aten::reflection_pad1d"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("reflection_pad1d")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, [4] * 2)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, [4] * 2)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, [4] * 2)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_reflection_pad2d_fwd_bwd(self):
        """[graph_capture_bwd] aten::reflection_pad2d"""
        op_name = "aten::reflection_pad2d"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("reflection_pad2d")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, [4] * 4)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, [4] * 4)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, [4] * 4)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_reflection_pad3d_fwd_bwd(self):
        """[graph_capture_bwd] aten::reflection_pad3d"""
        op_name = "aten::reflection_pad3d"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("reflection_pad3d")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, [4] * 6)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, [4] * 6)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, [4] * 6)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_relu_fwd_bwd(self):
        """[make_graphed] aten::relu"""
        op_name = "aten::relu"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("relu")

            def fn(t_self):
                return op_fn(t_self)

            t_self_s = torch.randn([5], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s,))

            for _ in range(3):
                t_self_data = torch.randn([5], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_remainder_Scalar_fwd_bwd(self):
        """[graph_capture_bwd] aten::remainder.Scalar"""
        op_name = "aten::remainder.Scalar"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("remainder")

            for trial in range(3):
                t_self = torch.randn([5, 1], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, 1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 1)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_remainder_Scalar_Tensor_fwd(self):
        """[graph_capture] aten::remainder.Scalar_Tensor"""
        op_name = "aten::remainder.Scalar_Tensor"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("remainder")

            for trial in range(3):
                other = torch.randn([5, 1], dtype=torch.float16, device="npu")
                out_e = op_fn(1, other)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(1, other)
                torch.npu.synchronize()
                other_st = other.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(1, other_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_remainder_Tensor_fwd_bwd(self):
        """[make_graphed] aten::remainder.Tensor"""
        op_name = "aten::remainder.Tensor"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("remainder")

            def fn(t_self, other):
                return op_fn(t_self, other)

            t_self_s = torch.randn([5, 1], dtype=torch.float16, device="npu", requires_grad=True)
            other_s = torch.randn([5], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s, other_s,))

            for _ in range(3):
                t_self_data = torch.randn([5, 1], dtype=torch.float16, device="npu")
                other_data = torch.randn([5], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                other_e = other_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e, other_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                other_g = other_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g, other_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)
                if other_e.grad is not None and other_g.grad is not None:
                    self.assertEqual(other_g.grad.cpu(), other_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            other_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_renorm_fwd_bwd(self):
        """[graph_capture_bwd] aten::renorm"""
        op_name = "aten::renorm"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("renorm")

            for trial in range(3):
                t_self = torch.randn([5, 5, 5], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, 2, 1, 0.5)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 2, 1, 0.5)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 2, 1, 0.5)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_replication_pad1d_fwd_bwd(self):
        """[graph_capture_bwd] aten::replication_pad1d"""
        op_name = "aten::replication_pad1d"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("replication_pad1d")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, [4] * 2)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, [4] * 2)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, [4] * 2)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_replication_pad2d_fwd_bwd(self):
        """[graph_capture_bwd] aten::replication_pad2d"""
        op_name = "aten::replication_pad2d"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("replication_pad2d")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, [4] * 4)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, [4] * 4)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, [4] * 4)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_replication_pad3d_fwd_bwd(self):
        """[graph_capture_bwd] aten::replication_pad3d"""
        op_name = "aten::replication_pad3d"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("replication_pad3d")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, [4] * 6)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, [4] * 6)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, [4] * 6)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_roll_fwd_bwd(self):
        """[graph_capture_bwd] aten::roll"""
        op_name = "aten::roll"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("roll")

            for trial in range(3):
                t_self = torch.randn([5, 5, 5], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, 0, 0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 0, 0)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 0, 0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_round_fwd_bwd(self):
        """[make_graphed] aten::round"""
        op_name = "aten::round"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("round")

            def fn(t_self):
                return op_fn(t_self)

            t_self_s = torch.randn([20], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s,))

            for _ in range(3):
                t_self_data = torch.randn([20], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_round_decimals_fwd_bwd(self):
        """[graph_capture_bwd] aten::round.decimals"""
        op_name = "aten::round.decimals"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("round")

            for trial in range(3):
                t_self = torch.randn([20], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, decimals=0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, decimals=0)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, decimals=0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_rrelu_with_noise_fwd(self):
        """[graph_capture] aten::rrelu_with_noise"""
        op_name = "aten::rrelu_with_noise"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("rrelu_with_noise")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                noise = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, noise, 0.125, 0.3333333333333333, False, None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, noise, 0.125, 0.3333333333333333, False, None)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                noise_st = noise.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, noise_st, 0.125, 0.3333333333333333, False, None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_rsqrt_fwd_bwd(self):
        """[make_graphed] aten::rsqrt"""
        op_name = "aten::rsqrt"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("rsqrt")

            def fn(t_self):
                return op_fn(t_self)

            t_self_s = torch.randn([20], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s,))

            for _ in range(3):
                t_self_data = torch.randn([20], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_rsub_Scalar_fwd_bwd(self):
        """[graph_capture_bwd] aten::rsub.Scalar"""
        op_name = "aten::rsub.Scalar"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("rsub")

            for trial in range(3):
                t_self = torch.randn([5, 1], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, 1, 1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 1, 1)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 1, 1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_rsub_Tensor_fwd_bwd(self):
        """[graph_capture_bwd] aten::rsub.Tensor"""
        op_name = "aten::rsub.Tensor"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("rsub")

            for trial in range(3):
                t_self = torch.randn([5, 1], dtype=torch.float16, device="npu", requires_grad=True)
                other = torch.randn([5], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, other, alpha=1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, other, alpha=1)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                other_st = other.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, other_st, alpha=1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)
                if other.grad is not None and other_st.grad is not None:
                    self.assertEqual(other_st.grad.cpu(), other.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_scaled_dot_product_attention_fwd(self):
        """[graph_capture] aten::scaled_dot_product_attention"""
        op_name = "aten::scaled_dot_product_attention"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("scaled_dot_product_attention")

            for trial in range(3):
                query = torch.randn([4, 16], dtype=torch.float16, device="npu")
                key = torch.randn([4, 16], dtype=torch.float16, device="npu")
                value = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(query, key, value, None, 0.0, False, scale=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(query, key, value, None, 0.0, False, scale=None)
                torch.npu.synchronize()
                query_st = query.clone()
                key_st = key.clone()
                value_st = value.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(query_st, key_st, value_st, None, 0.0, False, scale=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_scaled_dot_product_attention_fwd(self):
        """[graph_capture] aten::scaled_dot_product_attention"""
        op_name = "aten::scaled_dot_product_attention"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("scaled_dot_product_attention")

            for trial in range(3):
                query = torch.randn([4, 16], dtype=torch.float16, device="npu")
                key = torch.randn([4, 16], dtype=torch.float16, device="npu")
                value = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(query, key, value, None, 0.0, False, scale=None, enable_gqa=False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(query, key, value, None, 0.0, False, scale=None, enable_gqa=False)
                torch.npu.synchronize()
                query_st = query.clone()
                key_st = key.clone()
                value_st = value.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(query_st, key_st, value_st, None, 0.0, False, scale=None, enable_gqa=False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_scatter_add_fwd_bwd(self):
        """[graph_capture_bwd] aten::scatter_add"""
        op_name = "aten::scatter_add"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("scatter_add")

            for trial in range(3):
                t_self = torch.randn([10, 5], dtype=torch.float16, device="npu", requires_grad=True)
                index = torch.randint(0, 10, [5, 5], dtype=torch.int64, device="npu")
                src = torch.randn([5, 5], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, 0, index, src)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 0, index, src)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                index_st = index.clone()
                src_st = src.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 0, index_st, src_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)
                if index.grad is not None and index_st.grad is not None:
                    self.assertEqual(index_st.grad.cpu(), index.grad.cpu(), atol=1e-3, rtol=1e-3)
                if src.grad is not None and src_st.grad is not None:
                    self.assertEqual(src_st.grad.cpu(), src.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_searchsorted_Scalar_fwd(self):
        """[graph_capture] aten::searchsorted.Scalar"""
        op_name = "aten::searchsorted.Scalar"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("searchsorted")

            for trial in range(3):
                sorted_sequence = torch.randn([10], dtype=torch.float16, device="npu")
                out_e = op_fn(sorted_sequence, 1, out_int32=False, right=False, side=None, sorter=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(sorted_sequence, 1, out_int32=False, right=False, side=None, sorter=None)
                torch.npu.synchronize()
                sorted_sequence_st = sorted_sequence.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(sorted_sequence_st, 1, out_int32=False, right=False, side=None, sorter=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_searchsorted_Tensor_fwd(self):
        """[graph_capture] aten::searchsorted.Tensor"""
        op_name = "aten::searchsorted.Tensor"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("searchsorted")

            for trial in range(3):
                sorted_sequence = torch.randn([10], dtype=torch.float16, device="npu")
                t_self = torch.randn([10], dtype=torch.float16, device="npu")
                out_e = op_fn(sorted_sequence, t_self, out_int32=False, right=False, side=None, sorter=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(sorted_sequence, t_self, out_int32=False, right=False, side=None, sorter=None)
                torch.npu.synchronize()
                sorted_sequence_st = sorted_sequence.clone()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(sorted_sequence_st, t_self_st, out_int32=False, right=False, side=None, sorter=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_sgn_fwd_bwd(self):
        """[make_graphed] aten::sgn"""
        op_name = "aten::sgn"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("sgn")

            def fn(t_self):
                return op_fn(t_self)

            t_self_s = torch.randn([20, 20], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s,))

            for _ in range(3):
                t_self_data = torch.randn([20, 20], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_sigmoid_fwd_bwd(self):
        """[make_graphed] aten::sigmoid"""
        op_name = "aten::sigmoid"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("sigmoid")

            def fn(t_self):
                return op_fn(t_self)

            t_self_s = torch.randn([20], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s,))

            for _ in range(3):
                t_self_data = torch.randn([20], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_sign_fwd_bwd(self):
        """[make_graphed] aten::sign"""
        op_name = "aten::sign"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("sign")

            def fn(t_self):
                return op_fn(t_self)

            t_self_s = torch.randn([20, 20], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s,))

            for _ in range(3):
                t_self_data = torch.randn([20, 20], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_silu_fwd_bwd(self):
        """[make_graphed] aten::silu"""
        op_name = "aten::silu"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("silu")

            def fn(t_self):
                return op_fn(t_self)

            t_self_s = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s,))

            for _ in range(3):
                t_self_data = torch.randn([4, 16], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_sin_fwd_bwd(self):
        """[make_graphed] aten::sin"""
        op_name = "aten::sin"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("sin")

            def fn(t_self):
                return op_fn(t_self)

            t_self_s = torch.randn([20, 20], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s,))

            for _ in range(3):
                t_self_data = torch.randn([20, 20], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_sinc_fwd_bwd(self):
        """[make_graphed] aten::sinc"""
        op_name = "aten::sinc"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("sinc")

            def fn(t_self):
                return op_fn(t_self)

            t_self_s = torch.randn([20], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s,))

            for _ in range(3):
                t_self_data = torch.randn([20], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_sinh_fwd_bwd(self):
        """[make_graphed] aten::sinh"""
        op_name = "aten::sinh"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("sinh")

            def fn(t_self):
                return op_fn(t_self)

            t_self_s = torch.randn([20, 20], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s,))

            for _ in range(3):
                t_self_data = torch.randn([20, 20], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_slogdet_fwd(self):
        """[graph_capture] aten::slogdet"""
        op_name = "aten::slogdet"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("slogdet")

            for trial in range(3):
                t_self = torch.randn([5, 5], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_smooth_l1_loss_fwd_bwd(self):
        """[graph_capture_bwd] aten::smooth_l1_loss"""
        op_name = "aten::smooth_l1_loss"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("smooth_l1_loss")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                target = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, target, 1, 1.0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, target, 1, 1.0)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                target_st = target.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, target_st, 1, 1.0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)
                if target.grad is not None and target_st.grad is not None:
                    self.assertEqual(target_st.grad.cpu(), target.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_soft_margin_loss_fwd(self):
        """[graph_capture] aten::soft_margin_loss"""
        op_name = "aten::soft_margin_loss"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("soft_margin_loss")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                target = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, target, 1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, target, 1)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                target_st = target.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, target_st, 1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_softplus_fwd_bwd(self):
        """[graph_capture_bwd] aten::softplus"""
        op_name = "aten::softplus"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("softplus")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, 1, 20)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 1, 20)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 1, 20)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_softshrink_fwd_bwd(self):
        """[graph_capture_bwd] aten::softshrink"""
        op_name = "aten::softshrink"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("softshrink")

            for trial in range(3):
                t_self = torch.randn([5, 5], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, lambd=0.0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, lambd=0.0)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, lambd=0.0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_sort_fwd_bwd(self):
        """[graph_capture_bwd] aten::sort"""
        op_name = "aten::sort"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("sort")

            for trial in range(3):
                t_self = torch.randn([8000], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, -1, False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, -1, False)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, -1, False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_sort_stable_fwd_bwd(self):
        """[graph_capture_bwd] aten::sort.stable"""
        op_name = "aten::sort.stable"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("sort")

            for trial in range(3):
                t_self = torch.randn([8000], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, dim=-1, descending=False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, dim=-1, descending=False)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, dim=-1, descending=False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_sort_values_fwd_bwd(self):
        """[graph_capture_bwd] aten::sort.values"""
        op_name = "aten::sort.values"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("sort")

            for trial in range(3):
                t_self = torch.randn([8000], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, -1, False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, -1, False)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, -1, False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_sort_values_stable_fwd_bwd(self):
        """[graph_capture_bwd] aten::sort.values_stable"""
        op_name = "aten::sort.values_stable"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("sort")

            for trial in range(3):
                t_self = torch.randn([8000], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, dim=-1, descending=False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, dim=-1, descending=False)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, dim=-1, descending=False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_sqrt_fwd_bwd(self):
        """[make_graphed] aten::sqrt"""
        op_name = "aten::sqrt"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("sqrt")

            def fn(t_self):
                return op_fn(t_self)

            t_self_s = torch.randn([20, 20], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s,))

            for _ in range(3):
                t_self_data = torch.randn([20, 20], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_stack_fwd_bwd(self):
        """[graph_capture_bwd] aten::stack"""
        op_name = "aten::stack"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("stack")

            for trial in range(3):
                tensors = [torch.randn([3, 4], dtype=torch.float16, device="npu", requires_grad=True)]
                out_e = op_fn(tensors, -1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(tensors, -1)
                torch.npu.synchronize()
                tensors_st = [t.clone().requires_grad_(True) for t in tensors]
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(tensors_st, -1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_std_correction_fwd_bwd(self):
        """[graph_capture_bwd] aten::std.correction"""
        op_name = "aten::std.correction"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("std")

            for trial in range(3):
                t_self = torch.randn([5, 5], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, None, correction=None, keepdim=False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, None, correction=None, keepdim=False)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, None, correction=None, keepdim=False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_std_mean_correction_fwd_bwd(self):
        """[graph_capture_bwd] aten::std_mean.correction"""
        op_name = "aten::std_mean.correction"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("std_mean")

            for trial in range(3):
                t_self = torch.randn([5, 5], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, None, correction=None, keepdim=False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, None, correction=None, keepdim=False)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, None, correction=None, keepdim=False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_stft_fwd_bwd(self):
        """[graph_capture_bwd] aten::stft"""
        op_name = "aten::stft"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("stft")

            for trial in range(3):
                t_self = torch.randn([100], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, n_fft=10, return_complex=True, hop_length=None, win_length=None, window=None, normalized=False, onesided=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, n_fft=10, return_complex=True, hop_length=None, win_length=None, window=None, normalized=False, onesided=None)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, n_fft=10, return_complex=True, hop_length=None, win_length=None, window=None, normalized=False, onesided=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_stft_fwd_bwd(self):
        """[graph_capture_bwd] aten::stft"""
        op_name = "aten::stft"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("stft")

            for trial in range(3):
                t_self = torch.randn([100], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, n_fft=10, return_complex=True, hop_length=None, win_length=None, window=None, normalized=False, onesided=None, align_to_window=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, n_fft=10, return_complex=True, hop_length=None, win_length=None, window=None, normalized=False, onesided=None, align_to_window=None)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, n_fft=10, return_complex=True, hop_length=None, win_length=None, window=None, normalized=False, onesided=None, align_to_window=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_sub_Scalar_fwd_bwd(self):
        """[graph_capture_bwd] aten::sub.Scalar"""
        op_name = "aten::sub.Scalar"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("sub")

            for trial in range(3):
                t_self = torch.randn([5, 1], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, 1, 1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 1, 1)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 1, 1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_sub_Tensor_fwd_bwd(self):
        """[graph_capture_bwd] aten::sub.Tensor"""
        op_name = "aten::sub.Tensor"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("sub")

            for trial in range(3):
                t_self = torch.randn([5, 1], dtype=torch.float16, device="npu", requires_grad=True)
                other = torch.randn([5], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, other, alpha=1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, other, alpha=1)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                other_st = other.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, other_st, alpha=1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)
                if other.grad is not None and other_st.grad is not None:
                    self.assertEqual(other_st.grad.cpu(), other.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_sum_fwd_bwd(self):
        """[graph_capture_bwd] aten::sum"""
        op_name = "aten::sum"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("sum")

            for trial in range(3):
                t_self = torch.randn([2], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, dtype=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, dtype=None)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, dtype=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_sum_dim_IntList_fwd_bwd(self):
        """[graph_capture_bwd] aten::sum.dim_IntList"""
        op_name = "aten::sum.dim_IntList"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("sum")

            for trial in range(3):
                t_self = torch.randn([2], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, [0] * 1, False, dtype=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, [0] * 1, False, dtype=None)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, [0] * 1, False, dtype=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_take_fwd_bwd(self):
        """[make_graphed] aten::take"""
        op_name = "aten::take"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("take")

            def fn(t_self, index):
                return op_fn(t_self, index)

            t_self_s = torch.randn([3, 3], dtype=torch.float16, device="npu", requires_grad=True)
            index_s = torch.randint(0, 10, [3], dtype=torch.int64, device="npu")
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s, index_s,))

            for _ in range(3):
                t_self_data = torch.randn([3, 3], dtype=torch.float16, device="npu")
                index_data = torch.randint(0, 10, [3], dtype=torch.int64, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                index_e = index_data.clone()
                out_e = op_fn(t_self_e, index_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                index_g = index_data.clone()
                out_g = graphed_fn(t_self_g, index_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)
                if index_e.grad is not None and index_g.grad is not None:
                    self.assertEqual(index_g.grad.cpu(), index_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            index_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_tan_fwd_bwd(self):
        """[make_graphed] aten::tan"""
        op_name = "aten::tan"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("tan")

            def fn(t_self):
                return op_fn(t_self)

            t_self_s = torch.randn([20, 20], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s,))

            for _ in range(3):
                t_self_data = torch.randn([20, 20], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_tanh_fwd_bwd(self):
        """[make_graphed] aten::tanh"""
        op_name = "aten::tanh"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("tanh")

            def fn(t_self):
                return op_fn(t_self)

            t_self_s = torch.randn([20, 20], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s,))

            for _ in range(3):
                t_self_data = torch.randn([20, 20], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_threshold_fwd_bwd(self):
        """[graph_capture_bwd] aten::threshold"""
        op_name = "aten::threshold"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("threshold")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, 1, 1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 1, 1)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 1, 1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_topk_fwd_bwd(self):
        """[graph_capture_bwd] aten::topk"""
        op_name = "aten::topk"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("topk")

            for trial in range(3):
                t_self = torch.randn([5, 10, 5], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, 3, -1, True, True)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 3, -1, True, True)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 3, -1, True, True)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_topk_values_fwd_bwd(self):
        """[graph_capture_bwd] aten::topk.values"""
        op_name = "aten::topk.values"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("topk")

            for trial in range(3):
                t_self = torch.randn([5, 10, 5], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, 3, -1, True, True)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 3, -1, True, True)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 3, -1, True, True)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_trace_fwd_bwd(self):
        """[make_graphed] aten::trace"""
        op_name = "aten::trace"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("trace")

            def fn(t_self):
                return op_fn(t_self)

            t_self_s = torch.randn([5, 5], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s,))

            for _ in range(3):
                t_self_data = torch.randn([5, 5], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_triangular_solve_X_fwd_bwd(self):
        """[graph_capture_bwd] aten::triangular_solve.X"""
        op_name = "aten::triangular_solve.X"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("triangular_solve")

            for trial in range(3):
                t_self = torch.randn([5, 1], dtype=torch.float16, device="npu", requires_grad=True)
                A = torch.randn([5, 5], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, A, True, False, False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, A, True, False, False)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                A_st = A.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, A_st, True, False, False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)
                if A.grad is not None and A_st.grad is not None:
                    self.assertEqual(A_st.grad.cpu(), A.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_tril_fwd_bwd(self):
        """[graph_capture_bwd] aten::tril"""
        op_name = "aten::tril"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("tril")

            for trial in range(3):
                t_self = torch.randn([10, 10], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, 0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 0)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_triu_fwd_bwd(self):
        """[graph_capture_bwd] aten::triu"""
        op_name = "aten::triu"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("triu")

            for trial in range(3):
                t_self = torch.randn([10, 10], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, 0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 0)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_trunc_fwd_bwd(self):
        """[make_graphed] aten::trunc"""
        op_name = "aten::trunc"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("trunc")

            def fn(t_self):
                return op_fn(t_self)

            t_self_s = torch.randn([20, 20], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s,))

            for _ in range(3):
                t_self_data = torch.randn([20, 20], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_unique_consecutive_fwd(self):
        """[graph_capture] aten::unique_consecutive"""
        op_name = "aten::unique_consecutive"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("unique_consecutive")

            for trial in range(3):
                t_self = torch.randn([5], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, dim=None, return_counts=False, return_inverse=False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, dim=None, return_counts=False, return_inverse=False)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, dim=None, return_counts=False, return_inverse=False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_unique_dim_fwd(self):
        """[graph_capture] aten::unique_dim"""
        op_name = "aten::unique_dim"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("unique_dim")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, 0, True, False, False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 0, True, False, False)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 0, True, False, False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_upsample_bicubic2d_fwd_bwd(self):
        """[graph_capture_bwd] aten::upsample_bicubic2d"""
        op_name = "aten::upsample_bicubic2d"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("upsample_bicubic2d")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, [4] * 2, False, None, None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, [4] * 2, False, None, None)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, [4] * 2, False, None, None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten__upsample_bicubic2d_aa_fwd_bwd(self):
        """[graph_capture_bwd] aten::_upsample_bicubic2d_aa"""
        op_name = "aten::_upsample_bicubic2d_aa"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("_upsample_bicubic2d_aa")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, [4] * 2, False, None, None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, [4] * 2, False, None, None)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, [4] * 2, False, None, None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_upsample_bilinear2d_fwd_bwd(self):
        """[graph_capture_bwd] aten::upsample_bilinear2d"""
        op_name = "aten::upsample_bilinear2d"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("upsample_bilinear2d")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, [4] * 2, False, None, None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, [4] * 2, False, None, None)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, [4] * 2, False, None, None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_upsample_linear1d_fwd_bwd(self):
        """[graph_capture_bwd] aten::upsample_linear1d"""
        op_name = "aten::upsample_linear1d"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("upsample_linear1d")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, [4] * 1, False, None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, [4] * 1, False, None)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, [4] * 1, False, None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_upsample_nearest1d_fwd_bwd(self):
        """[graph_capture_bwd] aten::upsample_nearest1d"""
        op_name = "aten::upsample_nearest1d"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("upsample_nearest1d")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, [4] * 1, None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, [4] * 1, None)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, [4] * 1, None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_upsample_nearest2d_fwd_bwd(self):
        """[graph_capture_bwd] aten::upsample_nearest2d"""
        op_name = "aten::upsample_nearest2d"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("upsample_nearest2d")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, [4] * 2, None, None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, [4] * 2, None, None)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, [4] * 2, None, None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_upsample_nearest3d_fwd_bwd(self):
        """[graph_capture_bwd] aten::upsample_nearest3d"""
        op_name = "aten::upsample_nearest3d"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("upsample_nearest3d")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, [4] * 3, None, None, None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, [4] * 3, None, None, None)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, [4] * 3, None, None, None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten__upsample_nearest_exact3d_fwd_bwd(self):
        """[graph_capture_bwd] aten::_upsample_nearest_exact3d"""
        op_name = "aten::_upsample_nearest_exact3d"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("_upsample_nearest_exact3d")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, [4] * 3, None, None, None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, [4] * 3, None, None, None)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, [4] * 3, None, None, None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_upsample_trilinear3d_fwd_bwd(self):
        """[graph_capture_bwd] aten::upsample_trilinear3d"""
        op_name = "aten::upsample_trilinear3d"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("upsample_trilinear3d")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, [4] * 3, False, None, None, None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, [4] * 3, False, None, None, None)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, [4] * 3, False, None, None, None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_var_correction_fwd_bwd(self):
        """[graph_capture_bwd] aten::var.correction"""
        op_name = "aten::var.correction"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("var")

            for trial in range(3):
                t_self = torch.randn([5, 5], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, None, correction=None, keepdim=False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, None, correction=None, keepdim=False)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, None, correction=None, keepdim=False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_var_mean_correction_fwd_bwd(self):
        """[graph_capture_bwd] aten::var_mean.correction"""
        op_name = "aten::var_mean.correction"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("var_mean")

            for trial in range(3):
                t_self = torch.randn([5, 5], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, None, correction=None, keepdim=False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, None, correction=None, keepdim=False)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, None, correction=None, keepdim=False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_vdot_fwd_bwd(self):
        """[make_graphed] aten::vdot"""
        op_name = "aten::vdot"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("vdot")

            def fn(t_self, other):
                return op_fn(t_self, other)

            t_self_s = torch.randn([5], dtype=torch.float16, device="npu", requires_grad=True)
            other_s = torch.randn([5], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s, other_s,))

            for _ in range(3):
                t_self_data = torch.randn([5], dtype=torch.float16, device="npu")
                other_data = torch.randn([5], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                other_e = other_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e, other_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                other_g = other_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g, other_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)
                if other_e.grad is not None and other_g.grad is not None:
                    self.assertEqual(other_g.grad.cpu(), other_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            other_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_view_as_complex_fwd_bwd(self):
        """[make_graphed] aten::view_as_complex"""
        op_name = "aten::view_as_complex"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("view_as_complex")

            def fn(t_self):
                return op_fn(t_self)

            t_self_s = torch.randn([5, 2], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s,))

            for _ in range(3):
                t_self_data = torch.randn([5, 2], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_where_fwd_bwd(self):
        """[make_graphed] aten::where"""
        op_name = "aten::where"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("where")

            def fn(condition):
                return op_fn(condition)

            condition_s = torch.randn([10, 10], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (condition_s,))

            for _ in range(3):
                condition_data = torch.randn([10, 10], dtype=torch.float16, device="npu")
                condition_e = condition_data.clone().requires_grad_(True)
                out_e = op_fn(condition_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                condition_g = condition_data.clone().requires_grad_(True)
                out_g = graphed_fn(condition_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if condition_e.grad is not None and condition_g.grad is not None:
                    self.assertEqual(condition_g.grad.cpu(), condition_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            condition_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_where_self_fwd_bwd(self):
        """[make_graphed] aten::where.self"""
        op_name = "aten::where.self"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("where")

            def fn(condition, t_self, other):
                return op_fn(condition, t_self, other)

            condition_s = torch.randint(0, 2, [10, 10], device="npu").bool()
            t_self_s = torch.randn([10, 10], dtype=torch.float16, device="npu", requires_grad=True)
            other_s = torch.randn([10, 10], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (condition_s, t_self_s, other_s,))

            for _ in range(3):
                condition_data = torch.randint(0, 2, [10, 10], device="npu").bool()
                t_self_data = torch.randn([10, 10], dtype=torch.float16, device="npu")
                other_data = torch.randn([10, 10], dtype=torch.float16, device="npu")
                condition_e = condition_data.clone()
                t_self_e = t_self_data.clone().requires_grad_(True)
                other_e = other_data.clone().requires_grad_(True)
                out_e = op_fn(condition_e, t_self_e, other_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                condition_g = condition_data.clone()
                t_self_g = t_self_data.clone().requires_grad_(True)
                other_g = other_data.clone().requires_grad_(True)
                out_g = graphed_fn(condition_g, t_self_g, other_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if condition_e.grad is not None and condition_g.grad is not None:
                    self.assertEqual(condition_g.grad.cpu(), condition_e.grad.cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)
                if other_e.grad is not None and other_g.grad is not None:
                    self.assertEqual(other_g.grad.cpu(), other_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            condition_s = None
            t_self_s = None
            other_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_xlogy_OutScalar_Other_fwd_bwd(self):
        """[graph_capture_bwd] aten::xlogy.OutScalar_Other"""
        op_name = "aten::xlogy.OutScalar_Other"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("xlogy")

            for trial in range(3):
                t_self = torch.randn([5, 1], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, 1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 1)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_xlogy_OutScalar_Self_fwd_bwd(self):
        """[graph_capture_bwd] aten::xlogy.OutScalar_Self"""
        op_name = "aten::xlogy.OutScalar_Self"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("xlogy")

            for trial in range(3):
                other = torch.randn([5, 1], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(1, other)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(1, other)
                torch.npu.synchronize()
                other_st = other.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(1, other_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if other.grad is not None and other_st.grad is not None:
                    self.assertEqual(other_st.grad.cpu(), other.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_xlogy_OutTensor_fwd_bwd(self):
        """[graph_capture_bwd] aten::xlogy.OutTensor"""
        op_name = "aten::xlogy.OutTensor"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("xlogy")

            for trial in range(3):
                t_self = torch.randn([5, 1], dtype=torch.float16, device="npu", requires_grad=True)
                other = torch.rand([5], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, other)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, other)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                other_st = other.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, other_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)
                if other.grad is not None and other_st.grad is not None:
                    self.assertEqual(other_st.grad.cpu(), other.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_xlogy_Scalar_Other_fwd_bwd(self):
        """[graph_capture_bwd] aten::xlogy.Scalar_Other"""
        op_name = "aten::xlogy.Scalar_Other"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("xlogy")

            for trial in range(3):
                t_self = torch.randn([5, 1], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, 1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 1)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_xlogy_Scalar_Self_fwd_bwd(self):
        """[graph_capture_bwd] aten::xlogy.Scalar_Self"""
        op_name = "aten::xlogy.Scalar_Self"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("xlogy")

            for trial in range(3):
                other = torch.randn([5, 1], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(1, other)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(1, other)
                torch.npu.synchronize()
                other_st = other.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(1, other_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if other.grad is not None and other_st.grad is not None:
                    self.assertEqual(other_st.grad.cpu(), other.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_xlogy_Tensor_fwd_bwd(self):
        """[make_graphed] aten::xlogy.Tensor"""
        op_name = "aten::xlogy.Tensor"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("xlogy")

            def fn(t_self, other):
                return op_fn(t_self, other)

            t_self_s = torch.randn([5, 1], dtype=torch.float16, device="npu", requires_grad=True)
            other_s = torch.rand([5], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s, other_s,))

            for _ in range(3):
                t_self_data = torch.randn([5, 1], dtype=torch.float16, device="npu")
                other_data = torch.rand([5], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                other_e = other_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e, other_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                other_g = other_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g, other_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)
                if other_e.grad is not None and other_g.grad is not None:
                    self.assertEqual(other_g.grad.cpu(), other_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            other_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_isin_Tensor_Tensor_fwd(self):
        """[graph_capture] aten::isin.Tensor_Tensor"""
        op_name = "aten::isin.Tensor_Tensor"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("isin")

            for trial in range(3):
                elements = torch.randn([20], dtype=torch.float16, device="npu")
                test_elements = torch.randn([5], dtype=torch.float16, device="npu")
                out_e = op_fn(elements, test_elements, assume_unique=False, invert=False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(elements, test_elements, assume_unique=False, invert=False)
                torch.npu.synchronize()
                elements_st = elements.clone()
                test_elements_st = test_elements.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(elements_st, test_elements_st, assume_unique=False, invert=False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_logit_fwd_bwd(self):
        """[graph_capture_bwd] aten::logit"""
        op_name = "aten::logit"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("logit")

            for trial in range(3):
                t_self = torch.randn([5, 5, 5], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, None)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "official", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "official", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_copysign_Scalar_fwd_bwd(self):
        """[graph_capture_bwd] aten::copysign.Scalar"""
        op_name = "aten::copysign.Scalar"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("copysign")

            for trial in range(3):
                t_self = torch.randn([5, 1], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, 1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 1)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten__lazy_clone_fwd_bwd(self):
        """[make_graphed] aten::_lazy_clone"""
        op_name = "aten::_lazy_clone"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("_lazy_clone")

            def fn(t_self):
                return op_fn(t_self)

            t_self_s = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s,))

            for _ in range(3):
                t_self_data = torch.randn([4, 16], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_broadcast_to_fwd_bwd(self):
        """[graph_capture_bwd] aten::broadcast_to"""
        op_name = "aten::broadcast_to"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("broadcast_to")

            for trial in range(3):
                t_self = torch.randn([5, 1, 1], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, [5, 5, 5])
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, [5, 5, 5])
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, [5, 5, 5])
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_chunk_fwd_bwd(self):
        """[graph_capture_bwd] aten::chunk"""
        op_name = "aten::chunk"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("chunk")

            for trial in range(3):
                t_self = torch.randn([5, 5, 5], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, 2, 0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 2, 0)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 2, 0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_tensor_split_sections_fwd_bwd(self):
        """[graph_capture_bwd] aten::tensor_split.sections"""
        op_name = "aten::tensor_split.sections"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("tensor_split")

            for trial in range(3):
                t_self = torch.randn([5, 5, 5], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, 2, 0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 2, 0)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 2, 0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_tensor_split_indices_fwd_bwd(self):
        """[graph_capture_bwd] aten::tensor_split.indices"""
        op_name = "aten::tensor_split.indices"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("tensor_split")

            for trial in range(3):
                t_self = torch.randn([5, 5, 5], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, [0], 0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, [0], 0)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, [0], 0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_conv1d_fwd_bwd(self):
        """[graph_capture_bwd] aten::conv1d"""
        op_name = "aten::conv1d"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("conv1d")

            for trial in range(3):
                t_input = torch.randn([1, 3, 4], dtype=torch.float16, device="npu", requires_grad=True)
                weight = torch.randn([3, 3, 3], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_input, weight, stride=[2], padding=2, groups=1, bias=None, dilation=1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_input, weight, stride=[2], padding=2, groups=1, bias=None, dilation=1)
                torch.npu.synchronize()
                t_input_st = t_input.clone().requires_grad_(True)
                weight_st = weight.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_input_st, weight_st, stride=[2], padding=2, groups=1, bias=None, dilation=1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_input.grad is not None and t_input_st.grad is not None:
                    self.assertEqual(t_input_st.grad.cpu(), t_input.grad.cpu(), atol=1e-3, rtol=1e-3)
                if weight.grad is not None and weight_st.grad is not None:
                    self.assertEqual(weight_st.grad.cpu(), weight.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_conv2d_fwd_bwd(self):
        """[graph_capture_bwd] aten::conv2d"""
        op_name = "aten::conv2d"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("conv2d")

            for trial in range(3):
                t_input = torch.randn([1, 3, 4, 4], dtype=torch.float16, device="npu", requires_grad=True)
                weight = torch.randn([3, 3, 3, 3], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_input, weight, stride=[2, 2], padding=2, groups=1, bias=None, dilation=1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_input, weight, stride=[2, 2], padding=2, groups=1, bias=None, dilation=1)
                torch.npu.synchronize()
                t_input_st = t_input.clone().requires_grad_(True)
                weight_st = weight.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_input_st, weight_st, stride=[2, 2], padding=2, groups=1, bias=None, dilation=1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_input.grad is not None and t_input_st.grad is not None:
                    self.assertEqual(t_input_st.grad.cpu(), t_input.grad.cpu(), atol=1e-3, rtol=1e-3)
                if weight.grad is not None and weight_st.grad is not None:
                    self.assertEqual(weight_st.grad.cpu(), weight.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_conv3d_fwd_bwd(self):
        """[graph_capture_bwd] aten::conv3d"""
        op_name = "aten::conv3d"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("conv3d")

            for trial in range(3):
                t_input = torch.randn([1, 1, 4, 4, 4], dtype=torch.float16, device="npu", requires_grad=True)
                weight = torch.randn([1, 1, 1, 1, 1], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_input, weight, padding='same', bias=None, stride=1, dilation=1, groups=1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_input, weight, padding='same', bias=None, stride=1, dilation=1, groups=1)
                torch.npu.synchronize()
                t_input_st = t_input.clone().requires_grad_(True)
                weight_st = weight.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_input_st, weight_st, padding='same', bias=None, stride=1, dilation=1, groups=1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_input.grad is not None and t_input_st.grad is not None:
                    self.assertEqual(t_input_st.grad.cpu(), t_input.grad.cpu(), atol=1e-3, rtol=1e-3)
                if weight.grad is not None and weight_st.grad is not None:
                    self.assertEqual(weight_st.grad.cpu(), weight.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_conv1d_padding_fwd_bwd(self):
        """[graph_capture_bwd] aten::conv1d.padding"""
        op_name = "aten::conv1d.padding"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("conv1d")

            for trial in range(3):
                t_input = torch.randn([1, 3, 4], dtype=torch.float16, device="npu", requires_grad=True)
                weight = torch.randn([3, 3, 3], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_input, weight, stride=[2], padding=2, groups=1, bias=None, dilation=1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_input, weight, stride=[2], padding=2, groups=1, bias=None, dilation=1)
                torch.npu.synchronize()
                t_input_st = t_input.clone().requires_grad_(True)
                weight_st = weight.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_input_st, weight_st, stride=[2], padding=2, groups=1, bias=None, dilation=1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_input.grad is not None and t_input_st.grad is not None:
                    self.assertEqual(t_input_st.grad.cpu(), t_input.grad.cpu(), atol=1e-3, rtol=1e-3)
                if weight.grad is not None and weight_st.grad is not None:
                    self.assertEqual(weight_st.grad.cpu(), weight.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_conv2d_padding_fwd_bwd(self):
        """[graph_capture_bwd] aten::conv2d.padding"""
        op_name = "aten::conv2d.padding"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("conv2d")

            for trial in range(3):
                t_input = torch.randn([1, 3, 4, 4], dtype=torch.float16, device="npu", requires_grad=True)
                weight = torch.randn([3, 3, 3, 3], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_input, weight, stride=[2, 2], padding=2, groups=1, bias=None, dilation=1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_input, weight, stride=[2, 2], padding=2, groups=1, bias=None, dilation=1)
                torch.npu.synchronize()
                t_input_st = t_input.clone().requires_grad_(True)
                weight_st = weight.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_input_st, weight_st, stride=[2, 2], padding=2, groups=1, bias=None, dilation=1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_input.grad is not None and t_input_st.grad is not None:
                    self.assertEqual(t_input_st.grad.cpu(), t_input.grad.cpu(), atol=1e-3, rtol=1e-3)
                if weight.grad is not None and weight_st.grad is not None:
                    self.assertEqual(weight_st.grad.cpu(), weight.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_conv3d_padding_fwd_bwd(self):
        """[graph_capture_bwd] aten::conv3d.padding"""
        op_name = "aten::conv3d.padding"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("conv3d")

            for trial in range(3):
                t_input = torch.randn([1, 1, 4, 4, 4], dtype=torch.float16, device="npu", requires_grad=True)
                weight = torch.randn([1, 1, 1, 1, 1], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_input, weight, padding='same', bias=None, stride=1, dilation=1, groups=1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_input, weight, padding='same', bias=None, stride=1, dilation=1, groups=1)
                torch.npu.synchronize()
                t_input_st = t_input.clone().requires_grad_(True)
                weight_st = weight.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_input_st, weight_st, padding='same', bias=None, stride=1, dilation=1, groups=1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_input.grad is not None and t_input_st.grad is not None:
                    self.assertEqual(t_input_st.grad.cpu(), t_input.grad.cpu(), atol=1e-3, rtol=1e-3)
                if weight.grad is not None and weight_st.grad is not None:
                    self.assertEqual(weight_st.grad.cpu(), weight.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_conv_transpose1d_fwd_bwd(self):
        """[graph_capture_bwd] aten::conv_transpose1d"""
        op_name = "aten::conv_transpose1d"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("conv_transpose1d")

            for trial in range(3):
                t_input = torch.randn([1, 3, 4], dtype=torch.float16, device="npu", requires_grad=True)
                weight = torch.randn([3, 3, 3], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_input, weight, stride=[2], padding=2, output_padding=[1], groups=1, bias=None, dilation=1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_input, weight, stride=[2], padding=2, output_padding=[1], groups=1, bias=None, dilation=1)
                torch.npu.synchronize()
                t_input_st = t_input.clone().requires_grad_(True)
                weight_st = weight.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_input_st, weight_st, stride=[2], padding=2, output_padding=[1], groups=1, bias=None, dilation=1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_input.grad is not None and t_input_st.grad is not None:
                    self.assertEqual(t_input_st.grad.cpu(), t_input.grad.cpu(), atol=1e-3, rtol=1e-3)
                if weight.grad is not None and weight_st.grad is not None:
                    self.assertEqual(weight_st.grad.cpu(), weight.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_conv_transpose2d_input_fwd_bwd(self):
        """[graph_capture_bwd] aten::conv_transpose2d.input"""
        op_name = "aten::conv_transpose2d.input"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("conv_transpose2d")

            for trial in range(3):
                t_input = torch.randn([1, 3, 4, 4], dtype=torch.float16, device="npu", requires_grad=True)
                weight = torch.randn([3, 3, 3, 3], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_input, weight, stride=[2, 2], padding=2, output_padding=[1, 1], groups=1, bias=None, dilation=1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_input, weight, stride=[2, 2], padding=2, output_padding=[1, 1], groups=1, bias=None, dilation=1)
                torch.npu.synchronize()
                t_input_st = t_input.clone().requires_grad_(True)
                weight_st = weight.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_input_st, weight_st, stride=[2, 2], padding=2, output_padding=[1, 1], groups=1, bias=None, dilation=1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_input.grad is not None and t_input_st.grad is not None:
                    self.assertEqual(t_input_st.grad.cpu(), t_input.grad.cpu(), atol=1e-3, rtol=1e-3)
                if weight.grad is not None and weight_st.grad is not None:
                    self.assertEqual(weight_st.grad.cpu(), weight.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_conv_transpose3d_input_fwd_bwd(self):
        """[graph_capture_bwd] aten::conv_transpose3d.input"""
        op_name = "aten::conv_transpose3d.input"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("conv_transpose3d")

            for trial in range(3):
                t_input = torch.randn([1, 3, 4, 4, 4], dtype=torch.float16, device="npu", requires_grad=True)
                weight = torch.randn([3, 3, 3, 3, 3], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_input, weight, stride=[2, 2, 2], padding=2, output_padding=[1, 1, 1], groups=1, bias=None, dilation=1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_input, weight, stride=[2, 2, 2], padding=2, output_padding=[1, 1, 1], groups=1, bias=None, dilation=1)
                torch.npu.synchronize()
                t_input_st = t_input.clone().requires_grad_(True)
                weight_st = weight.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_input_st, weight_st, stride=[2, 2, 2], padding=2, output_padding=[1, 1, 1], groups=1, bias=None, dilation=1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_input.grad is not None and t_input_st.grad is not None:
                    self.assertEqual(t_input_st.grad.cpu(), t_input.grad.cpu(), atol=1e-3, rtol=1e-3)
                if weight.grad is not None and weight_st.grad is not None:
                    self.assertEqual(weight_st.grad.cpu(), weight.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_cummax_fwd_bwd(self):
        """[graph_capture_bwd] aten::cummax"""
        op_name = "aten::cummax"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("cummax")

            for trial in range(3):
                t_self = torch.randn([5, 5, 5], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, 0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 0)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_cummin_fwd_bwd(self):
        """[graph_capture_bwd] aten::cummin"""
        op_name = "aten::cummin"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("cummin")

            for trial in range(3):
                t_self = torch.randn([5, 5, 5], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, 0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 0)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_diagonal_fwd_bwd(self):
        """[graph_capture_bwd] aten::diagonal"""
        op_name = "aten::diagonal"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("diagonal")

            for trial in range(3):
                t_self = torch.randn([5, 5], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, 0, 0, 1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 0, 0, 1)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 0, 0, 1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_unflatten_int_fwd_bwd(self):
        """[graph_capture_bwd] aten::unflatten.int"""
        op_name = "aten::unflatten.int"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("unflatten")

            for trial in range(3):
                t_self = torch.randn([8], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, 0, [8])
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 0, [8])
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 0, [8])
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_fill_Scalar_fwd_bwd(self):
        """[graph_capture_bwd] aten::fill.Scalar"""
        op_name = "aten::fill.Scalar"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("fill")

            for trial in range(3):
                t_self = torch.randn([20], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, value=True)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, value=True)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, value=True)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_fill_Tensor_fwd_bwd(self):
        """[make_graphed] aten::fill.Tensor"""
        op_name = "aten::fill.Tensor"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("fill")

            def fn(t_self, value):
                return op_fn(t_self, value)

            t_self_s = torch.randn([20], dtype=torch.float16, device="npu", requires_grad=True)
            value_s = torch.randn([], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s, value_s,))

            for _ in range(3):
                t_self_data = torch.randn([20], dtype=torch.float16, device="npu")
                value_data = torch.randn([], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                value_e = value_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e, value_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                value_g = value_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g, value_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)
                if value_e.grad is not None and value_g.grad is not None:
                    self.assertEqual(value_g.grad.cpu(), value_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            value_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_layer_norm_fwd_bwd(self):
        """[graph_capture_bwd] aten::layer_norm"""
        op_name = "aten::layer_norm"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("layer_norm")

            for trial in range(3):
                t_input = torch.randn([1, 2, 3], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_input, eps=0.5, normalized_shape=[1, 2, 3], weight=None, bias=None, cudnn_enable=True)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_input, eps=0.5, normalized_shape=[1, 2, 3], weight=None, bias=None, cudnn_enable=True)
                torch.npu.synchronize()
                t_input_st = t_input.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_input_st, eps=0.5, normalized_shape=[1, 2, 3], weight=None, bias=None, cudnn_enable=True)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_input.grad is not None and t_input_st.grad is not None:
                    self.assertEqual(t_input_st.grad.cpu(), t_input.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_linear_fwd_bwd(self):
        """[make_graphed] aten::linear"""
        op_name = "aten::linear"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("linear")

            def fn(t_input, weight):
                return op_fn(t_input, weight)

            t_input_s = torch.randn([3], dtype=torch.float16, device="npu", requires_grad=True)
            weight_s = torch.randn([4, 3], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_input_s, weight_s,))

            for _ in range(3):
                t_input_data = torch.randn([3], dtype=torch.float16, device="npu")
                weight_data = torch.randn([4, 3], dtype=torch.float16, device="npu")
                t_input_e = t_input_data.clone().requires_grad_(True)
                weight_e = weight_data.clone().requires_grad_(True)
                out_e = op_fn(t_input_e, weight_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_input_g = t_input_data.clone().requires_grad_(True)
                weight_g = weight_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_input_g, weight_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_input_e.grad is not None and t_input_g.grad is not None:
                    self.assertEqual(t_input_g.grad.cpu(), t_input_e.grad.cpu(), atol=1e-3, rtol=1e-3)
                if weight_e.grad is not None and weight_g.grad is not None:
                    self.assertEqual(weight_g.grad.cpu(), weight_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_input_s = None
            weight_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_logcumsumexp_fwd_bwd(self):
        """[graph_capture_bwd] aten::logcumsumexp"""
        op_name = "aten::logcumsumexp"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("logcumsumexp")

            for trial in range(3):
                t_self = torch.randn([5, 5, 5], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, 0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 0)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_matmul_fwd_bwd(self):
        """[make_graphed] aten::matmul"""
        op_name = "aten::matmul"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("matmul")

            def fn(t_self, other):
                return op_fn(t_self, other)

            t_self_s = torch.randn([20], dtype=torch.float16, device="npu", requires_grad=True)
            other_s = torch.randn([20], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s, other_s,))

            for _ in range(3):
                t_self_data = torch.randn([20], dtype=torch.float16, device="npu")
                other_data = torch.randn([20], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                other_e = other_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e, other_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                other_g = other_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g, other_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)
                if other_e.grad is not None and other_g.grad is not None:
                    self.assertEqual(other_g.grad.cpu(), other_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            other_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_mode_values_fwd_bwd(self):
        """[graph_capture_bwd] aten::mode.values"""
        op_name = "aten::mode.values"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("mode")

            for trial in range(3):
                t_self = torch.randn([5, 5, 5], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, -1, False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, -1, False)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, -1, False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_mvlgamma_fwd_bwd(self):
        """[graph_capture_bwd] aten::mvlgamma"""
        op_name = "aten::mvlgamma"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("mvlgamma")

            for trial in range(3):
                t_self = torch.randn([5, 5], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, 1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 1)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_narrow_fwd_bwd(self):
        """[graph_capture_bwd] aten::narrow"""
        op_name = "aten::narrow"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("narrow")

            for trial in range(3):
                t_self = torch.randn([5, 5, 5], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, 1, 2, 2)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 1, 2, 2)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 1, 2, 2)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_narrow_Tensor_fwd_bwd(self):
        """[graph_capture_bwd] aten::narrow.Tensor"""
        op_name = "aten::narrow.Tensor"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("narrow")

            for trial in range(3):
                t_self = torch.randn([20, 5, 5], dtype=torch.float16, device="npu", requires_grad=True)
                start = torch.randint(0, 10, [], dtype=torch.int64, device="npu")
                out_e = op_fn(t_self, 0, start, 2)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 0, start, 2)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                start_st = start.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 0, start_st, 2)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)
                if start.grad is not None and start_st.grad is not None:
                    self.assertEqual(start_st.grad.cpu(), start.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten__native_batch_norm_legit_no_training_fwd(self):
        """[graph_capture] aten::_native_batch_norm_legit_no_training"""
        op_name = "aten::_native_batch_norm_legit_no_training"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("_native_batch_norm_legit_no_training")

            for trial in range(3):
                t_input = torch.randn([4, 16], dtype=torch.float16, device="npu")
                running_mean = torch.randn([16], dtype=torch.float16, device="npu")
                running_var = torch.randn([16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_input, None, None, running_mean, running_var, 0.0, 0.0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_input, None, None, running_mean, running_var, 0.0, 0.0)
                torch.npu.synchronize()
                t_input_st = t_input.clone()
                running_mean_st = running_mean.clone()
                running_var_st = running_var.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_input_st, None, None, running_mean_st, running_var_st, 0.0, 0.0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten__euclidean_dist_fwd_bwd(self):
        """[make_graphed] aten::_euclidean_dist"""
        op_name = "aten::_euclidean_dist"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("_euclidean_dist")

            def fn(x1, x2):
                return op_fn(x1, x2)

            x1_s = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
            x2_s = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (x1_s, x2_s,))

            for _ in range(3):
                x1_data = torch.randn([4, 16], dtype=torch.float16, device="npu")
                x2_data = torch.randn([4, 16], dtype=torch.float16, device="npu")
                x1_e = x1_data.clone().requires_grad_(True)
                x2_e = x2_data.clone().requires_grad_(True)
                out_e = op_fn(x1_e, x2_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                x1_g = x1_data.clone().requires_grad_(True)
                x2_g = x2_data.clone().requires_grad_(True)
                out_g = graphed_fn(x1_g, x2_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if x1_e.grad is not None and x1_g.grad is not None:
                    self.assertEqual(x1_g.grad.cpu(), x1_e.grad.cpu(), atol=1e-3, rtol=1e-3)
                if x2_e.grad is not None and x2_g.grad is not None:
                    self.assertEqual(x2_g.grad.cpu(), x2_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            x1_s = None
            x2_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_permute_fwd_bwd(self):
        """[graph_capture_bwd] aten::permute"""
        op_name = "aten::permute"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("permute")

            for trial in range(3):
                t_self = torch.randn([1, 2, 3, 4], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, [0, 2, 3, 1])
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, [0, 2, 3, 1])
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, [0, 2, 3, 1])
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_native_channel_shuffle_fwd(self):
        """[graph_capture] aten::native_channel_shuffle"""
        op_name = "aten::native_channel_shuffle"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("native_channel_shuffle")

            for trial in range(3):
                t_self = torch.randn([1, 4, 4, 4], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, 4)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 4)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 4)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_rad2deg_fwd_bwd(self):
        """[make_graphed] aten::rad2deg"""
        op_name = "aten::rad2deg"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("rad2deg")

            def fn(t_self):
                return op_fn(t_self)

            t_self_s = torch.randn([20, 20], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s,))

            for _ in range(3):
                t_self_data = torch.randn([20, 20], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_deg2rad_fwd_bwd(self):
        """[make_graphed] aten::deg2rad"""
        op_name = "aten::deg2rad"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("deg2rad")

            def fn(t_self):
                return op_fn(t_self)

            t_self_s = torch.randn([20, 20], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s,))

            for _ in range(3):
                t_self_data = torch.randn([20, 20], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_rand_like_fwd(self):
        """[graph_capture] aten::rand_like"""
        op_name = "aten::rand_like"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("rand_like")

            for trial in range(3):
                t_self = torch.randn([5, 5], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, dtype=None, layout=None, device=None, pin_memory=None, memory_format=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, dtype=None, layout=None, device=None, pin_memory=None, memory_format=None)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, dtype=None, layout=None, device=None, pin_memory=None, memory_format=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_rand_like_generator_fwd(self):
        """[graph_capture] aten::rand_like.generator"""
        op_name = "aten::rand_like.generator"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("rand_like")

            for trial in range(3):
                t_self = torch.randn([5, 5], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, dtype=None, layout=None, device=None, pin_memory=None, memory_format=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, dtype=None, layout=None, device=None, pin_memory=None, memory_format=None)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, dtype=None, layout=None, device=None, pin_memory=None, memory_format=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_randint_like_fwd(self):
        """[graph_capture] aten::randint_like"""
        op_name = "aten::randint_like"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("randint_like")

            for trial in range(3):
                t_self = torch.randn([5, 5], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, 10, dtype=None, layout=None, device=None, pin_memory=None, memory_format=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 10, dtype=None, layout=None, device=None, pin_memory=None, memory_format=None)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 10, dtype=None, layout=None, device=None, pin_memory=None, memory_format=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_randint_like_generator_fwd(self):
        """[graph_capture] aten::randint_like.generator"""
        op_name = "aten::randint_like.generator"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("randint_like")

            for trial in range(3):
                t_self = torch.randn([5, 5], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, 10, dtype=None, layout=None, device=None, pin_memory=None, memory_format=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 10, dtype=None, layout=None, device=None, pin_memory=None, memory_format=None)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 10, dtype=None, layout=None, device=None, pin_memory=None, memory_format=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_randn_like_fwd(self):
        """[graph_capture] aten::randn_like"""
        op_name = "aten::randn_like"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("randn_like")

            for trial in range(3):
                t_self = torch.randn([5, 5], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, dtype=None, layout=None, device=None, pin_memory=None, memory_format=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, dtype=None, layout=None, device=None, pin_memory=None, memory_format=None)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, dtype=None, layout=None, device=None, pin_memory=None, memory_format=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_randn_like_generator_fwd(self):
        """[graph_capture] aten::randn_like.generator"""
        op_name = "aten::randn_like.generator"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("randn_like")

            for trial in range(3):
                t_self = torch.randn([5, 5], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, dtype=None, layout=None, device=None, pin_memory=None, memory_format=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, dtype=None, layout=None, device=None, pin_memory=None, memory_format=None)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, dtype=None, layout=None, device=None, pin_memory=None, memory_format=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_reshape_fwd_bwd(self):
        """[graph_capture_bwd] aten::reshape"""
        op_name = "aten::reshape"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("reshape")

            for trial in range(3):
                t_self = torch.randn([5, 5, 5], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, [25, 5])
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, [25, 5])
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, [25, 5])
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_select_int_fwd_bwd(self):
        """[graph_capture_bwd] aten::select.int"""
        op_name = "aten::select.int"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("select")

            for trial in range(3):
                t_self = torch.randn([5, 5, 5], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, 1, 2)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 1, 2)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 1, 2)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_slice_Tensor_fwd_bwd(self):
        """[graph_capture_bwd] aten::slice.Tensor"""
        op_name = "aten::slice.Tensor"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("slice")

            for trial in range(3):
                t_self = torch.randn([3], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, 0, None, None, 1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 0, None, None, 1)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 0, None, None, 1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_slice_inverse_fwd_bwd(self):
        """[graph_capture_bwd] aten::slice_inverse"""
        op_name = "aten::slice_inverse"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("slice_inverse")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                src = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, src, 0, None, None, 1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, src, 0, None, None, 1)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                src_st = src.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, src_st, 0, None, None, 1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)
                if src.grad is not None and src_st.grad is not None:
                    self.assertEqual(src_st.grad.cpu(), src.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_unsafe_split_Tensor_fwd_bwd(self):
        """[graph_capture_bwd] aten::unsafe_split.Tensor"""
        op_name = "aten::unsafe_split.Tensor"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("unsafe_split")

            for trial in range(3):
                t_self = torch.randn([5, 5, 5], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, 2, 0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 2, 0)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 2, 0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_split_Tensor_fwd_bwd(self):
        """[graph_capture_bwd] aten::split.Tensor"""
        op_name = "aten::split.Tensor"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("split")

            for trial in range(3):
                t_self = torch.randn([5, 5, 5], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, [1, 3, 1], 0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, [1, 3, 1], 0)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, [1, 3, 1], 0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_split_sizes_fwd_bwd(self):
        """[graph_capture_bwd] aten::split.sizes"""
        op_name = "aten::split.sizes"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("split")

            for trial in range(3):
                t_self = torch.randn([5, 5, 5], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, [1, 3, 1], 0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, [1, 3, 1], 0)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, [1, 3, 1], 0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_split_with_sizes_fwd_bwd(self):
        """[graph_capture_bwd] aten::split_with_sizes"""
        op_name = "aten::split_with_sizes"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("split_with_sizes")

            for trial in range(3):
                t_self = torch.randn([5, 5, 5], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, [1, 3, 1], 0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, [1, 3, 1], 0)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, [1, 3, 1], 0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_squeeze_fwd_bwd(self):
        """[make_graphed] aten::squeeze"""
        op_name = "aten::squeeze"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("squeeze")

            def fn(t_self):
                return op_fn(t_self)

            t_self_s = torch.randn([1, 1, 1, 1], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s,))

            for _ in range(3):
                t_self_data = torch.randn([1, 1, 1, 1], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_squeeze_dim_fwd_bwd(self):
        """[graph_capture_bwd] aten::squeeze.dim"""
        op_name = "aten::squeeze.dim"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("squeeze")

            for trial in range(3):
                t_self = torch.randn([1, 1, 1, 1], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, [])
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, [])
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, [])
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_squeeze_dims_fwd_bwd(self):
        """[graph_capture_bwd] aten::squeeze.dims"""
        op_name = "aten::squeeze.dims"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("squeeze")

            for trial in range(3):
                t_self = torch.randn([1, 1, 1, 1], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, [])
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, [])
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, [])
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten__chunk_cat_fwd(self):
        """[graph_capture] aten::_chunk_cat"""
        op_name = "aten::_chunk_cat"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("_chunk_cat")

            for trial in range(3):
                tensors = [torch.randn([1, 2, 3], dtype=torch.float16, device="npu"), torch.randn([1, 2, 3], dtype=torch.float16, device="npu")]
                out_e = op_fn(tensors, -1, 5)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(tensors, -1, 5)
                torch.npu.synchronize()
                tensors_st = [t.clone() for t in tensors]
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(tensors_st, -1, 5)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten__stack_fwd(self):
        """[graph_capture] aten::_stack"""
        op_name = "aten::_stack"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("_stack")

            for trial in range(3):
                tensors = [torch.randn([4, 16], dtype=torch.float16, device="npu"), torch.randn([4, 16], dtype=torch.float16, device="npu")]
                out_e = op_fn(tensors, 0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(tensors, 0)
                torch.npu.synchronize()
                tensors_st = [t.clone() for t in tensors]
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(tensors_st, 0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_sum_to_size_fwd_bwd(self):
        """[graph_capture_bwd] aten::sum_to_size"""
        op_name = "aten::sum_to_size"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("sum_to_size")

            for trial in range(3):
                t_self = torch.randn([5], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, [1])
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, [1])
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, [1])
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_t_fwd_bwd(self):
        """[make_graphed] aten::t"""
        op_name = "aten::t"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("t")

            def fn(t_self):
                return op_fn(t_self)

            t_self_s = torch.randn([1, 2], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s,))

            for _ in range(3):
                t_self_data = torch.randn([1, 2], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_tile_fwd_bwd(self):
        """[graph_capture_bwd] aten::tile"""
        op_name = "aten::tile"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("tile")

            for trial in range(3):
                t_self = torch.randn([2], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, [])
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, [])
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, [])
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_transpose_int_fwd_bwd(self):
        """[graph_capture_bwd] aten::transpose.int"""
        op_name = "aten::transpose.int"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("transpose")

            for trial in range(3):
                t_self = torch.randn([1, 2, 3], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, -1, -2)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, -1, -2)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, -1, -2)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_rot90_fwd_bwd(self):
        """[graph_capture_bwd] aten::rot90"""
        op_name = "aten::rot90"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("rot90")

            for trial in range(3):
                t_self = torch.randn([5, 5, 5], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, 1, [0,1])
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 1, [0,1])
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 1, [0,1])
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_unsqueeze_fwd_bwd(self):
        """[graph_capture_bwd] aten::unsqueeze"""
        op_name = "aten::unsqueeze"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("unsqueeze")

            for trial in range(3):
                t_self = torch.randn([3, 4, 5], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, 0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 0)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_frexp_Tensor_fwd_bwd(self):
        """[make_graphed] aten::frexp.Tensor"""
        op_name = "aten::frexp.Tensor"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("frexp")

            def fn(t_self):
                return op_fn(t_self)

            t_self_s = torch.randn([20], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s,))

            for _ in range(3):
                t_self_data = torch.randn([20], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_clone_fwd_bwd(self):
        """[graph_capture_bwd] aten::clone"""
        op_name = "aten::clone"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("clone")

            for trial in range(3):
                t_self = torch.randn([5, 10, 5], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, memory_format=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, memory_format=None)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, memory_format=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten__grouped_mm_fwd_bwd(self):
        """[graph_capture_bwd] aten::_grouped_mm"""
        op_name = "aten::_grouped_mm"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("_grouped_mm")

            for trial in range(3):
                t_self = torch.randn([4, 16, 32], dtype=torch.float16, device="npu", requires_grad=True)
                mat2 = torch.randn([4, 32, 64], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, mat2, None, None, None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, mat2, None, None, None)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                mat2_st = mat2.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, mat2_st, None, None, None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)
                if mat2.grad is not None and mat2_st.grad is not None:
                    self.assertEqual(mat2_st.grad.cpu(), mat2.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_unbind_int_fwd_bwd(self):
        """[graph_capture_bwd] aten::unbind.int"""
        op_name = "aten::unbind.int"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("unbind")

            for trial in range(3):
                t_self = torch.randn([5], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, 0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 0)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten__to_copy_fwd_bwd(self):
        """[graph_capture_bwd] aten::_to_copy"""
        op_name = "aten::_to_copy"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("_to_copy")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, dtype=None, layout=None, device=None, pin_memory=None, non_blocking=False, memory_format=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, dtype=None, layout=None, device=None, pin_memory=None, non_blocking=False, memory_format=None)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, dtype=None, layout=None, device=None, pin_memory=None, non_blocking=False, memory_format=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_lift_fwd(self):
        """[graph_capture] aten::lift"""
        op_name = "aten::lift"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("lift")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_lift_fresh_fwd(self):
        """[graph_capture] aten::lift_fresh"""
        op_name = "aten::lift_fresh"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("lift_fresh")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_masked_fill_Scalar_fwd_bwd(self):
        """[graph_capture_bwd] aten::masked_fill.Scalar"""
        op_name = "aten::masked_fill.Scalar"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("masked_fill")

            for trial in range(3):
                t_self = torch.randn([5, 5], dtype=torch.float16, device="npu", requires_grad=True)
                mask = torch.randint(0, 2, [5, 5], device="npu").bool()
                out_e = op_fn(t_self, mask, 10)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, mask, 10)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                mask_st = mask.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, mask_st, 10)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)
                if mask.grad is not None and mask_st.grad is not None:
                    self.assertEqual(mask_st.grad.cpu(), mask.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_masked_fill_Tensor_fwd_bwd(self):
        """[make_graphed] aten::masked_fill.Tensor"""
        op_name = "aten::masked_fill.Tensor"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("masked_fill")

            def fn(t_self, mask, value):
                return op_fn(t_self, mask, value)

            t_self_s = torch.randn([5, 5], dtype=torch.float16, device="npu", requires_grad=True)
            mask_s = torch.randint(0, 2, [5, 5], device="npu").bool()
            value_s = torch.randn([], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s, mask_s, value_s,))

            for _ in range(3):
                t_self_data = torch.randn([5, 5], dtype=torch.float16, device="npu")
                mask_data = torch.randint(0, 2, [5, 5], device="npu").bool()
                value_data = torch.randn([], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                mask_e = mask_data.clone()
                value_e = value_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e, mask_e, value_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                mask_g = mask_data.clone()
                value_g = value_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g, mask_g, value_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)
                if mask_e.grad is not None and mask_g.grad is not None:
                    self.assertEqual(mask_g.grad.cpu(), mask_e.grad.cpu(), atol=1e-3, rtol=1e-3)
                if value_e.grad is not None and value_g.grad is not None:
                    self.assertEqual(value_g.grad.cpu(), value_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            mask_s = None
            value_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_masked_scatter_fwd_bwd(self):
        """[make_graphed] aten::masked_scatter"""
        op_name = "aten::masked_scatter"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("masked_scatter")

            def fn(t_self, mask, source):
                return op_fn(t_self, mask, source)

            t_self_s = torch.randn([5, 5], dtype=torch.float16, device="npu", requires_grad=True)
            mask_s = torch.randint(0, 2, [5, 5], device="npu").bool()
            source_s = torch.randn([5, 5], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s, mask_s, source_s,))

            for _ in range(3):
                t_self_data = torch.randn([5, 5], dtype=torch.float16, device="npu")
                mask_data = torch.randint(0, 2, [5, 5], device="npu").bool()
                source_data = torch.randn([5, 5], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                mask_e = mask_data.clone()
                source_e = source_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e, mask_e, source_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                mask_g = mask_data.clone()
                source_g = source_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g, mask_g, source_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)
                if mask_e.grad is not None and mask_g.grad is not None:
                    self.assertEqual(mask_g.grad.cpu(), mask_e.grad.cpu(), atol=1e-3, rtol=1e-3)
                if source_e.grad is not None and source_g.grad is not None:
                    self.assertEqual(source_g.grad.cpu(), source_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            mask_s = None
            source_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_put_fwd_bwd(self):
        """[graph_capture_bwd] aten::put"""
        op_name = "aten::put"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("put")

            for trial in range(3):
                t_self = torch.randn([3, 3], dtype=torch.float16, device="npu", requires_grad=True)
                index = torch.randint(0, 10, [3], dtype=torch.int64, device="npu")
                source = torch.randn([3], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, index, source, False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, index, source, False)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                index_st = index.clone()
                source_st = source.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, index_st, source_st, False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)
                if index.grad is not None and index_st.grad is not None:
                    self.assertEqual(index_st.grad.cpu(), index.grad.cpu(), atol=1e-3, rtol=1e-3)
                if source.grad is not None and source_st.grad is not None:
                    self.assertEqual(source_st.grad.cpu(), source.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_bitwise_left_shift_Tensor_Scalar_fwd(self):
        """[graph_capture] aten::bitwise_left_shift.Tensor_Scalar"""
        op_name = "aten::bitwise_left_shift.Tensor_Scalar"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("bitwise_left_shift")

            for trial in range(3):
                t_self = torch.randint(0, 10, [5, 1], dtype=torch.int32, device="npu")
                out_e = op_fn(t_self, 1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 1)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_bitwise_left_shift_Scalar_Tensor_fwd(self):
        """[graph_capture] aten::bitwise_left_shift.Scalar_Tensor"""
        op_name = "aten::bitwise_left_shift.Scalar_Tensor"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("bitwise_left_shift")

            for trial in range(3):
                other = torch.randint(0, 10, [5, 1], dtype=torch.int32, device="npu")
                out_e = op_fn(1, other)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(1, other)
                torch.npu.synchronize()
                other_st = other.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(1, other_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_bitwise_right_shift_Tensor_Scalar_fwd(self):
        """[graph_capture] aten::bitwise_right_shift.Tensor_Scalar"""
        op_name = "aten::bitwise_right_shift.Tensor_Scalar"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("bitwise_right_shift")

            for trial in range(3):
                t_self = torch.randint(0, 10, [5, 1], dtype=torch.int32, device="npu")
                out_e = op_fn(t_self, 1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 1)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_bitwise_right_shift_Scalar_Tensor_fwd(self):
        """[graph_capture] aten::bitwise_right_shift.Scalar_Tensor"""
        op_name = "aten::bitwise_right_shift.Scalar_Tensor"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("bitwise_right_shift")

            for trial in range(3):
                other = torch.randint(0, 10, [5, 1], dtype=torch.int32, device="npu")
                out_e = op_fn(1, other)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(1, other)
                torch.npu.synchronize()
                other_st = other.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(1, other_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_cross_entropy_loss_fwd_bwd(self):
        """[graph_capture_bwd] aten::cross_entropy_loss"""
        op_name = "aten::cross_entropy_loss"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("cross_entropy_loss")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                target = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, target, None, 1, -100, 0.0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, target, None, 1, -100, 0.0)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                target_st = target.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, target_st, None, 1, -100, 0.0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)
                if target.grad is not None and target_st.grad is not None:
                    self.assertEqual(target_st.grad.cpu(), target.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_linalg_vander_fwd_bwd(self):
        """[graph_capture_bwd] aten::linalg_vander"""
        op_name = "aten::linalg_vander"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("linalg_vander")

            for trial in range(3):
                x = torch.randn([3], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(x, N=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x, N=None)
                torch.npu.synchronize()
                x_st = x.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x_st, N=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if x.grad is not None and x_st.grad is not None:
                    self.assertEqual(x_st.grad.cpu(), x.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_cholesky_solve_fwd_bwd(self):
        """[graph_capture_bwd] aten::cholesky_solve"""
        op_name = "aten::cholesky_solve"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("cholesky_solve")

            for trial in range(3):
                t_self = torch.randn([5, 5], dtype=torch.float16, device="npu", requires_grad=True)
                input2 = torch.randn([5, 5], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, input2, False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, input2, False)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                input2_st = input2.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, input2_st, False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)
                if input2.grad is not None and input2_st.grad is not None:
                    self.assertEqual(input2_st.grad.cpu(), input2.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_dist_fwd_bwd(self):
        """[graph_capture_bwd] aten::dist"""
        op_name = "aten::dist"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("dist")

            for trial in range(3):
                t_self = torch.randn([5, 5, 5], dtype=torch.float16, device="npu", requires_grad=True)
                other = torch.randn([5, 5, 5], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, other, 2)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, other, 2)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                other_st = other.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, other_st, 2)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)
                if other.grad is not None and other_st.grad is not None:
                    self.assertEqual(other_st.grad.cpu(), other.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_normal_functional_fwd(self):
        """[graph_capture] aten::normal_functional"""
        op_name = "aten::normal_functional"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("normal_functional")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, 0, 1, generator=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 0, 1, generator=None)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 0, 1, generator=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_alias_fwd_bwd(self):
        """[make_graphed] aten::alias"""
        op_name = "aten::alias"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("alias")

            def fn(t_self):
                return op_fn(t_self)

            t_self_s = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s,))

            for _ in range(3):
                t_self_data = torch.randn([4, 16], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_nll_loss_nd_fwd_bwd(self):
        """[graph_capture_bwd] aten::nll_loss_nd"""
        op_name = "aten::nll_loss_nd"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("nll_loss_nd")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                target = torch.randint(0, 10, [4], dtype=torch.int64, device="npu")
                out_e = op_fn(t_self, target, None, 1, -100)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, target, None, 1, -100)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                target_st = target.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, target_st, None, 1, -100)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)
                if target.grad is not None and target_st.grad is not None:
                    self.assertEqual(target_st.grad.cpu(), target.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_nll_loss_fwd_bwd(self):
        """[graph_capture_bwd] aten::nll_loss"""
        op_name = "aten::nll_loss"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("nll_loss")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                target = torch.randint(0, 10, [4], dtype=torch.int64, device="npu")
                out_e = op_fn(t_self, target, None, 1, -100)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, target, None, 1, -100)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                target_st = target.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, target_st, None, 1, -100)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)
                if target.grad is not None and target_st.grad is not None:
                    self.assertEqual(target_st.grad.cpu(), target.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_nll_loss2d_fwd_bwd(self):
        """[graph_capture_bwd] aten::nll_loss2d"""
        op_name = "aten::nll_loss2d"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("nll_loss2d")

            for trial in range(3):
                t_self = torch.randn([4, 16, 4, 4], dtype=torch.float16, device="npu", requires_grad=True)
                target = torch.randint(0, 10, [4, 4, 4], dtype=torch.int64, device="npu")
                out_e = op_fn(t_self, target, None, 1, -100)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, target, None, 1, -100)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                target_st = target.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, target_st, None, 1, -100)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)
                if target.grad is not None and target_st.grad is not None:
                    self.assertEqual(target_st.grad.cpu(), target.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten__pad_circular_fwd_bwd(self):
        """[graph_capture_bwd] aten::_pad_circular"""
        op_name = "aten::_pad_circular"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("_pad_circular")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, [0])
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, [0])
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, [0])
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_isinf_fwd(self):
        """[graph_capture] aten::isinf"""
        op_name = "aten::isinf"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("isinf")

            for trial in range(3):
                t_self = torch.randn([20, 20], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_special_xlog1py_self_scalar_fwd_bwd(self):
        """[graph_capture_bwd] aten::special_xlog1py.self_scalar"""
        op_name = "aten::special_xlog1py.self_scalar"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("special_xlog1py")

            for trial in range(3):
                other = torch.randn([5, 1], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(1, other)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(1, other)
                torch.npu.synchronize()
                other_st = other.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(1, other_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if other.grad is not None and other_st.grad is not None:
                    self.assertEqual(other_st.grad.cpu(), other.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_special_xlog1py_other_scalar_fwd_bwd(self):
        """[graph_capture_bwd] aten::special_xlog1py.other_scalar"""
        op_name = "aten::special_xlog1py.other_scalar"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("special_xlog1py")

            for trial in range(3):
                t_self = torch.randn([5, 1], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, 1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 1)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_special_zeta_self_scalar_fwd_bwd(self):
        """[graph_capture_bwd] aten::special_zeta.self_scalar"""
        op_name = "aten::special_zeta.self_scalar"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("special_zeta")

            for trial in range(3):
                other = torch.randn([5, 1], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(1, other)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(1, other)
                torch.npu.synchronize()
                other_st = other.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(1, other_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if other.grad is not None and other_st.grad is not None:
                    self.assertEqual(other_st.grad.cpu(), other.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_fft_fft_fwd_bwd(self):
        """[graph_capture_bwd] aten::fft_fft"""
        op_name = "aten::fft_fft"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("fft_fft")

            for trial in range(3):
                t_self = torch.randn([5, 6, 7], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, n=10, dim=1, norm='ortho')
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, n=10, dim=1, norm='ortho')
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, n=10, dim=1, norm='ortho')
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_fft_ifft_fwd_bwd(self):
        """[graph_capture_bwd] aten::fft_ifft"""
        op_name = "aten::fft_ifft"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("fft_ifft")

            for trial in range(3):
                t_self = torch.randn([5, 6, 7], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, n=10, dim=1, norm='ortho')
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, n=10, dim=1, norm='ortho')
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, n=10, dim=1, norm='ortho')
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_fft_rfft_fwd_bwd(self):
        """[graph_capture_bwd] aten::fft_rfft"""
        op_name = "aten::fft_rfft"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("fft_rfft")

            for trial in range(3):
                t_self = torch.randn([5, 6, 7], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, n=10, dim=1, norm='ortho')
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, n=10, dim=1, norm='ortho')
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, n=10, dim=1, norm='ortho')
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_fft_irfft_fwd_bwd(self):
        """[graph_capture_bwd] aten::fft_irfft"""
        op_name = "aten::fft_irfft"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("fft_irfft")

            for trial in range(3):
                t_self = torch.randn([5, 6, 7], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, n=10, dim=1, norm='ortho')
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, n=10, dim=1, norm='ortho')
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, n=10, dim=1, norm='ortho')
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_fft_hfft_fwd_bwd(self):
        """[graph_capture_bwd] aten::fft_hfft"""
        op_name = "aten::fft_hfft"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("fft_hfft")

            for trial in range(3):
                t_self = torch.randn([5, 6, 7], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, n=10, dim=1, norm='ortho')
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, n=10, dim=1, norm='ortho')
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, n=10, dim=1, norm='ortho')
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_fft_ihfft_fwd_bwd(self):
        """[graph_capture_bwd] aten::fft_ihfft"""
        op_name = "aten::fft_ihfft"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("fft_ihfft")

            for trial in range(3):
                t_self = torch.randn([5, 6, 7], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, n=10, dim=1, norm='ortho')
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, n=10, dim=1, norm='ortho')
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, n=10, dim=1, norm='ortho')
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_fft_fft2_fwd_bwd(self):
        """[graph_capture_bwd] aten::fft_fft2"""
        op_name = "aten::fft_fft2"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("fft_fft2")

            for trial in range(3):
                t_self = torch.randn([5, 6, 7], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, s=[3, 10], dim=[1, 2], norm='ortho')
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, s=[3, 10], dim=[1, 2], norm='ortho')
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, s=[3, 10], dim=[1, 2], norm='ortho')
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_fft_ifft2_fwd_bwd(self):
        """[graph_capture_bwd] aten::fft_ifft2"""
        op_name = "aten::fft_ifft2"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("fft_ifft2")

            for trial in range(3):
                t_self = torch.randn([5, 6, 7], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, s=[3, 10], dim=[1, 2], norm='ortho')
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, s=[3, 10], dim=[1, 2], norm='ortho')
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, s=[3, 10], dim=[1, 2], norm='ortho')
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_fft_rfft2_fwd_bwd(self):
        """[graph_capture_bwd] aten::fft_rfft2"""
        op_name = "aten::fft_rfft2"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("fft_rfft2")

            for trial in range(3):
                t_self = torch.randn([5, 6, 7], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, s=[3, 10], dim=[1, 2], norm='ortho')
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, s=[3, 10], dim=[1, 2], norm='ortho')
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, s=[3, 10], dim=[1, 2], norm='ortho')
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_fft_irfft2_fwd_bwd(self):
        """[graph_capture_bwd] aten::fft_irfft2"""
        op_name = "aten::fft_irfft2"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("fft_irfft2")

            for trial in range(3):
                t_self = torch.randn([5, 6, 7], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, s=[3, 10], dim=[1, 2], norm='ortho')
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, s=[3, 10], dim=[1, 2], norm='ortho')
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, s=[3, 10], dim=[1, 2], norm='ortho')
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_fft_hfft2_fwd_bwd(self):
        """[graph_capture_bwd] aten::fft_hfft2"""
        op_name = "aten::fft_hfft2"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("fft_hfft2")

            for trial in range(3):
                t_self = torch.randn([5, 6, 7], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, s=[3, 10], dim=[1, 2], norm='ortho')
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, s=[3, 10], dim=[1, 2], norm='ortho')
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, s=[3, 10], dim=[1, 2], norm='ortho')
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_fft_ihfft2_fwd_bwd(self):
        """[graph_capture_bwd] aten::fft_ihfft2"""
        op_name = "aten::fft_ihfft2"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("fft_ihfft2")

            for trial in range(3):
                t_self = torch.randn([5, 6, 7], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, s=[3, 10], dim=[1, 2], norm='ortho')
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, s=[3, 10], dim=[1, 2], norm='ortho')
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, s=[3, 10], dim=[1, 2], norm='ortho')
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_fft_fftn_fwd_bwd(self):
        """[graph_capture_bwd] aten::fft_fftn"""
        op_name = "aten::fft_fftn"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("fft_fftn")

            for trial in range(3):
                t_self = torch.randn([5, 6, 7], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, s=[3, 10], dim=[1, 2], norm='ortho')
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, s=[3, 10], dim=[1, 2], norm='ortho')
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, s=[3, 10], dim=[1, 2], norm='ortho')
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_fft_ifftn_fwd_bwd(self):
        """[graph_capture_bwd] aten::fft_ifftn"""
        op_name = "aten::fft_ifftn"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("fft_ifftn")

            for trial in range(3):
                t_self = torch.randn([5, 6, 7], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, s=[3, 10], dim=[1, 2], norm='ortho')
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, s=[3, 10], dim=[1, 2], norm='ortho')
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, s=[3, 10], dim=[1, 2], norm='ortho')
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_fft_rfftn_fwd_bwd(self):
        """[graph_capture_bwd] aten::fft_rfftn"""
        op_name = "aten::fft_rfftn"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("fft_rfftn")

            for trial in range(3):
                t_self = torch.randn([5, 6, 7], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, s=[3, 10], dim=[1, 2], norm='ortho')
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, s=[3, 10], dim=[1, 2], norm='ortho')
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, s=[3, 10], dim=[1, 2], norm='ortho')
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_fft_irfftn_fwd_bwd(self):
        """[graph_capture_bwd] aten::fft_irfftn"""
        op_name = "aten::fft_irfftn"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("fft_irfftn")

            for trial in range(3):
                t_self = torch.randn([5, 6, 7], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, s=[3, 10], dim=[1, 2], norm='ortho')
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, s=[3, 10], dim=[1, 2], norm='ortho')
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, s=[3, 10], dim=[1, 2], norm='ortho')
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_fft_hfftn_fwd_bwd(self):
        """[graph_capture_bwd] aten::fft_hfftn"""
        op_name = "aten::fft_hfftn"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("fft_hfftn")

            for trial in range(3):
                t_self = torch.randn([5, 6, 7], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, s=[3, 10], dim=[1, 2], norm='ortho')
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, s=[3, 10], dim=[1, 2], norm='ortho')
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, s=[3, 10], dim=[1, 2], norm='ortho')
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_fft_ihfftn_fwd_bwd(self):
        """[graph_capture_bwd] aten::fft_ihfftn"""
        op_name = "aten::fft_ihfftn"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("fft_ihfftn")

            for trial in range(3):
                t_self = torch.randn([5, 6, 7], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, s=[3, 10], dim=[1, 2], norm='ortho')
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, s=[3, 10], dim=[1, 2], norm='ortho')
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, s=[3, 10], dim=[1, 2], norm='ortho')
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_linalg_lstsq_fwd_bwd(self):
        """[graph_capture_bwd] aten::linalg_lstsq"""
        op_name = "aten::linalg_lstsq"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("linalg_lstsq")

            for trial in range(3):
                t_self = torch.randn([2, 3], dtype=torch.float16, device="npu", requires_grad=True)
                b = torch.randn([2, 3], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, b, None, driver=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, b, None, driver=None)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                b_st = b.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, b_st, None, driver=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)
                if b.grad is not None and b_st.grad is not None:
                    self.assertEqual(b_st.grad.cpu(), b.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten__test_parallel_materialize_fwd(self):
        """[graph_capture] aten::_test_parallel_materialize"""
        op_name = "aten::_test_parallel_materialize"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("_test_parallel_materialize")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, 0, False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 0, False)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 0, False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten__test_warn_in_autograd_fwd_bwd(self):
        """[make_graphed] aten::_test_warn_in_autograd"""
        op_name = "aten::_test_warn_in_autograd"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("_test_warn_in_autograd")

            def fn(t_self):
                return op_fn(t_self)

            t_self_s = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s,))

            for _ in range(3):
                t_self_data = torch.randn([4, 16], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten__test_autograd_multiple_dispatch_fullcoverage_fwd_bwd(self):
        """[make_graphed] aten::_test_autograd_multiple_dispatch.fullcoverage"""
        op_name = "aten::_test_autograd_multiple_dispatch.fullcoverage"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("_test_autograd_multiple_dispatch")

            def fn(t_self):
                return op_fn(t_self)

            t_self_s = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s,))

            for _ in range(3):
                t_self_data = torch.randn([4, 16], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten__test_autograd_multiple_dispatch_ntonly_fwd_bwd(self):
        """[graph_capture_bwd] aten::_test_autograd_multiple_dispatch.ntonly"""
        op_name = "aten::_test_autograd_multiple_dispatch.ntonly"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("_test_autograd_multiple_dispatch")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, False)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten__test_autograd_multiple_dispatch_view_fwd_bwd(self):
        """[make_graphed] aten::_test_autograd_multiple_dispatch_view"""
        op_name = "aten::_test_autograd_multiple_dispatch_view"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("_test_autograd_multiple_dispatch_view")

            def fn(t_self):
                return op_fn(t_self)

            t_self_s = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s,))

            for _ in range(3):
                t_self_data = torch.randn([4, 16], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten__safe_softmax_fwd_bwd(self):
        """[graph_capture_bwd] aten::_safe_softmax"""
        op_name = "aten::_safe_softmax"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("_safe_softmax")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, 0, None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 0, None)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 0, None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_special_chebyshev_polynomial_t_x_scalar_fwd(self):
        """[graph_capture] aten::special_chebyshev_polynomial_t.x_scalar"""
        op_name = "aten::special_chebyshev_polynomial_t.x_scalar"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("special_chebyshev_polynomial_t")

            for trial in range(3):
                n = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(1, n)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(1, n)
                torch.npu.synchronize()
                n_st = n.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(1, n_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_special_chebyshev_polynomial_t_n_scalar_fwd(self):
        """[graph_capture] aten::special_chebyshev_polynomial_t.n_scalar"""
        op_name = "aten::special_chebyshev_polynomial_t.n_scalar"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("special_chebyshev_polynomial_t")

            for trial in range(3):
                x = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(x, 1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x, 1)
                torch.npu.synchronize()
                x_st = x.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x_st, 1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_special_chebyshev_polynomial_u_x_scalar_fwd(self):
        """[graph_capture] aten::special_chebyshev_polynomial_u.x_scalar"""
        op_name = "aten::special_chebyshev_polynomial_u.x_scalar"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("special_chebyshev_polynomial_u")

            for trial in range(3):
                n = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(1, n)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(1, n)
                torch.npu.synchronize()
                n_st = n.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(1, n_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_special_chebyshev_polynomial_u_n_scalar_fwd(self):
        """[graph_capture] aten::special_chebyshev_polynomial_u.n_scalar"""
        op_name = "aten::special_chebyshev_polynomial_u.n_scalar"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("special_chebyshev_polynomial_u")

            for trial in range(3):
                x = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(x, 1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x, 1)
                torch.npu.synchronize()
                x_st = x.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x_st, 1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_special_chebyshev_polynomial_v_x_scalar_fwd(self):
        """[graph_capture] aten::special_chebyshev_polynomial_v.x_scalar"""
        op_name = "aten::special_chebyshev_polynomial_v.x_scalar"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("special_chebyshev_polynomial_v")

            for trial in range(3):
                n = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(1, n)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(1, n)
                torch.npu.synchronize()
                n_st = n.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(1, n_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_special_chebyshev_polynomial_v_n_scalar_fwd(self):
        """[graph_capture] aten::special_chebyshev_polynomial_v.n_scalar"""
        op_name = "aten::special_chebyshev_polynomial_v.n_scalar"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("special_chebyshev_polynomial_v")

            for trial in range(3):
                x = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(x, 1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x, 1)
                torch.npu.synchronize()
                x_st = x.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x_st, 1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_special_chebyshev_polynomial_w_x_scalar_fwd(self):
        """[graph_capture] aten::special_chebyshev_polynomial_w.x_scalar"""
        op_name = "aten::special_chebyshev_polynomial_w.x_scalar"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("special_chebyshev_polynomial_w")

            for trial in range(3):
                n = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(1, n)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(1, n)
                torch.npu.synchronize()
                n_st = n.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(1, n_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_special_chebyshev_polynomial_w_n_scalar_fwd(self):
        """[graph_capture] aten::special_chebyshev_polynomial_w.n_scalar"""
        op_name = "aten::special_chebyshev_polynomial_w.n_scalar"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("special_chebyshev_polynomial_w")

            for trial in range(3):
                x = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(x, 1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x, 1)
                torch.npu.synchronize()
                x_st = x.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x_st, 1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_special_hermite_polynomial_h_x_scalar_fwd(self):
        """[graph_capture] aten::special_hermite_polynomial_h.x_scalar"""
        op_name = "aten::special_hermite_polynomial_h.x_scalar"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("special_hermite_polynomial_h")

            for trial in range(3):
                n = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(1, n)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(1, n)
                torch.npu.synchronize()
                n_st = n.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(1, n_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_special_hermite_polynomial_h_n_scalar_fwd(self):
        """[graph_capture] aten::special_hermite_polynomial_h.n_scalar"""
        op_name = "aten::special_hermite_polynomial_h.n_scalar"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("special_hermite_polynomial_h")

            for trial in range(3):
                x = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(x, 1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x, 1)
                torch.npu.synchronize()
                x_st = x.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x_st, 1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_special_hermite_polynomial_he_x_scalar_fwd(self):
        """[graph_capture] aten::special_hermite_polynomial_he.x_scalar"""
        op_name = "aten::special_hermite_polynomial_he.x_scalar"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("special_hermite_polynomial_he")

            for trial in range(3):
                n = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(1, n)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(1, n)
                torch.npu.synchronize()
                n_st = n.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(1, n_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_special_hermite_polynomial_he_n_scalar_fwd(self):
        """[graph_capture] aten::special_hermite_polynomial_he.n_scalar"""
        op_name = "aten::special_hermite_polynomial_he.n_scalar"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("special_hermite_polynomial_he")

            for trial in range(3):
                x = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(x, 1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x, 1)
                torch.npu.synchronize()
                x_st = x.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x_st, 1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_special_laguerre_polynomial_l_x_scalar_fwd(self):
        """[graph_capture] aten::special_laguerre_polynomial_l.x_scalar"""
        op_name = "aten::special_laguerre_polynomial_l.x_scalar"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("special_laguerre_polynomial_l")

            for trial in range(3):
                n = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(1, n)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(1, n)
                torch.npu.synchronize()
                n_st = n.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(1, n_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_special_laguerre_polynomial_l_n_scalar_fwd(self):
        """[graph_capture] aten::special_laguerre_polynomial_l.n_scalar"""
        op_name = "aten::special_laguerre_polynomial_l.n_scalar"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("special_laguerre_polynomial_l")

            for trial in range(3):
                x = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(x, 1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x, 1)
                torch.npu.synchronize()
                x_st = x.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x_st, 1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_special_legendre_polynomial_p_x_scalar_fwd(self):
        """[graph_capture] aten::special_legendre_polynomial_p.x_scalar"""
        op_name = "aten::special_legendre_polynomial_p.x_scalar"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("special_legendre_polynomial_p")

            for trial in range(3):
                n = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(1, n)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(1, n)
                torch.npu.synchronize()
                n_st = n.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(1, n_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_special_legendre_polynomial_p_n_scalar_fwd(self):
        """[graph_capture] aten::special_legendre_polynomial_p.n_scalar"""
        op_name = "aten::special_legendre_polynomial_p.n_scalar"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("special_legendre_polynomial_p")

            for trial in range(3):
                x = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(x, 1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x, 1)
                torch.npu.synchronize()
                x_st = x.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x_st, 1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_special_shifted_chebyshev_polynomial_t_x_scalar_fwd(self):
        """[graph_capture] aten::special_shifted_chebyshev_polynomial_t.x_scalar"""
        op_name = "aten::special_shifted_chebyshev_polynomial_t.x_scalar"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("special_shifted_chebyshev_polynomial_t")

            for trial in range(3):
                n = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(1, n)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(1, n)
                torch.npu.synchronize()
                n_st = n.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(1, n_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_special_shifted_chebyshev_polynomial_t_n_scalar_fwd(self):
        """[graph_capture] aten::special_shifted_chebyshev_polynomial_t.n_scalar"""
        op_name = "aten::special_shifted_chebyshev_polynomial_t.n_scalar"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("special_shifted_chebyshev_polynomial_t")

            for trial in range(3):
                x = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(x, 1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x, 1)
                torch.npu.synchronize()
                x_st = x.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x_st, 1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_special_shifted_chebyshev_polynomial_u_x_scalar_fwd(self):
        """[graph_capture] aten::special_shifted_chebyshev_polynomial_u.x_scalar"""
        op_name = "aten::special_shifted_chebyshev_polynomial_u.x_scalar"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("special_shifted_chebyshev_polynomial_u")

            for trial in range(3):
                n = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(1, n)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(1, n)
                torch.npu.synchronize()
                n_st = n.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(1, n_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_special_shifted_chebyshev_polynomial_u_n_scalar_fwd(self):
        """[graph_capture] aten::special_shifted_chebyshev_polynomial_u.n_scalar"""
        op_name = "aten::special_shifted_chebyshev_polynomial_u.n_scalar"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("special_shifted_chebyshev_polynomial_u")

            for trial in range(3):
                x = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(x, 1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x, 1)
                torch.npu.synchronize()
                x_st = x.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x_st, 1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_special_shifted_chebyshev_polynomial_v_x_scalar_fwd(self):
        """[graph_capture] aten::special_shifted_chebyshev_polynomial_v.x_scalar"""
        op_name = "aten::special_shifted_chebyshev_polynomial_v.x_scalar"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("special_shifted_chebyshev_polynomial_v")

            for trial in range(3):
                n = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(1, n)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(1, n)
                torch.npu.synchronize()
                n_st = n.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(1, n_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_special_shifted_chebyshev_polynomial_v_n_scalar_fwd(self):
        """[graph_capture] aten::special_shifted_chebyshev_polynomial_v.n_scalar"""
        op_name = "aten::special_shifted_chebyshev_polynomial_v.n_scalar"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("special_shifted_chebyshev_polynomial_v")

            for trial in range(3):
                x = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(x, 1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x, 1)
                torch.npu.synchronize()
                x_st = x.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x_st, 1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_special_shifted_chebyshev_polynomial_w_x_scalar_fwd(self):
        """[graph_capture] aten::special_shifted_chebyshev_polynomial_w.x_scalar"""
        op_name = "aten::special_shifted_chebyshev_polynomial_w.x_scalar"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("special_shifted_chebyshev_polynomial_w")

            for trial in range(3):
                n = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(1, n)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(1, n)
                torch.npu.synchronize()
                n_st = n.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(1, n_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_aten_special_shifted_chebyshev_polynomial_w_n_scalar_fwd(self):
        """[graph_capture] aten::special_shifted_chebyshev_polynomial_w.n_scalar"""
        op_name = "aten::special_shifted_chebyshev_polynomial_w.n_scalar"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("special_shifted_chebyshev_polynomial_w")

            for trial in range(3):
                x = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(x, 1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x, 1)
                torch.npu.synchronize()
                x_st = x.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x_st, 1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "aten_composite", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "aten_composite", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()


if __name__ == "__main__":
    run_tests()
