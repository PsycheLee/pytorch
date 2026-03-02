#!/usr/bin/env python3
"""
ACLGraph NPU 自定义算子测试 — npu:: ops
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


class TestAclgraphCustomOps(TestCase):
    """ACLGraph NPU 自定义算子测试（npu:: ops）"""

    @classmethod
    def tearDownClass(cls):
        super().tearDownClass()
        _report.print_summary()
        _report.export_all()

    def test_aclgraph_npu_ffn_worker_scheduler_fwd(self):
        """[graph_capture] npu::ffn_worker_scheduler"""
        op_name = "npu::ffn_worker_scheduler"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("ffn_worker_scheduler")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, sync_group_size=1, execute_mode=0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, sync_group_size=1, execute_mode=0)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, sync_group_size=1, execute_mode=0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_attention_worker_scheduler_fwd(self):
        """[graph_capture] npu::attention_worker_scheduler"""
        op_name = "npu::attention_worker_scheduler"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("attention_worker_scheduler")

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

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_top_k_top_p_sample_fwd(self):
        """[graph_capture] npu::npu_top_k_top_p_sample"""
        op_name = "npu::npu_top_k_top_p_sample"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_top_k_top_p_sample")

            for trial in range(3):
                logits = torch.randn([4, 16], dtype=torch.float16, device="npu")
                top_k = torch.randn([4, 16], dtype=torch.float16, device="npu")
                top_p = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(logits, top_k, top_p, q=None, min_ps=None, eps=1e-8, is_need_logits=False, top_k_guess=32, ks_max=1024, input_is_logits=True, post_sample='qSample', generator=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(logits, top_k, top_p, q=None, min_ps=None, eps=1e-8, is_need_logits=False, top_k_guess=32, ks_max=1024, input_is_logits=True, post_sample='qSample', generator=None)
                torch.npu.synchronize()
                logits_st = logits.clone()
                top_k_st = top_k.clone()
                top_p_st = top_p.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(logits_st, top_k_st, top_p_st, q=None, min_ps=None, eps=1e-8, is_need_logits=False, top_k_guess=32, ks_max=1024, input_is_logits=True, post_sample='qSample', generator=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_gather_backward_fwd(self):
        """[graph_capture] npu::npu_gather_backward"""
        op_name = "npu::npu_gather_backward"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_gather_backward")

            for trial in range(3):
                grad = torch.randn([4, 16], dtype=torch.float16, device="npu")
                index = torch.randint(0, 10, [4, 16], dtype=torch.int64, device="npu")
                out_e = op_fn(grad, [0], 0, index, False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(grad, [0], 0, index, False)
                torch.npu.synchronize()
                grad_st = grad.clone()
                index_st = index.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(grad_st, [0], 0, index_st, False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_gelu_fwd_bwd(self):
        """[graph_capture_bwd] npu::npu_gelu"""
        op_name = "npu::npu_gelu"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_gelu")

            for trial in range(3):
                t_self = torch.randn([4, 64], dtype=torch.float16, device="npu", requires_grad=True)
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

            _report.record(op_name, "custom", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_gelu_backward_fwd(self):
        """[graph_capture] npu::npu_gelu_backward"""
        op_name = "npu::npu_gelu_backward"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_gelu_backward")

            for trial in range(3):
                grad_output = torch.randn([4, 16], dtype=torch.float16, device="npu")
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(grad_output, t_self, approximate='none')
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(grad_output, t_self, approximate='none')
                torch.npu.synchronize()
                grad_output_st = grad_output.clone()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(grad_output_st, t_self_st, approximate='none')
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_gelu_mul_fwd(self):
        """[graph_capture] npu::npu_gelu_mul"""
        op_name = "npu::npu_gelu_mul"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_gelu_mul")

            for trial in range(3):
                t_input = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_input, approximate='none')
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_input, approximate='none')
                torch.npu.synchronize()
                t_input_st = t_input.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_input_st, approximate='none')
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_gelu_quant_fwd(self):
        """[graph_capture] npu::npu_gelu_quant"""
        op_name = "npu::npu_gelu_quant"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_gelu_quant")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, input_scale=None, input_offset=None, approximate='none', quant_mode='dynamic', dst_type=None, round_mode='rint')
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, input_scale=None, input_offset=None, approximate='none', quant_mode='dynamic', dst_type=None, round_mode='rint')
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, input_scale=None, input_offset=None, approximate='none', quant_mode='dynamic', dst_type=None, round_mode='rint')
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu__conv_depthwise2d_backward_fwd(self):
        """[graph_capture] npu::_conv_depthwise2d_backward"""
        op_name = "npu::_conv_depthwise2d_backward"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("_conv_depthwise2d_backward")

            for trial in range(3):
                grad_output = torch.randn([4, 16], dtype=torch.float16, device="npu")
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                weight = torch.randn([32, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(grad_output, t_self, weight, [4] * 2, [4] * 2, [4] * 2, [4] * 2)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(grad_output, t_self, weight, [4] * 2, [4] * 2, [4] * 2, [4] * 2)
                torch.npu.synchronize()
                grad_output_st = grad_output.clone()
                t_self_st = t_self.clone()
                weight_st = weight.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(grad_output_st, t_self_st, weight_st, [4] * 2, [4] * 2, [4] * 2, [4] * 2)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu__dropout_with_byte_mask_fwd_bwd(self):
        """[graph_capture_bwd] npu::_dropout_with_byte_mask"""
        op_name = "npu::_dropout_with_byte_mask"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("_dropout_with_byte_mask")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, 0.0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 0.0)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 0.0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu__dropout_with_byte_mask_backward_fwd(self):
        """[graph_capture] npu::_dropout_with_byte_mask_backward"""
        op_name = "npu::_dropout_with_byte_mask_backward"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("_dropout_with_byte_mask_backward")

            for trial in range(3):
                grad_output = torch.randn([4, 16], dtype=torch.float16, device="npu")
                mask = torch.randint(0, 2, [4, 16], device="npu").bool()
                out_e = op_fn(grad_output, mask, 0.0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(grad_output, mask, 0.0)
                torch.npu.synchronize()
                grad_output_st = grad_output.clone()
                mask_st = mask.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(grad_output_st, mask_st, 0.0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu__npu_ciou_fwd_bwd(self):
        """[graph_capture_bwd] npu::_npu_ciou"""
        op_name = "npu::_npu_ciou"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("_npu_ciou")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                gtboxes = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, gtboxes, False, True, 0, False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, gtboxes, False, True, 0, False)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                gtboxes_st = gtboxes.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, gtboxes_st, False, True, 0, False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)
                if gtboxes.grad is not None and gtboxes_st.grad is not None:
                    self.assertEqual(gtboxes_st.grad.cpu(), gtboxes.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu__npu_dropout_fwd_bwd(self):
        """[graph_capture_bwd] npu::_npu_dropout"""
        op_name = "npu::_npu_dropout"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("_npu_dropout")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, 0.0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 0.0)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 0.0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu__npu_dropout_gen_mask_Tensor_fwd(self):
        """[graph_capture] npu::_npu_dropout_gen_mask.Tensor"""
        op_name = "npu::_npu_dropout_gen_mask.Tensor"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("_npu_dropout_gen_mask")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, [0], 0.0, 0, 0, parallel=True, sync=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, [0], 0.0, 0, 0, parallel=True, sync=None)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, [0], 0.0, 0, 0, parallel=True, sync=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_quant_lightning_indexer_fwd(self):
        """[graph_capture] npu::npu_quant_lightning_indexer"""
        op_name = "npu::npu_quant_lightning_indexer"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_quant_lightning_indexer")

            for trial in range(3):
                query = torch.randn([4, 16], dtype=torch.float16, device="npu")
                key = torch.randn([4, 16], dtype=torch.float16, device="npu")
                weights = torch.randn([4, 16], dtype=torch.float16, device="npu")
                query_dequant_scale = torch.randn([4, 16], dtype=torch.float16, device="npu")
                key_dequant_scale = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(query, key, weights, query_dequant_scale, key_dequant_scale, 0, 0, actual_seq_lengths_query=None, actual_seq_lengths_key=None, block_table=None, layout_query="BSND", layout_key="BSND", sparse_count=2048, sparse_mode=3, pre_tokens=9223372036854775807, next_tokens=9223372036854775807)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(query, key, weights, query_dequant_scale, key_dequant_scale, 0, 0, actual_seq_lengths_query=None, actual_seq_lengths_key=None, block_table=None, layout_query="BSND", layout_key="BSND", sparse_count=2048, sparse_mode=3, pre_tokens=9223372036854775807, next_tokens=9223372036854775807)
                torch.npu.synchronize()
                query_st = query.clone()
                key_st = key.clone()
                weights_st = weights.clone()
                query_dequant_scale_st = query_dequant_scale.clone()
                key_dequant_scale_st = key_dequant_scale.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(query_st, key_st, weights_st, query_dequant_scale_st, key_dequant_scale_st, 0, 0, actual_seq_lengths_query=None, actual_seq_lengths_key=None, block_table=None, layout_query="BSND", layout_key="BSND", sparse_count=2048, sparse_mode=3, pre_tokens=9223372036854775807, next_tokens=9223372036854775807)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu__npu_silent_check_fwd(self):
        """[graph_capture] npu::_npu_silent_check"""
        op_name = "npu::_npu_silent_check"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("_npu_silent_check")

            for trial in range(3):
                input_grad = torch.randn([4, 16], dtype=torch.float16, device="npu")
                val = torch.randn([4, 16], dtype=torch.float16, device="npu")
                pre_val = torch.randn([4, 16], dtype=torch.float16, device="npu")
                min_val = torch.randn([4, 16], dtype=torch.float16, device="npu")
                max_val = torch.randn([4, 16], dtype=torch.float16, device="npu")
                val_counter = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(input_grad, val, pre_val, min_val, max_val, val_counter, 0, 0.0, 0.0, 0.0, 0.0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(input_grad, val, pre_val, min_val, max_val, val_counter, 0, 0.0, 0.0, 0.0, 0.0)
                torch.npu.synchronize()
                input_grad_st = input_grad.clone()
                val_st = val.clone()
                pre_val_st = pre_val.clone()
                min_val_st = min_val.clone()
                max_val_st = max_val.clone()
                val_counter_st = val_counter.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(input_grad_st, val_st, pre_val_st, min_val_st, max_val_st, val_counter_st, 0, 0.0, 0.0, 0.0, 0.0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu__npu_silent_check_v2_fwd(self):
        """[graph_capture] npu::_npu_silent_check_v2"""
        op_name = "npu::_npu_silent_check_v2"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("_npu_silent_check_v2")

            for trial in range(3):
                val = torch.randn([4, 16], dtype=torch.float16, device="npu")
                input_grad = torch.randn([4, 16], dtype=torch.float16, device="npu")
                sfda = torch.randn([4, 16], dtype=torch.float16, device="npu")
                step = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(val, input_grad, sfda, step, 0, 0.0, 0.0, 0.0, 0.0, 0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(val, input_grad, sfda, step, 0, 0.0, 0.0, 0.0, 0.0, 0)
                torch.npu.synchronize()
                val_st = val.clone()
                input_grad_st = input_grad.clone()
                sfda_st = sfda.clone()
                step_st = step.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(val_st, input_grad_st, sfda_st, step_st, 0, 0.0, 0.0, 0.0, 0.0, 0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu__npu_silent_check_v3_fwd(self):
        """[graph_capture] npu::_npu_silent_check_v3"""
        op_name = "npu::_npu_silent_check_v3"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("_npu_silent_check_v3")

            for trial in range(3):
                val = torch.randn([4, 16], dtype=torch.float16, device="npu")
                input_grad = torch.randn([4, 16], dtype=torch.float16, device="npu")
                step = torch.randn([4, 16], dtype=torch.float16, device="npu")
                max = torch.randn([4, 16], dtype=torch.float16, device="npu")
                avg = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(val, input_grad, step, max, avg, 0.0, 0.0, 0.0, 0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(val, input_grad, step, max, avg, 0.0, 0.0, 0.0, 0)
                torch.npu.synchronize()
                val_st = val.clone()
                input_grad_st = input_grad.clone()
                step_st = step.clone()
                max_st = max.clone()
                avg_st = avg.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(val_st, input_grad_st, step_st, max_st, avg_st, 0.0, 0.0, 0.0, 0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_batch_norm_gather_stats_update_fwd(self):
        """[graph_capture] npu::batch_norm_gather_stats_update"""
        op_name = "npu::batch_norm_gather_stats_update"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("batch_norm_gather_stats_update")

            for trial in range(3):
                t_input = torch.randn([4, 16], dtype=torch.float16, device="npu")
                mean = torch.randn([4, 16], dtype=torch.float16, device="npu")
                invstd = torch.randn([4, 16], dtype=torch.float16, device="npu")
                counts = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_input, mean, invstd, None, None, 0.0, 0.0, counts)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_input, mean, invstd, None, None, 0.0, 0.0, counts)
                torch.npu.synchronize()
                t_input_st = t_input.clone()
                mean_st = mean.clone()
                invstd_st = invstd.clone()
                counts_st = counts.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_input_st, mean_st, invstd_st, None, None, 0.0, 0.0, counts_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_batch_norm_reduce_fwd(self):
        """[graph_capture] npu::batch_norm_reduce"""
        op_name = "npu::batch_norm_reduce"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("batch_norm_reduce")

            for trial in range(3):
                t_input = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_input, 0.0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_input, 0.0)
                torch.npu.synchronize()
                t_input_st = t_input.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_input_st, 0.0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_crop_and_resize_fwd(self):
        """[graph_capture] npu::crop_and_resize"""
        op_name = "npu::crop_and_resize"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("crop_and_resize")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, [0], [0], 0, "bilinear")
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, [0], [0], 0, "bilinear")
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, [0], [0], 0, "bilinear")
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_decode_jpeg_fwd(self):
        """[graph_capture] npu::decode_jpeg"""
        op_name = "npu::decode_jpeg"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("decode_jpeg")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, [0], 3, False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, [0], 3, False)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, [0], 3, False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_dropout_with_byte_mask_fwd(self):
        """[graph_capture] npu::dropout_with_byte_mask"""
        op_name = "npu::dropout_with_byte_mask"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("dropout_with_byte_mask")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, 0.0, False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 0.0, False)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 0.0, False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_fast_gelu_fwd_bwd(self):
        """[make_graphed] npu::fast_gelu"""
        op_name = "npu::fast_gelu"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("fast_gelu")

            def fn(t_self):
                return op_fn(t_self)

            t_self_s = torch.randn([3, 16, 32], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s,))

            for _ in range(3):
                t_self_data = torch.randn([3, 16, 32], dtype=torch.float16, device="npu")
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

            _report.record(op_name, "custom", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_image_normalize_fwd(self):
        """[graph_capture] npu::image_normalize"""
        op_name = "npu::image_normalize"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("image_normalize")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, 0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 0)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_img_to_tensor_fwd(self):
        """[graph_capture] npu::img_to_tensor"""
        op_name = "npu::img_to_tensor"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("img_to_tensor")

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

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_kl_div_backward_fwd(self):
        """[graph_capture] npu::kl_div_backward"""
        op_name = "npu::kl_div_backward"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("kl_div_backward")

            for trial in range(3):
                grad_output = torch.randn([4, 16], dtype=torch.float16, device="npu")
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                target = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(grad_output, t_self, target, 1, log_target=False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(grad_output, t_self, target, 1, log_target=False)
                torch.npu.synchronize()
                grad_output_st = grad_output.clone()
                t_self_st = t_self.clone()
                target_st = target.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(grad_output_st, t_self_st, target_st, 1, log_target=False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_l1_loss_backward_fwd(self):
        """[graph_capture] npu::l1_loss_backward"""
        op_name = "npu::l1_loss_backward"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("l1_loss_backward")

            for trial in range(3):
                grad_output = torch.randn([4, 16], dtype=torch.float16, device="npu")
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                target = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(grad_output, t_self, target, 0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(grad_output, t_self, target, 0)
                torch.npu.synchronize()
                grad_output_st = grad_output.clone()
                t_self_st = t_self.clone()
                target_st = target.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(grad_output_st, t_self_st, target_st, 0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_slow_conv_dilated2d_backward_fwd(self):
        """[graph_capture] npu::slow_conv_dilated2d_backward"""
        op_name = "npu::slow_conv_dilated2d_backward"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("slow_conv_dilated2d_backward")

            for trial in range(3):
                grad_output = torch.randn([4, 16], dtype=torch.float16, device="npu")
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                weight = torch.randn([32, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(grad_output, t_self, weight, [4] * 2, [4] * 2, [4] * 2, [4] * 2)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(grad_output, t_self, weight, [4] * 2, [4] * 2, [4] * 2, [4] * 2)
                torch.npu.synchronize()
                grad_output_st = grad_output.clone()
                t_self_st = t_self.clone()
                weight_st = weight.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(grad_output_st, t_self_st, weight_st, [4] * 2, [4] * 2, [4] * 2, [4] * 2)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_add_layer_norm_fwd_bwd(self):
        """[graph_capture_bwd] npu::npu_add_layer_norm"""
        op_name = "npu::npu_add_layer_norm"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_add_layer_norm")

            for trial in range(3):
                x1 = torch.randn([4, 64], dtype=torch.float16, device="npu", requires_grad=True)
                x2 = torch.randn([4, 64], dtype=torch.float16, device="npu", requires_grad=True)
                gamma = torch.randn([64], dtype=torch.float16, device="npu", requires_grad=True)
                beta = torch.randn([64], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(x1, x2, gamma, beta, epsilon=1e-05, additional_output=False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x1, x2, gamma, beta, epsilon=1e-05, additional_output=False)
                torch.npu.synchronize()
                x1_st = x1.clone().requires_grad_(True)
                x2_st = x2.clone().requires_grad_(True)
                gamma_st = gamma.clone().requires_grad_(True)
                beta_st = beta.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x1_st, x2_st, gamma_st, beta_st, epsilon=1e-05, additional_output=False)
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
                if gamma.grad is not None and gamma_st.grad is not None:
                    self.assertEqual(gamma_st.grad.cpu(), gamma.grad.cpu(), atol=1e-3, rtol=1e-3)
                if beta.grad is not None and beta_st.grad is not None:
                    self.assertEqual(beta_st.grad.cpu(), beta.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_add_layer_norm_backward_fwd(self):
        """[graph_capture] npu::npu_add_layer_norm_backward"""
        op_name = "npu::npu_add_layer_norm_backward"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_add_layer_norm_backward")

            for trial in range(3):
                x1 = torch.randn([4, 16], dtype=torch.float16, device="npu")
                x2 = torch.randn([4, 16], dtype=torch.float16, device="npu")
                rstd = torch.randn([4, 16], dtype=torch.float16, device="npu")
                mean = torch.randn([4, 16], dtype=torch.float16, device="npu")
                gamma = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(None, x1, x2, rstd, mean, gamma, None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(None, x1, x2, rstd, mean, gamma, None)
                torch.npu.synchronize()
                x1_st = x1.clone()
                x2_st = x2.clone()
                rstd_st = rstd.clone()
                mean_st = mean.clone()
                gamma_st = gamma.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(None, x1_st, x2_st, rstd_st, mean_st, gamma_st, None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_add_rms_norm_fwd(self):
        """[graph_capture] npu::npu_add_rms_norm"""
        op_name = "npu::npu_add_rms_norm"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_add_rms_norm")

            for trial in range(3):
                x1 = torch.randn([4, 16], dtype=torch.float16, device="npu")
                x2 = torch.randn([4, 16], dtype=torch.float16, device="npu")
                gamma = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(x1, x2, gamma, 1e-06)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x1, x2, gamma, 1e-06)
                torch.npu.synchronize()
                x1_st = x1.clone()
                x2_st = x2.clone()
                gamma_st = gamma.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x1_st, x2_st, gamma_st, 1e-06)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_add_rms_norm_v2_fwd(self):
        """[graph_capture] npu::npu_add_rms_norm_v2"""
        op_name = "npu::npu_add_rms_norm_v2"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_add_rms_norm_v2")

            for trial in range(3):
                x1 = torch.randn([4, 16], dtype=torch.float16, device="npu")
                x2 = torch.randn([4, 16], dtype=torch.float16, device="npu")
                gamma = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(x1, x2, gamma, 1e-06)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x1, x2, gamma, 1e-06)
                torch.npu.synchronize()
                x1_st = x1.clone()
                x2_st = x2.clone()
                gamma_st = gamma.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x1_st, x2_st, gamma_st, 1e-06)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_add_rms_norm_v2_functional_fwd(self):
        """[graph_capture] npu::npu_add_rms_norm_v2_functional"""
        op_name = "npu::npu_add_rms_norm_v2_functional"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_add_rms_norm_v2_functional")

            for trial in range(3):
                x1 = torch.randn([4, 16], dtype=torch.float16, device="npu")
                x2 = torch.randn([4, 16], dtype=torch.float16, device="npu")
                gamma = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(x1, x2, gamma, 1e-06)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x1, x2, gamma, 1e-06)
                torch.npu.synchronize()
                x1_st = x1.clone()
                x2_st = x2.clone()
                gamma_st = gamma.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x1_st, x2_st, gamma_st, 1e-06)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_rms_norm_quant_fwd(self):
        """[graph_capture] npu::npu_rms_norm_quant"""
        op_name = "npu::npu_rms_norm_quant"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_rms_norm_quant")

            for trial in range(3):
                x = torch.randn([4, 16], dtype=torch.float16, device="npu")
                gamma = torch.randn([4, 16], dtype=torch.float16, device="npu")
                beta = torch.randn([4, 16], dtype=torch.float16, device="npu")
                scale = torch.randn([4, 16], dtype=torch.float16, device="npu")
                offset = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(x, gamma, beta, scale, offset, 1e-06)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x, gamma, beta, scale, offset, 1e-06)
                torch.npu.synchronize()
                x_st = x.clone()
                gamma_st = gamma.clone()
                beta_st = beta.clone()
                scale_st = scale.clone()
                offset_st = offset.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x_st, gamma_st, beta_st, scale_st, offset_st, 1e-06)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_add_rms_norm_cast_fwd(self):
        """[graph_capture] npu::npu_add_rms_norm_cast"""
        op_name = "npu::npu_add_rms_norm_cast"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_add_rms_norm_cast")

            for trial in range(3):
                x1 = torch.randn([4, 16], dtype=torch.float16, device="npu")
                x2 = torch.randn([4, 16], dtype=torch.float16, device="npu")
                gamma = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(x1, x2, gamma, 1e-06)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x1, x2, gamma, 1e-06)
                torch.npu.synchronize()
                x1_st = x1.clone()
                x2_st = x2.clone()
                gamma_st = gamma.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x1_st, x2_st, gamma_st, 1e-06)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_add_rms_norm_quant_fwd(self):
        """[graph_capture] npu::npu_add_rms_norm_quant"""
        op_name = "npu::npu_add_rms_norm_quant"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_add_rms_norm_quant")

            for trial in range(3):
                x1 = torch.randn([4, 16], dtype=torch.float16, device="npu")
                x2 = torch.randn([4, 16], dtype=torch.float16, device="npu")
                gamma = torch.randn([4, 16], dtype=torch.float16, device="npu")
                scales1 = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(x1, x2, gamma, scales1, None, None, None, None, axis=-1, epsilon=1e-06, div_mode=True, dst_type=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x1, x2, gamma, scales1, None, None, None, None, axis=-1, epsilon=1e-06, div_mode=True, dst_type=None)
                torch.npu.synchronize()
                x1_st = x1.clone()
                x2_st = x2.clone()
                gamma_st = gamma.clone()
                scales1_st = scales1.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x1_st, x2_st, gamma_st, scales1_st, None, None, None, None, axis=-1, epsilon=1e-06, div_mode=True, dst_type=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_attention_update_fwd(self):
        """[graph_capture] npu::npu_attention_update"""
        op_name = "npu::npu_attention_update"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_attention_update")

            for trial in range(3):
                lse = [torch.randn([4, 16], dtype=torch.float16, device="npu"), torch.randn([4, 16], dtype=torch.float16, device="npu")]
                local_out = [torch.randn([4, 16], dtype=torch.float16, device="npu"), torch.randn([4, 16], dtype=torch.float16, device="npu")]
                out_e = op_fn(lse, local_out, 0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(lse, local_out, 0)
                torch.npu.synchronize()
                lse_st = [t.clone() for t in lse]
                local_out_st = [t.clone() for t in local_out]
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(lse_st, local_out_st, 0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_alltoallv_gmm_fwd(self):
        """[graph_capture] npu::npu_alltoallv_gmm"""
        op_name = "npu::npu_alltoallv_gmm"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_alltoallv_gmm")

            for trial in range(3):
                gmm_x = torch.randn([4, 16], dtype=torch.float16, device="npu")
                gmm_weight = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(gmm_x, gmm_weight, 'none', 0, [0], [0], send_counts_tensor=None, recv_counts_tensor=None, mm_x=None, mm_weight=None, trans_gmm_weight=False, trans_mm_weight=False, permute_out_flag=False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(gmm_x, gmm_weight, 'none', 0, [0], [0], send_counts_tensor=None, recv_counts_tensor=None, mm_x=None, mm_weight=None, trans_gmm_weight=False, trans_mm_weight=False, permute_out_flag=False)
                torch.npu.synchronize()
                gmm_x_st = gmm_x.clone()
                gmm_weight_st = gmm_weight.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(gmm_x_st, gmm_weight_st, 'none', 0, [0], [0], send_counts_tensor=None, recv_counts_tensor=None, mm_x=None, mm_weight=None, trans_gmm_weight=False, trans_mm_weight=False, permute_out_flag=False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_gmm_alltoallv_fwd(self):
        """[graph_capture] npu::npu_gmm_alltoallv"""
        op_name = "npu::npu_gmm_alltoallv"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_gmm_alltoallv")

            for trial in range(3):
                gmm_x = torch.randn([4, 16], dtype=torch.float16, device="npu")
                gmm_weight = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(gmm_x, gmm_weight, 'none', 0, [0], [0], send_counts_tensor=None, recv_counts_tensor=None, mm_x=None, mm_weight=None, trans_gmm_weight=False, trans_mm_weight=False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(gmm_x, gmm_weight, 'none', 0, [0], [0], send_counts_tensor=None, recv_counts_tensor=None, mm_x=None, mm_weight=None, trans_gmm_weight=False, trans_mm_weight=False)
                torch.npu.synchronize()
                gmm_x_st = gmm_x.clone()
                gmm_weight_st = gmm_weight.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(gmm_x_st, gmm_weight_st, 'none', 0, [0], [0], send_counts_tensor=None, recv_counts_tensor=None, mm_x=None, mm_weight=None, trans_gmm_weight=False, trans_mm_weight=False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_all_gather_base_mm_fwd(self):
        """[graph_capture] npu::npu_all_gather_base_mm"""
        op_name = "npu::npu_all_gather_base_mm"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_all_gather_base_mm")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                x2 = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, x2, 'none', 0, bias=None, x1_scale=None, x2_scale=None, gather_index=0, gather_output=True, comm_turn=0, output_dtype=None, comm_mode=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, x2, 'none', 0, bias=None, x1_scale=None, x2_scale=None, gather_index=0, gather_output=True, comm_turn=0, output_dtype=None, comm_mode=None)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                x2_st = x2.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, x2_st, 'none', 0, bias=None, x1_scale=None, x2_scale=None, gather_index=0, gather_output=True, comm_turn=0, output_dtype=None, comm_mode=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_all_gather_quant_mm_fwd(self):
        """[graph_capture] npu::npu_all_gather_quant_mm"""
        op_name = "npu::npu_all_gather_quant_mm"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_all_gather_quant_mm")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                x2 = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, x2, 'none', 0, bias=None, x1_scale=None, x2_scale=None, quant_scale=None, block_size=0, gather_index=0, gather_output=True, comm_turn=0, group_sizes=None, amax_output=False, y_dtype=None, x1_dtype=None, x2_dtype=None, x1_scale_dtype=None, x2_scale_dtype=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, x2, 'none', 0, bias=None, x1_scale=None, x2_scale=None, quant_scale=None, block_size=0, gather_index=0, gather_output=True, comm_turn=0, group_sizes=None, amax_output=False, y_dtype=None, x1_dtype=None, x2_dtype=None, x1_scale_dtype=None, x2_scale_dtype=None)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                x2_st = x2.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, x2_st, 'none', 0, bias=None, x1_scale=None, x2_scale=None, quant_scale=None, block_size=0, gather_index=0, gather_output=True, comm_turn=0, group_sizes=None, amax_output=False, y_dtype=None, x1_dtype=None, x2_dtype=None, x1_scale_dtype=None, x2_scale_dtype=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_alloc_float_status_fwd(self):
        """[graph_capture] npu::npu_alloc_float_status"""
        op_name = "npu::npu_alloc_float_status"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_alloc_float_status")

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

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_anchor_response_flags_fwd(self):
        """[graph_capture] npu::npu_anchor_response_flags"""
        op_name = "npu::npu_anchor_response_flags"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_anchor_response_flags")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, [4] * 2, [4] * 2, 0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, [4] * 2, [4] * 2, 0)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, [4] * 2, [4] * 2, 0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_anti_quant_fwd(self):
        """[graph_capture] npu::npu_anti_quant"""
        op_name = "npu::npu_anti_quant"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_anti_quant")

            for trial in range(3):
                x = torch.randint(0, 10, [10, 100], dtype=torch.int8, device="npu")
                scale = torch.randn([100], dtype=torch.float16, device="npu")
                out_e = op_fn(x, scale, offset=None, dst_dtype=None, src_dtype=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x, scale, offset=None, dst_dtype=None, src_dtype=None)
                torch.npu.synchronize()
                x_st = x.clone()
                scale_st = scale.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x_st, scale_st, offset=None, dst_dtype=None, src_dtype=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_apply_adam_fwd(self):
        """[graph_capture] npu::npu_apply_adam"""
        op_name = "npu::npu_apply_adam"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_apply_adam")

            for trial in range(3):
                grad = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(1, 1, 1, 1, 1, 1, grad)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(1, 1, 1, 1, 1, 1, grad)
                torch.npu.synchronize()
                grad_st = grad.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(1, 1, 1, 1, 1, 1, grad_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_apply_adam_w_fwd(self):
        """[graph_capture] npu::npu_apply_adam_w"""
        op_name = "npu::npu_apply_adam_w"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_apply_adam_w")

            for trial in range(3):
                grad = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(1, 1, 1, 1, 1, 1, 1, grad, None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(1, 1, 1, 1, 1, 1, 1, grad, None)
                torch.npu.synchronize()
                grad_st = grad.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(1, 1, 1, 1, 1, 1, 1, grad_st, None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_apply_rotary_pos_emb_fwd(self):
        """[graph_capture] npu::npu_apply_rotary_pos_emb"""
        op_name = "npu::npu_apply_rotary_pos_emb"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_apply_rotary_pos_emb")

            for trial in range(3):
                query = torch.randn([4, 16], dtype=torch.float16, device="npu")
                key = torch.randn([4, 16], dtype=torch.float16, device="npu")
                cos = torch.randn([4, 16], dtype=torch.float16, device="npu")
                sin = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(query, key, cos, sin, 'BSH', 'half')
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(query, key, cos, sin, 'BSH', 'half')
                torch.npu.synchronize()
                query_st = query.clone()
                key_st = key.clone()
                cos_st = cos.clone()
                sin_st = sin.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(query_st, key_st, cos_st, sin_st, 'BSH', 'half')
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_kv_rmsnorm_rope_cache_fwd(self):
        """[graph_capture] npu::npu_kv_rmsnorm_rope_cache"""
        op_name = "npu::npu_kv_rmsnorm_rope_cache"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_kv_rmsnorm_rope_cache")

            for trial in range(3):
                kv = torch.randn([4, 16], dtype=torch.float16, device="npu")
                gamma = torch.randn([4, 16], dtype=torch.float16, device="npu")
                cos = torch.randn([4, 16], dtype=torch.float16, device="npu")
                sin = torch.randn([4, 16], dtype=torch.float16, device="npu")
                index = torch.randint(0, 10, [4, 16], dtype=torch.int64, device="npu")
                k_cache = torch.randn([4, 16], dtype=torch.float16, device="npu")
                ckv_cache = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(kv, gamma, cos, sin, index, k_cache, ckv_cache, k_rope_scale=None, c_kv_scale=None, k_rope_offset=None, c_kv_offset=None, v=None, epsilon=1e-5, cache_mode='Norm', is_output_kv=False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(kv, gamma, cos, sin, index, k_cache, ckv_cache, k_rope_scale=None, c_kv_scale=None, k_rope_offset=None, c_kv_offset=None, v=None, epsilon=1e-5, cache_mode='Norm', is_output_kv=False)
                torch.npu.synchronize()
                kv_st = kv.clone()
                gamma_st = gamma.clone()
                cos_st = cos.clone()
                sin_st = sin.clone()
                index_st = index.clone()
                k_cache_st = k_cache.clone()
                ckv_cache_st = ckv_cache.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(kv_st, gamma_st, cos_st, sin_st, index_st, k_cache_st, ckv_cache_st, k_rope_scale=None, c_kv_scale=None, k_rope_offset=None, c_kv_offset=None, v=None, epsilon=1e-5, cache_mode='Norm', is_output_kv=False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_kv_rmsnorm_rope_cache_v2_fwd(self):
        """[graph_capture] npu::npu_kv_rmsnorm_rope_cache_v2"""
        op_name = "npu::npu_kv_rmsnorm_rope_cache_v2"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_kv_rmsnorm_rope_cache_v2")

            for trial in range(3):
                kv = torch.randn([4, 16], dtype=torch.float16, device="npu")
                gamma = torch.randn([4, 16], dtype=torch.float16, device="npu")
                cos = torch.randn([4, 16], dtype=torch.float16, device="npu")
                sin = torch.randn([4, 16], dtype=torch.float16, device="npu")
                index = torch.randint(0, 10, [4, 16], dtype=torch.int64, device="npu")
                k_cache = torch.randn([4, 16], dtype=torch.float16, device="npu")
                ckv_cache = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(kv, gamma, cos, sin, index, k_cache, ckv_cache, k_rope_scale=None, c_kv_scale=None, k_rope_offset=None, c_kv_offset=None, v=None, epsilon=1e-5, cache_mode='Norm', is_output_kv=False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(kv, gamma, cos, sin, index, k_cache, ckv_cache, k_rope_scale=None, c_kv_scale=None, k_rope_offset=None, c_kv_offset=None, v=None, epsilon=1e-5, cache_mode='Norm', is_output_kv=False)
                torch.npu.synchronize()
                kv_st = kv.clone()
                gamma_st = gamma.clone()
                cos_st = cos.clone()
                sin_st = sin.clone()
                index_st = index.clone()
                k_cache_st = k_cache.clone()
                ckv_cache_st = ckv_cache.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(kv_st, gamma_st, cos_st, sin_st, index_st, k_cache_st, ckv_cache_st, k_rope_scale=None, c_kv_scale=None, k_rope_offset=None, c_kv_offset=None, v=None, epsilon=1e-5, cache_mode='Norm', is_output_kv=False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_kv_rmsnorm_rope_cache_v2_functional_fwd(self):
        """[graph_capture] npu::npu_kv_rmsnorm_rope_cache_v2_functional"""
        op_name = "npu::npu_kv_rmsnorm_rope_cache_v2_functional"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_kv_rmsnorm_rope_cache_v2_functional")

            for trial in range(3):
                kv = torch.randn([4, 16], dtype=torch.float16, device="npu")
                gamma = torch.randn([4, 16], dtype=torch.float16, device="npu")
                cos = torch.randn([4, 16], dtype=torch.float16, device="npu")
                sin = torch.randn([4, 16], dtype=torch.float16, device="npu")
                index = torch.randint(0, 10, [4, 16], dtype=torch.int64, device="npu")
                k_cache = torch.randn([4, 16], dtype=torch.float16, device="npu")
                ckv_cache = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(kv, gamma, cos, sin, index, k_cache, ckv_cache, k_rope_scale=None, c_kv_scale=None, k_rope_offset=None, c_kv_offset=None, v=None, epsilon=1e-5, cache_mode='Norm', is_output_kv=False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(kv, gamma, cos, sin, index, k_cache, ckv_cache, k_rope_scale=None, c_kv_scale=None, k_rope_offset=None, c_kv_offset=None, v=None, epsilon=1e-5, cache_mode='Norm', is_output_kv=False)
                torch.npu.synchronize()
                kv_st = kv.clone()
                gamma_st = gamma.clone()
                cos_st = cos.clone()
                sin_st = sin.clone()
                index_st = index.clone()
                k_cache_st = k_cache.clone()
                ckv_cache_st = ckv_cache.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(kv_st, gamma_st, cos_st, sin_st, index_st, k_cache_st, ckv_cache_st, k_rope_scale=None, c_kv_scale=None, k_rope_offset=None, c_kv_offset=None, v=None, epsilon=1e-5, cache_mode='Norm', is_output_kv=False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_qkv_rms_norm_rope_cache_fwd(self):
        """[graph_capture] npu::npu_qkv_rms_norm_rope_cache"""
        op_name = "npu::npu_qkv_rms_norm_rope_cache"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_qkv_rms_norm_rope_cache")

            for trial in range(3):
                qkv = torch.randn([4, 16], dtype=torch.float16, device="npu")
                q_gamma = torch.randn([4, 16], dtype=torch.float16, device="npu")
                k_gamma = torch.randn([4, 16], dtype=torch.float16, device="npu")
                cos = torch.randn([4, 16], dtype=torch.float16, device="npu")
                sin = torch.randn([4, 16], dtype=torch.float16, device="npu")
                index = torch.randint(0, 10, [4, 16], dtype=torch.int64, device="npu")
                q_out = torch.randn([4, 16], dtype=torch.float16, device="npu")
                k_cache = torch.randn([4, 16], dtype=torch.float16, device="npu")
                v_cache = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(qkv, q_gamma, k_gamma, cos, sin, index, q_out, k_cache, v_cache, [4] * 4, [4] * 3, k_scale=None, v_scale=None, k_offset=None, v_offset=None, epsilon=1e-6, cache_mode='PA_NZ', is_output_qkv=False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(qkv, q_gamma, k_gamma, cos, sin, index, q_out, k_cache, v_cache, [4] * 4, [4] * 3, k_scale=None, v_scale=None, k_offset=None, v_offset=None, epsilon=1e-6, cache_mode='PA_NZ', is_output_qkv=False)
                torch.npu.synchronize()
                qkv_st = qkv.clone()
                q_gamma_st = q_gamma.clone()
                k_gamma_st = k_gamma.clone()
                cos_st = cos.clone()
                sin_st = sin.clone()
                index_st = index.clone()
                q_out_st = q_out.clone()
                k_cache_st = k_cache.clone()
                v_cache_st = v_cache.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(qkv_st, q_gamma_st, k_gamma_st, cos_st, sin_st, index_st, q_out_st, k_cache_st, v_cache_st, [4] * 4, [4] * 3, k_scale=None, v_scale=None, k_offset=None, v_offset=None, epsilon=1e-6, cache_mode='PA_NZ', is_output_qkv=False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_qkv_rms_norm_rope_cache_functional_fwd(self):
        """[graph_capture] npu::npu_qkv_rms_norm_rope_cache_functional"""
        op_name = "npu::npu_qkv_rms_norm_rope_cache_functional"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_qkv_rms_norm_rope_cache_functional")

            for trial in range(3):
                qkv = torch.randn([4, 16], dtype=torch.float16, device="npu")
                q_gamma = torch.randn([4, 16], dtype=torch.float16, device="npu")
                k_gamma = torch.randn([4, 16], dtype=torch.float16, device="npu")
                cos = torch.randn([4, 16], dtype=torch.float16, device="npu")
                sin = torch.randn([4, 16], dtype=torch.float16, device="npu")
                index = torch.randint(0, 10, [4, 16], dtype=torch.int64, device="npu")
                q_out = torch.randn([4, 16], dtype=torch.float16, device="npu")
                k_cache = torch.randn([4, 16], dtype=torch.float16, device="npu")
                v_cache = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(qkv, q_gamma, k_gamma, cos, sin, index, q_out, k_cache, v_cache, [4] * 4, [4] * 3, k_scale=None, v_scale=None, k_offset=None, v_offset=None, epsilon=1e-6, cache_mode='PA_NZ', is_output_qkv=False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(qkv, q_gamma, k_gamma, cos, sin, index, q_out, k_cache, v_cache, [4] * 4, [4] * 3, k_scale=None, v_scale=None, k_offset=None, v_offset=None, epsilon=1e-6, cache_mode='PA_NZ', is_output_qkv=False)
                torch.npu.synchronize()
                qkv_st = qkv.clone()
                q_gamma_st = q_gamma.clone()
                k_gamma_st = k_gamma.clone()
                cos_st = cos.clone()
                sin_st = sin.clone()
                index_st = index.clone()
                q_out_st = q_out.clone()
                k_cache_st = k_cache.clone()
                v_cache_st = v_cache.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(qkv_st, q_gamma_st, k_gamma_st, cos_st, sin_st, index_st, q_out_st, k_cache_st, v_cache_st, [4] * 4, [4] * 3, k_scale=None, v_scale=None, k_offset=None, v_offset=None, epsilon=1e-6, cache_mode='PA_NZ', is_output_qkv=False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_batch_gather_matmul_fwd(self):
        """[graph_capture] npu::npu_batch_gather_matmul"""
        op_name = "npu::npu_batch_gather_matmul"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_batch_gather_matmul")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                x = torch.randn([4, 16], dtype=torch.float16, device="npu")
                weight_b = torch.randn([4, 16], dtype=torch.float16, device="npu")
                indices = torch.randint(0, 10, [4, 16], dtype=torch.int64, device="npu")
                out_e = op_fn(t_self, x, weight_b, indices, None, 0, 1e-3, 0, -1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, x, weight_b, indices, None, 0, 1e-3, 0, -1)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                x_st = x.clone()
                weight_b_st = weight_b.clone()
                indices_st = indices.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, x_st, weight_b_st, indices_st, None, 0, 1e-3, 0, -1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_batch_nms_fwd(self):
        """[graph_capture] npu::npu_batch_nms"""
        op_name = "npu::npu_batch_nms"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_batch_nms")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                scores = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, scores, 0.0, 0.0, 0, 0, False, False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, scores, 0.0, 0.0, 0, 0, False, False)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                scores_st = scores.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, scores_st, 0.0, 0.0, 0, 0, False, False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_bert_apply_adam_fwd(self):
        """[graph_capture] npu::npu_bert_apply_adam"""
        op_name = "npu::npu_bert_apply_adam"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_bert_apply_adam")

            for trial in range(3):
                grad = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(1, 1, 1, 1, grad, 1, 1, 1, None, 0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(1, 1, 1, 1, grad, 1, 1, 1, None, 0)
                torch.npu.synchronize()
                grad_st = grad.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(1, 1, 1, 1, grad_st, 1, 1, 1, None, 0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_binary_cross_entropy_with_logits_backward_fwd(self):
        """[graph_capture] npu::npu_binary_cross_entropy_with_logits_backward"""
        op_name = "npu::npu_binary_cross_entropy_with_logits_backward"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_binary_cross_entropy_with_logits_backward")

            for trial in range(3):
                grad_output = torch.randn([4, 16], dtype=torch.float16, device="npu")
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                target = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(grad_output, t_self, target, None, None, 0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(grad_output, t_self, target, None, None, 0)
                torch.npu.synchronize()
                grad_output_st = grad_output.clone()
                t_self_st = t_self.clone()
                target_st = target.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(grad_output_st, t_self_st, target_st, None, None, 0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_bmmV2_fwd_bwd(self):
        """[graph_capture_bwd] npu::npu_bmmV2"""
        op_name = "npu::npu_bmmV2"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_bmmV2")

            for trial in range(3):
                t_self = torch.randn([10, 3, 4], dtype=torch.float16, device="npu", requires_grad=True)
                mat2 = torch.randn([10, 4, 5], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, mat2, output_sizes=[])
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, mat2, output_sizes=[])
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                mat2_st = mat2.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, mat2_st, output_sizes=[])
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

            _report.record(op_name, "custom", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_bmm_v2_mat1_backward_fwd(self):
        """[graph_capture] npu::npu_bmm_v2_mat1_backward"""
        op_name = "npu::npu_bmm_v2_mat1_backward"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_bmm_v2_mat1_backward")

            for trial in range(3):
                grad = torch.randn([4, 16], dtype=torch.float16, device="npu")
                mat1 = torch.randn([16, 32], dtype=torch.float16, device="npu")
                mat2 = torch.randn([16, 32], dtype=torch.float16, device="npu")
                out_e = op_fn(grad, mat1, mat2, [0])
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(grad, mat1, mat2, [0])
                torch.npu.synchronize()
                grad_st = grad.clone()
                mat1_st = mat1.clone()
                mat2_st = mat2.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(grad_st, mat1_st, mat2_st, [0])
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_bmm_v2_mat2_backward_fwd(self):
        """[graph_capture] npu::npu_bmm_v2_mat2_backward"""
        op_name = "npu::npu_bmm_v2_mat2_backward"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_bmm_v2_mat2_backward")

            for trial in range(3):
                grad = torch.randn([4, 16], dtype=torch.float16, device="npu")
                mat1 = torch.randn([16, 32], dtype=torch.float16, device="npu")
                mat2 = torch.randn([16, 32], dtype=torch.float16, device="npu")
                out_e = op_fn(grad, mat1, mat2, [0])
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(grad, mat1, mat2, [0])
                torch.npu.synchronize()
                grad_st = grad.clone()
                mat1_st = mat1.clone()
                mat2_st = mat2.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(grad_st, mat1_st, mat2_st, [0])
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_bounding_box_decode_fwd(self):
        """[graph_capture] npu::npu_bounding_box_decode"""
        op_name = "npu::npu_bounding_box_decode"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_bounding_box_decode")

            for trial in range(3):
                rois = torch.randn([2, 4], dtype=torch.float16, device="npu")
                deltas = torch.randn([2, 4], dtype=torch.float16, device="npu")
                out_e = op_fn(rois, deltas, means0=0, means1=0, means2=0, means3=0, stds0=0.1, stds1=0.1, stds2=0.2, stds3=0.2, max_shape=[10, 10], wh_ratio_clip=0.1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(rois, deltas, means0=0, means1=0, means2=0, means3=0, stds0=0.1, stds1=0.1, stds2=0.2, stds3=0.2, max_shape=[10, 10], wh_ratio_clip=0.1)
                torch.npu.synchronize()
                rois_st = rois.clone()
                deltas_st = deltas.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(rois_st, deltas_st, means0=0, means1=0, means2=0, means3=0, stds0=0.1, stds1=0.1, stds2=0.2, stds3=0.2, max_shape=[10, 10], wh_ratio_clip=0.1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_bounding_box_encode_fwd(self):
        """[graph_capture] npu::npu_bounding_box_encode"""
        op_name = "npu::npu_bounding_box_encode"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_bounding_box_encode")

            for trial in range(3):
                anchor_box = torch.randn([2, 4], dtype=torch.float16, device="npu")
                ground_truth_box = torch.randn([2, 4], dtype=torch.float16, device="npu")
                out_e = op_fn(anchor_box, ground_truth_box, means0=0, means1=0, means2=0, means3=0, stds0=0.1, stds1=0.1, stds2=0.2, stds3=0.2)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(anchor_box, ground_truth_box, means0=0, means1=0, means2=0, means3=0, stds0=0.1, stds1=0.1, stds2=0.2, stds3=0.2)
                torch.npu.synchronize()
                anchor_box_st = anchor_box.clone()
                ground_truth_box_st = ground_truth_box.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(anchor_box_st, ground_truth_box_st, means0=0, means1=0, means2=0, means3=0, stds0=0.1, stds1=0.1, stds2=0.2, stds3=0.2)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_broadcast_fwd(self):
        """[graph_capture] npu::npu_broadcast"""
        op_name = "npu::npu_broadcast"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_broadcast")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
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

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_ciou_fwd(self):
        """[graph_capture] npu::npu_ciou"""
        op_name = "npu::npu_ciou"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_ciou")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                gtboxes = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, gtboxes, False, True, 0, False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, gtboxes, False, True, 0, False)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                gtboxes_st = gtboxes.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, gtboxes_st, False, True, 0, False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_ciou_backward_fwd(self):
        """[graph_capture] npu::npu_ciou_backward"""
        op_name = "npu::npu_ciou_backward"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_ciou_backward")

            for trial in range(3):
                grad = torch.randn([4, 16], dtype=torch.float16, device="npu")
                bboxes = torch.randn([4, 16], dtype=torch.float16, device="npu")
                gtboxes = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(grad, bboxes, gtboxes, None, False, True, 0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(grad, bboxes, gtboxes, None, False, True, 0)
                torch.npu.synchronize()
                grad_st = grad.clone()
                bboxes_st = bboxes.clone()
                gtboxes_st = gtboxes.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(grad_st, bboxes_st, gtboxes_st, None, False, True, 0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_clear_float_status_fwd(self):
        """[graph_capture] npu::npu_clear_float_status"""
        op_name = "npu::npu_clear_float_status"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_clear_float_status")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, 0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 0)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_confusion_transpose_fwd_bwd(self):
        """[graph_capture_bwd] npu::npu_confusion_transpose"""
        op_name = "npu::npu_confusion_transpose"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_confusion_transpose")

            for trial in range(3):
                t_self = torch.randn([1, 576, 2560], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, perm=[0, 2, 1, 3], shape=[1, 576, 32, 80], transpose_first=False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, perm=[0, 2, 1, 3], shape=[1, 576, 32, 80], transpose_first=False)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, perm=[0, 2, 1, 3], shape=[1, 576, 32, 80], transpose_first=False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_confusion_transpose_backward_fwd(self):
        """[graph_capture] npu::npu_confusion_transpose_backward"""
        op_name = "npu::npu_confusion_transpose_backward"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_confusion_transpose_backward")

            for trial in range(3):
                grad = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(grad, [0], [0], False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(grad, [0], [0], False)
                torch.npu.synchronize()
                grad_st = grad.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(grad_st, [0], [0], False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_conv2d_fwd(self):
        """[graph_capture] npu::npu_conv2d"""
        op_name = "npu::npu_conv2d"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_conv2d")

            for trial in range(3):
                t_input = torch.randn([4, 8, 32, 32], dtype=torch.float16, device="npu")
                weight = torch.randn([16, 8, 3, 3], dtype=torch.float16, device="npu")
                out_e = op_fn(t_input, weight, stride=[1, 1], padding=[1, 1], dilation=[1, 1], groups=1, bias=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_input, weight, stride=[1, 1], padding=[1, 1], dilation=[1, 1], groups=1, bias=None)
                torch.npu.synchronize()
                t_input_st = t_input.clone()
                weight_st = weight.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_input_st, weight_st, stride=[1, 1], padding=[1, 1], dilation=[1, 1], groups=1, bias=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_conv2d_backward_fwd(self):
        """[graph_capture] npu::npu_conv2d_backward"""
        op_name = "npu::npu_conv2d_backward"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_conv2d_backward")

            for trial in range(3):
                t_input = torch.randn([4, 16], dtype=torch.float16, device="npu")
                grad_output = torch.randn([4, 16], dtype=torch.float16, device="npu")
                weight = torch.randn([32, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_input, grad_output, weight, [0], [0], [0], 0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_input, grad_output, weight, [0], [0], [0], 0)
                torch.npu.synchronize()
                t_input_st = t_input.clone()
                grad_output_st = grad_output.clone()
                weight_st = weight.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_input_st, grad_output_st, weight_st, [0], [0], [0], 0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_conv3d_fwd(self):
        """[graph_capture] npu::npu_conv3d"""
        op_name = "npu::npu_conv3d"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_conv3d")

            for trial in range(3):
                t_input = torch.randn([1, 64, 4, 14, 14], dtype=torch.float16, device="npu")
                weight = torch.randn([1, 64, 3, 3, 3], dtype=torch.float16, device="npu")
                out_e = op_fn(t_input, weight, stride=[1, 1, 1], padding=[1, 1, 1], dilation=[1, 1, 1], groups=1, bias=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_input, weight, stride=[1, 1, 1], padding=[1, 1, 1], dilation=[1, 1, 1], groups=1, bias=None)
                torch.npu.synchronize()
                t_input_st = t_input.clone()
                weight_st = weight.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_input_st, weight_st, stride=[1, 1, 1], padding=[1, 1, 1], dilation=[1, 1, 1], groups=1, bias=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_conv3d_backward_fwd(self):
        """[graph_capture] npu::npu_conv3d_backward"""
        op_name = "npu::npu_conv3d_backward"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_conv3d_backward")

            for trial in range(3):
                t_input = torch.randn([4, 16], dtype=torch.float16, device="npu")
                grad = torch.randn([4, 16], dtype=torch.float16, device="npu")
                weight = torch.randn([32, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_input, grad, weight, [0], [0], [0], 0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_input, grad, weight, [0], [0], [0], 0)
                torch.npu.synchronize()
                t_input_st = t_input.clone()
                grad_st = grad.clone()
                weight_st = weight.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_input_st, grad_st, weight_st, [0], [0], [0], 0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_conv_transpose2d_fwd(self):
        """[graph_capture] npu::npu_conv_transpose2d"""
        op_name = "npu::npu_conv_transpose2d"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_conv_transpose2d")

            for trial in range(3):
                t_input = torch.randn([1, 3, 3, 3], dtype=torch.float16, device="npu")
                weight = torch.randn([3, 2, 3, 3], dtype=torch.float16, device="npu")
                out_e = op_fn(t_input, weight, padding=[0, 0], output_padding=[0, 0], stride=[1, 1], dilation=[1, 1], groups=1, bias=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_input, weight, padding=[0, 0], output_padding=[0, 0], stride=[1, 1], dilation=[1, 1], groups=1, bias=None)
                torch.npu.synchronize()
                t_input_st = t_input.clone()
                weight_st = weight.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_input_st, weight_st, padding=[0, 0], output_padding=[0, 0], stride=[1, 1], dilation=[1, 1], groups=1, bias=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_conv_transpose2d_backward_fwd(self):
        """[graph_capture] npu::npu_conv_transpose2d_backward"""
        op_name = "npu::npu_conv_transpose2d_backward"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_conv_transpose2d_backward")

            for trial in range(3):
                t_input = torch.randn([4, 16], dtype=torch.float16, device="npu")
                grad_output = torch.randn([4, 16], dtype=torch.float16, device="npu")
                weight = torch.randn([32, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_input, grad_output, weight, [0], [0], [0], [0], 0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_input, grad_output, weight, [0], [0], [0], [0], 0)
                torch.npu.synchronize()
                t_input_st = t_input.clone()
                grad_output_st = grad_output.clone()
                weight_st = weight.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_input_st, grad_output_st, weight_st, [0], [0], [0], [0], 0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_conv_transpose3d_backward_fwd(self):
        """[graph_capture] npu::npu_conv_transpose3d_backward"""
        op_name = "npu::npu_conv_transpose3d_backward"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_conv_transpose3d_backward")

            for trial in range(3):
                t_input = torch.randn([4, 16], dtype=torch.float16, device="npu")
                grad_output = torch.randn([4, 16], dtype=torch.float16, device="npu")
                weight = torch.randn([32, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_input, grad_output, weight, [0], [0], [0], [0], 0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_input, grad_output, weight, [0], [0], [0], [0], 0)
                torch.npu.synchronize()
                t_input_st = t_input.clone()
                grad_output_st = grad_output.clone()
                weight_st = weight.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_input_st, grad_output_st, weight_st, [0], [0], [0], [0], 0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_convert_weight_to_int4pack_fwd(self):
        """[graph_capture] npu::npu_convert_weight_to_int4pack"""
        op_name = "npu::npu_convert_weight_to_int4pack"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_convert_weight_to_int4pack")

            for trial in range(3):
                weight = torch.randn([32, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(weight, 0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(weight, 0)
                torch.npu.synchronize()
                weight_st = weight.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(weight_st, 0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_convolution_fwd_bwd(self):
        """[graph_capture_bwd] npu::npu_convolution"""
        op_name = "npu::npu_convolution"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_convolution")

            for trial in range(3):
                t_input = torch.randn([4, 8, 32, 32], dtype=torch.float16, device="npu", requires_grad=True)
                weight = torch.randn([16, 8, 3, 3], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_input, weight, stride=[1, 1], padding=[1, 1], dilation=[1, 1], groups=1, bias=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_input, weight, stride=[1, 1], padding=[1, 1], dilation=[1, 1], groups=1, bias=None)
                torch.npu.synchronize()
                t_input_st = t_input.clone().requires_grad_(True)
                weight_st = weight.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_input_st, weight_st, stride=[1, 1], padding=[1, 1], dilation=[1, 1], groups=1, bias=None)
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

            _report.record(op_name, "custom", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_convolution_backward_fwd(self):
        """[graph_capture] npu::npu_convolution_backward"""
        op_name = "npu::npu_convolution_backward"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_convolution_backward")

            for trial in range(3):
                t_input = torch.randn([4, 16], dtype=torch.float16, device="npu")
                grad_output = torch.randn([4, 16], dtype=torch.float16, device="npu")
                weight = torch.randn([32, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_input, grad_output, weight, [0], [0], [0], 0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_input, grad_output, weight, [0], [0], [0], 0)
                torch.npu.synchronize()
                t_input_st = t_input.clone()
                grad_output_st = grad_output.clone()
                weight_st = weight.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_input_st, grad_output_st, weight_st, [0], [0], [0], 0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_convolution_transpose_fwd_bwd(self):
        """[graph_capture_bwd] npu::npu_convolution_transpose"""
        op_name = "npu::npu_convolution_transpose"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_convolution_transpose")

            for trial in range(3):
                t_input = torch.randn([1, 3, 3, 3], dtype=torch.float16, device="npu", requires_grad=True)
                weight = torch.randn([3, 2, 3, 3], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_input, weight, padding=[0, 0], output_padding=[0, 0], stride=[1, 1], dilation=[1, 1], groups=1, bias=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_input, weight, padding=[0, 0], output_padding=[0, 0], stride=[1, 1], dilation=[1, 1], groups=1, bias=None)
                torch.npu.synchronize()
                t_input_st = t_input.clone().requires_grad_(True)
                weight_st = weight.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_input_st, weight_st, padding=[0, 0], output_padding=[0, 0], stride=[1, 1], dilation=[1, 1], groups=1, bias=None)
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

            _report.record(op_name, "custom", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_convolution_transpose_backward_fwd(self):
        """[graph_capture] npu::npu_convolution_transpose_backward"""
        op_name = "npu::npu_convolution_transpose_backward"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_convolution_transpose_backward")

            for trial in range(3):
                t_input = torch.randn([4, 16], dtype=torch.float16, device="npu")
                grad = torch.randn([4, 16], dtype=torch.float16, device="npu")
                weight = torch.randn([32, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_input, grad, weight, [0], [0], [0], [0], 0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_input, grad, weight, [0], [0], [0], [0], 0)
                torch.npu.synchronize()
                t_input_st = t_input.clone()
                grad_st = grad.clone()
                weight_st = weight.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_input_st, grad_st, weight_st, [0], [0], [0], [0], 0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_deep_norm_fwd_bwd(self):
        """[graph_capture_bwd] npu::npu_deep_norm"""
        op_name = "npu::npu_deep_norm"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_deep_norm")

            for trial in range(3):
                x = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                gx = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                beta = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                gamma = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(x, gx, beta, gamma, 0.3, 1e-06)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x, gx, beta, gamma, 0.3, 1e-06)
                torch.npu.synchronize()
                x_st = x.clone().requires_grad_(True)
                gx_st = gx.clone().requires_grad_(True)
                beta_st = beta.clone().requires_grad_(True)
                gamma_st = gamma.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x_st, gx_st, beta_st, gamma_st, 0.3, 1e-06)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if x.grad is not None and x_st.grad is not None:
                    self.assertEqual(x_st.grad.cpu(), x.grad.cpu(), atol=1e-3, rtol=1e-3)
                if gx.grad is not None and gx_st.grad is not None:
                    self.assertEqual(gx_st.grad.cpu(), gx.grad.cpu(), atol=1e-3, rtol=1e-3)
                if beta.grad is not None and beta_st.grad is not None:
                    self.assertEqual(beta_st.grad.cpu(), beta.grad.cpu(), atol=1e-3, rtol=1e-3)
                if gamma.grad is not None and gamma_st.grad is not None:
                    self.assertEqual(gamma_st.grad.cpu(), gamma.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_deep_norm_backward_fwd(self):
        """[graph_capture] npu::npu_deep_norm_backward"""
        op_name = "npu::npu_deep_norm_backward"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_deep_norm_backward")

            for trial in range(3):
                dy = torch.randn([4, 16], dtype=torch.float16, device="npu")
                x = torch.randn([4, 16], dtype=torch.float16, device="npu")
                gx = torch.randn([4, 16], dtype=torch.float16, device="npu")
                gamma = torch.randn([4, 16], dtype=torch.float16, device="npu")
                mean = torch.randn([4, 16], dtype=torch.float16, device="npu")
                rstd = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(dy, x, gx, gamma, mean, rstd, 0.3)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(dy, x, gx, gamma, mean, rstd, 0.3)
                torch.npu.synchronize()
                dy_st = dy.clone()
                x_st = x.clone()
                gx_st = gx.clone()
                gamma_st = gamma.clone()
                mean_st = mean.clone()
                rstd_st = rstd.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(dy_st, x_st, gx_st, gamma_st, mean_st, rstd_st, 0.3)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_deformable_conv2d_fwd_bwd(self):
        """[graph_capture_bwd] npu::npu_deformable_conv2d"""
        op_name = "npu::npu_deformable_conv2d"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_deformable_conv2d")

            for trial in range(3):
                t_input = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                weight = torch.randn([32, 16], dtype=torch.float16, device="npu", requires_grad=True)
                offset = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_input, weight, offset, None, [4] * 2, [0], [0], [1,1,1,1], 1, 1, True)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_input, weight, offset, None, [4] * 2, [0], [0], [1,1,1,1], 1, 1, True)
                torch.npu.synchronize()
                t_input_st = t_input.clone().requires_grad_(True)
                weight_st = weight.clone().requires_grad_(True)
                offset_st = offset.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_input_st, weight_st, offset_st, None, [4] * 2, [0], [0], [1,1,1,1], 1, 1, True)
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
                if offset.grad is not None and offset_st.grad is not None:
                    self.assertEqual(offset_st.grad.cpu(), offset.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_deformable_conv2dbk_fwd(self):
        """[graph_capture] npu::npu_deformable_conv2dbk"""
        op_name = "npu::npu_deformable_conv2dbk"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_deformable_conv2dbk")

            for trial in range(3):
                t_input = torch.randn([4, 16], dtype=torch.float16, device="npu")
                grad_output = torch.randn([4, 16], dtype=torch.float16, device="npu")
                offset_out = torch.randn([4, 16], dtype=torch.float16, device="npu")
                weight = torch.randn([32, 16], dtype=torch.float16, device="npu")
                offset = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_input, grad_output, offset_out, weight, offset, [4] * 2, [0], [0], [1,1,1,1], 1, 1, True)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_input, grad_output, offset_out, weight, offset, [4] * 2, [0], [0], [1,1,1,1], 1, 1, True)
                torch.npu.synchronize()
                t_input_st = t_input.clone()
                grad_output_st = grad_output.clone()
                offset_out_st = offset_out.clone()
                weight_st = weight.clone()
                offset_st = offset.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_input_st, grad_output_st, offset_out_st, weight_st, offset_st, [4] * 2, [0], [0], [1,1,1,1], 1, 1, True)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_diou_fwd_bwd(self):
        """[graph_capture_bwd] npu::npu_diou"""
        op_name = "npu::npu_diou"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_diou")

            for trial in range(3):
                t_self = torch.randn([4, 32], dtype=torch.float16, device="npu", requires_grad=True)
                gtboxes = torch.randn([4, 32], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, gtboxes, trans=False, is_cross=True, mode=0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, gtboxes, trans=False, is_cross=True, mode=0)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                gtboxes_st = gtboxes.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, gtboxes_st, trans=False, is_cross=True, mode=0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)
                if gtboxes.grad is not None and gtboxes_st.grad is not None:
                    self.assertEqual(gtboxes_st.grad.cpu(), gtboxes.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_diou_backward_fwd(self):
        """[graph_capture] npu::npu_diou_backward"""
        op_name = "npu::npu_diou_backward"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_diou_backward")

            for trial in range(3):
                grad = torch.randn([4, 16], dtype=torch.float16, device="npu")
                bboxes = torch.randn([4, 16], dtype=torch.float16, device="npu")
                gtboxes = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(grad, bboxes, gtboxes, False, False, 0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(grad, bboxes, gtboxes, False, False, 0)
                torch.npu.synchronize()
                grad_st = grad.clone()
                bboxes_st = bboxes.clone()
                gtboxes_st = gtboxes.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(grad_st, bboxes_st, gtboxes_st, False, False, 0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_dropout_backward_fwd(self):
        """[graph_capture] npu::npu_dropout_backward"""
        op_name = "npu::npu_dropout_backward"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_dropout_backward")

            for trial in range(3):
                grad_output = torch.randn([4, 16], dtype=torch.float16, device="npu")
                mask = torch.randint(0, 2, [4, 16], device="npu").bool()
                out_e = op_fn(grad_output, mask, 0.0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(grad_output, mask, 0.0)
                torch.npu.synchronize()
                grad_output_st = grad_output.clone()
                mask_st = mask.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(grad_output_st, mask_st, 0.0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_dropout_do_mask_fwd_bwd(self):
        """[graph_capture_bwd] npu::npu_dropout_do_mask"""
        op_name = "npu::npu_dropout_do_mask"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_dropout_do_mask")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                mask = torch.randint(0, 2, [4, 16], device="npu").bool()
                out_e = op_fn(t_self, mask, 0.0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, mask, 0.0)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                mask_st = mask.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, mask_st, 0.0)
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

            _report.record(op_name, "custom", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_moe_token_permute_with_routing_map_fwd_bwd(self):
        """[graph_capture_bwd] npu::npu_moe_token_permute_with_routing_map"""
        op_name = "npu::npu_moe_token_permute_with_routing_map"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_moe_token_permute_with_routing_map")

            for trial in range(3):
                tokens = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                routing_map = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(tokens, routing_map, probs=None, num_out_tokens=None, drop_and_pad=False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(tokens, routing_map, probs=None, num_out_tokens=None, drop_and_pad=False)
                torch.npu.synchronize()
                tokens_st = tokens.clone().requires_grad_(True)
                routing_map_st = routing_map.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(tokens_st, routing_map_st, probs=None, num_out_tokens=None, drop_and_pad=False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if tokens.grad is not None and tokens_st.grad is not None:
                    self.assertEqual(tokens_st.grad.cpu(), tokens.grad.cpu(), atol=1e-3, rtol=1e-3)
                if routing_map.grad is not None and routing_map_st.grad is not None:
                    self.assertEqual(routing_map_st.grad.cpu(), routing_map.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_moe_token_permute_with_routing_map_grad_fwd(self):
        """[graph_capture] npu::npu_moe_token_permute_with_routing_map_grad"""
        op_name = "npu::npu_moe_token_permute_with_routing_map_grad"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_moe_token_permute_with_routing_map_grad")

            for trial in range(3):
                permuted_token_out_grad = torch.randn([4, 16], dtype=torch.float16, device="npu")
                sorted_indices = torch.randn([4, 16], dtype=torch.float16, device="npu")
                routing_map = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(permuted_token_out_grad, None, sorted_indices, routing_map, 0, 0, False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(permuted_token_out_grad, None, sorted_indices, routing_map, 0, 0, False)
                torch.npu.synchronize()
                permuted_token_out_grad_st = permuted_token_out_grad.clone()
                sorted_indices_st = sorted_indices.clone()
                routing_map_st = routing_map.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(permuted_token_out_grad_st, None, sorted_indices_st, routing_map_st, 0, 0, False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_dropout_with_add_softmax_fwd_bwd(self):
        """[graph_capture_bwd] npu::npu_dropout_with_add_softmax"""
        op_name = "npu::npu_dropout_with_add_softmax"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_dropout_with_add_softmax")

            for trial in range(3):
                t_self = torch.randn([4, 12, 64, 64], dtype=torch.float16, device="npu", requires_grad=True)
                x1 = torch.randn([4, 12, 64, 64], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, x1, alpha=0.1, prob=0.0, axis=-1, dim=0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, x1, alpha=0.1, prob=0.0, axis=-1, dim=0)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                x1_st = x1.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, x1_st, alpha=0.1, prob=0.0, axis=-1, dim=0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)
                if x1.grad is not None and x1_st.grad is not None:
                    self.assertEqual(x1_st.grad.cpu(), x1.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_dropout_with_add_softmax_backward_fwd(self):
        """[graph_capture] npu::npu_dropout_with_add_softmax_backward"""
        op_name = "npu::npu_dropout_with_add_softmax_backward"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_dropout_with_add_softmax_backward")

            for trial in range(3):
                grad = torch.randn([4, 16], dtype=torch.float16, device="npu")
                mask = torch.randint(0, 2, [4, 16], device="npu").bool()
                softmax_out = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(grad, mask, softmax_out, 1, 0.0, 0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(grad, mask, softmax_out, 1, 0.0, 0)
                torch.npu.synchronize()
                grad_st = grad.clone()
                mask_st = mask.clone()
                softmax_out_st = softmax_out.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(grad_st, mask_st, softmax_out_st, 1, 0.0, 0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_dtype_cast_fwd_bwd(self):
        """[graph_capture_bwd] npu::npu_dtype_cast"""
        op_name = "npu::npu_dtype_cast"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_dtype_cast")

            for trial in range(3):
                t_self = torch.randn([64, 10], dtype=torch.float16, device="npu", requires_grad=True)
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

            _report.record(op_name, "custom", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu__npu_dtype_cast_fwd_bwd(self):
        """[graph_capture_bwd] npu::_npu_dtype_cast"""
        op_name = "npu::_npu_dtype_cast"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("_npu_dtype_cast")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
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

            _report.record(op_name, "custom", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_dtype_cast_backward_fwd(self):
        """[graph_capture] npu::npu_dtype_cast_backward"""
        op_name = "npu::npu_dtype_cast_backward"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_dtype_cast_backward")

            for trial in range(3):
                grad = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(grad, None, None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(grad, None, None)
                torch.npu.synchronize()
                grad_st = grad.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(grad_st, None, None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu__npu_dtype_cast_backward_fwd(self):
        """[graph_capture] npu::_npu_dtype_cast_backward"""
        op_name = "npu::_npu_dtype_cast_backward"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("_npu_dtype_cast_backward")

            for trial in range(3):
                grad = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(grad)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(grad)
                torch.npu.synchronize()
                grad_st = grad.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(grad_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_dynamic_quant_fwd(self):
        """[graph_capture] npu::npu_dynamic_quant"""
        op_name = "npu::npu_dynamic_quant"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_dynamic_quant")

            for trial in range(3):
                t_input = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_input, smooth_scales=None, group_index=None, dst_type=None, quant_mode="pertoken")
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_input, smooth_scales=None, group_index=None, dst_type=None, quant_mode="pertoken")
                torch.npu.synchronize()
                t_input_st = t_input.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_input_st, smooth_scales=None, group_index=None, dst_type=None, quant_mode="pertoken")
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_dynamic_quant_asymmetric_fwd(self):
        """[graph_capture] npu::npu_dynamic_quant_asymmetric"""
        op_name = "npu::npu_dynamic_quant_asymmetric"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_dynamic_quant_asymmetric")

            for trial in range(3):
                t_input = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_input, smooth_scales=None, group_index=None, dst_type=None, quant_mode="pertoken")
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_input, smooth_scales=None, group_index=None, dst_type=None, quant_mode="pertoken")
                torch.npu.synchronize()
                t_input_st = t_input.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_input_st, smooth_scales=None, group_index=None, dst_type=None, quant_mode="pertoken")
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_fast_gelu_fwd_bwd(self):
        """[make_graphed] npu::npu_fast_gelu"""
        op_name = "npu::npu_fast_gelu"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_fast_gelu")

            def fn(t_self):
                return op_fn(t_self)

            t_self_s = torch.randn([3, 16, 32], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s,))

            for _ in range(3):
                t_self_data = torch.randn([3, 16, 32], dtype=torch.float16, device="npu")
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

            _report.record(op_name, "custom", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_fast_gelu_backward_fwd(self):
        """[graph_capture] npu::npu_fast_gelu_backward"""
        op_name = "npu::npu_fast_gelu_backward"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_fast_gelu_backward")

            for trial in range(3):
                grad = torch.randn([4, 16], dtype=torch.float16, device="npu")
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(grad, t_self)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(grad, t_self)
                torch.npu.synchronize()
                grad_st = grad.clone()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(grad_st, t_self_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_dynamic_dual_level_mx_quant_fwd(self):
        """[graph_capture] npu::npu_dynamic_dual_level_mx_quant"""
        op_name = "npu::npu_dynamic_dual_level_mx_quant"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_dynamic_dual_level_mx_quant")

            for trial in range(3):
                t_input = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_input, smooth_scale=None, round_mode="rint")
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_input, smooth_scale=None, round_mode="rint")
                torch.npu.synchronize()
                t_input_st = t_input.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_input_st, smooth_scale=None, round_mode="rint")
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_dynamic_mx_quant_fwd(self):
        """[graph_capture] npu::npu_dynamic_mx_quant"""
        op_name = "npu::npu_dynamic_mx_quant"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_dynamic_mx_quant")

            for trial in range(3):
                t_input = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_input, axis=-1, round_mode="rint", dst_type=296, block_size=32, scale_alg=0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_input, axis=-1, round_mode="rint", dst_type=296, block_size=32, scale_alg=0)
                torch.npu.synchronize()
                t_input_st = t_input.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_input_st, axis=-1, round_mode="rint", dst_type=296, block_size=32, scale_alg=0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_dynamic_mx_quant_with_dual_axis_fwd(self):
        """[graph_capture] npu::npu_dynamic_mx_quant_with_dual_axis"""
        op_name = "npu::npu_dynamic_mx_quant_with_dual_axis"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_dynamic_mx_quant_with_dual_axis")

            for trial in range(3):
                t_input = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_input, round_mode="rint", dst_type=296, scale_alg=0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_input, round_mode="rint", dst_type=296, scale_alg=0)
                torch.npu.synchronize()
                t_input_st = t_input.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_input_st, round_mode="rint", dst_type=296, scale_alg=0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_grouped_dynamic_mx_quant_fwd(self):
        """[graph_capture] npu::npu_grouped_dynamic_mx_quant"""
        op_name = "npu::npu_grouped_dynamic_mx_quant"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_grouped_dynamic_mx_quant")

            for trial in range(3):
                x = torch.randn([4, 16], dtype=torch.float16, device="npu")
                group_index = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(x, group_index, round_mode="rint", dst_type=23, blocksize=32)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x, group_index, round_mode="rint", dst_type=23, blocksize=32)
                torch.npu.synchronize()
                x_st = x.clone()
                group_index_st = group_index.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x_st, group_index_st, round_mode="rint", dst_type=23, blocksize=32)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_ffn_fwd(self):
        """[graph_capture] npu::npu_ffn"""
        op_name = "npu::npu_ffn"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_ffn")

            for trial in range(3):
                x = torch.randn([4, 16], dtype=torch.float16, device="npu")
                weight1 = torch.randn([4, 16], dtype=torch.float16, device="npu")
                weight2 = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(x, weight1, weight2, 'none', expert_tokens=None, expert_tokens_index=None, bias1=None, bias2=None, scale=None, offset=None, deq_scale1=None, deq_scale2=None, antiquant_scale1=None, antiquant_scale2=None, antiquant_offset1=None, antiquant_offset2=None, inner_precise=None, output_dtype=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x, weight1, weight2, 'none', expert_tokens=None, expert_tokens_index=None, bias1=None, bias2=None, scale=None, offset=None, deq_scale1=None, deq_scale2=None, antiquant_scale1=None, antiquant_scale2=None, antiquant_offset1=None, antiquant_offset2=None, inner_precise=None, output_dtype=None)
                torch.npu.synchronize()
                x_st = x.clone()
                weight1_st = weight1.clone()
                weight2_st = weight2.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x_st, weight1_st, weight2_st, 'none', expert_tokens=None, expert_tokens_index=None, bias1=None, bias2=None, scale=None, offset=None, deq_scale1=None, deq_scale2=None, antiquant_scale1=None, antiquant_scale2=None, antiquant_offset1=None, antiquant_offset2=None, inner_precise=None, output_dtype=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_fused_attention_score_fwd(self):
        """[graph_capture] npu::npu_fused_attention_score"""
        op_name = "npu::npu_fused_attention_score"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_fused_attention_score")

            for trial in range(3):
                query_layer = torch.randn([4, 16], dtype=torch.float16, device="npu")
                key_layer = torch.randn([4, 16], dtype=torch.float16, device="npu")
                value_layer = torch.randn([4, 16], dtype=torch.float16, device="npu")
                attention_mask = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(query_layer, key_layer, value_layer, attention_mask, 1, 0.0, False, False, False, False, False, False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(query_layer, key_layer, value_layer, attention_mask, 1, 0.0, False, False, False, False, False, False)
                torch.npu.synchronize()
                query_layer_st = query_layer.clone()
                key_layer_st = key_layer.clone()
                value_layer_st = value_layer.clone()
                attention_mask_st = attention_mask.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(query_layer_st, key_layer_st, value_layer_st, attention_mask_st, 1, 0.0, False, False, False, False, False, False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_fused_attention_score_backward_fwd(self):
        """[graph_capture] npu::npu_fused_attention_score_backward"""
        op_name = "npu::npu_fused_attention_score_backward"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_fused_attention_score_backward")

            for trial in range(3):
                grad_output = torch.randn([4, 16], dtype=torch.float16, device="npu")
                softmax_output = torch.randn([4, 16], dtype=torch.float16, device="npu")
                query_layer = torch.randn([4, 16], dtype=torch.float16, device="npu")
                key_layer = torch.randn([4, 16], dtype=torch.float16, device="npu")
                value_layer = torch.randn([4, 16], dtype=torch.float16, device="npu")
                mask = torch.randint(0, 2, [4, 16], device="npu").bool()
                out_e = op_fn(grad_output, softmax_output, query_layer, key_layer, value_layer, mask, 1, 0.0, False, False, False, False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(grad_output, softmax_output, query_layer, key_layer, value_layer, mask, 1, 0.0, False, False, False, False)
                torch.npu.synchronize()
                grad_output_st = grad_output.clone()
                softmax_output_st = softmax_output.clone()
                query_layer_st = query_layer.clone()
                key_layer_st = key_layer.clone()
                value_layer_st = value_layer.clone()
                mask_st = mask.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(grad_output_st, softmax_output_st, query_layer_st, key_layer_st, value_layer_st, mask_st, 1, 0.0, False, False, False, False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_fused_attention_score_fwd_fwd_bwd(self):
        """[graph_capture_bwd] npu::npu_fused_attention_score_fwd"""
        op_name = "npu::npu_fused_attention_score_fwd"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_fused_attention_score_fwd")

            for trial in range(3):
                query_layer = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                key_layer = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                value_layer = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                attention_mask = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(query_layer, key_layer, value_layer, attention_mask, 1, 0.0, False, False, False, False, False, False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(query_layer, key_layer, value_layer, attention_mask, 1, 0.0, False, False, False, False, False, False)
                torch.npu.synchronize()
                query_layer_st = query_layer.clone().requires_grad_(True)
                key_layer_st = key_layer.clone().requires_grad_(True)
                value_layer_st = value_layer.clone().requires_grad_(True)
                attention_mask_st = attention_mask.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(query_layer_st, key_layer_st, value_layer_st, attention_mask_st, 1, 0.0, False, False, False, False, False, False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if query_layer.grad is not None and query_layer_st.grad is not None:
                    self.assertEqual(query_layer_st.grad.cpu(), query_layer.grad.cpu(), atol=1e-3, rtol=1e-3)
                if key_layer.grad is not None and key_layer_st.grad is not None:
                    self.assertEqual(key_layer_st.grad.cpu(), key_layer.grad.cpu(), atol=1e-3, rtol=1e-3)
                if value_layer.grad is not None and value_layer_st.grad is not None:
                    self.assertEqual(value_layer_st.grad.cpu(), value_layer.grad.cpu(), atol=1e-3, rtol=1e-3)
                if attention_mask.grad is not None and attention_mask_st.grad is not None:
                    self.assertEqual(attention_mask_st.grad.cpu(), attention_mask.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_fused_attention_score_grad_fwd(self):
        """[graph_capture] npu::npu_fused_attention_score_grad"""
        op_name = "npu::npu_fused_attention_score_grad"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_fused_attention_score_grad")

            for trial in range(3):
                grad_output = torch.randn([4, 16], dtype=torch.float16, device="npu")
                softmax_output = torch.randn([4, 16], dtype=torch.float16, device="npu")
                query_layer = torch.randn([4, 16], dtype=torch.float16, device="npu")
                key_layer = torch.randn([4, 16], dtype=torch.float16, device="npu")
                value_layer = torch.randn([4, 16], dtype=torch.float16, device="npu")
                mask = torch.randint(0, 2, [4, 16], device="npu").bool()
                out_e = op_fn(grad_output, softmax_output, query_layer, key_layer, value_layer, mask, 1, 0.0, False, False, False, False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(grad_output, softmax_output, query_layer, key_layer, value_layer, mask, 1, 0.0, False, False, False, False)
                torch.npu.synchronize()
                grad_output_st = grad_output.clone()
                softmax_output_st = softmax_output.clone()
                query_layer_st = query_layer.clone()
                key_layer_st = key_layer.clone()
                value_layer_st = value_layer.clone()
                mask_st = mask.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(grad_output_st, softmax_output_st, query_layer_st, key_layer_st, value_layer_st, mask_st, 1, 0.0, False, False, False, False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_fused_infer_attention_score_fwd(self):
        """[graph_capture] npu::npu_fused_infer_attention_score"""
        op_name = "npu::npu_fused_infer_attention_score"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_fused_infer_attention_score")

            for trial in range(3):
                query = torch.randn([4, 16], dtype=torch.float16, device="npu")
                key = torch.randn([4, 16], dtype=torch.float16, device="npu")
                value = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(query, key, value, pse_shift=None, atten_mask=None, actual_seq_lengths=None, actual_seq_lengths_kv=None, dequant_scale1=None, quant_scale1=None, dequant_scale2=None, quant_scale2=None, quant_offset2=None, antiquant_scale=None, antiquant_offset=None, key_antiquant_scale=None, key_antiquant_offset=None, value_antiquant_scale=None, value_antiquant_offset=None, block_table=None, query_padding_size=None, kv_padding_size=None, key_shared_prefix=None, value_shared_prefix=None, actual_shared_prefix_len=None, query_rope=None, key_rope=None, key_rope_antiquant_scale=None, num_heads=1, scale=1.0, pre_tokens=2147483647, next_tokens=2147483647, input_layout="BSH", num_key_value_heads=0, sparse_mode=0, inner_precise=0, block_size=0, antiquant_mode=0, key_antiquant_mode=0, value_antiquant_mode=0, softmax_lse_flag=False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(query, key, value, pse_shift=None, atten_mask=None, actual_seq_lengths=None, actual_seq_lengths_kv=None, dequant_scale1=None, quant_scale1=None, dequant_scale2=None, quant_scale2=None, quant_offset2=None, antiquant_scale=None, antiquant_offset=None, key_antiquant_scale=None, key_antiquant_offset=None, value_antiquant_scale=None, value_antiquant_offset=None, block_table=None, query_padding_size=None, kv_padding_size=None, key_shared_prefix=None, value_shared_prefix=None, actual_shared_prefix_len=None, query_rope=None, key_rope=None, key_rope_antiquant_scale=None, num_heads=1, scale=1.0, pre_tokens=2147483647, next_tokens=2147483647, input_layout="BSH", num_key_value_heads=0, sparse_mode=0, inner_precise=0, block_size=0, antiquant_mode=0, key_antiquant_mode=0, value_antiquant_mode=0, softmax_lse_flag=False)
                torch.npu.synchronize()
                query_st = query.clone()
                key_st = key.clone()
                value_st = value.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(query_st, key_st, value_st, pse_shift=None, atten_mask=None, actual_seq_lengths=None, actual_seq_lengths_kv=None, dequant_scale1=None, quant_scale1=None, dequant_scale2=None, quant_scale2=None, quant_offset2=None, antiquant_scale=None, antiquant_offset=None, key_antiquant_scale=None, key_antiquant_offset=None, value_antiquant_scale=None, value_antiquant_offset=None, block_table=None, query_padding_size=None, kv_padding_size=None, key_shared_prefix=None, value_shared_prefix=None, actual_shared_prefix_len=None, query_rope=None, key_rope=None, key_rope_antiquant_scale=None, num_heads=1, scale=1.0, pre_tokens=2147483647, next_tokens=2147483647, input_layout="BSH", num_key_value_heads=0, sparse_mode=0, inner_precise=0, block_size=0, antiquant_mode=0, key_antiquant_mode=0, value_antiquant_mode=0, softmax_lse_flag=False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu__npu_fused_infer_attention_score_get_max_workspace_fwd(self):
        """[graph_capture] npu::_npu_fused_infer_attention_score_get_max_workspace"""
        op_name = "npu::_npu_fused_infer_attention_score_get_max_workspace"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("_npu_fused_infer_attention_score_get_max_workspace")

            for trial in range(3):
                query = torch.randn([4, 16], dtype=torch.float16, device="npu")
                key = torch.randn([4, 16], dtype=torch.float16, device="npu")
                value = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(query, key, value, pse_shift=None, atten_mask=None, actual_seq_lengths=None, actual_seq_lengths_kv=None, dequant_scale1=None, quant_scale1=None, dequant_scale2=None, quant_scale2=None, quant_offset2=None, antiquant_scale=None, antiquant_offset=None, key_antiquant_scale=None, key_antiquant_offset=None, value_antiquant_scale=None, value_antiquant_offset=None, block_table=None, query_padding_size=None, kv_padding_size=None, key_shared_prefix=None, value_shared_prefix=None, actual_shared_prefix_len=None, query_rope=None, key_rope=None, key_rope_antiquant_scale=None, num_heads=1, scale=1.0, pre_tokens=2147483647, next_tokens=2147483647, input_layout="BSH", num_key_value_heads=0, sparse_mode=0, inner_precise=0, block_size=0, antiquant_mode=0, key_antiquant_mode=0, value_antiquant_mode=0, softmax_lse_flag=False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(query, key, value, pse_shift=None, atten_mask=None, actual_seq_lengths=None, actual_seq_lengths_kv=None, dequant_scale1=None, quant_scale1=None, dequant_scale2=None, quant_scale2=None, quant_offset2=None, antiquant_scale=None, antiquant_offset=None, key_antiquant_scale=None, key_antiquant_offset=None, value_antiquant_scale=None, value_antiquant_offset=None, block_table=None, query_padding_size=None, kv_padding_size=None, key_shared_prefix=None, value_shared_prefix=None, actual_shared_prefix_len=None, query_rope=None, key_rope=None, key_rope_antiquant_scale=None, num_heads=1, scale=1.0, pre_tokens=2147483647, next_tokens=2147483647, input_layout="BSH", num_key_value_heads=0, sparse_mode=0, inner_precise=0, block_size=0, antiquant_mode=0, key_antiquant_mode=0, value_antiquant_mode=0, softmax_lse_flag=False)
                torch.npu.synchronize()
                query_st = query.clone()
                key_st = key.clone()
                value_st = value.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(query_st, key_st, value_st, pse_shift=None, atten_mask=None, actual_seq_lengths=None, actual_seq_lengths_kv=None, dequant_scale1=None, quant_scale1=None, dequant_scale2=None, quant_scale2=None, quant_offset2=None, antiquant_scale=None, antiquant_offset=None, key_antiquant_scale=None, key_antiquant_offset=None, value_antiquant_scale=None, value_antiquant_offset=None, block_table=None, query_padding_size=None, kv_padding_size=None, key_shared_prefix=None, value_shared_prefix=None, actual_shared_prefix_len=None, query_rope=None, key_rope=None, key_rope_antiquant_scale=None, num_heads=1, scale=1.0, pre_tokens=2147483647, next_tokens=2147483647, input_layout="BSH", num_key_value_heads=0, sparse_mode=0, inner_precise=0, block_size=0, antiquant_mode=0, key_antiquant_mode=0, value_antiquant_mode=0, softmax_lse_flag=False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_fused_infer_attention_score_v2_fwd(self):
        """[graph_capture] npu::npu_fused_infer_attention_score_v2"""
        op_name = "npu::npu_fused_infer_attention_score_v2"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_fused_infer_attention_score_v2")

            for trial in range(3):
                query = torch.randn([4, 16], dtype=torch.float16, device="npu")
                key = torch.randn([4, 16], dtype=torch.float16, device="npu")
                value = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(query, key, value, query_rope=None, key_rope=None, pse_shift=None, atten_mask=None, actual_seq_qlen=None, actual_seq_kvlen=None, block_table=None, dequant_scale_query=None, dequant_scale_key=None, dequant_offset_key=None, dequant_scale_value=None, dequant_offset_value=None, dequant_scale_key_rope=None, quant_scale_out=None, quant_offset_out=None, learnable_sink=None, num_query_heads=1, num_key_value_heads=0, softmax_scale=1.0, pre_tokens=2147483647, next_tokens=2147483647, input_layout="BSH", sparse_mode=0, block_size=0, query_quant_mode=0, key_quant_mode=0, value_quant_mode=0, inner_precise=0, return_softmax_lse=False, query_dtype=None, key_dtype=None, value_dtype=None, query_rope_dtype=None, key_rope_dtype=None, key_shared_prefix_dtype=None, value_shared_prefix_dtype=None, dequant_scale_query_dtype=None, dequant_scale_key_dtype=None, dequant_scale_value_dtype=None, dequant_scale_key_rope_dtype=None, out_dtype=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(query, key, value, query_rope=None, key_rope=None, pse_shift=None, atten_mask=None, actual_seq_qlen=None, actual_seq_kvlen=None, block_table=None, dequant_scale_query=None, dequant_scale_key=None, dequant_offset_key=None, dequant_scale_value=None, dequant_offset_value=None, dequant_scale_key_rope=None, quant_scale_out=None, quant_offset_out=None, learnable_sink=None, num_query_heads=1, num_key_value_heads=0, softmax_scale=1.0, pre_tokens=2147483647, next_tokens=2147483647, input_layout="BSH", sparse_mode=0, block_size=0, query_quant_mode=0, key_quant_mode=0, value_quant_mode=0, inner_precise=0, return_softmax_lse=False, query_dtype=None, key_dtype=None, value_dtype=None, query_rope_dtype=None, key_rope_dtype=None, key_shared_prefix_dtype=None, value_shared_prefix_dtype=None, dequant_scale_query_dtype=None, dequant_scale_key_dtype=None, dequant_scale_value_dtype=None, dequant_scale_key_rope_dtype=None, out_dtype=None)
                torch.npu.synchronize()
                query_st = query.clone()
                key_st = key.clone()
                value_st = value.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(query_st, key_st, value_st, query_rope=None, key_rope=None, pse_shift=None, atten_mask=None, actual_seq_qlen=None, actual_seq_kvlen=None, block_table=None, dequant_scale_query=None, dequant_scale_key=None, dequant_offset_key=None, dequant_scale_value=None, dequant_offset_value=None, dequant_scale_key_rope=None, quant_scale_out=None, quant_offset_out=None, learnable_sink=None, num_query_heads=1, num_key_value_heads=0, softmax_scale=1.0, pre_tokens=2147483647, next_tokens=2147483647, input_layout="BSH", sparse_mode=0, block_size=0, query_quant_mode=0, key_quant_mode=0, value_quant_mode=0, inner_precise=0, return_softmax_lse=False, query_dtype=None, key_dtype=None, value_dtype=None, query_rope_dtype=None, key_rope_dtype=None, key_shared_prefix_dtype=None, value_shared_prefix_dtype=None, dequant_scale_query_dtype=None, dequant_scale_key_dtype=None, dequant_scale_value_dtype=None, dequant_scale_key_rope_dtype=None, out_dtype=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu__npu_fused_infer_attention_score_v2_get_max_workspace_fwd(self):
        """[graph_capture] npu::_npu_fused_infer_attention_score_v2_get_max_workspace"""
        op_name = "npu::_npu_fused_infer_attention_score_v2_get_max_workspace"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("_npu_fused_infer_attention_score_v2_get_max_workspace")

            for trial in range(3):
                query = torch.randn([4, 16], dtype=torch.float16, device="npu")
                key = torch.randn([4, 16], dtype=torch.float16, device="npu")
                value = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(query, key, value, query_rope=None, key_rope=None, pse_shift=None, atten_mask=None, actual_seq_qlen=None, actual_seq_kvlen=None, block_table=None, dequant_scale_query=None, dequant_scale_key=None, dequant_offset_key=None, dequant_scale_value=None, dequant_offset_value=None, dequant_scale_key_rope=None, quant_scale_out=None, quant_offset_out=None, learnable_sink=None, num_query_heads=1, num_key_value_heads=0, softmax_scale=1.0, pre_tokens=2147483647, next_tokens=2147483647, input_layout="BSH", sparse_mode=0, block_size=0, query_quant_mode=0, key_quant_mode=0, value_quant_mode=0, inner_precise=0, return_softmax_lse=False, query_dtype=None, key_dtype=None, value_dtype=None, query_rope_dtype=None, key_rope_dtype=None, key_shared_prefix_dtype=None, value_shared_prefix_dtype=None, dequant_scale_query_dtype=None, dequant_scale_key_dtype=None, dequant_scale_value_dtype=None, dequant_scale_key_rope_dtype=None, out_dtype=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(query, key, value, query_rope=None, key_rope=None, pse_shift=None, atten_mask=None, actual_seq_qlen=None, actual_seq_kvlen=None, block_table=None, dequant_scale_query=None, dequant_scale_key=None, dequant_offset_key=None, dequant_scale_value=None, dequant_offset_value=None, dequant_scale_key_rope=None, quant_scale_out=None, quant_offset_out=None, learnable_sink=None, num_query_heads=1, num_key_value_heads=0, softmax_scale=1.0, pre_tokens=2147483647, next_tokens=2147483647, input_layout="BSH", sparse_mode=0, block_size=0, query_quant_mode=0, key_quant_mode=0, value_quant_mode=0, inner_precise=0, return_softmax_lse=False, query_dtype=None, key_dtype=None, value_dtype=None, query_rope_dtype=None, key_rope_dtype=None, key_shared_prefix_dtype=None, value_shared_prefix_dtype=None, dequant_scale_query_dtype=None, dequant_scale_key_dtype=None, dequant_scale_value_dtype=None, dequant_scale_key_rope_dtype=None, out_dtype=None)
                torch.npu.synchronize()
                query_st = query.clone()
                key_st = key.clone()
                value_st = value.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(query_st, key_st, value_st, query_rope=None, key_rope=None, pse_shift=None, atten_mask=None, actual_seq_qlen=None, actual_seq_kvlen=None, block_table=None, dequant_scale_query=None, dequant_scale_key=None, dequant_offset_key=None, dequant_scale_value=None, dequant_offset_value=None, dequant_scale_key_rope=None, quant_scale_out=None, quant_offset_out=None, learnable_sink=None, num_query_heads=1, num_key_value_heads=0, softmax_scale=1.0, pre_tokens=2147483647, next_tokens=2147483647, input_layout="BSH", sparse_mode=0, block_size=0, query_quant_mode=0, key_quant_mode=0, value_quant_mode=0, inner_precise=0, return_softmax_lse=False, query_dtype=None, key_dtype=None, value_dtype=None, query_rope_dtype=None, key_rope_dtype=None, key_shared_prefix_dtype=None, value_shared_prefix_dtype=None, dequant_scale_query_dtype=None, dequant_scale_key_dtype=None, dequant_scale_value_dtype=None, dequant_scale_key_rope_dtype=None, out_dtype=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_fusion_attention_v3_fwd_bwd(self):
        """[graph_capture_bwd] npu::npu_fusion_attention_v3"""
        op_name = "npu::npu_fusion_attention_v3"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_fusion_attention_v3")

            for trial in range(3):
                query = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                key = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                value = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(query, key, value, 0, 'none', None, None, None, 1., 1., 2147483647, 2147483647, 0, None, None, None, 0, True, False, "", None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(query, key, value, 0, 'none', None, None, None, 1., 1., 2147483647, 2147483647, 0, None, None, None, 0, True, False, "", None)
                torch.npu.synchronize()
                query_st = query.clone().requires_grad_(True)
                key_st = key.clone().requires_grad_(True)
                value_st = value.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(query_st, key_st, value_st, 0, 'none', None, None, None, 1., 1., 2147483647, 2147483647, 0, None, None, None, 0, True, False, "", None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if query.grad is not None and query_st.grad is not None:
                    self.assertEqual(query_st.grad.cpu(), query.grad.cpu(), atol=1e-3, rtol=1e-3)
                if key.grad is not None and key_st.grad is not None:
                    self.assertEqual(key_st.grad.cpu(), key.grad.cpu(), atol=1e-3, rtol=1e-3)
                if value.grad is not None and value_st.grad is not None:
                    self.assertEqual(value_st.grad.cpu(), value.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_fusion_attention_grad_v3_fwd(self):
        """[graph_capture] npu::npu_fusion_attention_grad_v3"""
        op_name = "npu::npu_fusion_attention_grad_v3"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_fusion_attention_grad_v3")

            for trial in range(3):
                query = torch.randn([4, 16], dtype=torch.float16, device="npu")
                key = torch.randn([4, 16], dtype=torch.float16, device="npu")
                value = torch.randn([4, 16], dtype=torch.float16, device="npu")
                dy = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(query, key, value, dy, 0, 'none', pse=None, padding_mask=None, atten_mask=None, softmax_max=None, softmax_sum=None, softmax_in=None, attention_in=None, scale_value=1., keep_prob=1., pre_tockens=2147483647, next_tockens=2147483647, inner_precise=0, seed=None, offset=None, prefix=None, actual_seq_qlen=None, actual_seq_kvlen=None, sparse_mode=0, gen_mask_parallel=True, sync=False, softmax_layout="", sink=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(query, key, value, dy, 0, 'none', pse=None, padding_mask=None, atten_mask=None, softmax_max=None, softmax_sum=None, softmax_in=None, attention_in=None, scale_value=1., keep_prob=1., pre_tockens=2147483647, next_tockens=2147483647, inner_precise=0, seed=None, offset=None, prefix=None, actual_seq_qlen=None, actual_seq_kvlen=None, sparse_mode=0, gen_mask_parallel=True, sync=False, softmax_layout="", sink=None)
                torch.npu.synchronize()
                query_st = query.clone()
                key_st = key.clone()
                value_st = value.clone()
                dy_st = dy.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(query_st, key_st, value_st, dy_st, 0, 'none', pse=None, padding_mask=None, atten_mask=None, softmax_max=None, softmax_sum=None, softmax_in=None, attention_in=None, scale_value=1., keep_prob=1., pre_tockens=2147483647, next_tockens=2147483647, inner_precise=0, seed=None, offset=None, prefix=None, actual_seq_qlen=None, actual_seq_kvlen=None, sparse_mode=0, gen_mask_parallel=True, sync=False, softmax_layout="", sink=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_fusion_attention_fwd_bwd(self):
        """[graph_capture_bwd] npu::npu_fusion_attention"""
        op_name = "npu::npu_fusion_attention"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_fusion_attention")

            for trial in range(3):
                query = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                key = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                value = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(query, key, value, 0, 'none', None, None, None, 1., 1., 2147483647, 2147483647, 0, None, None, None, 0, True, False, "", None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(query, key, value, 0, 'none', None, None, None, 1., 1., 2147483647, 2147483647, 0, None, None, None, 0, True, False, "", None)
                torch.npu.synchronize()
                query_st = query.clone().requires_grad_(True)
                key_st = key.clone().requires_grad_(True)
                value_st = value.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(query_st, key_st, value_st, 0, 'none', None, None, None, 1., 1., 2147483647, 2147483647, 0, None, None, None, 0, True, False, "", None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if query.grad is not None and query_st.grad is not None:
                    self.assertEqual(query_st.grad.cpu(), query.grad.cpu(), atol=1e-3, rtol=1e-3)
                if key.grad is not None and key_st.grad is not None:
                    self.assertEqual(key_st.grad.cpu(), key.grad.cpu(), atol=1e-3, rtol=1e-3)
                if value.grad is not None and value_st.grad is not None:
                    self.assertEqual(value_st.grad.cpu(), value.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_fusion_attention_grad_fwd(self):
        """[graph_capture] npu::npu_fusion_attention_grad"""
        op_name = "npu::npu_fusion_attention_grad"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_fusion_attention_grad")

            for trial in range(3):
                query = torch.randn([4, 16], dtype=torch.float16, device="npu")
                key = torch.randn([4, 16], dtype=torch.float16, device="npu")
                value = torch.randn([4, 16], dtype=torch.float16, device="npu")
                dy = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(query, key, value, dy, 0, 'none', pse=None, padding_mask=None, atten_mask=None, softmax_max=None, softmax_sum=None, softmax_in=None, attention_in=None, scale_value=1., keep_prob=1., pre_tockens=2147483647, next_tockens=2147483647, inner_precise=0, seed=0, offset=0, numels=0, prefix=None, actual_seq_qlen=None, actual_seq_kvlen=None, sparse_mode=0, gen_mask_parallel=True, sync=False, softmax_layout="", sink=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(query, key, value, dy, 0, 'none', pse=None, padding_mask=None, atten_mask=None, softmax_max=None, softmax_sum=None, softmax_in=None, attention_in=None, scale_value=1., keep_prob=1., pre_tockens=2147483647, next_tockens=2147483647, inner_precise=0, seed=0, offset=0, numels=0, prefix=None, actual_seq_qlen=None, actual_seq_kvlen=None, sparse_mode=0, gen_mask_parallel=True, sync=False, softmax_layout="", sink=None)
                torch.npu.synchronize()
                query_st = query.clone()
                key_st = key.clone()
                value_st = value.clone()
                dy_st = dy.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(query_st, key_st, value_st, dy_st, 0, 'none', pse=None, padding_mask=None, atten_mask=None, softmax_max=None, softmax_sum=None, softmax_in=None, attention_in=None, scale_value=1., keep_prob=1., pre_tockens=2147483647, next_tockens=2147483647, inner_precise=0, seed=0, offset=0, numels=0, prefix=None, actual_seq_qlen=None, actual_seq_kvlen=None, sparse_mode=0, gen_mask_parallel=True, sync=False, softmax_layout="", sink=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_quant_fusion_attention_fwd_bwd(self):
        """[graph_capture_bwd] npu::npu_quant_fusion_attention"""
        op_name = "npu::npu_quant_fusion_attention"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_quant_fusion_attention")

            for trial in range(3):
                query = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                key = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                value = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(query, key, value, 0, 'none', pse=None, padding_mask=None, atten_mask=None, query_rope=None, key_rope=None, d_scale_q=None, d_scale_k=None, d_scale_v=None, scale=1., keep_prob=1., pre_tokens=2147483647, next_tokens=2147483647, inner_precise=0, prefix=None, actual_seq_qlen=None, actual_seq_kvlen=None, sparse_mode=0, out_dtype=None, gen_mask_parallel=True, sync=False, pse_type=1, q_start_idx=None, kv_start_idx=None, softmax_layout="", sink=None, query_quant_mode=0, query_dtype=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(query, key, value, 0, 'none', pse=None, padding_mask=None, atten_mask=None, query_rope=None, key_rope=None, d_scale_q=None, d_scale_k=None, d_scale_v=None, scale=1., keep_prob=1., pre_tokens=2147483647, next_tokens=2147483647, inner_precise=0, prefix=None, actual_seq_qlen=None, actual_seq_kvlen=None, sparse_mode=0, out_dtype=None, gen_mask_parallel=True, sync=False, pse_type=1, q_start_idx=None, kv_start_idx=None, softmax_layout="", sink=None, query_quant_mode=0, query_dtype=None)
                torch.npu.synchronize()
                query_st = query.clone().requires_grad_(True)
                key_st = key.clone().requires_grad_(True)
                value_st = value.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(query_st, key_st, value_st, 0, 'none', pse=None, padding_mask=None, atten_mask=None, query_rope=None, key_rope=None, d_scale_q=None, d_scale_k=None, d_scale_v=None, scale=1., keep_prob=1., pre_tokens=2147483647, next_tokens=2147483647, inner_precise=0, prefix=None, actual_seq_qlen=None, actual_seq_kvlen=None, sparse_mode=0, out_dtype=None, gen_mask_parallel=True, sync=False, pse_type=1, q_start_idx=None, kv_start_idx=None, softmax_layout="", sink=None, query_quant_mode=0, query_dtype=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if query.grad is not None and query_st.grad is not None:
                    self.assertEqual(query_st.grad.cpu(), query.grad.cpu(), atol=1e-3, rtol=1e-3)
                if key.grad is not None and key_st.grad is not None:
                    self.assertEqual(key_st.grad.cpu(), key.grad.cpu(), atol=1e-3, rtol=1e-3)
                if value.grad is not None and value_st.grad is not None:
                    self.assertEqual(value_st.grad.cpu(), value.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_quant_fusion_attention_grad_fwd(self):
        """[graph_capture] npu::npu_quant_fusion_attention_grad"""
        op_name = "npu::npu_quant_fusion_attention_grad"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_quant_fusion_attention_grad")

            for trial in range(3):
                query = torch.randn([4, 16], dtype=torch.float16, device="npu")
                key = torch.randn([4, 16], dtype=torch.float16, device="npu")
                value = torch.randn([4, 16], dtype=torch.float16, device="npu")
                dy = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(query, key, value, dy, 0, 'none', pse=None, padding_mask=None, atten_mask=None, d_scale_q=None, d_scale_k=None, d_scale_v=None, softmax_max=None, softmax_sum=None, softmax_in=None, attention_in=None, query_rope=None, key_rope=None, scale_value=1., keep_prob=1., pre_tokens=2147483647, next_tokens=2147483647, inner_precise=0, seed=0, offset=0, numels=0, prefix=None, actual_seq_qlen=None, actual_seq_kvlen=None, sparse_mode=0, out_dtype=None, gen_mask_parallel=True, sync=False, pse_type=1, q_start_idx=None, kv_start_idx=None, softmax_layout="", sink=None, query_quant_mode=0, query_dtype=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(query, key, value, dy, 0, 'none', pse=None, padding_mask=None, atten_mask=None, d_scale_q=None, d_scale_k=None, d_scale_v=None, softmax_max=None, softmax_sum=None, softmax_in=None, attention_in=None, query_rope=None, key_rope=None, scale_value=1., keep_prob=1., pre_tokens=2147483647, next_tokens=2147483647, inner_precise=0, seed=0, offset=0, numels=0, prefix=None, actual_seq_qlen=None, actual_seq_kvlen=None, sparse_mode=0, out_dtype=None, gen_mask_parallel=True, sync=False, pse_type=1, q_start_idx=None, kv_start_idx=None, softmax_layout="", sink=None, query_quant_mode=0, query_dtype=None)
                torch.npu.synchronize()
                query_st = query.clone()
                key_st = key.clone()
                value_st = value.clone()
                dy_st = dy.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(query_st, key_st, value_st, dy_st, 0, 'none', pse=None, padding_mask=None, atten_mask=None, d_scale_q=None, d_scale_k=None, d_scale_v=None, softmax_max=None, softmax_sum=None, softmax_in=None, attention_in=None, query_rope=None, key_rope=None, scale_value=1., keep_prob=1., pre_tokens=2147483647, next_tokens=2147483647, inner_precise=0, seed=0, offset=0, numels=0, prefix=None, actual_seq_qlen=None, actual_seq_kvlen=None, sparse_mode=0, out_dtype=None, gen_mask_parallel=True, sync=False, pse_type=1, q_start_idx=None, kv_start_idx=None, softmax_layout="", sink=None, query_quant_mode=0, query_dtype=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_fusion_attention_v2_fwd_bwd(self):
        """[graph_capture_bwd] npu::npu_fusion_attention_v2"""
        op_name = "npu::npu_fusion_attention_v2"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_fusion_attention_v2")

            for trial in range(3):
                query = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                key = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                value = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(query, key, value, 0, 'none', pse=None, padding_mask=None, atten_mask=None, query_rope=None, key_rope=None, scale=1., keep_prob=1., pre_tokens=2147483647, next_tokens=2147483647, inner_precise=0, prefix=None, actual_seq_qlen=None, actual_seq_kvlen=None, sparse_mode=0, gen_mask_parallel=True, sync=False, pse_type=1, q_start_idx=None, kv_start_idx=None, softmax_layout="", sink=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(query, key, value, 0, 'none', pse=None, padding_mask=None, atten_mask=None, query_rope=None, key_rope=None, scale=1., keep_prob=1., pre_tokens=2147483647, next_tokens=2147483647, inner_precise=0, prefix=None, actual_seq_qlen=None, actual_seq_kvlen=None, sparse_mode=0, gen_mask_parallel=True, sync=False, pse_type=1, q_start_idx=None, kv_start_idx=None, softmax_layout="", sink=None)
                torch.npu.synchronize()
                query_st = query.clone().requires_grad_(True)
                key_st = key.clone().requires_grad_(True)
                value_st = value.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(query_st, key_st, value_st, 0, 'none', pse=None, padding_mask=None, atten_mask=None, query_rope=None, key_rope=None, scale=1., keep_prob=1., pre_tokens=2147483647, next_tokens=2147483647, inner_precise=0, prefix=None, actual_seq_qlen=None, actual_seq_kvlen=None, sparse_mode=0, gen_mask_parallel=True, sync=False, pse_type=1, q_start_idx=None, kv_start_idx=None, softmax_layout="", sink=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if query.grad is not None and query_st.grad is not None:
                    self.assertEqual(query_st.grad.cpu(), query.grad.cpu(), atol=1e-3, rtol=1e-3)
                if key.grad is not None and key_st.grad is not None:
                    self.assertEqual(key_st.grad.cpu(), key.grad.cpu(), atol=1e-3, rtol=1e-3)
                if value.grad is not None and value_st.grad is not None:
                    self.assertEqual(value_st.grad.cpu(), value.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_fusion_attention_grad_v2_fwd(self):
        """[graph_capture] npu::npu_fusion_attention_grad_v2"""
        op_name = "npu::npu_fusion_attention_grad_v2"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_fusion_attention_grad_v2")

            for trial in range(3):
                query = torch.randn([4, 16], dtype=torch.float16, device="npu")
                key = torch.randn([4, 16], dtype=torch.float16, device="npu")
                value = torch.randn([4, 16], dtype=torch.float16, device="npu")
                dy = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(query, key, value, dy, 0, 'none', pse=None, padding_mask=None, atten_mask=None, softmax_max=None, softmax_sum=None, softmax_in=None, attention_in=None, query_rope=None, key_rope=None, scale_value=1., keep_prob=1., pre_tokens=2147483647, next_tokens=2147483647, inner_precise=0, seed=0, offset=0, numels=0, prefix=None, actual_seq_qlen=None, actual_seq_kvlen=None, sparse_mode=0, gen_mask_parallel=True, sync=False, pse_type=1, q_start_idx=None, kv_start_idx=None, softmax_layout="", sink=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(query, key, value, dy, 0, 'none', pse=None, padding_mask=None, atten_mask=None, softmax_max=None, softmax_sum=None, softmax_in=None, attention_in=None, query_rope=None, key_rope=None, scale_value=1., keep_prob=1., pre_tokens=2147483647, next_tokens=2147483647, inner_precise=0, seed=0, offset=0, numels=0, prefix=None, actual_seq_qlen=None, actual_seq_kvlen=None, sparse_mode=0, gen_mask_parallel=True, sync=False, pse_type=1, q_start_idx=None, kv_start_idx=None, softmax_layout="", sink=None)
                torch.npu.synchronize()
                query_st = query.clone()
                key_st = key.clone()
                value_st = value.clone()
                dy_st = dy.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(query_st, key_st, value_st, dy_st, 0, 'none', pse=None, padding_mask=None, atten_mask=None, softmax_max=None, softmax_sum=None, softmax_in=None, attention_in=None, query_rope=None, key_rope=None, scale_value=1., keep_prob=1., pre_tokens=2147483647, next_tokens=2147483647, inner_precise=0, seed=0, offset=0, numels=0, prefix=None, actual_seq_qlen=None, actual_seq_kvlen=None, sparse_mode=0, gen_mask_parallel=True, sync=False, pse_type=1, q_start_idx=None, kv_start_idx=None, softmax_layout="", sink=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_fused_floyd_attention_fwd_bwd(self):
        """[graph_capture_bwd] npu::npu_fused_floyd_attention"""
        op_name = "npu::npu_fused_floyd_attention"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_fused_floyd_attention")

            for trial in range(3):
                query_ik = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                key_ij = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                value_ij = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                key_jk = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                value_jk = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(query_ik, key_ij, value_ij, key_jk, value_jk, atten_mask=None, scale_value=1.)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(query_ik, key_ij, value_ij, key_jk, value_jk, atten_mask=None, scale_value=1.)
                torch.npu.synchronize()
                query_ik_st = query_ik.clone().requires_grad_(True)
                key_ij_st = key_ij.clone().requires_grad_(True)
                value_ij_st = value_ij.clone().requires_grad_(True)
                key_jk_st = key_jk.clone().requires_grad_(True)
                value_jk_st = value_jk.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(query_ik_st, key_ij_st, value_ij_st, key_jk_st, value_jk_st, atten_mask=None, scale_value=1.)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if query_ik.grad is not None and query_ik_st.grad is not None:
                    self.assertEqual(query_ik_st.grad.cpu(), query_ik.grad.cpu(), atol=1e-3, rtol=1e-3)
                if key_ij.grad is not None and key_ij_st.grad is not None:
                    self.assertEqual(key_ij_st.grad.cpu(), key_ij.grad.cpu(), atol=1e-3, rtol=1e-3)
                if value_ij.grad is not None and value_ij_st.grad is not None:
                    self.assertEqual(value_ij_st.grad.cpu(), value_ij.grad.cpu(), atol=1e-3, rtol=1e-3)
                if key_jk.grad is not None and key_jk_st.grad is not None:
                    self.assertEqual(key_jk_st.grad.cpu(), key_jk.grad.cpu(), atol=1e-3, rtol=1e-3)
                if value_jk.grad is not None and value_jk_st.grad is not None:
                    self.assertEqual(value_jk_st.grad.cpu(), value_jk.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_fused_floyd_attention_backward_fwd(self):
        """[graph_capture] npu::npu_fused_floyd_attention_backward"""
        op_name = "npu::npu_fused_floyd_attention_backward"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_fused_floyd_attention_backward")

            for trial in range(3):
                grad_output = torch.randn([4, 16], dtype=torch.float16, device="npu")
                query_ik = torch.randn([4, 16], dtype=torch.float16, device="npu")
                key_ij = torch.randn([4, 16], dtype=torch.float16, device="npu")
                value_ij = torch.randn([4, 16], dtype=torch.float16, device="npu")
                key_jk = torch.randn([4, 16], dtype=torch.float16, device="npu")
                value_jk = torch.randn([4, 16], dtype=torch.float16, device="npu")
                attention_out = torch.randn([4, 16], dtype=torch.float16, device="npu")
                softmax_max = torch.randn([4, 16], dtype=torch.float16, device="npu")
                softmax_sum = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(grad_output, query_ik, key_ij, value_ij, key_jk, value_jk, attention_out, softmax_max, softmax_sum, atten_mask=None, scale_value=1.)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(grad_output, query_ik, key_ij, value_ij, key_jk, value_jk, attention_out, softmax_max, softmax_sum, atten_mask=None, scale_value=1.)
                torch.npu.synchronize()
                grad_output_st = grad_output.clone()
                query_ik_st = query_ik.clone()
                key_ij_st = key_ij.clone()
                value_ij_st = value_ij.clone()
                key_jk_st = key_jk.clone()
                value_jk_st = value_jk.clone()
                attention_out_st = attention_out.clone()
                softmax_max_st = softmax_max.clone()
                softmax_sum_st = softmax_sum.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(grad_output_st, query_ik_st, key_ij_st, value_ij_st, key_jk_st, value_jk_st, attention_out_st, softmax_max_st, softmax_sum_st, atten_mask=None, scale_value=1.)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_fused_attention_layernorm_qkv_fwd_fwd(self):
        """[graph_capture] npu::npu_fused_attention_layernorm_qkv_fwd"""
        op_name = "npu::npu_fused_attention_layernorm_qkv_fwd"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_fused_attention_layernorm_qkv_fwd")

            for trial in range(3):
                x = torch.randn([4, 16], dtype=torch.float16, device="npu")
                kernel_query = torch.randn([4, 16], dtype=torch.float16, device="npu")
                kernel_key = torch.randn([4, 16], dtype=torch.float16, device="npu")
                kernel_value = torch.randn([4, 16], dtype=torch.float16, device="npu")
                gamma = torch.randn([4, 16], dtype=torch.float16, device="npu")
                beta = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(x, kernel_query, kernel_key, kernel_value, gamma, beta, None, None, None, 128, 12, 1e-05)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x, kernel_query, kernel_key, kernel_value, gamma, beta, None, None, None, 128, 12, 1e-05)
                torch.npu.synchronize()
                x_st = x.clone()
                kernel_query_st = kernel_query.clone()
                kernel_key_st = kernel_key.clone()
                kernel_value_st = kernel_value.clone()
                gamma_st = gamma.clone()
                beta_st = beta.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x_st, kernel_query_st, kernel_key_st, kernel_value_st, gamma_st, beta_st, None, None, None, 128, 12, 1e-05)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_fused_attention_qkv_grad_fwd(self):
        """[graph_capture] npu::npu_fused_attention_qkv_grad"""
        op_name = "npu::npu_fused_attention_qkv_grad"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_fused_attention_qkv_grad")

            for trial in range(3):
                grad_output_query = torch.randn([4, 16], dtype=torch.float16, device="npu")
                grad_output_key = torch.randn([4, 16], dtype=torch.float16, device="npu")
                grad_output_value = torch.randn([4, 16], dtype=torch.float16, device="npu")
                query_kernel = torch.randn([4, 16], dtype=torch.float16, device="npu")
                key_kernel = torch.randn([4, 16], dtype=torch.float16, device="npu")
                value_kernel = torch.randn([4, 16], dtype=torch.float16, device="npu")
                hidden_states = torch.randn([4, 16], dtype=torch.float16, device="npu")
                grad_output_ln = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(grad_output_query, grad_output_key, grad_output_value, query_kernel, key_kernel, value_kernel, hidden_states, grad_output_ln)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(grad_output_query, grad_output_key, grad_output_value, query_kernel, key_kernel, value_kernel, hidden_states, grad_output_ln)
                torch.npu.synchronize()
                grad_output_query_st = grad_output_query.clone()
                grad_output_key_st = grad_output_key.clone()
                grad_output_value_st = grad_output_value.clone()
                query_kernel_st = query_kernel.clone()
                key_kernel_st = key_kernel.clone()
                value_kernel_st = value_kernel.clone()
                hidden_states_st = hidden_states.clone()
                grad_output_ln_st = grad_output_ln.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(grad_output_query_st, grad_output_key_st, grad_output_value_st, query_kernel_st, key_kernel_st, value_kernel_st, hidden_states_st, grad_output_ln_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_geglu_fwd_bwd(self):
        """[graph_capture_bwd] npu::npu_geglu"""
        op_name = "npu::npu_geglu"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_geglu")

            for trial in range(3):
                t_self = torch.randn([2, 10, 1024], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, dim=-1, approximate=1, activate_left=False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, dim=-1, approximate=1, activate_left=False)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, dim=-1, approximate=1, activate_left=False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_geglu_grad_fwd(self):
        """[graph_capture] npu::npu_geglu_grad"""
        op_name = "npu::npu_geglu_grad"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_geglu_grad")

            for trial in range(3):
                grad_output = torch.randn([4, 16], dtype=torch.float16, device="npu")
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                gelu = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(grad_output, t_self, gelu, -1, 1, False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(grad_output, t_self, gelu, -1, 1, False)
                torch.npu.synchronize()
                grad_output_st = grad_output.clone()
                t_self_st = t_self.clone()
                gelu_st = gelu.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(grad_output_st, t_self_st, gelu_st, -1, 1, False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_get_float_status_fwd(self):
        """[graph_capture] npu::npu_get_float_status"""
        op_name = "npu::npu_get_float_status"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_get_float_status")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, 0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 0)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_giou_fwd_bwd(self):
        """[graph_capture_bwd] npu::npu_giou"""
        op_name = "npu::npu_giou"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_giou")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                gtboxes = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, gtboxes, False, False, 0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, gtboxes, False, False, 0)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                gtboxes_st = gtboxes.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, gtboxes_st, False, False, 0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)
                if gtboxes.grad is not None and gtboxes_st.grad is not None:
                    self.assertEqual(gtboxes_st.grad.cpu(), gtboxes.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_giou_backward_fwd(self):
        """[graph_capture] npu::npu_giou_backward"""
        op_name = "npu::npu_giou_backward"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_giou_backward")

            for trial in range(3):
                grad = torch.randn([4, 16], dtype=torch.float16, device="npu")
                bboxes = torch.randn([4, 16], dtype=torch.float16, device="npu")
                gtboxes = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(grad, bboxes, gtboxes, False, False, 0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(grad, bboxes, gtboxes, False, False, 0)
                torch.npu.synchronize()
                grad_st = grad.clone()
                bboxes_st = bboxes.clone()
                gtboxes_st = gtboxes.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(grad_st, bboxes_st, gtboxes_st, False, False, 0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_grid_assign_positive_fwd(self):
        """[graph_capture] npu::npu_grid_assign_positive"""
        op_name = "npu::npu_grid_assign_positive"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_grid_assign_positive")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                overlaps = torch.randn([4, 16], dtype=torch.float16, device="npu")
                box_responsible_flags = torch.randn([4, 16], dtype=torch.float16, device="npu")
                max_overlaps = torch.randn([4, 16], dtype=torch.float16, device="npu")
                argmax_overlaps = torch.randn([4, 16], dtype=torch.float16, device="npu")
                gt_max_overlaps = torch.randn([4, 16], dtype=torch.float16, device="npu")
                gt_argmax_overlaps = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, overlaps, box_responsible_flags, max_overlaps, argmax_overlaps, gt_max_overlaps, gt_argmax_overlaps, 0, 0.0, 0.0, False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, overlaps, box_responsible_flags, max_overlaps, argmax_overlaps, gt_max_overlaps, gt_argmax_overlaps, 0, 0.0, 0.0, False)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                overlaps_st = overlaps.clone()
                box_responsible_flags_st = box_responsible_flags.clone()
                max_overlaps_st = max_overlaps.clone()
                argmax_overlaps_st = argmax_overlaps.clone()
                gt_max_overlaps_st = gt_max_overlaps.clone()
                gt_argmax_overlaps_st = gt_argmax_overlaps.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, overlaps_st, box_responsible_flags_st, max_overlaps_st, argmax_overlaps_st, gt_max_overlaps_st, gt_argmax_overlaps_st, 0, 0.0, 0.0, False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_group_norm_silu_fwd(self):
        """[graph_capture] npu::npu_group_norm_silu"""
        op_name = "npu::npu_group_norm_silu"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_group_norm_silu")

            for trial in range(3):
                t_input = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_input, None, None, 0, 0.00001)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_input, None, None, 0, 0.00001)
                torch.npu.synchronize()
                t_input_st = t_input.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_input_st, None, None, 0, 0.00001)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_grouped_matmul_fwd(self):
        """[graph_capture] npu::npu_grouped_matmul"""
        op_name = "npu::npu_grouped_matmul"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_grouped_matmul")

            for trial in range(3):
                x = [torch.randn([4, 16], dtype=torch.float16, device="npu"), torch.randn([4, 16], dtype=torch.float16, device="npu")]
                weight = [torch.randn([4, 16], dtype=torch.float16, device="npu"), torch.randn([4, 16], dtype=torch.float16, device="npu")]
                out_e = op_fn(x, weight, bias=None, scale=None, offset=None, antiquant_scale=None, antiquant_offset=None, per_token_scale=None, group_list=None, activation_input=None, activation_quant_scale=None, activation_quant_offset=None, split_item=0, group_type=None, group_list_type=0, act_type=0, tuning_config=None, output_dtype=None, x_dtype=None, weight_dtype=None, scale_dtype=None, per_token_scale_dtype=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x, weight, bias=None, scale=None, offset=None, antiquant_scale=None, antiquant_offset=None, per_token_scale=None, group_list=None, activation_input=None, activation_quant_scale=None, activation_quant_offset=None, split_item=0, group_type=None, group_list_type=0, act_type=0, tuning_config=None, output_dtype=None, x_dtype=None, weight_dtype=None, scale_dtype=None, per_token_scale_dtype=None)
                torch.npu.synchronize()
                x_st = [t.clone() for t in x]
                weight_st = [t.clone() for t in weight]
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x_st, weight_st, bias=None, scale=None, offset=None, antiquant_scale=None, antiquant_offset=None, per_token_scale=None, group_list=None, activation_input=None, activation_quant_scale=None, activation_quant_offset=None, split_item=0, group_type=None, group_list_type=0, act_type=0, tuning_config=None, output_dtype=None, x_dtype=None, weight_dtype=None, scale_dtype=None, per_token_scale_dtype=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_grouped_matmul_List_fwd(self):
        """[graph_capture] npu::npu_grouped_matmul.List"""
        op_name = "npu::npu_grouped_matmul.List"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_grouped_matmul")

            for trial in range(3):
                x = [torch.randn([4, 16], dtype=torch.float16, device="npu"), torch.randn([4, 16], dtype=torch.float16, device="npu")]
                weight = [torch.randn([4, 16], dtype=torch.float16, device="npu"), torch.randn([4, 16], dtype=torch.float16, device="npu")]
                out_e = op_fn(x, weight, bias=None, scale=None, offset=None, antiquant_scale=None, antiquant_offset=None, per_token_scale=None, group_list=None, activation_input=None, activation_quant_scale=None, activation_quant_offset=None, split_item=0, group_type=None, group_list_type=0, act_type=0, output_dtype=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x, weight, bias=None, scale=None, offset=None, antiquant_scale=None, antiquant_offset=None, per_token_scale=None, group_list=None, activation_input=None, activation_quant_scale=None, activation_quant_offset=None, split_item=0, group_type=None, group_list_type=0, act_type=0, output_dtype=None)
                torch.npu.synchronize()
                x_st = [t.clone() for t in x]
                weight_st = [t.clone() for t in weight]
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x_st, weight_st, bias=None, scale=None, offset=None, antiquant_scale=None, antiquant_offset=None, per_token_scale=None, group_list=None, activation_input=None, activation_quant_scale=None, activation_quant_offset=None, split_item=0, group_type=None, group_list_type=0, act_type=0, output_dtype=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_grouped_matmul_finalize_routing_fwd(self):
        """[graph_capture] npu::npu_grouped_matmul_finalize_routing"""
        op_name = "npu::npu_grouped_matmul_finalize_routing"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_grouped_matmul_finalize_routing")

            for trial in range(3):
                x = torch.randn([4, 16], dtype=torch.float16, device="npu")
                w = torch.randn([4, 16], dtype=torch.float16, device="npu")
                group_list = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(x, w, group_list, scale=None, bias=None, offset=None, pertoken_scale=None, shared_input=None, logit=None, row_index=None, dtype=None, shared_input_weight=1.0, shared_input_offset=0, output_bs=0, group_list_type=1, tuning_config=None, x_dtype=None, w_dtype=None, scale_dtype=None, pertoken_scale_dtype=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x, w, group_list, scale=None, bias=None, offset=None, pertoken_scale=None, shared_input=None, logit=None, row_index=None, dtype=None, shared_input_weight=1.0, shared_input_offset=0, output_bs=0, group_list_type=1, tuning_config=None, x_dtype=None, w_dtype=None, scale_dtype=None, pertoken_scale_dtype=None)
                torch.npu.synchronize()
                x_st = x.clone()
                w_st = w.clone()
                group_list_st = group_list.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x_st, w_st, group_list_st, scale=None, bias=None, offset=None, pertoken_scale=None, shared_input=None, logit=None, row_index=None, dtype=None, shared_input_weight=1.0, shared_input_offset=0, output_bs=0, group_list_type=1, tuning_config=None, x_dtype=None, w_dtype=None, scale_dtype=None, pertoken_scale_dtype=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_gru_fwd_bwd(self):
        """[graph_capture_bwd] npu::npu_gru"""
        op_name = "npu::npu_gru"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_gru")

            for trial in range(3):
                t_input = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                hx = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                weight_input = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                weight_hidden = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                bias_input = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                bias_hidden = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                seq_length = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_input, hx, weight_input, weight_hidden, bias_input, bias_hidden, seq_length, False, 0, 0.0, False, False, False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_input, hx, weight_input, weight_hidden, bias_input, bias_hidden, seq_length, False, 0, 0.0, False, False, False)
                torch.npu.synchronize()
                t_input_st = t_input.clone().requires_grad_(True)
                hx_st = hx.clone().requires_grad_(True)
                weight_input_st = weight_input.clone().requires_grad_(True)
                weight_hidden_st = weight_hidden.clone().requires_grad_(True)
                bias_input_st = bias_input.clone().requires_grad_(True)
                bias_hidden_st = bias_hidden.clone().requires_grad_(True)
                seq_length_st = seq_length.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_input_st, hx_st, weight_input_st, weight_hidden_st, bias_input_st, bias_hidden_st, seq_length_st, False, 0, 0.0, False, False, False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_input.grad is not None and t_input_st.grad is not None:
                    self.assertEqual(t_input_st.grad.cpu(), t_input.grad.cpu(), atol=1e-3, rtol=1e-3)
                if hx.grad is not None and hx_st.grad is not None:
                    self.assertEqual(hx_st.grad.cpu(), hx.grad.cpu(), atol=1e-3, rtol=1e-3)
                if weight_input.grad is not None and weight_input_st.grad is not None:
                    self.assertEqual(weight_input_st.grad.cpu(), weight_input.grad.cpu(), atol=1e-3, rtol=1e-3)
                if weight_hidden.grad is not None and weight_hidden_st.grad is not None:
                    self.assertEqual(weight_hidden_st.grad.cpu(), weight_hidden.grad.cpu(), atol=1e-3, rtol=1e-3)
                if bias_input.grad is not None and bias_input_st.grad is not None:
                    self.assertEqual(bias_input_st.grad.cpu(), bias_input.grad.cpu(), atol=1e-3, rtol=1e-3)
                if bias_hidden.grad is not None and bias_hidden_st.grad is not None:
                    self.assertEqual(bias_hidden_st.grad.cpu(), bias_hidden.grad.cpu(), atol=1e-3, rtol=1e-3)
                if seq_length.grad is not None and seq_length_st.grad is not None:
                    self.assertEqual(seq_length_st.grad.cpu(), seq_length.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_gru_backward_fwd(self):
        """[graph_capture] npu::npu_gru_backward"""
        op_name = "npu::npu_gru_backward"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_gru_backward")

            for trial in range(3):
                t_input = torch.randn([4, 16], dtype=torch.float16, device="npu")
                weight_input = torch.randn([4, 16], dtype=torch.float16, device="npu")
                weight_hidden = torch.randn([4, 16], dtype=torch.float16, device="npu")
                bias_input = torch.randn([4, 16], dtype=torch.float16, device="npu")
                bias_hidden = torch.randn([4, 16], dtype=torch.float16, device="npu")
                seq_length = torch.randn([4, 16], dtype=torch.float16, device="npu")
                hx = torch.randn([4, 16], dtype=torch.float16, device="npu")
                y_output = torch.randn([4, 16], dtype=torch.float16, device="npu")
                h_output = torch.randn([4, 16], dtype=torch.float16, device="npu")
                output_updata = torch.randn([4, 16], dtype=torch.float16, device="npu")
                output_reset = torch.randn([4, 16], dtype=torch.float16, device="npu")
                output_new = torch.randn([4, 16], dtype=torch.float16, device="npu")
                hidden_new = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(None, None, t_input, weight_input, weight_hidden, bias_input, bias_hidden, seq_length, hx, y_output, h_output, output_updata, output_reset, output_new, hidden_new)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(None, None, t_input, weight_input, weight_hidden, bias_input, bias_hidden, seq_length, hx, y_output, h_output, output_updata, output_reset, output_new, hidden_new)
                torch.npu.synchronize()
                t_input_st = t_input.clone()
                weight_input_st = weight_input.clone()
                weight_hidden_st = weight_hidden.clone()
                bias_input_st = bias_input.clone()
                bias_hidden_st = bias_hidden.clone()
                seq_length_st = seq_length.clone()
                hx_st = hx.clone()
                y_output_st = y_output.clone()
                h_output_st = h_output.clone()
                output_updata_st = output_updata.clone()
                output_reset_st = output_reset.clone()
                output_new_st = output_new.clone()
                hidden_new_st = hidden_new.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(None, None, t_input_st, weight_input_st, weight_hidden_st, bias_input_st, bias_hidden_st, seq_length_st, hx_st, y_output_st, h_output_st, output_updata_st, output_reset_st, output_new_st, hidden_new_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_ifmr_fwd(self):
        """[graph_capture] npu::npu_ifmr"""
        op_name = "npu::npu_ifmr"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_ifmr")

            for trial in range(3):
                data = torch.randn([4, 16], dtype=torch.float16, device="npu")
                data_min = torch.randn([4, 16], dtype=torch.float16, device="npu")
                data_max = torch.randn([4, 16], dtype=torch.float16, device="npu")
                cumsum = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(data, data_min, data_max, cumsum, 0.0, 0.0, 0.0, 0.0, 0.0, False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(data, data_min, data_max, cumsum, 0.0, 0.0, 0.0, 0.0, 0.0, False)
                torch.npu.synchronize()
                data_st = data.clone()
                data_min_st = data_min.clone()
                data_max_st = data_max.clone()
                cumsum_st = cumsum.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(data_st, data_min_st, data_max_st, cumsum_st, 0.0, 0.0, 0.0, 0.0, 0.0, False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_incre_flash_attention_fwd(self):
        """[graph_capture] npu::npu_incre_flash_attention"""
        op_name = "npu::npu_incre_flash_attention"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_incre_flash_attention")

            for trial in range(3):
                query = torch.randn([1, 32, 1, 128], dtype=torch.float16, device="npu")
                key = torch.randn([1, 32, 2048, 128], dtype=torch.float16, device="npu")
                value = torch.randn([1, 32, 2048, 128], dtype=torch.float16, device="npu")
                out_e = op_fn(query, key, value, padding_mask=None, atten_mask=None, pse_shift=None, actual_seq_lengths=None, antiquant_scale=None, antiquant_offset=None, block_table=None, dequant_scale1=None, quant_scale1=None, dequant_scale2=None, quant_scale2=None, quant_offset2=None, kv_padding_size=None, num_heads=1, scale_value=1.0, input_layout="BSH", num_key_value_heads=0, block_size=0, inner_precise=1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(query, key, value, padding_mask=None, atten_mask=None, pse_shift=None, actual_seq_lengths=None, antiquant_scale=None, antiquant_offset=None, block_table=None, dequant_scale1=None, quant_scale1=None, dequant_scale2=None, quant_scale2=None, quant_offset2=None, kv_padding_size=None, num_heads=1, scale_value=1.0, input_layout="BSH", num_key_value_heads=0, block_size=0, inner_precise=1)
                torch.npu.synchronize()
                query_st = query.clone()
                key_st = key.clone()
                value_st = value.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(query_st, key_st, value_st, padding_mask=None, atten_mask=None, pse_shift=None, actual_seq_lengths=None, antiquant_scale=None, antiquant_offset=None, block_table=None, dequant_scale1=None, quant_scale1=None, dequant_scale2=None, quant_scale2=None, quant_offset2=None, kv_padding_size=None, num_heads=1, scale_value=1.0, input_layout="BSH", num_key_value_heads=0, block_size=0, inner_precise=1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_interleave_rope_fwd(self):
        """[graph_capture] npu::npu_interleave_rope"""
        op_name = "npu::npu_interleave_rope"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_interleave_rope")

            for trial in range(3):
                x = torch.randn([4, 16], dtype=torch.float16, device="npu")
                cos = torch.randn([4, 16], dtype=torch.float16, device="npu")
                sin = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(x, cos, sin)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x, cos, sin)
                torch.npu.synchronize()
                x_st = x.clone()
                cos_st = cos.clone()
                sin_st = sin.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x_st, cos_st, sin_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_indexing_fwd(self):
        """[graph_capture] npu::npu_indexing"""
        op_name = "npu::npu_indexing"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_indexing")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, [0], [0], [0], 0, 0, 0, 0, 0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, [0], [0], [0], 0, 0, 0, 0, 0)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, [0], [0], [0], 0, 0, 0, 0, 0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_iou_fwd(self):
        """[graph_capture] npu::npu_iou"""
        op_name = "npu::npu_iou"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_iou")

            for trial in range(3):
                bboxes = torch.randn([3, 4], dtype=torch.float16, device="npu")
                gtboxes = torch.randn([3, 4], dtype=torch.float16, device="npu")
                out_e = op_fn(bboxes, gtboxes, mode=0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(bboxes, gtboxes, mode=0)
                torch.npu.synchronize()
                bboxes_st = bboxes.clone()
                gtboxes_st = gtboxes.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(bboxes_st, gtboxes_st, mode=0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_kv_quant_sparse_flash_attention_fwd(self):
        """[graph_capture] npu::npu_kv_quant_sparse_flash_attention"""
        op_name = "npu::npu_kv_quant_sparse_flash_attention"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_kv_quant_sparse_flash_attention")

            for trial in range(3):
                query = torch.randn([4, 16], dtype=torch.float16, device="npu")
                key = torch.randn([4, 16], dtype=torch.float16, device="npu")
                value = torch.randn([4, 16], dtype=torch.float16, device="npu")
                sparse_indices = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(query, key, value, sparse_indices, 0.0, 0, 0, key_dequant_scale=None, value_dequant_scale=None, block_table=None, actual_seq_lengths_query=None, actual_seq_lengths_kv=None, sparse_block_size=1, layout_query="BSND", layout_kv="BSND", sparse_mode=3, pre_tokens=9223372036854775807, next_tokens=9223372036854775807, attention_mode=0, quant_scale_repo_mode=1, tile_size=128, rope_head_dim=64)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(query, key, value, sparse_indices, 0.0, 0, 0, key_dequant_scale=None, value_dequant_scale=None, block_table=None, actual_seq_lengths_query=None, actual_seq_lengths_kv=None, sparse_block_size=1, layout_query="BSND", layout_kv="BSND", sparse_mode=3, pre_tokens=9223372036854775807, next_tokens=9223372036854775807, attention_mode=0, quant_scale_repo_mode=1, tile_size=128, rope_head_dim=64)
                torch.npu.synchronize()
                query_st = query.clone()
                key_st = key.clone()
                value_st = value.clone()
                sparse_indices_st = sparse_indices.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(query_st, key_st, value_st, sparse_indices_st, 0.0, 0, 0, key_dequant_scale=None, value_dequant_scale=None, block_table=None, actual_seq_lengths_query=None, actual_seq_lengths_kv=None, sparse_block_size=1, layout_query="BSND", layout_kv="BSND", sparse_mode=3, pre_tokens=9223372036854775807, next_tokens=9223372036854775807, attention_mode=0, quant_scale_repo_mode=1, tile_size=128, rope_head_dim=64)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_layer_norm_eval_fwd(self):
        """[graph_capture] npu::npu_layer_norm_eval"""
        op_name = "npu::npu_layer_norm_eval"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_layer_norm_eval")

            for trial in range(3):
                t_input = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_input, normalized_shape=[4], weight={'shape': [4]}, bias={'shape': [4]}, eps=1e-05)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_input, normalized_shape=[4], weight={'shape': [4]}, bias={'shape': [4]}, eps=1e-05)
                torch.npu.synchronize()
                t_input_st = t_input.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_input_st, normalized_shape=[4], weight={'shape': [4]}, bias={'shape': [4]}, eps=1e-05)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_layernorm_grad_fwd(self):
        """[graph_capture] npu::npu_layernorm_grad"""
        op_name = "npu::npu_layernorm_grad"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_layernorm_grad")

            for trial in range(3):
                grad_out = torch.randn([4, 16], dtype=torch.float16, device="npu")
                t_input = torch.randn([4, 16], dtype=torch.float16, device="npu")
                mean = torch.randn([4, 16], dtype=torch.float16, device="npu")
                rstd = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(grad_out, t_input, [0], mean, rstd, None, None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(grad_out, t_input, [0], mean, rstd, None, None)
                torch.npu.synchronize()
                grad_out_st = grad_out.clone()
                t_input_st = t_input.clone()
                mean_st = mean.clone()
                rstd_st = rstd.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(grad_out_st, t_input_st, [0], mean_st, rstd_st, None, None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_lightning_indexer_fwd_bwd(self):
        """[graph_capture_bwd] npu::npu_lightning_indexer"""
        op_name = "npu::npu_lightning_indexer"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_lightning_indexer")

            for trial in range(3):
                query = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                key = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                weights = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(query, key, weights, actual_seq_lengths_query=None, actual_seq_lengths_key=None, block_table=None, layout_query="BSND", layout_key="BSND", sparse_count=2048, sparse_mode=3, pre_tokens=9223372036854775807, next_tokens=9223372036854775807, return_value=False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(query, key, weights, actual_seq_lengths_query=None, actual_seq_lengths_key=None, block_table=None, layout_query="BSND", layout_key="BSND", sparse_count=2048, sparse_mode=3, pre_tokens=9223372036854775807, next_tokens=9223372036854775807, return_value=False)
                torch.npu.synchronize()
                query_st = query.clone().requires_grad_(True)
                key_st = key.clone().requires_grad_(True)
                weights_st = weights.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(query_st, key_st, weights_st, actual_seq_lengths_query=None, actual_seq_lengths_key=None, block_table=None, layout_query="BSND", layout_key="BSND", sparse_count=2048, sparse_mode=3, pre_tokens=9223372036854775807, next_tokens=9223372036854775807, return_value=False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if query.grad is not None and query_st.grad is not None:
                    self.assertEqual(query_st.grad.cpu(), query.grad.cpu(), atol=1e-3, rtol=1e-3)
                if key.grad is not None and key_st.grad is not None:
                    self.assertEqual(key_st.grad.cpu(), key.grad.cpu(), atol=1e-3, rtol=1e-3)
                if weights.grad is not None and weights_st.grad is not None:
                    self.assertEqual(weights_st.grad.cpu(), weights.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_lightning_indexer_grad_fwd(self):
        """[graph_capture] npu::npu_lightning_indexer_grad"""
        op_name = "npu::npu_lightning_indexer_grad"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_lightning_indexer_grad")

            for trial in range(3):
                query = torch.randn([4, 16], dtype=torch.float16, device="npu")
                key = torch.randn([4, 16], dtype=torch.float16, device="npu")
                dy = torch.randn([4, 16], dtype=torch.float16, device="npu")
                sparse_indices = torch.randn([4, 16], dtype=torch.float16, device="npu")
                weights = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(query, key, dy, sparse_indices, weights, None, None, "BSND", 3, 9223372036854775807, 9223372036854775807)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(query, key, dy, sparse_indices, weights, None, None, "BSND", 3, 9223372036854775807, 9223372036854775807)
                torch.npu.synchronize()
                query_st = query.clone()
                key_st = key.clone()
                dy_st = dy.clone()
                sparse_indices_st = sparse_indices.clone()
                weights_st = weights.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(query_st, key_st, dy_st, sparse_indices_st, weights_st, None, None, "BSND", 3, 9223372036854775807, 9223372036854775807)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_linear_fwd_bwd(self):
        """[make_graphed] npu::npu_linear"""
        op_name = "npu::npu_linear"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_linear")

            def fn(t_input, weight):
                return op_fn(t_input, weight)

            t_input_s = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
            weight_s = torch.randn([32, 16], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_input_s, weight_s,))

            for _ in range(3):
                t_input_data = torch.randn([4, 16], dtype=torch.float16, device="npu")
                weight_data = torch.randn([32, 16], dtype=torch.float16, device="npu")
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

            _report.record(op_name, "custom", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_input_s = None
            weight_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_linear_backward_fwd(self):
        """[graph_capture] npu::npu_linear_backward"""
        op_name = "npu::npu_linear_backward"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_linear_backward")

            for trial in range(3):
                grad = torch.randn([4, 16], dtype=torch.float16, device="npu")
                t_input = torch.randn([4, 16], dtype=torch.float16, device="npu")
                weight = torch.randn([32, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(grad, t_input, weight)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(grad, t_input, weight)
                torch.npu.synchronize()
                grad_st = grad.clone()
                t_input_st = t_input.clone()
                weight_st = weight.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(grad_st, t_input_st, weight_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_lstm_fwd_bwd(self):
        """[graph_capture_bwd] npu::npu_lstm"""
        op_name = "npu::npu_lstm"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_lstm")

            for trial in range(3):
                t_input = torch.randn([5, 3, 10], dtype=torch.float16, device="npu", requires_grad=True)
                weight = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                bias = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                seq_mask = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                h = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                c = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_input, weight, bias, seq_mask, h, c, False, 0, 0.0, False, False, False, False, False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_input, weight, bias, seq_mask, h, c, False, 0, 0.0, False, False, False, False, False)
                torch.npu.synchronize()
                t_input_st = t_input.clone().requires_grad_(True)
                weight_st = weight.clone().requires_grad_(True)
                bias_st = bias.clone().requires_grad_(True)
                seq_mask_st = seq_mask.clone().requires_grad_(True)
                h_st = h.clone().requires_grad_(True)
                c_st = c.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_input_st, weight_st, bias_st, seq_mask_st, h_st, c_st, False, 0, 0.0, False, False, False, False, False)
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
                if bias.grad is not None and bias_st.grad is not None:
                    self.assertEqual(bias_st.grad.cpu(), bias.grad.cpu(), atol=1e-3, rtol=1e-3)
                if seq_mask.grad is not None and seq_mask_st.grad is not None:
                    self.assertEqual(seq_mask_st.grad.cpu(), seq_mask.grad.cpu(), atol=1e-3, rtol=1e-3)
                if h.grad is not None and h_st.grad is not None:
                    self.assertEqual(h_st.grad.cpu(), h.grad.cpu(), atol=1e-3, rtol=1e-3)
                if c.grad is not None and c_st.grad is not None:
                    self.assertEqual(c_st.grad.cpu(), c.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_lstm_backward_fwd(self):
        """[graph_capture] npu::npu_lstm_backward"""
        op_name = "npu::npu_lstm_backward"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_lstm_backward")

            for trial in range(3):
                t_input = torch.randn([4, 16], dtype=torch.float16, device="npu")
                weight = torch.randn([32, 16], dtype=torch.float16, device="npu")
                bias = torch.randn([32], dtype=torch.float16, device="npu")
                hx = torch.randn([4, 16], dtype=torch.float16, device="npu")
                cx = torch.randn([4, 16], dtype=torch.float16, device="npu")
                y_output = torch.randn([4, 16], dtype=torch.float16, device="npu")
                h_output = torch.randn([4, 16], dtype=torch.float16, device="npu")
                c_output = torch.randn([4, 16], dtype=torch.float16, device="npu")
                i = torch.randn([4, 16], dtype=torch.float16, device="npu")
                j = torch.randn([4, 16], dtype=torch.float16, device="npu")
                f = torch.randn([4, 16], dtype=torch.float16, device="npu")
                o = torch.randn([4, 16], dtype=torch.float16, device="npu")
                tanhc = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(None, None, None, t_input, weight, bias, hx, cx, y_output, h_output, c_output, i, j, f, o, tanhc)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(None, None, None, t_input, weight, bias, hx, cx, y_output, h_output, c_output, i, j, f, o, tanhc)
                torch.npu.synchronize()
                t_input_st = t_input.clone()
                weight_st = weight.clone()
                bias_st = bias.clone()
                hx_st = hx.clone()
                cx_st = cx.clone()
                y_output_st = y_output.clone()
                h_output_st = h_output.clone()
                c_output_st = c_output.clone()
                i_st = i.clone()
                j_st = j.clone()
                f_st = f.clone()
                o_st = o.clone()
                tanhc_st = tanhc.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(None, None, None, t_input_st, weight_st, bias_st, hx_st, cx_st, y_output_st, h_output_st, c_output_st, i_st, j_st, f_st, o_st, tanhc_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_lstm_cell_fwd_bwd(self):
        """[make_graphed] npu::npu_lstm_cell"""
        op_name = "npu::npu_lstm_cell"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_lstm_cell")

            def fn(t_input, w_ih, w_hh, h, c):
                return op_fn(t_input, w_ih, w_hh, h, c)

            t_input_s = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
            w_ih_s = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
            w_hh_s = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
            h_s = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
            c_s = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_input_s, w_ih_s, w_hh_s, h_s, c_s,))

            for _ in range(3):
                t_input_data = torch.randn([4, 16], dtype=torch.float16, device="npu")
                w_ih_data = torch.randn([4, 16], dtype=torch.float16, device="npu")
                w_hh_data = torch.randn([4, 16], dtype=torch.float16, device="npu")
                h_data = torch.randn([4, 16], dtype=torch.float16, device="npu")
                c_data = torch.randn([4, 16], dtype=torch.float16, device="npu")
                t_input_e = t_input_data.clone().requires_grad_(True)
                w_ih_e = w_ih_data.clone().requires_grad_(True)
                w_hh_e = w_hh_data.clone().requires_grad_(True)
                h_e = h_data.clone().requires_grad_(True)
                c_e = c_data.clone().requires_grad_(True)
                out_e = op_fn(t_input_e, w_ih_e, w_hh_e, h_e, c_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_input_g = t_input_data.clone().requires_grad_(True)
                w_ih_g = w_ih_data.clone().requires_grad_(True)
                w_hh_g = w_hh_data.clone().requires_grad_(True)
                h_g = h_data.clone().requires_grad_(True)
                c_g = c_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_input_g, w_ih_g, w_hh_g, h_g, c_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_input_e.grad is not None and t_input_g.grad is not None:
                    self.assertEqual(t_input_g.grad.cpu(), t_input_e.grad.cpu(), atol=1e-3, rtol=1e-3)
                if w_ih_e.grad is not None and w_ih_g.grad is not None:
                    self.assertEqual(w_ih_g.grad.cpu(), w_ih_e.grad.cpu(), atol=1e-3, rtol=1e-3)
                if w_hh_e.grad is not None and w_hh_g.grad is not None:
                    self.assertEqual(w_hh_g.grad.cpu(), w_hh_e.grad.cpu(), atol=1e-3, rtol=1e-3)
                if h_e.grad is not None and h_g.grad is not None:
                    self.assertEqual(h_g.grad.cpu(), h_e.grad.cpu(), atol=1e-3, rtol=1e-3)
                if c_e.grad is not None and c_g.grad is not None:
                    self.assertEqual(c_g.grad.cpu(), c_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_input_s = None
            w_ih_s = None
            w_hh_s = None
            h_s = None
            c_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_lstm_cell_backward_fwd(self):
        """[graph_capture] npu::npu_lstm_cell_backward"""
        op_name = "npu::npu_lstm_cell_backward"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_lstm_cell_backward")

            for trial in range(3):
                t_input = torch.randn([4, 16], dtype=torch.float16, device="npu")
                w_ih = torch.randn([4, 16], dtype=torch.float16, device="npu")
                w_hh = torch.randn([4, 16], dtype=torch.float16, device="npu")
                h = torch.randn([4, 16], dtype=torch.float16, device="npu")
                c = torch.randn([4, 16], dtype=torch.float16, device="npu")
                y_output = torch.randn([4, 16], dtype=torch.float16, device="npu")
                h_output = torch.randn([4, 16], dtype=torch.float16, device="npu")
                c_output = torch.randn([4, 16], dtype=torch.float16, device="npu")
                i = torch.randn([4, 16], dtype=torch.float16, device="npu")
                j = torch.randn([4, 16], dtype=torch.float16, device="npu")
                f = torch.randn([4, 16], dtype=torch.float16, device="npu")
                o = torch.randn([4, 16], dtype=torch.float16, device="npu")
                tanhc = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(None, None, None, t_input, w_ih, w_hh, h, c, y_output, h_output, c_output, i, j, f, o, tanhc)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(None, None, None, t_input, w_ih, w_hh, h, c, y_output, h_output, c_output, i, j, f, o, tanhc)
                torch.npu.synchronize()
                t_input_st = t_input.clone()
                w_ih_st = w_ih.clone()
                w_hh_st = w_hh.clone()
                h_st = h.clone()
                c_st = c.clone()
                y_output_st = y_output.clone()
                h_output_st = h_output.clone()
                c_output_st = c_output.clone()
                i_st = i.clone()
                j_st = j.clone()
                f_st = f.clone()
                o_st = o.clone()
                tanhc_st = tanhc.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(None, None, None, t_input_st, w_ih_st, w_hh_st, h_st, c_st, y_output_st, h_output_st, c_output_st, i_st, j_st, f_st, o_st, tanhc_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_lstm_data_fwd_bwd(self):
        """[graph_capture_bwd] npu::npu_lstm_data"""
        op_name = "npu::npu_lstm_data"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_lstm_data")

            for trial in range(3):
                t_input = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                batch_sizes = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                weight = torch.randn([32, 16], dtype=torch.float16, device="npu", requires_grad=True)
                bias = torch.randn([32], dtype=torch.float16, device="npu", requires_grad=True)
                seq_mask = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                h = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                c = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_input, batch_sizes, weight, bias, seq_mask, h, c, False, 0, 0.0, False, False, False, False, False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_input, batch_sizes, weight, bias, seq_mask, h, c, False, 0, 0.0, False, False, False, False, False)
                torch.npu.synchronize()
                t_input_st = t_input.clone().requires_grad_(True)
                batch_sizes_st = batch_sizes.clone().requires_grad_(True)
                weight_st = weight.clone().requires_grad_(True)
                bias_st = bias.clone().requires_grad_(True)
                seq_mask_st = seq_mask.clone().requires_grad_(True)
                h_st = h.clone().requires_grad_(True)
                c_st = c.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_input_st, batch_sizes_st, weight_st, bias_st, seq_mask_st, h_st, c_st, False, 0, 0.0, False, False, False, False, False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_input.grad is not None and t_input_st.grad is not None:
                    self.assertEqual(t_input_st.grad.cpu(), t_input.grad.cpu(), atol=1e-3, rtol=1e-3)
                if batch_sizes.grad is not None and batch_sizes_st.grad is not None:
                    self.assertEqual(batch_sizes_st.grad.cpu(), batch_sizes.grad.cpu(), atol=1e-3, rtol=1e-3)
                if weight.grad is not None and weight_st.grad is not None:
                    self.assertEqual(weight_st.grad.cpu(), weight.grad.cpu(), atol=1e-3, rtol=1e-3)
                if bias.grad is not None and bias_st.grad is not None:
                    self.assertEqual(bias_st.grad.cpu(), bias.grad.cpu(), atol=1e-3, rtol=1e-3)
                if seq_mask.grad is not None and seq_mask_st.grad is not None:
                    self.assertEqual(seq_mask_st.grad.cpu(), seq_mask.grad.cpu(), atol=1e-3, rtol=1e-3)
                if h.grad is not None and h_st.grad is not None:
                    self.assertEqual(h_st.grad.cpu(), h.grad.cpu(), atol=1e-3, rtol=1e-3)
                if c.grad is not None and c_st.grad is not None:
                    self.assertEqual(c_st.grad.cpu(), c.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_lstm_data_backward_fwd(self):
        """[graph_capture] npu::npu_lstm_data_backward"""
        op_name = "npu::npu_lstm_data_backward"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_lstm_data_backward")

            for trial in range(3):
                t_input = torch.randn([4, 16], dtype=torch.float16, device="npu")
                batch_sizes = torch.randn([4, 16], dtype=torch.float16, device="npu")
                weight = torch.randn([32, 16], dtype=torch.float16, device="npu")
                bias = torch.randn([32], dtype=torch.float16, device="npu")
                init_h = torch.randn([4, 16], dtype=torch.float16, device="npu")
                init_c = torch.randn([4, 16], dtype=torch.float16, device="npu")
                y = torch.randn([4, 16], dtype=torch.float16, device="npu")
                h = torch.randn([4, 16], dtype=torch.float16, device="npu")
                c = torch.randn([4, 16], dtype=torch.float16, device="npu")
                i = torch.randn([4, 16], dtype=torch.float16, device="npu")
                j = torch.randn([4, 16], dtype=torch.float16, device="npu")
                f = torch.randn([4, 16], dtype=torch.float16, device="npu")
                o = torch.randn([4, 16], dtype=torch.float16, device="npu")
                tanhc = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(None, None, None, t_input, batch_sizes, weight, bias, init_h, init_c, y, h, c, i, j, f, o, tanhc, False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(None, None, None, t_input, batch_sizes, weight, bias, init_h, init_c, y, h, c, i, j, f, o, tanhc, False)
                torch.npu.synchronize()
                t_input_st = t_input.clone()
                batch_sizes_st = batch_sizes.clone()
                weight_st = weight.clone()
                bias_st = bias.clone()
                init_h_st = init_h.clone()
                init_c_st = init_c.clone()
                y_st = y.clone()
                h_st = h.clone()
                c_st = c.clone()
                i_st = i.clone()
                j_st = j.clone()
                f_st = f.clone()
                o_st = o.clone()
                tanhc_st = tanhc.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(None, None, None, t_input_st, batch_sizes_st, weight_st, bias_st, init_h_st, init_c_st, y_st, h_st, c_st, i_st, j_st, f_st, o_st, tanhc_st, False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_masked_fill_range_fwd(self):
        """[graph_capture] npu::npu_masked_fill_range"""
        op_name = "npu::npu_masked_fill_range"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_masked_fill_range")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                start = torch.randn([4, 16], dtype=torch.float16, device="npu")
                end = torch.randn([4, 16], dtype=torch.float16, device="npu")
                value = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, start, end, value, -1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, start, end, value, -1)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                start_st = start.clone()
                end_st = end.clone()
                value_st = value.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, start_st, end_st, value_st, -1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_masked_softmax_with_rel_pos_bias_fwd(self):
        """[graph_capture] npu::npu_masked_softmax_with_rel_pos_bias"""
        op_name = "npu::npu_masked_softmax_with_rel_pos_bias"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_masked_softmax_with_rel_pos_bias")

            for trial in range(3):
                x = torch.randn([4, 16], dtype=torch.float16, device="npu")
                relative_pos_bias = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(x, None, relative_pos_bias, 1.0, 0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x, None, relative_pos_bias, 1.0, 0)
                torch.npu.synchronize()
                x_st = x.clone()
                relative_pos_bias_st = relative_pos_bias.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x_st, None, relative_pos_bias_st, 1.0, 0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_max_dim_fwd_bwd(self):
        """[graph_capture_bwd] npu::npu_max.dim"""
        op_name = "npu::npu_max.dim"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_max")

            for trial in range(3):
                t_self = torch.randn([2, 2, 2, 2], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, dim=2, keepdim=False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, dim=2, keepdim=False)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, dim=2, keepdim=False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_max_names_dim_fwd(self):
        """[graph_capture] npu::npu_max.names_dim"""
        op_name = "npu::npu_max.names_dim"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_max")

            for trial in range(3):
                t_self = torch.randn([2, 2, 2, 2], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, dim=2, keepdim=False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, dim=2, keepdim=False)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, dim=2, keepdim=False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_max_backward_fwd(self):
        """[graph_capture] npu::npu_max_backward"""
        op_name = "npu::npu_max_backward"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_max_backward")

            for trial in range(3):
                grad = torch.randn([4, 16], dtype=torch.float16, device="npu")
                indices = torch.randint(0, 10, [4, 16], dtype=torch.int64, device="npu")
                out_e = op_fn(grad, 0, indices, [0], False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(grad, 0, indices, [0], False)
                torch.npu.synchronize()
                grad_st = grad.clone()
                indices_st = indices.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(grad_st, 0, indices_st, [0], False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_min_dim_fwd_bwd(self):
        """[graph_capture_bwd] npu::npu_min.dim"""
        op_name = "npu::npu_min.dim"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_min")

            for trial in range(3):
                t_self = torch.randn([2, 3, 4, 5], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, dim=2, keepdim=False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, dim=2, keepdim=False)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, dim=2, keepdim=False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_min_names_dim_fwd(self):
        """[graph_capture] npu::npu_min.names_dim"""
        op_name = "npu::npu_min.names_dim"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_min")

            for trial in range(3):
                t_self = torch.randn([2, 3, 4, 5], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, dim=2, keepdim=False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, dim=2, keepdim=False)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, dim=2, keepdim=False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_min_backward_fwd(self):
        """[graph_capture] npu::npu_min_backward"""
        op_name = "npu::npu_min_backward"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_min_backward")

            for trial in range(3):
                grad = torch.randn([4, 16], dtype=torch.float16, device="npu")
                indices = torch.randint(0, 10, [4, 16], dtype=torch.int64, device="npu")
                out_e = op_fn(grad, 0, indices, [0], False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(grad, 0, indices, [0], False)
                torch.npu.synchronize()
                grad_st = grad.clone()
                indices_st = indices.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(grad_st, 0, indices_st, [0], False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_mish_fwd_bwd(self):
        """[make_graphed] npu::npu_mish"""
        op_name = "npu::npu_mish"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_mish")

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

            _report.record(op_name, "custom", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_mish_backward_fwd(self):
        """[graph_capture] npu::npu_mish_backward"""
        op_name = "npu::npu_mish_backward"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_mish_backward")

            for trial in range(3):
                grad = torch.randn([4, 16], dtype=torch.float16, device="npu")
                t_input = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(grad, t_input)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(grad, t_input)
                torch.npu.synchronize()
                grad_st = grad.clone()
                t_input_st = t_input.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(grad_st, t_input_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_mla_prolog_fwd(self):
        """[graph_capture] npu::npu_mla_prolog"""
        op_name = "npu::npu_mla_prolog"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_mla_prolog")

            for trial in range(3):
                token_x = torch.randn([4, 16], dtype=torch.float16, device="npu")
                weight_dq = torch.randn([4, 16], dtype=torch.float16, device="npu")
                weight_uq_qr = torch.randn([4, 16], dtype=torch.float16, device="npu")
                weight_uk = torch.randn([4, 16], dtype=torch.float16, device="npu")
                weight_dkv_kr = torch.randn([4, 16], dtype=torch.float16, device="npu")
                rmsnorm_gamma_cq = torch.randn([4, 16], dtype=torch.float16, device="npu")
                rmsnorm_gamma_ckv = torch.randn([4, 16], dtype=torch.float16, device="npu")
                rope_sin = torch.randn([4, 16], dtype=torch.float16, device="npu")
                rope_cos = torch.randn([4, 16], dtype=torch.float16, device="npu")
                cache_index = torch.randn([4, 16], dtype=torch.float16, device="npu")
                kv_cache = torch.randn([4, 16], dtype=torch.float16, device="npu")
                kr_cache = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(token_x, weight_dq, weight_uq_qr, weight_uk, weight_dkv_kr, rmsnorm_gamma_cq, rmsnorm_gamma_ckv, rope_sin, rope_cos, cache_index, kv_cache, kr_cache, dequant_scale_x=None, dequant_scale_w_dq=None, dequant_scale_w_uq_qr=None, dequant_scale_w_dkv_kr=None, quant_scale_ckv=None, quant_scale_ckr=None, smooth_scales_cq=None, rmsnorm_epsilon_cq=1e-05, rmsnorm_epsilon_ckv=1e-05, cache_mode="PA_BSND")
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(token_x, weight_dq, weight_uq_qr, weight_uk, weight_dkv_kr, rmsnorm_gamma_cq, rmsnorm_gamma_ckv, rope_sin, rope_cos, cache_index, kv_cache, kr_cache, dequant_scale_x=None, dequant_scale_w_dq=None, dequant_scale_w_uq_qr=None, dequant_scale_w_dkv_kr=None, quant_scale_ckv=None, quant_scale_ckr=None, smooth_scales_cq=None, rmsnorm_epsilon_cq=1e-05, rmsnorm_epsilon_ckv=1e-05, cache_mode="PA_BSND")
                torch.npu.synchronize()
                token_x_st = token_x.clone()
                weight_dq_st = weight_dq.clone()
                weight_uq_qr_st = weight_uq_qr.clone()
                weight_uk_st = weight_uk.clone()
                weight_dkv_kr_st = weight_dkv_kr.clone()
                rmsnorm_gamma_cq_st = rmsnorm_gamma_cq.clone()
                rmsnorm_gamma_ckv_st = rmsnorm_gamma_ckv.clone()
                rope_sin_st = rope_sin.clone()
                rope_cos_st = rope_cos.clone()
                cache_index_st = cache_index.clone()
                kv_cache_st = kv_cache.clone()
                kr_cache_st = kr_cache.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(token_x_st, weight_dq_st, weight_uq_qr_st, weight_uk_st, weight_dkv_kr_st, rmsnorm_gamma_cq_st, rmsnorm_gamma_ckv_st, rope_sin_st, rope_cos_st, cache_index_st, kv_cache_st, kr_cache_st, dequant_scale_x=None, dequant_scale_w_dq=None, dequant_scale_w_uq_qr=None, dequant_scale_w_dkv_kr=None, quant_scale_ckv=None, quant_scale_ckr=None, smooth_scales_cq=None, rmsnorm_epsilon_cq=1e-05, rmsnorm_epsilon_ckv=1e-05, cache_mode="PA_BSND")
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_mla_prolog_v2_fwd(self):
        """[graph_capture] npu::npu_mla_prolog_v2"""
        op_name = "npu::npu_mla_prolog_v2"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_mla_prolog_v2")

            for trial in range(3):
                token_x = torch.randn([4, 16], dtype=torch.float16, device="npu")
                weight_dq = torch.randn([4, 16], dtype=torch.float16, device="npu")
                weight_uq_qr = torch.randn([4, 16], dtype=torch.float16, device="npu")
                weight_uk = torch.randn([4, 16], dtype=torch.float16, device="npu")
                weight_dkv_kr = torch.randn([4, 16], dtype=torch.float16, device="npu")
                rmsnorm_gamma_cq = torch.randn([4, 16], dtype=torch.float16, device="npu")
                rmsnorm_gamma_ckv = torch.randn([4, 16], dtype=torch.float16, device="npu")
                rope_sin = torch.randn([4, 16], dtype=torch.float16, device="npu")
                rope_cos = torch.randn([4, 16], dtype=torch.float16, device="npu")
                cache_index = torch.randn([4, 16], dtype=torch.float16, device="npu")
                kv_cache = torch.randn([4, 16], dtype=torch.float16, device="npu")
                kr_cache = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(token_x, weight_dq, weight_uq_qr, weight_uk, weight_dkv_kr, rmsnorm_gamma_cq, rmsnorm_gamma_ckv, rope_sin, rope_cos, cache_index, kv_cache, kr_cache, dequant_scale_x=None, dequant_scale_w_dq=None, dequant_scale_w_uq_qr=None, dequant_scale_w_dkv_kr=None, quant_scale_ckv=None, quant_scale_ckr=None, smooth_scales_cq=None, rmsnorm_epsilon_cq=1e-05, rmsnorm_epsilon_ckv=1e-05, cache_mode="PA_BSND")
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(token_x, weight_dq, weight_uq_qr, weight_uk, weight_dkv_kr, rmsnorm_gamma_cq, rmsnorm_gamma_ckv, rope_sin, rope_cos, cache_index, kv_cache, kr_cache, dequant_scale_x=None, dequant_scale_w_dq=None, dequant_scale_w_uq_qr=None, dequant_scale_w_dkv_kr=None, quant_scale_ckv=None, quant_scale_ckr=None, smooth_scales_cq=None, rmsnorm_epsilon_cq=1e-05, rmsnorm_epsilon_ckv=1e-05, cache_mode="PA_BSND")
                torch.npu.synchronize()
                token_x_st = token_x.clone()
                weight_dq_st = weight_dq.clone()
                weight_uq_qr_st = weight_uq_qr.clone()
                weight_uk_st = weight_uk.clone()
                weight_dkv_kr_st = weight_dkv_kr.clone()
                rmsnorm_gamma_cq_st = rmsnorm_gamma_cq.clone()
                rmsnorm_gamma_ckv_st = rmsnorm_gamma_ckv.clone()
                rope_sin_st = rope_sin.clone()
                rope_cos_st = rope_cos.clone()
                cache_index_st = cache_index.clone()
                kv_cache_st = kv_cache.clone()
                kr_cache_st = kr_cache.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(token_x_st, weight_dq_st, weight_uq_qr_st, weight_uk_st, weight_dkv_kr_st, rmsnorm_gamma_cq_st, rmsnorm_gamma_ckv_st, rope_sin_st, rope_cos_st, cache_index_st, kv_cache_st, kr_cache_st, dequant_scale_x=None, dequant_scale_w_dq=None, dequant_scale_w_uq_qr=None, dequant_scale_w_dkv_kr=None, quant_scale_ckv=None, quant_scale_ckr=None, smooth_scales_cq=None, rmsnorm_epsilon_cq=1e-05, rmsnorm_epsilon_ckv=1e-05, cache_mode="PA_BSND")
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_mla_prolog_v3_fwd(self):
        """[graph_capture] npu::npu_mla_prolog_v3"""
        op_name = "npu::npu_mla_prolog_v3"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_mla_prolog_v3")

            for trial in range(3):
                token_x = torch.randn([4, 16], dtype=torch.float16, device="npu")
                weight_dq = torch.randn([4, 16], dtype=torch.float16, device="npu")
                weight_uq_qr = torch.randn([4, 16], dtype=torch.float16, device="npu")
                weight_uk = torch.randn([4, 16], dtype=torch.float16, device="npu")
                weight_dkv_kr = torch.randn([4, 16], dtype=torch.float16, device="npu")
                rmsnorm_gamma_cq = torch.randn([4, 16], dtype=torch.float16, device="npu")
                rmsnorm_gamma_ckv = torch.randn([4, 16], dtype=torch.float16, device="npu")
                rope_sin = torch.randn([4, 16], dtype=torch.float16, device="npu")
                rope_cos = torch.randn([4, 16], dtype=torch.float16, device="npu")
                kv_cache = torch.randn([4, 16], dtype=torch.float16, device="npu")
                kr_cache = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(token_x, weight_dq, weight_uq_qr, weight_uk, weight_dkv_kr, rmsnorm_gamma_cq, rmsnorm_gamma_ckv, rope_sin, rope_cos, kv_cache, kr_cache, cache_index=None, dequant_scale_x=None, dequant_scale_w_dq=None, dequant_scale_w_uq_qr=None, dequant_scale_w_dkv_kr=None, quant_scale_ckv=None, quant_scale_ckr=None, smooth_scales_cq=None, actual_seq_len=None, k_nope_clip_alpha=None, rmsnorm_epsilon_cq=1e-05, rmsnorm_epsilon_ckv=1e-05, cache_mode="PA_BSND", query_norm_flag=False, weight_quant_mode=0, kv_cache_quant_mode=0, query_quant_mode=0, ckvkr_repo_mode=0, quant_scale_repo_mode=0, tile_size=128, qc_qr_scale=1.0, kc_scale=1.0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(token_x, weight_dq, weight_uq_qr, weight_uk, weight_dkv_kr, rmsnorm_gamma_cq, rmsnorm_gamma_ckv, rope_sin, rope_cos, kv_cache, kr_cache, cache_index=None, dequant_scale_x=None, dequant_scale_w_dq=None, dequant_scale_w_uq_qr=None, dequant_scale_w_dkv_kr=None, quant_scale_ckv=None, quant_scale_ckr=None, smooth_scales_cq=None, actual_seq_len=None, k_nope_clip_alpha=None, rmsnorm_epsilon_cq=1e-05, rmsnorm_epsilon_ckv=1e-05, cache_mode="PA_BSND", query_norm_flag=False, weight_quant_mode=0, kv_cache_quant_mode=0, query_quant_mode=0, ckvkr_repo_mode=0, quant_scale_repo_mode=0, tile_size=128, qc_qr_scale=1.0, kc_scale=1.0)
                torch.npu.synchronize()
                token_x_st = token_x.clone()
                weight_dq_st = weight_dq.clone()
                weight_uq_qr_st = weight_uq_qr.clone()
                weight_uk_st = weight_uk.clone()
                weight_dkv_kr_st = weight_dkv_kr.clone()
                rmsnorm_gamma_cq_st = rmsnorm_gamma_cq.clone()
                rmsnorm_gamma_ckv_st = rmsnorm_gamma_ckv.clone()
                rope_sin_st = rope_sin.clone()
                rope_cos_st = rope_cos.clone()
                kv_cache_st = kv_cache.clone()
                kr_cache_st = kr_cache.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(token_x_st, weight_dq_st, weight_uq_qr_st, weight_uk_st, weight_dkv_kr_st, rmsnorm_gamma_cq_st, rmsnorm_gamma_ckv_st, rope_sin_st, rope_cos_st, kv_cache_st, kr_cache_st, cache_index=None, dequant_scale_x=None, dequant_scale_w_dq=None, dequant_scale_w_uq_qr=None, dequant_scale_w_dkv_kr=None, quant_scale_ckv=None, quant_scale_ckr=None, smooth_scales_cq=None, actual_seq_len=None, k_nope_clip_alpha=None, rmsnorm_epsilon_cq=1e-05, rmsnorm_epsilon_ckv=1e-05, cache_mode="PA_BSND", query_norm_flag=False, weight_quant_mode=0, kv_cache_quant_mode=0, query_quant_mode=0, ckvkr_repo_mode=0, quant_scale_repo_mode=0, tile_size=128, qc_qr_scale=1.0, kc_scale=1.0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_mla_prolog_v3_functional_fwd(self):
        """[graph_capture] npu::npu_mla_prolog_v3_functional"""
        op_name = "npu::npu_mla_prolog_v3_functional"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_mla_prolog_v3_functional")

            for trial in range(3):
                token_x = torch.randn([4, 16], dtype=torch.float16, device="npu")
                weight_dq = torch.randn([4, 16], dtype=torch.float16, device="npu")
                weight_uq_qr = torch.randn([4, 16], dtype=torch.float16, device="npu")
                weight_uk = torch.randn([4, 16], dtype=torch.float16, device="npu")
                weight_dkv_kr = torch.randn([4, 16], dtype=torch.float16, device="npu")
                rmsnorm_gamma_cq = torch.randn([4, 16], dtype=torch.float16, device="npu")
                rmsnorm_gamma_ckv = torch.randn([4, 16], dtype=torch.float16, device="npu")
                rope_sin = torch.randn([4, 16], dtype=torch.float16, device="npu")
                rope_cos = torch.randn([4, 16], dtype=torch.float16, device="npu")
                kv_cache = torch.randn([4, 16], dtype=torch.float16, device="npu")
                kr_cache = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(token_x, weight_dq, weight_uq_qr, weight_uk, weight_dkv_kr, rmsnorm_gamma_cq, rmsnorm_gamma_ckv, rope_sin, rope_cos, kv_cache, kr_cache, cache_index=None, dequant_scale_x=None, dequant_scale_w_dq=None, dequant_scale_w_uq_qr=None, dequant_scale_w_dkv_kr=None, quant_scale_ckv=None, quant_scale_ckr=None, smooth_scales_cq=None, actual_seq_len=None, k_nope_clip_alpha=None, rmsnorm_epsilon_cq=1e-05, rmsnorm_epsilon_ckv=1e-05, cache_mode="PA_BSND", query_norm_flag=False, weight_quant_mode=0, kv_cache_quant_mode=0, query_quant_mode=0, ckvkr_repo_mode=0, quant_scale_repo_mode=0, tile_size=128, qc_qr_scale=1.0, kc_scale=1.0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(token_x, weight_dq, weight_uq_qr, weight_uk, weight_dkv_kr, rmsnorm_gamma_cq, rmsnorm_gamma_ckv, rope_sin, rope_cos, kv_cache, kr_cache, cache_index=None, dequant_scale_x=None, dequant_scale_w_dq=None, dequant_scale_w_uq_qr=None, dequant_scale_w_dkv_kr=None, quant_scale_ckv=None, quant_scale_ckr=None, smooth_scales_cq=None, actual_seq_len=None, k_nope_clip_alpha=None, rmsnorm_epsilon_cq=1e-05, rmsnorm_epsilon_ckv=1e-05, cache_mode="PA_BSND", query_norm_flag=False, weight_quant_mode=0, kv_cache_quant_mode=0, query_quant_mode=0, ckvkr_repo_mode=0, quant_scale_repo_mode=0, tile_size=128, qc_qr_scale=1.0, kc_scale=1.0)
                torch.npu.synchronize()
                token_x_st = token_x.clone()
                weight_dq_st = weight_dq.clone()
                weight_uq_qr_st = weight_uq_qr.clone()
                weight_uk_st = weight_uk.clone()
                weight_dkv_kr_st = weight_dkv_kr.clone()
                rmsnorm_gamma_cq_st = rmsnorm_gamma_cq.clone()
                rmsnorm_gamma_ckv_st = rmsnorm_gamma_ckv.clone()
                rope_sin_st = rope_sin.clone()
                rope_cos_st = rope_cos.clone()
                kv_cache_st = kv_cache.clone()
                kr_cache_st = kr_cache.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(token_x_st, weight_dq_st, weight_uq_qr_st, weight_uk_st, weight_dkv_kr_st, rmsnorm_gamma_cq_st, rmsnorm_gamma_ckv_st, rope_sin_st, rope_cos_st, kv_cache_st, kr_cache_st, cache_index=None, dequant_scale_x=None, dequant_scale_w_dq=None, dequant_scale_w_uq_qr=None, dequant_scale_w_dkv_kr=None, quant_scale_ckv=None, quant_scale_ckr=None, smooth_scales_cq=None, actual_seq_len=None, k_nope_clip_alpha=None, rmsnorm_epsilon_cq=1e-05, rmsnorm_epsilon_ckv=1e-05, cache_mode="PA_BSND", query_norm_flag=False, weight_quant_mode=0, kv_cache_quant_mode=0, query_quant_mode=0, ckvkr_repo_mode=0, quant_scale_repo_mode=0, tile_size=128, qc_qr_scale=1.0, kc_scale=1.0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_mm_all_reduce_base_fwd(self):
        """[graph_capture] npu::npu_mm_all_reduce_base"""
        op_name = "npu::npu_mm_all_reduce_base"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_mm_all_reduce_base")

            for trial in range(3):
                x1 = torch.randn([4, 16], dtype=torch.float16, device="npu")
                x2 = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(x1, x2, 'none', reduce_op='sum', bias=None, antiquant_scale=None, antiquant_offset=None, x3=None, dequant_scale=None, pertoken_scale=None, comm_quant_scale_1=None, comm_quant_scale_2=None, antiquant_group_size=0, comm_turn=0, group_sizes=None, y_dtype=None, x1_dtype=None, x2_dtype=None, dequant_scale_dtype=None, pertoken_scale_dtype=None, comm_quant_mode=0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x1, x2, 'none', reduce_op='sum', bias=None, antiquant_scale=None, antiquant_offset=None, x3=None, dequant_scale=None, pertoken_scale=None, comm_quant_scale_1=None, comm_quant_scale_2=None, antiquant_group_size=0, comm_turn=0, group_sizes=None, y_dtype=None, x1_dtype=None, x2_dtype=None, dequant_scale_dtype=None, pertoken_scale_dtype=None, comm_quant_mode=0)
                torch.npu.synchronize()
                x1_st = x1.clone()
                x2_st = x2.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x1_st, x2_st, 'none', reduce_op='sum', bias=None, antiquant_scale=None, antiquant_offset=None, x3=None, dequant_scale=None, pertoken_scale=None, comm_quant_scale_1=None, comm_quant_scale_2=None, antiquant_group_size=0, comm_turn=0, group_sizes=None, y_dtype=None, x1_dtype=None, x2_dtype=None, dequant_scale_dtype=None, pertoken_scale_dtype=None, comm_quant_mode=0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_matmul_all_to_all_fwd(self):
        """[graph_capture] npu::npu_matmul_all_to_all"""
        op_name = "npu::npu_matmul_all_to_all"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_matmul_all_to_all")

            for trial in range(3):
                x1 = torch.randn([4, 16], dtype=torch.float16, device="npu")
                x2 = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(x1, x2, 'none', 0, None, None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x1, x2, 'none', 0, None, None)
                torch.npu.synchronize()
                x1_st = x1.clone()
                x2_st = x2.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x1_st, x2_st, 'none', 0, None, None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_quant_matmul_all_to_all_fwd(self):
        """[graph_capture] npu::npu_quant_matmul_all_to_all"""
        op_name = "npu::npu_quant_matmul_all_to_all"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_quant_matmul_all_to_all")

            for trial in range(3):
                x1 = torch.randn([4, 16], dtype=torch.float16, device="npu")
                x2 = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(x1, x2, 'none', 0, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x1, x2, 'none', 0, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None)
                torch.npu.synchronize()
                x1_st = x1.clone()
                x2_st = x2.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x1_st, x2_st, 'none', 0, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_all_to_all_matmul_fwd(self):
        """[graph_capture] npu::npu_all_to_all_matmul"""
        op_name = "npu::npu_all_to_all_matmul"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_all_to_all_matmul")

            for trial in range(3):
                x1 = torch.randn([4, 16], dtype=torch.float16, device="npu")
                x2 = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(x1, x2, 'none', 0, None, None, True)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x1, x2, 'none', 0, None, None, True)
                torch.npu.synchronize()
                x1_st = x1.clone()
                x2_st = x2.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x1_st, x2_st, 'none', 0, None, None, True)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_all_to_all_quant_matmul_fwd(self):
        """[graph_capture] npu::npu_all_to_all_quant_matmul"""
        op_name = "npu::npu_all_to_all_quant_matmul"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_all_to_all_quant_matmul")

            for trial in range(3):
                x1 = torch.randn([4, 16], dtype=torch.float16, device="npu")
                x2 = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(x1, x2, 'none', 0, all2all_out_flag=True, bias=None, x1_scale=None, x2_scale=None, common_scale=None, x1_offset=None, x2_offset=None, x1_quant_mode=None, x2_quant_mode=None, common_quant_mode=None, group_sizes=None, all2all_axes=None, comm_quant_dtype=None, x1_quant_dtype=None, x1_dtype=None, x2_dtype=None, x1_scale_dtype=None, x2_scale_dtype=None, output_scale_dtype=None, comm_scale_dtype=None, y_dtype=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x1, x2, 'none', 0, all2all_out_flag=True, bias=None, x1_scale=None, x2_scale=None, common_scale=None, x1_offset=None, x2_offset=None, x1_quant_mode=None, x2_quant_mode=None, common_quant_mode=None, group_sizes=None, all2all_axes=None, comm_quant_dtype=None, x1_quant_dtype=None, x1_dtype=None, x2_dtype=None, x1_scale_dtype=None, x2_scale_dtype=None, output_scale_dtype=None, comm_scale_dtype=None, y_dtype=None)
                torch.npu.synchronize()
                x1_st = x1.clone()
                x2_st = x2.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x1_st, x2_st, 'none', 0, all2all_out_flag=True, bias=None, x1_scale=None, x2_scale=None, common_scale=None, x1_offset=None, x2_offset=None, x1_quant_mode=None, x2_quant_mode=None, common_quant_mode=None, group_sizes=None, all2all_axes=None, comm_quant_dtype=None, x1_quant_dtype=None, x1_dtype=None, x2_dtype=None, x1_scale_dtype=None, x2_scale_dtype=None, output_scale_dtype=None, comm_scale_dtype=None, y_dtype=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_mm_reduce_scatter_base_fwd(self):
        """[graph_capture] npu::npu_mm_reduce_scatter_base"""
        op_name = "npu::npu_mm_reduce_scatter_base"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_mm_reduce_scatter_base")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                x2 = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, x2, 'none', 0, reduce_op='sum', bias=None, x1_scale=None, x2_scale=None, comm_turn=0, output_dtype=None, comm_mode=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, x2, 'none', 0, reduce_op='sum', bias=None, x1_scale=None, x2_scale=None, comm_turn=0, output_dtype=None, comm_mode=None)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                x2_st = x2.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, x2_st, 'none', 0, reduce_op='sum', bias=None, x1_scale=None, x2_scale=None, comm_turn=0, output_dtype=None, comm_mode=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_quant_mm_reduce_scatter_fwd(self):
        """[graph_capture] npu::npu_quant_mm_reduce_scatter"""
        op_name = "npu::npu_quant_mm_reduce_scatter"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_quant_mm_reduce_scatter")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                x2 = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, x2, 'none', 0, reduce_op='sum', bias=None, x1_scale=None, x2_scale=None, quant_scale=None, block_size=0, comm_turn=0, group_sizes=None, amax_output=False, y_dtype=None, x1_dtype=None, x2_dtype=None, x1_scale_dtype=None, x2_scale_dtype=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, x2, 'none', 0, reduce_op='sum', bias=None, x1_scale=None, x2_scale=None, quant_scale=None, block_size=0, comm_turn=0, group_sizes=None, amax_output=False, y_dtype=None, x1_dtype=None, x2_dtype=None, x1_scale_dtype=None, x2_scale_dtype=None)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                x2_st = x2.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, x2_st, 'none', 0, reduce_op='sum', bias=None, x1_scale=None, x2_scale=None, quant_scale=None, block_size=0, comm_turn=0, group_sizes=None, amax_output=False, y_dtype=None, x1_dtype=None, x2_dtype=None, x1_scale_dtype=None, x2_scale_dtype=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_quant_reduce_scatter_fwd(self):
        """[graph_capture] npu::npu_quant_reduce_scatter"""
        op_name = "npu::npu_quant_reduce_scatter"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_quant_reduce_scatter")

            for trial in range(3):
                x = torch.randn([4, 16], dtype=torch.float16, device="npu")
                scales = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(x, scales, 'none', 0, reduce_op='sum', output_dtype=None, x_dtype=None, scales_dtype=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x, scales, 'none', 0, reduce_op='sum', output_dtype=None, x_dtype=None, scales_dtype=None)
                torch.npu.synchronize()
                x_st = x.clone()
                scales_st = scales.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x_st, scales_st, 'none', 0, reduce_op='sum', output_dtype=None, x_dtype=None, scales_dtype=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_quant_all_reduce_fwd(self):
        """[graph_capture] npu::npu_quant_all_reduce"""
        op_name = "npu::npu_quant_all_reduce"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_quant_all_reduce")

            for trial in range(3):
                x = torch.randn([4, 16], dtype=torch.float16, device="npu")
                scales = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(x, scales, 'none', 0, reduce_op='sum', output_dtype=None, x_dtype=None, scales_dtype=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x, scales, 'none', 0, reduce_op='sum', output_dtype=None, x_dtype=None, scales_dtype=None)
                torch.npu.synchronize()
                x_st = x.clone()
                scales_st = scales.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x_st, scales_st, 'none', 0, reduce_op='sum', output_dtype=None, x_dtype=None, scales_dtype=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_moe_compute_expert_tokens_fwd(self):
        """[graph_capture] npu::npu_moe_compute_expert_tokens"""
        op_name = "npu::npu_moe_compute_expert_tokens"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_moe_compute_expert_tokens")

            for trial in range(3):
                sorted_expert_for_source_row = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(sorted_expert_for_source_row, 0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(sorted_expert_for_source_row, 0)
                torch.npu.synchronize()
                sorted_expert_for_source_row_st = sorted_expert_for_source_row.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(sorted_expert_for_source_row_st, 0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_moe_finalize_routing_fwd(self):
        """[graph_capture] npu::npu_moe_finalize_routing"""
        op_name = "npu::npu_moe_finalize_routing"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_moe_finalize_routing")

            for trial in range(3):
                expanded_permuted_rows = torch.randn([4, 16], dtype=torch.float16, device="npu")
                expanded_src_to_dst_row = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(expanded_permuted_rows, None, None, None, None, expanded_src_to_dst_row, None, 0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(expanded_permuted_rows, None, None, None, None, expanded_src_to_dst_row, None, 0)
                torch.npu.synchronize()
                expanded_permuted_rows_st = expanded_permuted_rows.clone()
                expanded_src_to_dst_row_st = expanded_src_to_dst_row.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(expanded_permuted_rows_st, None, None, None, None, expanded_src_to_dst_row_st, None, 0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_moe_gating_top_k_softmax_fwd(self):
        """[graph_capture] npu::npu_moe_gating_top_k_softmax"""
        op_name = "npu::npu_moe_gating_top_k_softmax"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_moe_gating_top_k_softmax")

            for trial in range(3):
                x = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(x, None, 1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x, None, 1)
                torch.npu.synchronize()
                x_st = x.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x_st, None, 1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_moe_gating_top_k_softmax_v2_fwd(self):
        """[graph_capture] npu::npu_moe_gating_top_k_softmax_v2"""
        op_name = "npu::npu_moe_gating_top_k_softmax_v2"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_moe_gating_top_k_softmax_v2")

            for trial in range(3):
                x = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(x, k=1, finished=None, renorm=0, output_softmax=False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x, k=1, finished=None, renorm=0, output_softmax=False)
                torch.npu.synchronize()
                x_st = x.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x_st, k=1, finished=None, renorm=0, output_softmax=False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_moe_gating_top_k_fwd(self):
        """[graph_capture] npu::npu_moe_gating_top_k"""
        op_name = "npu::npu_moe_gating_top_k"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_moe_gating_top_k")

            for trial in range(3):
                x = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(x, 0, bias=None, k_group=1, group_count=1, group_select_mode=0, renorm=0, norm_type=0, out_flag=False, routed_scaling_factor=1.0, eps=1e-20)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x, 0, bias=None, k_group=1, group_count=1, group_select_mode=0, renorm=0, norm_type=0, out_flag=False, routed_scaling_factor=1.0, eps=1e-20)
                torch.npu.synchronize()
                x_st = x.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x_st, 0, bias=None, k_group=1, group_count=1, group_select_mode=0, renorm=0, norm_type=0, out_flag=False, routed_scaling_factor=1.0, eps=1e-20)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_moe_init_routing_fwd(self):
        """[graph_capture] npu::npu_moe_init_routing"""
        op_name = "npu::npu_moe_init_routing"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_moe_init_routing")

            for trial in range(3):
                x = torch.randn([4, 16], dtype=torch.float16, device="npu")
                row_idx = torch.randn([4, 16], dtype=torch.float16, device="npu")
                expert_idx = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(x, row_idx, expert_idx, 0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x, row_idx, expert_idx, 0)
                torch.npu.synchronize()
                x_st = x.clone()
                row_idx_st = row_idx.clone()
                expert_idx_st = expert_idx.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x_st, row_idx_st, expert_idx_st, 0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_moe_init_routing_v2_fwd(self):
        """[graph_capture] npu::npu_moe_init_routing_v2"""
        op_name = "npu::npu_moe_init_routing_v2"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_moe_init_routing_v2")

            for trial in range(3):
                x = torch.randn([4, 16], dtype=torch.float16, device="npu")
                expert_idx = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(x, expert_idx, scale=None, offset=None, active_num=-1, expert_capacity=-1, expert_num=-1, drop_pad_mode=0, expert_tokens_num_type=0, expert_tokens_num_flag=False, quant_mode=-1, active_expert_range=[], row_idx_type=0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x, expert_idx, scale=None, offset=None, active_num=-1, expert_capacity=-1, expert_num=-1, drop_pad_mode=0, expert_tokens_num_type=0, expert_tokens_num_flag=False, quant_mode=-1, active_expert_range=[], row_idx_type=0)
                torch.npu.synchronize()
                x_st = x.clone()
                expert_idx_st = expert_idx.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x_st, expert_idx_st, scale=None, offset=None, active_num=-1, expert_capacity=-1, expert_num=-1, drop_pad_mode=0, expert_tokens_num_type=0, expert_tokens_num_flag=False, quant_mode=-1, active_expert_range=[], row_idx_type=0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_moe_init_routing_quant_fwd(self):
        """[graph_capture] npu::npu_moe_init_routing_quant"""
        op_name = "npu::npu_moe_init_routing_quant"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_moe_init_routing_quant")

            for trial in range(3):
                x = torch.randn([4, 16], dtype=torch.float16, device="npu")
                expert_idx = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(x, expert_idx, scale=None, offset=None, active_num=1024, expert_capacity=0, expert_num=256, drop_pad_mode=0, expert_tokens_num_mode=0, expert_tokens_before_capacity_flag=False, quant_mode=1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x, expert_idx, scale=None, offset=None, active_num=1024, expert_capacity=0, expert_num=256, drop_pad_mode=0, expert_tokens_num_mode=0, expert_tokens_before_capacity_flag=False, quant_mode=1)
                torch.npu.synchronize()
                x_st = x.clone()
                expert_idx_st = expert_idx.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x_st, expert_idx_st, scale=None, offset=None, active_num=1024, expert_capacity=0, expert_num=256, drop_pad_mode=0, expert_tokens_num_mode=0, expert_tokens_before_capacity_flag=False, quant_mode=1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_grouped_matmul_swiglu_quant_fwd(self):
        """[graph_capture] npu::npu_grouped_matmul_swiglu_quant"""
        op_name = "npu::npu_grouped_matmul_swiglu_quant"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_grouped_matmul_swiglu_quant")

            for trial in range(3):
                x = torch.randn([4, 16], dtype=torch.float16, device="npu")
                weight = torch.randn([32, 16], dtype=torch.float16, device="npu")
                group_list = torch.randn([4, 16], dtype=torch.float16, device="npu")
                weight_scale = torch.randn([4, 16], dtype=torch.float16, device="npu")
                x_scale = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(x, weight, group_list, weight_scale, x_scale, bias=None, offset=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x, weight, group_list, weight_scale, x_scale, bias=None, offset=None)
                torch.npu.synchronize()
                x_st = x.clone()
                weight_st = weight.clone()
                group_list_st = group_list.clone()
                weight_scale_st = weight_scale.clone()
                x_scale_st = x_scale.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x_st, weight_st, group_list_st, weight_scale_st, x_scale_st, bias=None, offset=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_grouped_matmul_swiglu_quant_v2_fwd(self):
        """[graph_capture] npu::npu_grouped_matmul_swiglu_quant_v2"""
        op_name = "npu::npu_grouped_matmul_swiglu_quant_v2"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_grouped_matmul_swiglu_quant_v2")

            for trial in range(3):
                x = torch.randn([4, 16], dtype=torch.float16, device="npu")
                weight = [torch.randn([4, 16], dtype=torch.float16, device="npu"), torch.randn([4, 16], dtype=torch.float16, device="npu")]
                weight_scale = [torch.randn([4, 16], dtype=torch.float16, device="npu"), torch.randn([4, 16], dtype=torch.float16, device="npu")]
                x_scale = torch.randn([4, 16], dtype=torch.float16, device="npu")
                group_list = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(x, weight, weight_scale, x_scale, group_list, smooth_scale=None, weight_assist_matrix=None, bias=None, dequant_mode=0, dequant_dtype=0, quant_mode=0, quant_dtype=1, group_list_type=0, tuning_config=None, x_dtype=None, weight_dtype=None, weight_scale_dtype=None, x_scale_dtype=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x, weight, weight_scale, x_scale, group_list, smooth_scale=None, weight_assist_matrix=None, bias=None, dequant_mode=0, dequant_dtype=0, quant_mode=0, quant_dtype=1, group_list_type=0, tuning_config=None, x_dtype=None, weight_dtype=None, weight_scale_dtype=None, x_scale_dtype=None)
                torch.npu.synchronize()
                x_st = x.clone()
                weight_st = [t.clone() for t in weight]
                weight_scale_st = [t.clone() for t in weight_scale]
                x_scale_st = x_scale.clone()
                group_list_st = group_list.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x_st, weight_st, weight_scale_st, x_scale_st, group_list_st, smooth_scale=None, weight_assist_matrix=None, bias=None, dequant_mode=0, dequant_dtype=0, quant_mode=0, quant_dtype=1, group_list_type=0, tuning_config=None, x_dtype=None, weight_dtype=None, weight_scale_dtype=None, x_scale_dtype=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_ffn_worker_batching_fwd(self):
        """[graph_capture] npu::npu_ffn_worker_batching"""
        op_name = "npu::npu_ffn_worker_batching"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_ffn_worker_batching")

            for trial in range(3):
                schedule_context = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(schedule_context, 0, [4] * 4, token_dtype=0, need_schedule=0, layer_num=0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(schedule_context, 0, [4] * 4, token_dtype=0, need_schedule=0, layer_num=0)
                torch.npu.synchronize()
                schedule_context_st = schedule_context.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(schedule_context_st, 0, [4] * 4, token_dtype=0, need_schedule=0, layer_num=0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_moe_distribute_dispatch_fwd(self):
        """[graph_capture] npu::npu_moe_distribute_dispatch"""
        op_name = "npu::npu_moe_distribute_dispatch"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_moe_distribute_dispatch")

            for trial in range(3):
                x = torch.randn([4, 16], dtype=torch.float16, device="npu")
                expert_ids = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(x, expert_ids, 'none', 0, 0, 0, scales=None, x_active_mask=None, expert_scales=None, group_tp="", tp_world_size=0, tp_rank_id=0, expert_shard_type=0, shared_expert_num=1, shared_expert_rank_num=0, quant_mode=0, global_bs=0, expert_token_nums_type=1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x, expert_ids, 'none', 0, 0, 0, scales=None, x_active_mask=None, expert_scales=None, group_tp="", tp_world_size=0, tp_rank_id=0, expert_shard_type=0, shared_expert_num=1, shared_expert_rank_num=0, quant_mode=0, global_bs=0, expert_token_nums_type=1)
                torch.npu.synchronize()
                x_st = x.clone()
                expert_ids_st = expert_ids.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x_st, expert_ids_st, 'none', 0, 0, 0, scales=None, x_active_mask=None, expert_scales=None, group_tp="", tp_world_size=0, tp_rank_id=0, expert_shard_type=0, shared_expert_num=1, shared_expert_rank_num=0, quant_mode=0, global_bs=0, expert_token_nums_type=1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_moe_distribute_dispatch_v2_fwd(self):
        """[graph_capture] npu::npu_moe_distribute_dispatch_v2"""
        op_name = "npu::npu_moe_distribute_dispatch_v2"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_moe_distribute_dispatch_v2")

            for trial in range(3):
                x = torch.randn([4, 16], dtype=torch.float16, device="npu")
                expert_ids = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(x, expert_ids, 'none', 0, 0, 0, scales=None, x_active_mask=None, expert_scales=None, elastic_info=None, performance_info=None, group_tp="", tp_world_size=0, tp_rank_id=0, expert_shard_type=0, shared_expert_num=1, shared_expert_rank_num=0, quant_mode=0, global_bs=0, expert_token_nums_type=1, comm_alg="", zero_expert_num=0, copy_expert_num=0, const_expert_num=0, y_dtype=None, x_dtype=None, scales_dtype=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x, expert_ids, 'none', 0, 0, 0, scales=None, x_active_mask=None, expert_scales=None, elastic_info=None, performance_info=None, group_tp="", tp_world_size=0, tp_rank_id=0, expert_shard_type=0, shared_expert_num=1, shared_expert_rank_num=0, quant_mode=0, global_bs=0, expert_token_nums_type=1, comm_alg="", zero_expert_num=0, copy_expert_num=0, const_expert_num=0, y_dtype=None, x_dtype=None, scales_dtype=None)
                torch.npu.synchronize()
                x_st = x.clone()
                expert_ids_st = expert_ids.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x_st, expert_ids_st, 'none', 0, 0, 0, scales=None, x_active_mask=None, expert_scales=None, elastic_info=None, performance_info=None, group_tp="", tp_world_size=0, tp_rank_id=0, expert_shard_type=0, shared_expert_num=1, shared_expert_rank_num=0, quant_mode=0, global_bs=0, expert_token_nums_type=1, comm_alg="", zero_expert_num=0, copy_expert_num=0, const_expert_num=0, y_dtype=None, x_dtype=None, scales_dtype=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_moe_distribute_combine_fwd(self):
        """[graph_capture] npu::npu_moe_distribute_combine"""
        op_name = "npu::npu_moe_distribute_combine"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_moe_distribute_combine")

            for trial in range(3):
                expand_x = torch.randn([4, 16], dtype=torch.float16, device="npu")
                expert_ids = torch.randn([4, 16], dtype=torch.float16, device="npu")
                expand_idx = torch.randn([4, 16], dtype=torch.float16, device="npu")
                ep_send_counts = torch.randn([4, 16], dtype=torch.float16, device="npu")
                expert_scales = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(expand_x, expert_ids, expand_idx, ep_send_counts, expert_scales, 'none', 0, 0, 0, tp_send_counts=None, x_active_mask=None, activation_scale=None, weight_scale=None, group_list=None, expand_scales=None, shared_expert_x=None, group_tp="", tp_world_size=0, tp_rank_id=0, expert_shard_type=0, shared_expert_num=1, shared_expert_rank_num=0, global_bs=0, out_dtype=0, comm_quant_mode=0, group_list_type=0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(expand_x, expert_ids, expand_idx, ep_send_counts, expert_scales, 'none', 0, 0, 0, tp_send_counts=None, x_active_mask=None, activation_scale=None, weight_scale=None, group_list=None, expand_scales=None, shared_expert_x=None, group_tp="", tp_world_size=0, tp_rank_id=0, expert_shard_type=0, shared_expert_num=1, shared_expert_rank_num=0, global_bs=0, out_dtype=0, comm_quant_mode=0, group_list_type=0)
                torch.npu.synchronize()
                expand_x_st = expand_x.clone()
                expert_ids_st = expert_ids.clone()
                expand_idx_st = expand_idx.clone()
                ep_send_counts_st = ep_send_counts.clone()
                expert_scales_st = expert_scales.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(expand_x_st, expert_ids_st, expand_idx_st, ep_send_counts_st, expert_scales_st, 'none', 0, 0, 0, tp_send_counts=None, x_active_mask=None, activation_scale=None, weight_scale=None, group_list=None, expand_scales=None, shared_expert_x=None, group_tp="", tp_world_size=0, tp_rank_id=0, expert_shard_type=0, shared_expert_num=1, shared_expert_rank_num=0, global_bs=0, out_dtype=0, comm_quant_mode=0, group_list_type=0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_moe_distribute_combine_v2_fwd(self):
        """[graph_capture] npu::npu_moe_distribute_combine_v2"""
        op_name = "npu::npu_moe_distribute_combine_v2"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_moe_distribute_combine_v2")

            for trial in range(3):
                expand_x = torch.randn([4, 16], dtype=torch.float16, device="npu")
                expert_ids = torch.randn([4, 16], dtype=torch.float16, device="npu")
                assist_info_for_combine = torch.randn([4, 16], dtype=torch.float16, device="npu")
                ep_send_counts = torch.randn([4, 16], dtype=torch.float16, device="npu")
                expert_scales = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(expand_x, expert_ids, assist_info_for_combine, ep_send_counts, expert_scales, 'none', 0, 0, 0, tp_send_counts=None, x_active_mask=None, expand_scales=None, shared_expert_x=None, elastic_info=None, ori_x=None, const_expert_alpha_1=None, const_expert_alpha_2=None, const_expert_v=None, performance_info=None, group_tp="", tp_world_size=0, tp_rank_id=0, expert_shard_type=0, shared_expert_num=1, shared_expert_rank_num=0, global_bs=0, comm_quant_mode=0, comm_alg="", zero_expert_num=0, copy_expert_num=0, const_expert_num=0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(expand_x, expert_ids, assist_info_for_combine, ep_send_counts, expert_scales, 'none', 0, 0, 0, tp_send_counts=None, x_active_mask=None, expand_scales=None, shared_expert_x=None, elastic_info=None, ori_x=None, const_expert_alpha_1=None, const_expert_alpha_2=None, const_expert_v=None, performance_info=None, group_tp="", tp_world_size=0, tp_rank_id=0, expert_shard_type=0, shared_expert_num=1, shared_expert_rank_num=0, global_bs=0, comm_quant_mode=0, comm_alg="", zero_expert_num=0, copy_expert_num=0, const_expert_num=0)
                torch.npu.synchronize()
                expand_x_st = expand_x.clone()
                expert_ids_st = expert_ids.clone()
                assist_info_for_combine_st = assist_info_for_combine.clone()
                ep_send_counts_st = ep_send_counts.clone()
                expert_scales_st = expert_scales.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(expand_x_st, expert_ids_st, assist_info_for_combine_st, ep_send_counts_st, expert_scales_st, 'none', 0, 0, 0, tp_send_counts=None, x_active_mask=None, expand_scales=None, shared_expert_x=None, elastic_info=None, ori_x=None, const_expert_alpha_1=None, const_expert_alpha_2=None, const_expert_v=None, performance_info=None, group_tp="", tp_world_size=0, tp_rank_id=0, expert_shard_type=0, shared_expert_num=1, shared_expert_rank_num=0, global_bs=0, comm_quant_mode=0, comm_alg="", zero_expert_num=0, copy_expert_num=0, const_expert_num=0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu__npu_distribute_barrier_fwd(self):
        """[graph_capture] npu::_npu_distribute_barrier"""
        op_name = "npu::_npu_distribute_barrier"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("_npu_distribute_barrier")

            for trial in range(3):
                x_ref = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(x_ref, 'none', 0, time_out=None, elastic_info=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x_ref, 'none', 0, time_out=None, elastic_info=None)
                torch.npu.synchronize()
                x_ref_st = x_ref.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x_ref_st, 'none', 0, time_out=None, elastic_info=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_moe_update_expert_fwd(self):
        """[graph_capture] npu::npu_moe_update_expert"""
        op_name = "npu::npu_moe_update_expert"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_moe_update_expert")

            for trial in range(3):
                expert_ids = torch.randn([4, 16], dtype=torch.float16, device="npu")
                eplb_table = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(expert_ids, eplb_table, expert_scales=None, pruning_threshold=None, active_mask=None, local_rank_id=-1, world_size=-1, balance_mode=0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(expert_ids, eplb_table, expert_scales=None, pruning_threshold=None, active_mask=None, local_rank_id=-1, world_size=-1, balance_mode=0)
                torch.npu.synchronize()
                expert_ids_st = expert_ids.clone()
                eplb_table_st = eplb_table.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(expert_ids_st, eplb_table_st, expert_scales=None, pruning_threshold=None, active_mask=None, local_rank_id=-1, world_size=-1, balance_mode=0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_moe_re_routing_fwd(self):
        """[graph_capture] npu::npu_moe_re_routing"""
        op_name = "npu::npu_moe_re_routing"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_moe_re_routing")

            for trial in range(3):
                tokens = torch.randn([4, 16], dtype=torch.float16, device="npu")
                expert_token_num_per_rank = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(tokens, expert_token_num_per_rank, per_token_scales=None, expert_token_num_type=1, idx_type=0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(tokens, expert_token_num_per_rank, per_token_scales=None, expert_token_num_type=1, idx_type=0)
                torch.npu.synchronize()
                tokens_st = tokens.clone()
                expert_token_num_per_rank_st = expert_token_num_per_rank.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(tokens_st, expert_token_num_per_rank_st, per_token_scales=None, expert_token_num_type=1, idx_type=0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_moe_distribute_combine_add_rms_norm_fwd(self):
        """[graph_capture] npu::npu_moe_distribute_combine_add_rms_norm"""
        op_name = "npu::npu_moe_distribute_combine_add_rms_norm"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_moe_distribute_combine_add_rms_norm")

            for trial in range(3):
                expand_x = torch.randn([4, 16], dtype=torch.float16, device="npu")
                expert_ids = torch.randn([4, 16], dtype=torch.float16, device="npu")
                expand_idx = torch.randn([4, 16], dtype=torch.float16, device="npu")
                ep_send_counts = torch.randn([4, 16], dtype=torch.float16, device="npu")
                expert_scales = torch.randn([4, 16], dtype=torch.float16, device="npu")
                residual_x = torch.randn([4, 16], dtype=torch.float16, device="npu")
                gamma = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(expand_x, expert_ids, expand_idx, ep_send_counts, expert_scales, residual_x, gamma, 'none', 0, 0, 0, tp_send_counts=None, x_active_mask=None, activation_scale=None, weight_scale=None, group_list=None, expand_scales=None, shared_expert_x=None, elastic_info=None, ori_x=None, const_expert_alpha_1=None, const_expert_alpha_2=None, const_expert_v=None, group_tp="", tp_world_size=0, tp_rank_id=0, expert_shard_type=0, shared_expert_num=1, shared_expert_rank_num=0, global_bs=0, out_dtype=0, comm_quant_mode=0, group_list_type=0, comm_alg="", norm_eps=1e-06, zero_expert_num=0, copy_expert_num=0, const_expert_num=0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(expand_x, expert_ids, expand_idx, ep_send_counts, expert_scales, residual_x, gamma, 'none', 0, 0, 0, tp_send_counts=None, x_active_mask=None, activation_scale=None, weight_scale=None, group_list=None, expand_scales=None, shared_expert_x=None, elastic_info=None, ori_x=None, const_expert_alpha_1=None, const_expert_alpha_2=None, const_expert_v=None, group_tp="", tp_world_size=0, tp_rank_id=0, expert_shard_type=0, shared_expert_num=1, shared_expert_rank_num=0, global_bs=0, out_dtype=0, comm_quant_mode=0, group_list_type=0, comm_alg="", norm_eps=1e-06, zero_expert_num=0, copy_expert_num=0, const_expert_num=0)
                torch.npu.synchronize()
                expand_x_st = expand_x.clone()
                expert_ids_st = expert_ids.clone()
                expand_idx_st = expand_idx.clone()
                ep_send_counts_st = ep_send_counts.clone()
                expert_scales_st = expert_scales.clone()
                residual_x_st = residual_x.clone()
                gamma_st = gamma.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(expand_x_st, expert_ids_st, expand_idx_st, ep_send_counts_st, expert_scales_st, residual_x_st, gamma_st, 'none', 0, 0, 0, tp_send_counts=None, x_active_mask=None, activation_scale=None, weight_scale=None, group_list=None, expand_scales=None, shared_expert_x=None, elastic_info=None, ori_x=None, const_expert_alpha_1=None, const_expert_alpha_2=None, const_expert_v=None, group_tp="", tp_world_size=0, tp_rank_id=0, expert_shard_type=0, shared_expert_num=1, shared_expert_rank_num=0, global_bs=0, out_dtype=0, comm_quant_mode=0, group_list_type=0, comm_alg="", norm_eps=1e-06, zero_expert_num=0, copy_expert_num=0, const_expert_num=0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_add_rms_norm_dynamic_quant_fwd(self):
        """[graph_capture] npu::npu_add_rms_norm_dynamic_quant"""
        op_name = "npu::npu_add_rms_norm_dynamic_quant"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_add_rms_norm_dynamic_quant")

            for trial in range(3):
                x1 = torch.randn([4, 16], dtype=torch.float16, device="npu")
                x2 = torch.randn([4, 16], dtype=torch.float16, device="npu")
                gamma = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(x1, x2, gamma, smooth_scale1=None, smooth_scale2=None, beta=None, epsilon=1e-6, output_mask=[])
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x1, x2, gamma, smooth_scale1=None, smooth_scale2=None, beta=None, epsilon=1e-6, output_mask=[])
                torch.npu.synchronize()
                x1_st = x1.clone()
                x2_st = x2.clone()
                gamma_st = gamma.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x1_st, x2_st, gamma_st, smooth_scale1=None, smooth_scale2=None, beta=None, epsilon=1e-6, output_mask=[])
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_attention_worker_combine_fwd(self):
        """[graph_capture] npu::npu_attention_worker_combine"""
        op_name = "npu::npu_attention_worker_combine"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_attention_worker_combine")

            for trial in range(3):
                schedule_context = torch.randn([4, 16], dtype=torch.float16, device="npu")
                expert_scales = torch.randn([4, 16], dtype=torch.float16, device="npu")
                layer_id = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(schedule_context, expert_scales, layer_id, 0, token_dtype=0, need_schedule=0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(schedule_context, expert_scales, layer_id, 0, token_dtype=0, need_schedule=0)
                torch.npu.synchronize()
                schedule_context_st = schedule_context.clone()
                expert_scales_st = expert_scales.clone()
                layer_id_st = layer_id.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(schedule_context_st, expert_scales_st, layer_id_st, 0, token_dtype=0, need_schedule=0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_multi_head_attention_fwd_bwd(self):
        """[graph_capture_bwd] npu::npu_multi_head_attention"""
        op_name = "npu::npu_multi_head_attention"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_multi_head_attention")

            for trial in range(3):
                query = torch.randn([512, 1024], dtype=torch.float16, device="npu", requires_grad=True)
                key = torch.randn([512, 1024], dtype=torch.float16, device="npu", requires_grad=True)
                value = torch.randn([512, 1024], dtype=torch.float16, device="npu", requires_grad=True)
                query_weight = torch.randn([1024, 1024], dtype=torch.float16, device="npu", requires_grad=True)
                key_weight = torch.randn([1024, 1024], dtype=torch.float16, device="npu", requires_grad=True)
                value_weight = torch.randn([1024, 1024], dtype=torch.float16, device="npu", requires_grad=True)
                attn_mask = torch.randn([8, 16, 64, 64], dtype=torch.float16, device="npu", requires_grad=True)
                out_proj_weight = torch.randn([1024, 1024], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(query, key, value, query_weight, key_weight, value_weight, attn_mask, out_proj_weight, attn_head_num=16, attn_dim_per_head=64, src_len=64, tgt_len=64, query_bias=None, key_bias=None, value_bias=None, out_proj_bias=None, dropout_mask=None, dropout_prob=0.0, softmax_use_float=False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(query, key, value, query_weight, key_weight, value_weight, attn_mask, out_proj_weight, attn_head_num=16, attn_dim_per_head=64, src_len=64, tgt_len=64, query_bias=None, key_bias=None, value_bias=None, out_proj_bias=None, dropout_mask=None, dropout_prob=0.0, softmax_use_float=False)
                torch.npu.synchronize()
                query_st = query.clone().requires_grad_(True)
                key_st = key.clone().requires_grad_(True)
                value_st = value.clone().requires_grad_(True)
                query_weight_st = query_weight.clone().requires_grad_(True)
                key_weight_st = key_weight.clone().requires_grad_(True)
                value_weight_st = value_weight.clone().requires_grad_(True)
                attn_mask_st = attn_mask.clone().requires_grad_(True)
                out_proj_weight_st = out_proj_weight.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(query_st, key_st, value_st, query_weight_st, key_weight_st, value_weight_st, attn_mask_st, out_proj_weight_st, attn_head_num=16, attn_dim_per_head=64, src_len=64, tgt_len=64, query_bias=None, key_bias=None, value_bias=None, out_proj_bias=None, dropout_mask=None, dropout_prob=0.0, softmax_use_float=False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if query.grad is not None and query_st.grad is not None:
                    self.assertEqual(query_st.grad.cpu(), query.grad.cpu(), atol=1e-3, rtol=1e-3)
                if key.grad is not None and key_st.grad is not None:
                    self.assertEqual(key_st.grad.cpu(), key.grad.cpu(), atol=1e-3, rtol=1e-3)
                if value.grad is not None and value_st.grad is not None:
                    self.assertEqual(value_st.grad.cpu(), value.grad.cpu(), atol=1e-3, rtol=1e-3)
                if query_weight.grad is not None and query_weight_st.grad is not None:
                    self.assertEqual(query_weight_st.grad.cpu(), query_weight.grad.cpu(), atol=1e-3, rtol=1e-3)
                if key_weight.grad is not None and key_weight_st.grad is not None:
                    self.assertEqual(key_weight_st.grad.cpu(), key_weight.grad.cpu(), atol=1e-3, rtol=1e-3)
                if value_weight.grad is not None and value_weight_st.grad is not None:
                    self.assertEqual(value_weight_st.grad.cpu(), value_weight.grad.cpu(), atol=1e-3, rtol=1e-3)
                if attn_mask.grad is not None and attn_mask_st.grad is not None:
                    self.assertEqual(attn_mask_st.grad.cpu(), attn_mask.grad.cpu(), atol=1e-3, rtol=1e-3)
                if out_proj_weight.grad is not None and out_proj_weight_st.grad is not None:
                    self.assertEqual(out_proj_weight_st.grad.cpu(), out_proj_weight.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_multi_head_attention_backward_fwd(self):
        """[graph_capture] npu::npu_multi_head_attention_backward"""
        op_name = "npu::npu_multi_head_attention_backward"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_multi_head_attention_backward")

            for trial in range(3):
                query = torch.randn([4, 16], dtype=torch.float16, device="npu")
                key = torch.randn([4, 16], dtype=torch.float16, device="npu")
                value = torch.randn([4, 16], dtype=torch.float16, device="npu")
                query_weight = torch.randn([4, 16], dtype=torch.float16, device="npu")
                key_weight = torch.randn([4, 16], dtype=torch.float16, device="npu")
                value_weight = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_proj_weight = torch.randn([4, 16], dtype=torch.float16, device="npu")
                query_res = torch.randn([4, 16], dtype=torch.float16, device="npu")
                key_res = torch.randn([4, 16], dtype=torch.float16, device="npu")
                value_res = torch.randn([4, 16], dtype=torch.float16, device="npu")
                attn_scores = torch.randn([4, 16], dtype=torch.float16, device="npu")
                attn_res = torch.randn([4, 16], dtype=torch.float16, device="npu")
                context = torch.randn([4, 16], dtype=torch.float16, device="npu")
                y_grad = torch.randn([4, 16], dtype=torch.float16, device="npu")
                dropout_mask = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(query, key, value, query_weight, key_weight, value_weight, out_proj_weight, None, None, None, None, query_res, key_res, value_res, attn_scores, attn_res, context, y_grad, dropout_mask, 0, 0, 0, 0, 0.0, False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(query, key, value, query_weight, key_weight, value_weight, out_proj_weight, None, None, None, None, query_res, key_res, value_res, attn_scores, attn_res, context, y_grad, dropout_mask, 0, 0, 0, 0, 0.0, False)
                torch.npu.synchronize()
                query_st = query.clone()
                key_st = key.clone()
                value_st = value.clone()
                query_weight_st = query_weight.clone()
                key_weight_st = key_weight.clone()
                value_weight_st = value_weight.clone()
                out_proj_weight_st = out_proj_weight.clone()
                query_res_st = query_res.clone()
                key_res_st = key_res.clone()
                value_res_st = value_res.clone()
                attn_scores_st = attn_scores.clone()
                attn_res_st = attn_res.clone()
                context_st = context.clone()
                y_grad_st = y_grad.clone()
                dropout_mask_st = dropout_mask.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(query_st, key_st, value_st, query_weight_st, key_weight_st, value_weight_st, out_proj_weight_st, None, None, None, None, query_res_st, key_res_st, value_res_st, attn_scores_st, attn_res_st, context_st, y_grad_st, dropout_mask_st, 0, 0, 0, 0, 0.0, False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_nms_rotated_fwd(self):
        """[graph_capture] npu::npu_nms_rotated"""
        op_name = "npu::npu_nms_rotated"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_nms_rotated")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                scores = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, scores, 0.0, 0, -1, 0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, scores, 0.0, 0, -1, 0)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                scores_st = scores.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, scores_st, 0.0, 0, -1, 0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_nms_v4_fwd(self):
        """[graph_capture] npu::npu_nms_v4"""
        op_name = "npu::npu_nms_v4"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_nms_v4")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                scores = torch.randn([4, 16], dtype=torch.float16, device="npu")
                iou_threshold = torch.randn([4, 16], dtype=torch.float16, device="npu")
                scores_threshold = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, scores, 1, iou_threshold, scores_threshold, False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, scores, 1, iou_threshold, scores_threshold, False)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                scores_st = scores.clone()
                iou_threshold_st = iou_threshold.clone()
                scores_threshold_st = scores_threshold.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, scores_st, 1, iou_threshold_st, scores_threshold_st, False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_nms_with_mask_fwd(self):
        """[graph_capture] npu::npu_nms_with_mask"""
        op_name = "npu::npu_nms_with_mask"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_nms_with_mask")

            for trial in range(3):
                t_input = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_input, 1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_input, 1)
                torch.npu.synchronize()
                t_input_st = t_input.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_input_st, 1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_normalize_batch_fwd(self):
        """[graph_capture] npu::npu_normalize_batch"""
        op_name = "npu::npu_normalize_batch"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_normalize_batch")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                seq_len = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, seq_len, 0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, seq_len, 0)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                seq_len_st = seq_len.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, seq_len_st, 0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_one_hot_fwd(self):
        """[graph_capture] npu::npu_one_hot"""
        op_name = "npu::npu_one_hot"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_one_hot")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, -1, 1, 1, 0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, -1, 1, 1, 0)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, -1, 1, 1, 0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_pad_fwd(self):
        """[graph_capture] npu::npu_pad"""
        op_name = "npu::npu_pad"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_pad")

            for trial in range(3):
                t_input = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_input, [0])
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_input, [0])
                torch.npu.synchronize()
                t_input_st = t_input.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_input_st, [0])
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_prompt_flash_attention_fwd(self):
        """[graph_capture] npu::npu_prompt_flash_attention"""
        op_name = "npu::npu_prompt_flash_attention"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_prompt_flash_attention")

            for trial in range(3):
                query = torch.randn([1, 32, 2048, 128], dtype=torch.float16, device="npu")
                key = torch.randn([1, 32, 2048, 128], dtype=torch.float16, device="npu")
                value = torch.randn([1, 32, 2048, 128], dtype=torch.float16, device="npu")
                out_e = op_fn(query, key, value, padding_mask=None, atten_mask=None, pse_shift=None, actual_seq_lengths=None, deq_scale1=None, quant_scale1=None, deq_scale2=None, quant_scale2=None, quant_offset2=None, num_heads=1, scale_value=1.0, pre_tokens=2147483647, next_tokens=0, input_layout="BSH", num_key_value_heads=0, actual_seq_lengths_kv=None, sparse_mode=0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(query, key, value, padding_mask=None, atten_mask=None, pse_shift=None, actual_seq_lengths=None, deq_scale1=None, quant_scale1=None, deq_scale2=None, quant_scale2=None, quant_offset2=None, num_heads=1, scale_value=1.0, pre_tokens=2147483647, next_tokens=0, input_layout="BSH", num_key_value_heads=0, actual_seq_lengths_kv=None, sparse_mode=0)
                torch.npu.synchronize()
                query_st = query.clone()
                key_st = key.clone()
                value_st = value.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(query_st, key_st, value_st, padding_mask=None, atten_mask=None, pse_shift=None, actual_seq_lengths=None, deq_scale1=None, quant_scale1=None, deq_scale2=None, quant_scale2=None, quant_offset2=None, num_heads=1, scale_value=1.0, pre_tokens=2147483647, next_tokens=0, input_layout="BSH", num_key_value_heads=0, actual_seq_lengths_kv=None, sparse_mode=0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_ps_roi_pooling_fwd_bwd(self):
        """[graph_capture_bwd] npu::npu_ps_roi_pooling"""
        op_name = "npu::npu_ps_roi_pooling"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_ps_roi_pooling")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                rois = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, rois, 0.0, 0, 0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, rois, 0.0, 0, 0)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                rois_st = rois.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, rois_st, 0.0, 0, 0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)
                if rois.grad is not None and rois_st.grad is not None:
                    self.assertEqual(rois_st.grad.cpu(), rois.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_ps_roi_pooling_backward_fwd(self):
        """[graph_capture] npu::npu_ps_roi_pooling_backward"""
        op_name = "npu::npu_ps_roi_pooling_backward"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_ps_roi_pooling_backward")

            for trial in range(3):
                output_grad = torch.randn([4, 16], dtype=torch.float16, device="npu")
                rois = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(output_grad, rois, 0.0, 0, 0, [0])
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(output_grad, rois, 0.0, 0, 0, [0])
                torch.npu.synchronize()
                output_grad_st = output_grad.clone()
                rois_st = rois.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(output_grad_st, rois_st, 0.0, 0, 0, [0])
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_ptiou_fwd(self):
        """[graph_capture] npu::npu_ptiou"""
        op_name = "npu::npu_ptiou"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_ptiou")

            for trial in range(3):
                bboxes = torch.randn([3, 4], dtype=torch.float16, device="npu")
                gtboxes = torch.randn([3, 4], dtype=torch.float16, device="npu")
                out_e = op_fn(bboxes, gtboxes, mode=0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(bboxes, gtboxes, mode=0)
                torch.npu.synchronize()
                bboxes_st = bboxes.clone()
                gtboxes_st = gtboxes.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(bboxes_st, gtboxes_st, mode=0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_quant_matmul_reduce_sum_fwd(self):
        """[graph_capture] npu::npu_quant_matmul_reduce_sum"""
        op_name = "npu::npu_quant_matmul_reduce_sum"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_quant_matmul_reduce_sum")

            for trial in range(3):
                x1 = torch.randn([4, 16], dtype=torch.float16, device="npu")
                x2 = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(x1, x2, x1_scale=None, x2_scale=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x1, x2, x1_scale=None, x2_scale=None)
                torch.npu.synchronize()
                x1_st = x1.clone()
                x2_st = x2.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x1_st, x2_st, x1_scale=None, x2_scale=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_quant_conv2d_fwd(self):
        """[graph_capture] npu::npu_quant_conv2d"""
        op_name = "npu::npu_quant_conv2d"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_quant_conv2d")

            for trial in range(3):
                t_input = torch.randn([4, 16], dtype=torch.float16, device="npu")
                weight = torch.randn([32, 16], dtype=torch.float16, device="npu")
                scale = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_input, weight, scale, 1, 0, 1, 1, 0, 'rint', None, None, None, None, None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_input, weight, scale, 1, 0, 1, 1, 0, 'rint', None, None, None, None, None)
                torch.npu.synchronize()
                t_input_st = t_input.clone()
                weight_st = weight.clone()
                scale_st = scale.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_input_st, weight_st, scale_st, 1, 0, 1, 1, 0, 'rint', None, None, None, None, None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_quant_matmul_fwd(self):
        """[graph_capture] npu::npu_quant_matmul"""
        op_name = "npu::npu_quant_matmul"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_quant_matmul")

            for trial in range(3):
                x1 = torch.randn([4, 16], dtype=torch.float16, device="npu")
                x2 = torch.randn([4, 16], dtype=torch.float16, device="npu")
                scale = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(x1, x2, scale, offset=None, pertoken_scale=None, bias=None, output_dtype=None, x1_dtype=None, x2_dtype=None, pertoken_scale_dtype=None, scale_dtype=None, group_sizes=None, y_scale=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x1, x2, scale, offset=None, pertoken_scale=None, bias=None, output_dtype=None, x1_dtype=None, x2_dtype=None, pertoken_scale_dtype=None, scale_dtype=None, group_sizes=None, y_scale=None)
                torch.npu.synchronize()
                x1_st = x1.clone()
                x2_st = x2.clone()
                scale_st = scale.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x1_st, x2_st, scale_st, offset=None, pertoken_scale=None, bias=None, output_dtype=None, x1_dtype=None, x2_dtype=None, pertoken_scale_dtype=None, scale_dtype=None, group_sizes=None, y_scale=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_dual_level_quant_matmul_fwd(self):
        """[graph_capture] npu::npu_dual_level_quant_matmul"""
        op_name = "npu::npu_dual_level_quant_matmul"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_dual_level_quant_matmul")

            for trial in range(3):
                x1 = torch.randn([4, 16], dtype=torch.float16, device="npu")
                x2 = torch.randn([4, 16], dtype=torch.float16, device="npu")
                x1_level0_scale = torch.randn([4, 16], dtype=torch.float16, device="npu")
                x2_level0_scale = torch.randn([4, 16], dtype=torch.float16, device="npu")
                x1_level1_scale = torch.randn([4, 16], dtype=torch.float16, device="npu")
                x2_level1_scale = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(x1, x2, x1_level0_scale, x2_level0_scale, x1_level1_scale, x2_level1_scale, bias=None, output_dtype=15)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x1, x2, x1_level0_scale, x2_level0_scale, x1_level1_scale, x2_level1_scale, bias=None, output_dtype=15)
                torch.npu.synchronize()
                x1_st = x1.clone()
                x2_st = x2.clone()
                x1_level0_scale_st = x1_level0_scale.clone()
                x2_level0_scale_st = x2_level0_scale.clone()
                x1_level1_scale_st = x1_level1_scale.clone()
                x2_level1_scale_st = x2_level1_scale.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x1_st, x2_st, x1_level0_scale_st, x2_level0_scale_st, x1_level1_scale_st, x2_level1_scale_st, bias=None, output_dtype=15)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_fused_matmul_fwd(self):
        """[graph_capture] npu::npu_fused_matmul"""
        op_name = "npu::npu_fused_matmul"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_fused_matmul")

            for trial in range(3):
                x1 = torch.randn([4, 16], dtype=torch.float16, device="npu")
                x2 = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(x1, x2, bias=None, x3=None, fused_op_type='')
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x1, x2, bias=None, x3=None, fused_op_type='')
                torch.npu.synchronize()
                x1_st = x1.clone()
                x2_st = x2.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x1_st, x2_st, bias=None, x3=None, fused_op_type='')
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_quant_matmul_dequant_fwd(self):
        """[graph_capture] npu::npu_quant_matmul_dequant"""
        op_name = "npu::npu_quant_matmul_dequant"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_quant_matmul_dequant")

            for trial in range(3):
                x = torch.randn([4, 16], dtype=torch.float16, device="npu")
                quantized_weight = torch.randn([4, 16], dtype=torch.float16, device="npu")
                weight_scale = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(x, quantized_weight, weight_scale, bias=None, x_scale=None, x_offset=None, smooth_scale=None, quant_mode='pertoken')
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x, quantized_weight, weight_scale, bias=None, x_scale=None, x_offset=None, smooth_scale=None, quant_mode='pertoken')
                torch.npu.synchronize()
                x_st = x.clone()
                quantized_weight_st = quantized_weight.clone()
                weight_scale_st = weight_scale.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x_st, quantized_weight_st, weight_scale_st, bias=None, x_scale=None, x_offset=None, smooth_scale=None, quant_mode='pertoken')
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_quant_grouped_matmul_dequant_fwd(self):
        """[graph_capture] npu::npu_quant_grouped_matmul_dequant"""
        op_name = "npu::npu_quant_grouped_matmul_dequant"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_quant_grouped_matmul_dequant")

            for trial in range(3):
                x = torch.randn([4, 16], dtype=torch.float16, device="npu")
                quantized_weight = torch.randn([4, 16], dtype=torch.float16, device="npu")
                weight_scale = torch.randn([4, 16], dtype=torch.float16, device="npu")
                group_list = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(x, quantized_weight, weight_scale, group_list, bias=None, x_scale=None, x_offset=None, smooth_scale=None, quant_mode='pertoken')
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x, quantized_weight, weight_scale, group_list, bias=None, x_scale=None, x_offset=None, smooth_scale=None, quant_mode='pertoken')
                torch.npu.synchronize()
                x_st = x.clone()
                quantized_weight_st = quantized_weight.clone()
                weight_scale_st = weight_scale.clone()
                group_list_st = group_list.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x_st, quantized_weight_st, weight_scale_st, group_list_st, bias=None, x_scale=None, x_offset=None, smooth_scale=None, quant_mode='pertoken')
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_quant_scatter_fwd(self):
        """[graph_capture] npu::npu_quant_scatter"""
        op_name = "npu::npu_quant_scatter"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_quant_scatter")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                indices = torch.randint(0, 10, [4, 16], dtype=torch.int64, device="npu")
                updates = torch.randn([4, 16], dtype=torch.float16, device="npu")
                quant_scales = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, indices, updates, quant_scales, None, -2, -1, 'update', None, 'rint')
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, indices, updates, quant_scales, None, -2, -1, 'update', None, 'rint')
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                indices_st = indices.clone()
                updates_st = updates.clone()
                quant_scales_st = quant_scales.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, indices_st, updates_st, quant_scales_st, None, -2, -1, 'update', None, 'rint')
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_quantize_fwd(self):
        """[graph_capture] npu::npu_quantize"""
        op_name = "npu::npu_quantize"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_quantize")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                scales = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, scales, None, 0, 1, True)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, scales, None, 0, 1, True)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                scales_st = scales.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, scales_st, None, 0, 1, True)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_kronecker_quant_fwd(self):
        """[graph_capture] npu::npu_kronecker_quant"""
        op_name = "npu::npu_kronecker_quant"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_kronecker_quant")

            for trial in range(3):
                x = torch.randn([4, 16], dtype=torch.float16, device="npu")
                kronecker_p1 = torch.randn([4, 16], dtype=torch.float16, device="npu")
                kronecker_p2 = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(x, kronecker_p1, kronecker_p2, None, None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x, kronecker_p1, kronecker_p2, None, None)
                torch.npu.synchronize()
                x_st = x.clone()
                kronecker_p1_st = kronecker_p1.clone()
                kronecker_p2_st = kronecker_p2.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x_st, kronecker_p1_st, kronecker_p2_st, None, None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_group_quant_fwd(self):
        """[graph_capture] npu::npu_group_quant"""
        op_name = "npu::npu_group_quant"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_group_quant")

            for trial in range(3):
                x = torch.randn([4, 16], dtype=torch.float16, device="npu")
                scale = torch.randn([4, 16], dtype=torch.float16, device="npu")
                group_index = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(x, scale, group_index, offset=None, dst_dtype=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x, scale, group_index, offset=None, dst_dtype=None)
                torch.npu.synchronize()
                x_st = x.clone()
                scale_st = scale.clone()
                group_index_st = group_index.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x_st, scale_st, group_index_st, offset=None, dst_dtype=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_random_choice_with_mask_fwd(self):
        """[graph_capture] npu::npu_random_choice_with_mask"""
        op_name = "npu::npu_random_choice_with_mask"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_random_choice_with_mask")

            for trial in range(3):
                x = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(x, 256, 0, 0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x, 256, 0, 0)
                torch.npu.synchronize()
                x_st = x.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x_st, 256, 0, 0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_reshape_fwd(self):
        """[graph_capture] npu::npu_reshape"""
        op_name = "npu::npu_reshape"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_reshape")

            for trial in range(3):
                t_self = torch.randn([8, 8], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, shape=[4, 16], can_refresh=False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, shape=[4, 16], can_refresh=False)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, shape=[4, 16], can_refresh=False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_rms_norm_fwd_bwd(self):
        """[graph_capture_bwd] npu::npu_rms_norm"""
        op_name = "npu::npu_rms_norm"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_rms_norm")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                gamma = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, gamma, 1e-06)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, gamma, 1e-06)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                gamma_st = gamma.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, gamma_st, 1e-06)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)
                if gamma.grad is not None and gamma_st.grad is not None:
                    self.assertEqual(gamma_st.grad.cpu(), gamma.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_gemma_rms_norm_fwd(self):
        """[graph_capture] npu::npu_gemma_rms_norm"""
        op_name = "npu::npu_gemma_rms_norm"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_gemma_rms_norm")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                gamma = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, gamma, 1e-06)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, gamma, 1e-06)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                gamma_st = gamma.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, gamma_st, 1e-06)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_rms_norm_backward_fwd(self):
        """[graph_capture] npu::npu_rms_norm_backward"""
        op_name = "npu::npu_rms_norm_backward"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_rms_norm_backward")

            for trial in range(3):
                dy = torch.randn([4, 16], dtype=torch.float16, device="npu")
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                gamma = torch.randn([4, 16], dtype=torch.float16, device="npu")
                rstd = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(dy, t_self, gamma, rstd)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(dy, t_self, gamma, rstd)
                torch.npu.synchronize()
                dy_st = dy.clone()
                t_self_st = t_self.clone()
                gamma_st = gamma.clone()
                rstd_st = rstd.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(dy_st, t_self_st, gamma_st, rstd_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_roi_align_fwd(self):
        """[graph_capture] npu::npu_roi_align"""
        op_name = "npu::npu_roi_align"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_roi_align")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                rois = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, rois, 0.0, 0, 0, 0, 0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, rois, 0.0, 0, 0, 0, 0)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                rois_st = rois.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, rois_st, 0.0, 0, 0, 0, 0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_roi_alignbk_fwd(self):
        """[graph_capture] npu::npu_roi_alignbk"""
        op_name = "npu::npu_roi_alignbk"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_roi_alignbk")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                rois = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, rois, [0], 0, 0, 0.0, 0, None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, rois, [0], 0, 0, 0.0, 0, None)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                rois_st = rois.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, rois_st, [0], 0, 0, 0.0, 0, None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_rotary_mul_fwd_bwd(self):
        """[graph_capture_bwd] npu::npu_rotary_mul"""
        op_name = "npu::npu_rotary_mul"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_rotary_mul")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                r1 = torch.randn([1, 2048, 1, 128], dtype=torch.float16, device="npu", requires_grad=True)
                r2 = torch.randn([1, 2048, 1, 128], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, r1, r2, 'half', None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, r1, r2, 'half', None)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                r1_st = r1.clone().requires_grad_(True)
                r2_st = r2.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, r1_st, r2_st, 'half', None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)
                if r1.grad is not None and r1_st.grad is not None:
                    self.assertEqual(r1_st.grad.cpu(), r1.grad.cpu(), atol=1e-3, rtol=1e-3)
                if r2.grad is not None and r2_st.grad is not None:
                    self.assertEqual(r2_st.grad.cpu(), r2.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_rotary_mul_backward_fwd(self):
        """[graph_capture] npu::npu_rotary_mul_backward"""
        op_name = "npu::npu_rotary_mul_backward"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_rotary_mul_backward")

            for trial in range(3):
                grad = torch.randn([4, 16], dtype=torch.float16, device="npu")
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                r1 = torch.randn([4, 16], dtype=torch.float16, device="npu")
                r2 = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(grad, t_self, r1, r2, 'half')
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(grad, t_self, r1, r2, 'half')
                torch.npu.synchronize()
                grad_st = grad.clone()
                t_self_st = t_self.clone()
                r1_st = r1.clone()
                r2_st = r2.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(grad_st, t_self_st, r1_st, r2_st, 'half')
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_mrope_fwd(self):
        """[graph_capture] npu::npu_mrope"""
        op_name = "npu::npu_mrope"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_mrope")

            for trial in range(3):
                positions = torch.randn([4, 16], dtype=torch.float16, device="npu")
                query = torch.randn([4, 16], dtype=torch.float16, device="npu")
                key = torch.randn([4, 16], dtype=torch.float16, device="npu")
                cos_sin_cache = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(positions, query, key, cos_sin_cache, 0, mrope_section=None, rotary_mode='half')
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(positions, query, key, cos_sin_cache, 0, mrope_section=None, rotary_mode='half')
                torch.npu.synchronize()
                positions_st = positions.clone()
                query_st = query.clone()
                key_st = key.clone()
                cos_sin_cache_st = cos_sin_cache.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(positions_st, query_st, key_st, cos_sin_cache_st, 0, mrope_section=None, rotary_mode='half')
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_rotated_box_decode_fwd(self):
        """[graph_capture] npu::npu_rotated_box_decode"""
        op_name = "npu::npu_rotated_box_decode"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_rotated_box_decode")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                deltas = torch.randn([4, 16], dtype=torch.float16, device="npu")
                weight = torch.randn([32, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, deltas, weight)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, deltas, weight)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                deltas_st = deltas.clone()
                weight_st = weight.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, deltas_st, weight_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_rotated_box_encode_fwd(self):
        """[graph_capture] npu::npu_rotated_box_encode"""
        op_name = "npu::npu_rotated_box_encode"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_rotated_box_encode")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                gt_bboxes = torch.randn([4, 16], dtype=torch.float16, device="npu")
                weight = torch.randn([32, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, gt_bboxes, weight)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, gt_bboxes, weight)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                gt_bboxes_st = gt_bboxes.clone()
                weight_st = weight.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, gt_bboxes_st, weight_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_rotated_iou_fwd(self):
        """[graph_capture] npu::npu_rotated_iou"""
        op_name = "npu::npu_rotated_iou"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_rotated_iou")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                query_boxes = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, query_boxes, False, 0, True, 0.0, 0.0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, query_boxes, False, 0, True, 0.0, 0.0)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                query_boxes_st = query_boxes.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, query_boxes_st, False, 0, True, 0.0, 0.0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_rotated_overlaps_fwd(self):
        """[graph_capture] npu::npu_rotated_overlaps"""
        op_name = "npu::npu_rotated_overlaps"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_rotated_overlaps")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                query_boxes = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, query_boxes, False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, query_boxes, False)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                query_boxes_st = query_boxes.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, query_boxes_st, False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_scaled_masked_softmax_fwd_bwd(self):
        """[graph_capture_bwd] npu::npu_scaled_masked_softmax"""
        op_name = "npu::npu_scaled_masked_softmax"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_scaled_masked_softmax")

            for trial in range(3):
                x = torch.randn([16, 6, 128, 128], dtype=torch.float16, device="npu", requires_grad=True)
                mask = torch.randint(0, 2, [16, 6, 128, 128], device="npu").bool()
                out_e = op_fn(x, mask, scale=0.334, fixed_triu_mask=False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x, mask, scale=0.334, fixed_triu_mask=False)
                torch.npu.synchronize()
                x_st = x.clone().requires_grad_(True)
                mask_st = mask.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x_st, mask_st, scale=0.334, fixed_triu_mask=False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if x.grad is not None and x_st.grad is not None:
                    self.assertEqual(x_st.grad.cpu(), x.grad.cpu(), atol=1e-3, rtol=1e-3)
                if mask.grad is not None and mask_st.grad is not None:
                    self.assertEqual(mask_st.grad.cpu(), mask.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_scaled_masked_softmax_backward_fwd(self):
        """[graph_capture] npu::npu_scaled_masked_softmax_backward"""
        op_name = "npu::npu_scaled_masked_softmax_backward"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_scaled_masked_softmax_backward")

            for trial in range(3):
                y_grad = torch.randn([4, 16], dtype=torch.float16, device="npu")
                y = torch.randn([4, 16], dtype=torch.float16, device="npu")
                mask = torch.randint(0, 2, [4, 16], device="npu").bool()
                out_e = op_fn(y_grad, y, mask, 1, False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(y_grad, y, mask, 1, False)
                torch.npu.synchronize()
                y_grad_st = y_grad.clone()
                y_st = y.clone()
                mask_st = mask.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(y_grad_st, y_st, mask_st, 1, False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_scatter_fwd(self):
        """[graph_capture] npu::npu_scatter"""
        op_name = "npu::npu_scatter"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_scatter")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                indices = torch.randint(0, 10, [4, 16], dtype=torch.int64, device="npu")
                updates = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, indices, updates, 0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, indices, updates, 0)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                indices_st = indices.clone()
                updates_st = updates.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, indices_st, updates_st, 0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_scatter_list_fwd(self):
        """[graph_capture] npu::npu_scatter_list"""
        op_name = "npu::npu_scatter_list"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_scatter_list")

            for trial in range(3):
                t_self = [torch.randn([4, 16], dtype=torch.float16, device="npu"), torch.randn([4, 16], dtype=torch.float16, device="npu")]
                indices = torch.randint(0, 10, [4, 16], dtype=torch.int64, device="npu")
                updates = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, indices, updates, None, 'update', -2)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, indices, updates, None, 'update', -2)
                torch.npu.synchronize()
                t_self_st = [t.clone() for t in t_self]
                indices_st = indices.clone()
                updates_st = updates.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, indices_st, updates_st, None, 'update', -2)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_scatter_nd_update_fwd(self):
        """[graph_capture] npu::npu_scatter_nd_update"""
        op_name = "npu::npu_scatter_nd_update"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_scatter_nd_update")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                indices = torch.randint(0, 10, [4, 16], dtype=torch.int64, device="npu")
                updates = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, indices, updates)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, indices, updates)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                indices_st = indices.clone()
                updates_st = updates.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, indices_st, updates_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_scatter_pa_cache_value_fwd(self):
        """[graph_capture] npu::npu_scatter_pa_cache.value"""
        op_name = "npu::npu_scatter_pa_cache.value"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_scatter_pa_cache")

            for trial in range(3):
                key = torch.randn([4, 16], dtype=torch.float16, device="npu")
                slot_mapping = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(key, slot_mapping, compress_lens=None, compress_seq_offsets=None, seq_lens=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(key, slot_mapping, compress_lens=None, compress_seq_offsets=None, seq_lens=None)
                torch.npu.synchronize()
                key_st = key.clone()
                slot_mapping_st = slot_mapping.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(key_st, slot_mapping_st, compress_lens=None, compress_seq_offsets=None, seq_lens=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_scatter_pa_kv_cache_functional_fwd(self):
        """[graph_capture] npu::npu_scatter_pa_kv_cache_functional"""
        op_name = "npu::npu_scatter_pa_kv_cache_functional"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_scatter_pa_kv_cache_functional")

            for trial in range(3):
                key = torch.randn([4, 16], dtype=torch.float16, device="npu")
                value = torch.randn([4, 16], dtype=torch.float16, device="npu")
                key_cache = torch.randn([4, 16], dtype=torch.float16, device="npu")
                value_cache = torch.randn([4, 16], dtype=torch.float16, device="npu")
                slot_mapping = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(key, value, key_cache, value_cache, slot_mapping, compress_lens=None, compress_seq_offsets=None, seq_lens=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(key, value, key_cache, value_cache, slot_mapping, compress_lens=None, compress_seq_offsets=None, seq_lens=None)
                torch.npu.synchronize()
                key_st = key.clone()
                value_st = value.clone()
                key_cache_st = key_cache.clone()
                value_cache_st = value_cache.clone()
                slot_mapping_st = slot_mapping.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(key_st, value_st, key_cache_st, value_cache_st, slot_mapping_st, compress_lens=None, compress_seq_offsets=None, seq_lens=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_gather_pa_kv_cache_functional_fwd(self):
        """[graph_capture] npu::npu_gather_pa_kv_cache_functional"""
        op_name = "npu::npu_gather_pa_kv_cache_functional"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_gather_pa_kv_cache_functional")

            for trial in range(3):
                key_cache = torch.randn([4, 16], dtype=torch.float16, device="npu")
                value_cache = torch.randn([4, 16], dtype=torch.float16, device="npu")
                block_tables = torch.randn([4, 16], dtype=torch.float16, device="npu")
                seq_lens = torch.randn([4, 16], dtype=torch.float16, device="npu")
                key = torch.randn([4, 16], dtype=torch.float16, device="npu")
                value = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(key_cache, value_cache, block_tables, seq_lens, key, value, seq_offset=None, is_seq_lens_cumsum=False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(key_cache, value_cache, block_tables, seq_lens, key, value, seq_offset=None, is_seq_lens_cumsum=False)
                torch.npu.synchronize()
                key_cache_st = key_cache.clone()
                value_cache_st = value_cache.clone()
                block_tables_st = block_tables.clone()
                seq_lens_st = seq_lens.clone()
                key_st = key.clone()
                value_st = value.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(key_cache_st, value_cache_st, block_tables_st, seq_lens_st, key_st, value_st, seq_offset=None, is_seq_lens_cumsum=False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_sign_bits_pack_fwd(self):
        """[graph_capture] npu::npu_sign_bits_pack"""
        op_name = "npu::npu_sign_bits_pack"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_sign_bits_pack")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, 0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 0)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_sign_bits_unpack_fwd(self):
        """[graph_capture] npu::npu_sign_bits_unpack"""
        op_name = "npu::npu_sign_bits_unpack"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_sign_bits_unpack")

            for trial in range(3):
                t_input = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_input, 0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_input, 0)
                torch.npu.synchronize()
                t_input_st = t_input.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_input_st, 0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_silu_fwd_bwd(self):
        """[make_graphed] npu::npu_silu"""
        op_name = "npu::npu_silu"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_silu")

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

            _report.record(op_name, "custom", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_silu_backward_fwd(self):
        """[graph_capture] npu::npu_silu_backward"""
        op_name = "npu::npu_silu_backward"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_silu_backward")

            for trial in range(3):
                grad_output = torch.randn([4, 16], dtype=torch.float16, device="npu")
                x0 = torch.randn([4, 16], dtype=torch.float16, device="npu")
                x1 = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(grad_output, x0, x1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(grad_output, x0, x1)
                torch.npu.synchronize()
                grad_output_st = grad_output.clone()
                x0_st = x0.clone()
                x1_st = x1.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(grad_output_st, x0_st, x1_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_slice_fwd(self):
        """[graph_capture] npu::npu_slice"""
        op_name = "npu::npu_slice"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_slice")

            for trial in range(3):
                t_self = torch.randn([2, 5], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, offsets=[0, 0], size=[2, 2])
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, offsets=[0, 0], size=[2, 2])
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, offsets=[0, 0], size=[2, 2])
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_softmax_cross_entropy_with_logits_fwd_bwd(self):
        """[make_graphed] npu::npu_softmax_cross_entropy_with_logits"""
        op_name = "npu::npu_softmax_cross_entropy_with_logits"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_softmax_cross_entropy_with_logits")

            def fn(t_self, labels):
                return op_fn(t_self, labels)

            t_self_s = torch.randn([64, 10], dtype=torch.float16, device="npu", requires_grad=True)
            labels_s = torch.randn([64, 10], dtype=torch.float16, device="npu", requires_grad=True)
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_self_s, labels_s,))

            for _ in range(3):
                t_self_data = torch.randn([64, 10], dtype=torch.float16, device="npu")
                labels_data = torch.randn([64, 10], dtype=torch.float16, device="npu")
                t_self_e = t_self_data.clone().requires_grad_(True)
                labels_e = labels_data.clone().requires_grad_(True)
                out_e = op_fn(t_self_e, labels_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_self_g = t_self_data.clone().requires_grad_(True)
                labels_g = labels_data.clone().requires_grad_(True)
                out_g = graphed_fn(t_self_g, labels_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_self_e.grad is not None and t_self_g.grad is not None:
                    self.assertEqual(t_self_g.grad.cpu(), t_self_e.grad.cpu(), atol=1e-3, rtol=1e-3)
                if labels_e.grad is not None and labels_g.grad is not None:
                    self.assertEqual(labels_g.grad.cpu(), labels_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_self_s = None
            labels_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_softmax_cross_entropy_with_logits_backward_fwd(self):
        """[graph_capture] npu::npu_softmax_cross_entropy_with_logits_backward"""
        op_name = "npu::npu_softmax_cross_entropy_with_logits_backward"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_softmax_cross_entropy_with_logits_backward")

            for trial in range(3):
                grad = torch.randn([4, 16], dtype=torch.float16, device="npu")
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                labels = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(grad, t_self, labels)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(grad, t_self, labels)
                torch.npu.synchronize()
                grad_st = grad.clone()
                t_self_st = t_self.clone()
                labels_st = labels.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(grad_st, t_self_st, labels_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_sort_v2_fwd(self):
        """[graph_capture] npu::npu_sort_v2"""
        op_name = "npu::npu_sort_v2"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_sort_v2")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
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

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_stride_add_fwd(self):
        """[graph_capture] npu::npu_stride_add"""
        op_name = "npu::npu_stride_add"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_stride_add")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                other = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, other, 1, 1, 1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, other, 1, 1, 1)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                other_st = other.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, other_st, 1, 1, 1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_stride_copy_fwd(self):
        """[graph_capture] npu::npu_stride_copy"""
        op_name = "npu::npu_stride_copy"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_stride_copy")

            for trial in range(3):
                t_self = torch.randn([3, 3], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, shape=[2, 2], strides=[1, 2], storage_offset=0, stride=[0])
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, shape=[2, 2], strides=[1, 2], storage_offset=0, stride=[0])
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, shape=[2, 2], strides=[1, 2], storage_offset=0, stride=[0])
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_sub_sample_fwd(self):
        """[graph_capture] npu::npu_sub_sample"""
        op_name = "npu::npu_sub_sample"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_sub_sample")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, 0, 0.0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, 0, 0.0)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, 0, 0.0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_swiglu_fwd_bwd(self):
        """[graph_capture_bwd] npu::npu_swiglu"""
        op_name = "npu::npu_swiglu"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_swiglu")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_self, -1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, -1)
                torch.npu.synchronize()
                t_self_st = t_self.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, -1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_self.grad is not None and t_self_st.grad is not None:
                    self.assertEqual(t_self_st.grad.cpu(), t_self.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_swiglu_backward_fwd(self):
        """[graph_capture] npu::npu_swiglu_backward"""
        op_name = "npu::npu_swiglu_backward"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_swiglu_backward")

            for trial in range(3):
                grad_output = torch.randn([4, 16], dtype=torch.float16, device="npu")
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(grad_output, t_self, -1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(grad_output, t_self, -1)
                torch.npu.synchronize()
                grad_output_st = grad_output.clone()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(grad_output_st, t_self_st, -1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_swiglu_quant_fwd(self):
        """[graph_capture] npu::npu_swiglu_quant"""
        op_name = "npu::npu_swiglu_quant"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_swiglu_quant")

            for trial in range(3):
                x = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(x, smooth_scales=None, offsets=None, group_index=None, activate_left=False, quant_mode=0, group_list_type=0, dst_type=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x, smooth_scales=None, offsets=None, group_index=None, activate_left=False, quant_mode=0, group_list_type=0, dst_type=None)
                torch.npu.synchronize()
                x_st = x.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x_st, smooth_scales=None, offsets=None, group_index=None, activate_left=False, quant_mode=0, group_list_type=0, dst_type=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_clipped_swiglu_fwd(self):
        """[graph_capture] npu::npu_clipped_swiglu"""
        op_name = "npu::npu_clipped_swiglu"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_clipped_swiglu")

            for trial in range(3):
                x = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(x, group_index=None, dim=-1, alpha=1.702, limit=7.0, bias=1.0, interleaved=True)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x, group_index=None, dim=-1, alpha=1.702, limit=7.0, bias=1.0, interleaved=True)
                torch.npu.synchronize()
                x_st = x.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x_st, group_index=None, dim=-1, alpha=1.702, limit=7.0, bias=1.0, interleaved=True)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_dequant_swiglu_quant_fwd(self):
        """[graph_capture] npu::npu_dequant_swiglu_quant"""
        op_name = "npu::npu_dequant_swiglu_quant"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_dequant_swiglu_quant")

            for trial in range(3):
                x = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(x, weight_scale=None, activation_scale=None, bias=None, quant_scale=None, quant_offset=None, group_index=None, activate_left=False, quant_mode=0, dst_type=None, round_mode=None, activate_dim=None, swiglu_mode=0, clamp_limit=7.0, glu_alpha=1.702, glu_bias=1.0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x, weight_scale=None, activation_scale=None, bias=None, quant_scale=None, quant_offset=None, group_index=None, activate_left=False, quant_mode=0, dst_type=None, round_mode=None, activate_dim=None, swiglu_mode=0, clamp_limit=7.0, glu_alpha=1.702, glu_bias=1.0)
                torch.npu.synchronize()
                x_st = x.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x_st, weight_scale=None, activation_scale=None, bias=None, quant_scale=None, quant_offset=None, group_index=None, activate_left=False, quant_mode=0, dst_type=None, round_mode=None, activate_dim=None, swiglu_mode=0, clamp_limit=7.0, glu_alpha=1.702, glu_bias=1.0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_dequant_rope_quant_kvcache_fwd(self):
        """[graph_capture] npu::npu_dequant_rope_quant_kvcache"""
        op_name = "npu::npu_dequant_rope_quant_kvcache"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_dequant_rope_quant_kvcache")

            for trial in range(3):
                x = torch.randn([4, 16], dtype=torch.float16, device="npu")
                cos = torch.randn([4, 16], dtype=torch.float16, device="npu")
                sin = torch.randn([4, 16], dtype=torch.float16, device="npu")
                k_cache = torch.randn([4, 16], dtype=torch.float16, device="npu")
                v_cache = torch.randn([4, 16], dtype=torch.float16, device="npu")
                indices = torch.randint(0, 10, [4, 16], dtype=torch.int64, device="npu")
                scale_k = torch.randn([4, 16], dtype=torch.float16, device="npu")
                scale_v = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(x, cos, sin, k_cache, v_cache, indices, scale_k, scale_v, [4] * 3, offset_k=None, offset_v=None, weight_scale=None, activation_scale=None, bias=None, quant_mode=0, input_layout="BSND", kv_output=False, cache_mode="contiguous")
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x, cos, sin, k_cache, v_cache, indices, scale_k, scale_v, [4] * 3, offset_k=None, offset_v=None, weight_scale=None, activation_scale=None, bias=None, quant_mode=0, input_layout="BSND", kv_output=False, cache_mode="contiguous")
                torch.npu.synchronize()
                x_st = x.clone()
                cos_st = cos.clone()
                sin_st = sin.clone()
                k_cache_st = k_cache.clone()
                v_cache_st = v_cache.clone()
                indices_st = indices.clone()
                scale_k_st = scale_k.clone()
                scale_v_st = scale_v.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x_st, cos_st, sin_st, k_cache_st, v_cache_st, indices_st, scale_k_st, scale_v_st, [4] * 3, offset_k=None, offset_v=None, weight_scale=None, activation_scale=None, bias=None, quant_mode=0, input_layout="BSND", kv_output=False, cache_mode="contiguous")
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_rope_quant_kvcache_fwd(self):
        """[graph_capture] npu::npu_rope_quant_kvcache"""
        op_name = "npu::npu_rope_quant_kvcache"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_rope_quant_kvcache")

            for trial in range(3):
                x = torch.randn([4, 16], dtype=torch.float16, device="npu")
                cos = torch.randn([4, 16], dtype=torch.float16, device="npu")
                sin = torch.randn([4, 16], dtype=torch.float16, device="npu")
                k_cache = torch.randn([4, 16], dtype=torch.float16, device="npu")
                v_cache = torch.randn([4, 16], dtype=torch.float16, device="npu")
                indices = torch.randint(0, 10, [4, 16], dtype=torch.int64, device="npu")
                scale_k = torch.randn([4, 16], dtype=torch.float16, device="npu")
                scale_v = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(x, cos, sin, k_cache, v_cache, indices, scale_k, scale_v, [4] * 3, offset_k=None, offset_v=None, quant_mode=0, input_layout="BSND", kv_output=False, cache_mode="contiguous")
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x, cos, sin, k_cache, v_cache, indices, scale_k, scale_v, [4] * 3, offset_k=None, offset_v=None, quant_mode=0, input_layout="BSND", kv_output=False, cache_mode="contiguous")
                torch.npu.synchronize()
                x_st = x.clone()
                cos_st = cos.clone()
                sin_st = sin.clone()
                k_cache_st = k_cache.clone()
                v_cache_st = v_cache.clone()
                indices_st = indices.clone()
                scale_k_st = scale_k.clone()
                scale_v_st = scale_v.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x_st, cos_st, sin_st, k_cache_st, v_cache_st, indices_st, scale_k_st, scale_v_st, [4] * 3, offset_k=None, offset_v=None, quant_mode=0, input_layout="BSND", kv_output=False, cache_mode="contiguous")
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_dequant_bias_fwd(self):
        """[graph_capture] npu::npu_dequant_bias"""
        op_name = "npu::npu_dequant_bias"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_dequant_bias")

            for trial in range(3):
                x = torch.randn([4, 16], dtype=torch.float16, device="npu")
                weight_scale = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(x, weight_scale, None, None, output_dtype=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x, weight_scale, None, None, output_dtype=None)
                torch.npu.synchronize()
                x_st = x.clone()
                weight_scale_st = weight_scale.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x_st, weight_scale_st, None, None, output_dtype=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_trans_quant_param_fwd(self):
        """[graph_capture] npu::npu_trans_quant_param"""
        op_name = "npu::npu_trans_quant_param"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_trans_quant_param")

            for trial in range(3):
                scale = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(scale, None, 0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(scale, None, 0)
                torch.npu.synchronize()
                scale_st = scale.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(scale_st, None, 0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_transpose_fwd(self):
        """[graph_capture] npu::npu_transpose"""
        op_name = "npu::npu_transpose"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_transpose")

            for trial in range(3):
                t_self = torch.randn([5, 3, 6, 4], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, perm=[1, 0, 2, 3], require_contiguous=True)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, perm=[1, 0, 2, 3], require_contiguous=True)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, perm=[1, 0, 2, 3], require_contiguous=True)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_view_copy_fwd(self):
        """[graph_capture] npu::npu_view_copy"""
        op_name = "npu::npu_view_copy"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_view_copy")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                other = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, other, False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, other, False)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                other_st = other.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, other_st, False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_weight_quant_batchmatmul_fwd(self):
        """[graph_capture] npu::npu_weight_quant_batchmatmul"""
        op_name = "npu::npu_weight_quant_batchmatmul"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_weight_quant_batchmatmul")

            for trial in range(3):
                x = torch.randn([4, 16], dtype=torch.float16, device="npu")
                weight = torch.randn([32, 16], dtype=torch.float16, device="npu")
                antiquant_scale = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(x, weight, antiquant_scale, None, None, None, None, 0, 0, None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x, weight, antiquant_scale, None, None, None, None, 0, 0, None)
                torch.npu.synchronize()
                x_st = x.clone()
                weight_st = weight.clone()
                antiquant_scale_st = antiquant_scale.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x_st, weight_st, antiquant_scale_st, None, None, None, None, 0, 0, None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_transpose_batchmatmul_fwd(self):
        """[graph_capture] npu::npu_transpose_batchmatmul"""
        op_name = "npu::npu_transpose_batchmatmul"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_transpose_batchmatmul")

            for trial in range(3):
                t_input = torch.randn([4, 16], dtype=torch.float16, device="npu")
                weight = torch.randn([32, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_input, weight, bias=None, scale=None, perm_x1=None, perm_x2=None, perm_y=None, batch_split_factor=1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_input, weight, bias=None, scale=None, perm_x1=None, perm_x2=None, perm_y=None, batch_split_factor=1)
                torch.npu.synchronize()
                t_input_st = t_input.clone()
                weight_st = weight.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_input_st, weight_st, bias=None, scale=None, perm_x1=None, perm_x2=None, perm_y=None, batch_split_factor=1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_transpose_quant_batchmatmul_fwd(self):
        """[graph_capture] npu::npu_transpose_quant_batchmatmul"""
        op_name = "npu::npu_transpose_quant_batchmatmul"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_transpose_quant_batchmatmul")

            for trial in range(3):
                x1 = torch.randn([4, 16], dtype=torch.float16, device="npu")
                x2 = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(x1, x2, 0, bias=None, x1_scale=None, x2_scale=None, group_size=0, perm_x1=None, perm_x2=None, perm_y=None, batch_split_factor=1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x1, x2, 0, bias=None, x1_scale=None, x2_scale=None, group_size=0, perm_x1=None, perm_x2=None, perm_y=None, batch_split_factor=1)
                torch.npu.synchronize()
                x1_st = x1.clone()
                x2_st = x2.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x1_st, x2_st, 0, bias=None, x1_scale=None, x2_scale=None, group_size=0, perm_x1=None, perm_x2=None, perm_y=None, batch_split_factor=1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_yolo_boxes_encode_fwd(self):
        """[graph_capture] npu::npu_yolo_boxes_encode"""
        op_name = "npu::npu_yolo_boxes_encode"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_yolo_boxes_encode")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                gt_bboxes = torch.randn([4, 16], dtype=torch.float16, device="npu")
                stride = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, gt_bboxes, stride, False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, gt_bboxes, stride, False)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                gt_bboxes_st = gt_bboxes.clone()
                stride_st = stride.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, gt_bboxes_st, stride_st, False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_obfuscation_finalize_fwd(self):
        """[graph_capture] npu::obfuscation_finalize"""
        op_name = "npu::obfuscation_finalize"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("obfuscation_finalize")

            for trial in range(3):
                fd_to_close = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(fd_to_close)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(fd_to_close)
                torch.npu.synchronize()
                fd_to_close_st = fd_to_close.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(fd_to_close_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_obfuscation_calculate_fwd(self):
        """[graph_capture] npu::obfuscation_calculate"""
        op_name = "npu::obfuscation_calculate"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("obfuscation_calculate")

            for trial in range(3):
                fd = torch.randn([4, 16], dtype=torch.float16, device="npu")
                x = torch.randn([4, 16], dtype=torch.float16, device="npu")
                param = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(fd, x, param, obf_coefficient=1.0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(fd, x, param, obf_coefficient=1.0)
                torch.npu.synchronize()
                fd_st = fd.clone()
                x_st = x.clone()
                param_st = param.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(fd_st, x_st, param_st, obf_coefficient=1.0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_repeat_interleave_backward_int_fwd(self):
        """[graph_capture] npu::repeat_interleave_backward_int"""
        op_name = "npu::repeat_interleave_backward_int"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("repeat_interleave_backward_int")

            for trial in range(3):
                grad = torch.randn([4, 16], dtype=torch.float16, device="npu")
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(grad, t_self, 0, None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(grad, t_self, 0, None)
                torch.npu.synchronize()
                grad_st = grad.clone()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(grad_st, t_self_st, 0, None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_repeat_interleave_backward_tensor_fwd(self):
        """[graph_capture] npu::repeat_interleave_backward_tensor"""
        op_name = "npu::repeat_interleave_backward_tensor"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("repeat_interleave_backward_tensor")

            for trial in range(3):
                grad = torch.randn([4, 16], dtype=torch.float16, device="npu")
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                repeats = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(grad, t_self, repeats, None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(grad, t_self, repeats, None)
                torch.npu.synchronize()
                grad_st = grad.clone()
                t_self_st = t_self.clone()
                repeats_st = repeats.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(grad_st, t_self_st, repeats_st, None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_reverse_fwd(self):
        """[graph_capture] npu::reverse"""
        op_name = "npu::reverse"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("reverse")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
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

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_scatter_update_fwd(self):
        """[graph_capture] npu::scatter_update"""
        op_name = "npu::scatter_update"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("scatter_update")

            for trial in range(3):
                t_self = torch.randn([4, 8, 16, 64], dtype=torch.float16, device="npu")
                indices = torch.randint(0, 10, [4], dtype=torch.int32, device="npu")
                updates = torch.randn([4, 8, 4, 64], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, indices, updates, axis=-2)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, indices, updates, axis=-2)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                indices_st = indices.clone()
                updates_st = updates.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, indices_st, updates_st, axis=-2)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_slow_conv_transpose2d_backward_fwd(self):
        """[graph_capture] npu::slow_conv_transpose2d_backward"""
        op_name = "npu::slow_conv_transpose2d_backward"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("slow_conv_transpose2d_backward")

            for trial in range(3):
                grad_output = torch.randn([4, 16], dtype=torch.float16, device="npu")
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                weight = torch.randn([32, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(grad_output, t_self, weight, [4] * 2, [4] * 2, [4] * 2, [4] * 2, [4] * 2)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(grad_output, t_self, weight, [4] * 2, [4] * 2, [4] * 2, [4] * 2, [4] * 2)
                torch.npu.synchronize()
                grad_output_st = grad_output.clone()
                t_self_st = t_self.clone()
                weight_st = weight.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(grad_output_st, t_self_st, weight_st, [4] * 2, [4] * 2, [4] * 2, [4] * 2, [4] * 2)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_stft_backward_fwd(self):
        """[graph_capture] npu::stft_backward"""
        op_name = "npu::stft_backward"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("stft_backward")

            for trial in range(3):
                grad_output = torch.randn([4, 16], dtype=torch.float16, device="npu")
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(grad_output, t_self, 0, None, None, None, False, None, None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(grad_output, t_self, 0, None, None, None, False, None, None)
                torch.npu.synchronize()
                grad_output_st = grad_output.clone()
                t_self_st = t_self.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(grad_output_st, t_self_st, 0, None, None, None, False, None, None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_fft_r2c_backward_fwd(self):
        """[graph_capture] npu::fft_r2c_backward"""
        op_name = "npu::fft_r2c_backward"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("fft_r2c_backward")

            for trial in range(3):
                grad = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(grad, [0], 0, False, 0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(grad, [0], 0, False, 0)
                torch.npu.synchronize()
                grad_st = grad.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(grad_st, [0], 0, False, 0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_fft_c2r_backward_fwd(self):
        """[graph_capture] npu::fft_c2r_backward"""
        op_name = "npu::fft_c2r_backward"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("fft_c2r_backward")

            for trial in range(3):
                grad = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(grad, [0], 0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(grad, [0], 0)
                torch.npu.synchronize()
                grad_st = grad.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(grad_st, [0], 0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_cross_entropy_loss_fwd_bwd(self):
        """[graph_capture_bwd] npu::npu_cross_entropy_loss"""
        op_name = "npu::npu_cross_entropy_loss"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_cross_entropy_loss")

            for trial in range(3):
                t_input = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                target = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_input, target, None, 'mean', -100, 0.0, 0.0, False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_input, target, None, 'mean', -100, 0.0, 0.0, False)
                torch.npu.synchronize()
                t_input_st = t_input.clone().requires_grad_(True)
                target_st = target.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_input_st, target_st, None, 'mean', -100, 0.0, 0.0, False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if t_input.grad is not None and t_input_st.grad is not None:
                    self.assertEqual(t_input_st.grad.cpu(), t_input.grad.cpu(), atol=1e-3, rtol=1e-3)
                if target.grad is not None and target_st.grad is not None:
                    self.assertEqual(target_st.grad.cpu(), target.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_cross_entropy_loss_backward_fwd(self):
        """[graph_capture] npu::npu_cross_entropy_loss_backward"""
        op_name = "npu::npu_cross_entropy_loss_backward"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_cross_entropy_loss_backward")

            for trial in range(3):
                grad_loss = torch.randn([4, 16], dtype=torch.float16, device="npu")
                log_prob = torch.randn([4, 16], dtype=torch.float16, device="npu")
                target = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(grad_loss, log_prob, target, None, None, None, 'mean', -100, 0.0, 0.0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(grad_loss, log_prob, target, None, None, None, 'mean', -100, 0.0, 0.0)
                torch.npu.synchronize()
                grad_loss_st = grad_loss.clone()
                log_prob_st = log_prob.clone()
                target_st = target.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(grad_loss_st, log_prob_st, target_st, None, None, None, 'mean', -100, 0.0, 0.0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_group_norm_swish_fwd_bwd(self):
        """[graph_capture_bwd] npu::npu_group_norm_swish"""
        op_name = "npu::npu_group_norm_swish"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_group_norm_swish")

            for trial in range(3):
                t_input = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                weight = torch.randn([32, 16], dtype=torch.float16, device="npu", requires_grad=True)
                bias = torch.randn([32], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_input, 0, weight, bias, 1e-5, 1.0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_input, 0, weight, bias, 1e-5, 1.0)
                torch.npu.synchronize()
                t_input_st = t_input.clone().requires_grad_(True)
                weight_st = weight.clone().requires_grad_(True)
                bias_st = bias.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_input_st, 0, weight_st, bias_st, 1e-5, 1.0)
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
                if bias.grad is not None and bias_st.grad is not None:
                    self.assertEqual(bias_st.grad.cpu(), bias.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_group_norm_swish_grad_fwd(self):
        """[graph_capture] npu::npu_group_norm_swish_grad"""
        op_name = "npu::npu_group_norm_swish_grad"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_group_norm_swish_grad")

            for trial in range(3):
                grad = torch.randn([4, 16], dtype=torch.float16, device="npu")
                t_input = torch.randn([4, 16], dtype=torch.float16, device="npu")
                weight = torch.randn([32, 16], dtype=torch.float16, device="npu")
                bias = torch.randn([32], dtype=torch.float16, device="npu")
                mean = torch.randn([4, 16], dtype=torch.float16, device="npu")
                rstd = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(grad, t_input, 0, weight, bias, mean, rstd, 1.0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(grad, t_input, 0, weight, bias, mean, rstd, 1.0)
                torch.npu.synchronize()
                grad_st = grad.clone()
                t_input_st = t_input.clone()
                weight_st = weight.clone()
                bias_st = bias.clone()
                mean_st = mean.clone()
                rstd_st = rstd.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(grad_st, t_input_st, 0, weight_st, bias_st, mean_st, rstd_st, 1.0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_grouped_matmul_add_fwd(self):
        """[graph_capture] npu::npu_grouped_matmul_add"""
        op_name = "npu::npu_grouped_matmul_add"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_grouped_matmul_add")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                x = torch.randn([4, 16], dtype=torch.float16, device="npu")
                weight = torch.randn([32, 16], dtype=torch.float16, device="npu")
                group_list = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, x, weight, group_list, transpose_x=True, transpose_weight=False, group_type=2, group_list_type=0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, x, weight, group_list, transpose_x=True, transpose_weight=False, group_type=2, group_list_type=0)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                x_st = x.clone()
                weight_st = weight.clone()
                group_list_st = group_list.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, x_st, weight_st, group_list_st, transpose_x=True, transpose_weight=False, group_type=2, group_list_type=0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_gather_sparse_index_fwd_bwd(self):
        """[make_graphed] npu::npu_gather_sparse_index"""
        op_name = "npu::npu_gather_sparse_index"
        graphed_fn = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_gather_sparse_index")

            def fn(t_input, index):
                return op_fn(t_input, index)

            t_input_s = torch.randn([4, 64], dtype=torch.float16, device="npu", requires_grad=True)
            index_s = torch.randint(0, 10, [4, 16], dtype=torch.int64, device="npu")
            graphed_fn = torch_npu.npu.make_graphed_callables(fn, (t_input_s, index_s,))

            for _ in range(3):
                t_input_data = torch.randn([4, 64], dtype=torch.float16, device="npu")
                index_data = torch.randint(0, 10, [4, 16], dtype=torch.int64, device="npu")
                t_input_e = t_input_data.clone().requires_grad_(True)
                index_e = index_data.clone()
                out_e = op_fn(t_input_e, index_e)
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out)
                t_input_g = t_input_data.clone().requires_grad_(True)
                index_g = index_data.clone()
                out_g = graphed_fn(t_input_g, index_g)
                out_g.backward(grad_out)
                self.assertEqual(out_g.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)
                if t_input_e.grad is not None and t_input_g.grad is not None:
                    self.assertEqual(t_input_g.grad.cpu(), t_input_e.grad.cpu(), atol=1e-3, rtol=1e-3)
                if index_e.grad is not None and index_g.grad is not None:
                    self.assertEqual(index_g.grad.cpu(), index_e.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "make_graphed", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "make_graphed", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 和缓存，防止显存泄漏
            del graphed_fn
            t_input_s = None
            index_s = None
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_gather_sparse_index_backward_fwd(self):
        """[graph_capture] npu::npu_gather_sparse_index_backward"""
        op_name = "npu::npu_gather_sparse_index_backward"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_gather_sparse_index_backward")

            for trial in range(3):
                grad = torch.randn([4, 16], dtype=torch.float16, device="npu")
                index = torch.randint(0, 10, [4, 16], dtype=torch.int64, device="npu")
                out_e = op_fn(grad, [0], index)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(grad, [0], index)
                torch.npu.synchronize()
                grad_st = grad.clone()
                index_st = index.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(grad_st, [0], index_st)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu__npu_index_add_fwd(self):
        """[graph_capture] npu::_npu_index_add"""
        op_name = "npu::_npu_index_add"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("_npu_index_add")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                index = torch.randint(0, 10, [4, 16], dtype=torch.int64, device="npu")
                source = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, index, source, alpha=1)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, index, source, alpha=1)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                index_st = index.clone()
                source_st = source.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, index_st, source_st, alpha=1)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_nsa_compress_fwd_bwd(self):
        """[graph_capture_bwd] npu::npu_nsa_compress"""
        op_name = "npu::npu_nsa_compress"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_nsa_compress")

            for trial in range(3):
                t_input = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                weight = torch.randn([32, 16], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(t_input, weight, 0, 0, actual_seq_len=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_input, weight, 0, 0, actual_seq_len=None)
                torch.npu.synchronize()
                t_input_st = t_input.clone().requires_grad_(True)
                weight_st = weight.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_input_st, weight_st, 0, 0, actual_seq_len=None)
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

            _report.record(op_name, "custom", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_nsa_compress_grad_fwd(self):
        """[graph_capture] npu::npu_nsa_compress_grad"""
        op_name = "npu::npu_nsa_compress_grad"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_nsa_compress_grad")

            for trial in range(3):
                grad = torch.randn([4, 16], dtype=torch.float16, device="npu")
                t_input = torch.randn([4, 16], dtype=torch.float16, device="npu")
                weight = torch.randn([32, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(grad, t_input, weight, 0, 0, actual_seq_len=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(grad, t_input, weight, 0, 0, actual_seq_len=None)
                torch.npu.synchronize()
                grad_st = grad.clone()
                t_input_st = t_input.clone()
                weight_st = weight.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(grad_st, t_input_st, weight_st, 0, 0, actual_seq_len=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_nsa_compress_infer_cache_fwd(self):
        """[graph_capture] npu::npu_nsa_compress_infer.cache"""
        op_name = "npu::npu_nsa_compress_infer.cache"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_nsa_compress_infer")

            for trial in range(3):
                t_input = torch.randn([4, 16], dtype=torch.float16, device="npu")
                weight = torch.randn([32, 16], dtype=torch.float16, device="npu")
                slot_mapping = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_input, weight, slot_mapping, 0, 0, 0, block_table=None, actual_seq_len=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_input, weight, slot_mapping, 0, 0, 0, block_table=None, actual_seq_len=None)
                torch.npu.synchronize()
                t_input_st = t_input.clone()
                weight_st = weight.clone()
                slot_mapping_st = slot_mapping.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_input_st, weight_st, slot_mapping_st, 0, 0, 0, block_table=None, actual_seq_len=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_nsa_compress_attention_fwd_bwd(self):
        """[graph_capture_bwd] npu::npu_nsa_compress_attention"""
        op_name = "npu::npu_nsa_compress_attention"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_nsa_compress_attention")

            for trial in range(3):
                query = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                key = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                value = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(query, key, value, 0.0, 0, 0, 0, 0, 0, topk_mask=None, atten_mask=None, actual_seq_qlen=None, actual_cmp_seq_kvlen=None, actual_sel_seq_kvlen=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(query, key, value, 0.0, 0, 0, 0, 0, 0, topk_mask=None, atten_mask=None, actual_seq_qlen=None, actual_cmp_seq_kvlen=None, actual_sel_seq_kvlen=None)
                torch.npu.synchronize()
                query_st = query.clone().requires_grad_(True)
                key_st = key.clone().requires_grad_(True)
                value_st = value.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(query_st, key_st, value_st, 0.0, 0, 0, 0, 0, 0, topk_mask=None, atten_mask=None, actual_seq_qlen=None, actual_cmp_seq_kvlen=None, actual_sel_seq_kvlen=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if query.grad is not None and query_st.grad is not None:
                    self.assertEqual(query_st.grad.cpu(), query.grad.cpu(), atol=1e-3, rtol=1e-3)
                if key.grad is not None and key_st.grad is not None:
                    self.assertEqual(key_st.grad.cpu(), key.grad.cpu(), atol=1e-3, rtol=1e-3)
                if value.grad is not None and value_st.grad is not None:
                    self.assertEqual(value_st.grad.cpu(), value.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_nsa_compress_attention_infer_fwd(self):
        """[graph_capture] npu::npu_nsa_compress_attention_infer"""
        op_name = "npu::npu_nsa_compress_attention_infer"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_nsa_compress_attention_infer")

            for trial in range(3):
                query = torch.randn([4, 16], dtype=torch.float16, device="npu")
                key = torch.randn([4, 16], dtype=torch.float16, device="npu")
                value = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(query, key, value, 0.0, 0, 0, 0, 0, 0, 0, 0, layout='TND', atten_mask=None, block_table=None, topk_mask=None, actual_seq_qlen=None, actual_cmp_seq_kvlen=None, actual_sel_seq_kvlen=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(query, key, value, 0.0, 0, 0, 0, 0, 0, 0, 0, layout='TND', atten_mask=None, block_table=None, topk_mask=None, actual_seq_qlen=None, actual_cmp_seq_kvlen=None, actual_sel_seq_kvlen=None)
                torch.npu.synchronize()
                query_st = query.clone()
                key_st = key.clone()
                value_st = value.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(query_st, key_st, value_st, 0.0, 0, 0, 0, 0, 0, 0, 0, layout='TND', atten_mask=None, block_table=None, topk_mask=None, actual_seq_qlen=None, actual_cmp_seq_kvlen=None, actual_sel_seq_kvlen=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_nsa_select_attention_fwd_bwd(self):
        """[graph_capture_bwd] npu::npu_nsa_select_attention"""
        op_name = "npu::npu_nsa_select_attention"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_nsa_select_attention")

            for trial in range(3):
                query = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                key = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                value = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                topk_indices = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(query, key, value, topk_indices, 0.0, 0, 0, 0, atten_mask=None, actual_seq_qlen=None, actual_seq_kvlen=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(query, key, value, topk_indices, 0.0, 0, 0, 0, atten_mask=None, actual_seq_qlen=None, actual_seq_kvlen=None)
                torch.npu.synchronize()
                query_st = query.clone().requires_grad_(True)
                key_st = key.clone().requires_grad_(True)
                value_st = value.clone().requires_grad_(True)
                topk_indices_st = topk_indices.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(query_st, key_st, value_st, topk_indices_st, 0.0, 0, 0, 0, atten_mask=None, actual_seq_qlen=None, actual_seq_kvlen=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if query.grad is not None and query_st.grad is not None:
                    self.assertEqual(query_st.grad.cpu(), query.grad.cpu(), atol=1e-3, rtol=1e-3)
                if key.grad is not None and key_st.grad is not None:
                    self.assertEqual(key_st.grad.cpu(), key.grad.cpu(), atol=1e-3, rtol=1e-3)
                if value.grad is not None and value_st.grad is not None:
                    self.assertEqual(value_st.grad.cpu(), value.grad.cpu(), atol=1e-3, rtol=1e-3)
                if topk_indices.grad is not None and topk_indices_st.grad is not None:
                    self.assertEqual(topk_indices_st.grad.cpu(), topk_indices.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_nsa_select_attention_grad_fwd(self):
        """[graph_capture] npu::npu_nsa_select_attention_grad"""
        op_name = "npu::npu_nsa_select_attention_grad"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_nsa_select_attention_grad")

            for trial in range(3):
                grad = torch.randn([4, 16], dtype=torch.float16, device="npu")
                query = torch.randn([4, 16], dtype=torch.float16, device="npu")
                key = torch.randn([4, 16], dtype=torch.float16, device="npu")
                value = torch.randn([4, 16], dtype=torch.float16, device="npu")
                attention_out = torch.randn([4, 16], dtype=torch.float16, device="npu")
                softmax_max = torch.randn([4, 16], dtype=torch.float16, device="npu")
                softmax_sum = torch.randn([4, 16], dtype=torch.float16, device="npu")
                topk_indices = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(grad, query, key, value, attention_out, softmax_max, softmax_sum, topk_indices, 0.0, 0, 0, 0, atten_mask=None, actual_seq_qlen=None, actual_seq_kvlen=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(grad, query, key, value, attention_out, softmax_max, softmax_sum, topk_indices, 0.0, 0, 0, 0, atten_mask=None, actual_seq_qlen=None, actual_seq_kvlen=None)
                torch.npu.synchronize()
                grad_st = grad.clone()
                query_st = query.clone()
                key_st = key.clone()
                value_st = value.clone()
                attention_out_st = attention_out.clone()
                softmax_max_st = softmax_max.clone()
                softmax_sum_st = softmax_sum.clone()
                topk_indices_st = topk_indices.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(grad_st, query_st, key_st, value_st, attention_out_st, softmax_max_st, softmax_sum_st, topk_indices_st, 0.0, 0, 0, 0, atten_mask=None, actual_seq_qlen=None, actual_seq_kvlen=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_nsa_select_attention_infer_fwd(self):
        """[graph_capture] npu::npu_nsa_select_attention_infer"""
        op_name = "npu::npu_nsa_select_attention_infer"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_nsa_select_attention_infer")

            for trial in range(3):
                query = torch.randn([4, 16], dtype=torch.float16, device="npu")
                key = torch.randn([4, 16], dtype=torch.float16, device="npu")
                value = torch.randn([4, 16], dtype=torch.float16, device="npu")
                topk_indices = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(query, key, value, topk_indices, 0.0, 0, 0, 0, 0, 0, layout='BSND', atten_mask=None, block_table=None, actual_seq_qlen=None, actual_seq_kvlen=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(query, key, value, topk_indices, 0.0, 0, 0, 0, 0, 0, layout='BSND', atten_mask=None, block_table=None, actual_seq_qlen=None, actual_seq_kvlen=None)
                torch.npu.synchronize()
                query_st = query.clone()
                key_st = key.clone()
                value_st = value.clone()
                topk_indices_st = topk_indices.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(query_st, key_st, value_st, topk_indices_st, 0.0, 0, 0, 0, 0, 0, layout='BSND', atten_mask=None, block_table=None, actual_seq_qlen=None, actual_seq_kvlen=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_top_k_top_p_fwd(self):
        """[graph_capture] npu::npu_top_k_top_p"""
        op_name = "npu::npu_top_k_top_p"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_top_k_top_p")

            for trial in range(3):
                logits = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(logits, None, None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(logits, None, None)
                torch.npu.synchronize()
                logits_st = logits.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(logits_st, None, None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_moe_token_permute_fwd_bwd(self):
        """[graph_capture_bwd] npu::npu_moe_token_permute"""
        op_name = "npu::npu_moe_token_permute"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_moe_token_permute")

            for trial in range(3):
                tokens = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                indices = torch.randint(0, 10, [4, 16], dtype=torch.int64, device="npu")
                out_e = op_fn(tokens, indices, None, False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(tokens, indices, None, False)
                torch.npu.synchronize()
                tokens_st = tokens.clone().requires_grad_(True)
                indices_st = indices.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(tokens_st, indices_st, None, False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if tokens.grad is not None and tokens_st.grad is not None:
                    self.assertEqual(tokens_st.grad.cpu(), tokens.grad.cpu(), atol=1e-3, rtol=1e-3)
                if indices.grad is not None and indices_st.grad is not None:
                    self.assertEqual(indices_st.grad.cpu(), indices.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_moe_token_permute_grad_fwd(self):
        """[graph_capture] npu::npu_moe_token_permute_grad"""
        op_name = "npu::npu_moe_token_permute_grad"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_moe_token_permute_grad")

            for trial in range(3):
                tokens = torch.randn([4, 16], dtype=torch.float16, device="npu")
                grad_permuted_tokens = torch.randn([4, 16], dtype=torch.float16, device="npu")
                indices = torch.randint(0, 10, [4, 16], dtype=torch.int64, device="npu")
                sorted_indices = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(tokens, grad_permuted_tokens, indices, sorted_indices, False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(tokens, grad_permuted_tokens, indices, sorted_indices, False)
                torch.npu.synchronize()
                tokens_st = tokens.clone()
                grad_permuted_tokens_st = grad_permuted_tokens.clone()
                indices_st = indices.clone()
                sorted_indices_st = sorted_indices.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(tokens_st, grad_permuted_tokens_st, indices_st, sorted_indices_st, False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_moe_token_unpermute_fwd_bwd(self):
        """[graph_capture_bwd] npu::npu_moe_token_unpermute"""
        op_name = "npu::npu_moe_token_unpermute"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_moe_token_unpermute")

            for trial in range(3):
                permuted_tokens = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                sorted_indices = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(permuted_tokens, sorted_indices, None, False, None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(permuted_tokens, sorted_indices, None, False, None)
                torch.npu.synchronize()
                permuted_tokens_st = permuted_tokens.clone().requires_grad_(True)
                sorted_indices_st = sorted_indices.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(permuted_tokens_st, sorted_indices_st, None, False, None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if permuted_tokens.grad is not None and permuted_tokens_st.grad is not None:
                    self.assertEqual(permuted_tokens_st.grad.cpu(), permuted_tokens.grad.cpu(), atol=1e-3, rtol=1e-3)
                if sorted_indices.grad is not None and sorted_indices_st.grad is not None:
                    self.assertEqual(sorted_indices_st.grad.cpu(), sorted_indices.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_sparse_flash_attention_fwd_bwd(self):
        """[graph_capture_bwd] npu::npu_sparse_flash_attention"""
        op_name = "npu::npu_sparse_flash_attention"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_sparse_flash_attention")

            for trial in range(3):
                query = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                key = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                value = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                sparse_indices = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(query, key, value, sparse_indices, 0.0, block_table=None, actual_seq_lengths_query=None, actual_seq_lengths_kv=None, query_rope=None, key_rope=None, sparse_block_size=1, layout_query="BSND", layout_kv="BSND", sparse_mode=3, pre_tokens=9223372036854775807, next_tokens=9223372036854775807, attention_mode=0, return_softmax_lse=False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(query, key, value, sparse_indices, 0.0, block_table=None, actual_seq_lengths_query=None, actual_seq_lengths_kv=None, query_rope=None, key_rope=None, sparse_block_size=1, layout_query="BSND", layout_kv="BSND", sparse_mode=3, pre_tokens=9223372036854775807, next_tokens=9223372036854775807, attention_mode=0, return_softmax_lse=False)
                torch.npu.synchronize()
                query_st = query.clone().requires_grad_(True)
                key_st = key.clone().requires_grad_(True)
                value_st = value.clone().requires_grad_(True)
                sparse_indices_st = sparse_indices.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(query_st, key_st, value_st, sparse_indices_st, 0.0, block_table=None, actual_seq_lengths_query=None, actual_seq_lengths_kv=None, query_rope=None, key_rope=None, sparse_block_size=1, layout_query="BSND", layout_kv="BSND", sparse_mode=3, pre_tokens=9223372036854775807, next_tokens=9223372036854775807, attention_mode=0, return_softmax_lse=False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if query.grad is not None and query_st.grad is not None:
                    self.assertEqual(query_st.grad.cpu(), query.grad.cpu(), atol=1e-3, rtol=1e-3)
                if key.grad is not None and key_st.grad is not None:
                    self.assertEqual(key_st.grad.cpu(), key.grad.cpu(), atol=1e-3, rtol=1e-3)
                if value.grad is not None and value_st.grad is not None:
                    self.assertEqual(value_st.grad.cpu(), value.grad.cpu(), atol=1e-3, rtol=1e-3)
                if sparse_indices.grad is not None and sparse_indices_st.grad is not None:
                    self.assertEqual(sparse_indices_st.grad.cpu(), sparse_indices.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_sparse_flash_attention_grad_fwd(self):
        """[graph_capture] npu::npu_sparse_flash_attention_grad"""
        op_name = "npu::npu_sparse_flash_attention_grad"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_sparse_flash_attention_grad")

            for trial in range(3):
                query = torch.randn([4, 16], dtype=torch.float16, device="npu")
                key = torch.randn([4, 16], dtype=torch.float16, device="npu")
                value = torch.randn([4, 16], dtype=torch.float16, device="npu")
                sparse_indices = torch.randn([4, 16], dtype=torch.float16, device="npu")
                d_out = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out = torch.randn([4, 16], dtype=torch.float16, device="npu")
                softmax_max = torch.randn([4, 16], dtype=torch.float16, device="npu")
                softmax_sum = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(query, key, value, sparse_indices, d_out, out, softmax_max, softmax_sum, 0.0, 0, None, None, None, None, "BSND", 3, 9223372036854775807, 9223372036854775807, 0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(query, key, value, sparse_indices, d_out, out, softmax_max, softmax_sum, 0.0, 0, None, None, None, None, "BSND", 3, 9223372036854775807, 9223372036854775807, 0)
                torch.npu.synchronize()
                query_st = query.clone()
                key_st = key.clone()
                value_st = value.clone()
                sparse_indices_st = sparse_indices.clone()
                d_out_st = d_out.clone()
                out_st = out.clone()
                softmax_max_st = softmax_max.clone()
                softmax_sum_st = softmax_sum.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(query_st, key_st, value_st, sparse_indices_st, d_out_st, out_st, softmax_max_st, softmax_sum_st, 0.0, 0, None, None, None, None, "BSND", 3, 9223372036854775807, 9223372036854775807, 0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_sparse_lightning_indexer_grad_kl_loss_fwd(self):
        """[graph_capture] npu::npu_sparse_lightning_indexer_grad_kl_loss"""
        op_name = "npu::npu_sparse_lightning_indexer_grad_kl_loss"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_sparse_lightning_indexer_grad_kl_loss")

            for trial in range(3):
                query = torch.randn([4, 16], dtype=torch.float16, device="npu")
                key = torch.randn([4, 16], dtype=torch.float16, device="npu")
                query_index = torch.randn([4, 16], dtype=torch.float16, device="npu")
                key_index = torch.randn([4, 16], dtype=torch.float16, device="npu")
                weights = torch.randn([4, 16], dtype=torch.float16, device="npu")
                sparse_indices = torch.randn([4, 16], dtype=torch.float16, device="npu")
                softmax_max = torch.randn([4, 16], dtype=torch.float16, device="npu")
                softmax_sum = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(query, key, query_index, key_index, weights, sparse_indices, softmax_max, softmax_sum, 0.0, query_rope=None, key_rope=None, actual_seq_qlen=None, actual_seq_klen=None, layout='BSND', sparse_mode=3, pre_tokens=9223372036854775807, next_tokens=9223372036854775807)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(query, key, query_index, key_index, weights, sparse_indices, softmax_max, softmax_sum, 0.0, query_rope=None, key_rope=None, actual_seq_qlen=None, actual_seq_klen=None, layout='BSND', sparse_mode=3, pre_tokens=9223372036854775807, next_tokens=9223372036854775807)
                torch.npu.synchronize()
                query_st = query.clone()
                key_st = key.clone()
                query_index_st = query_index.clone()
                key_index_st = key_index.clone()
                weights_st = weights.clone()
                sparse_indices_st = sparse_indices.clone()
                softmax_max_st = softmax_max.clone()
                softmax_sum_st = softmax_sum.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(query_st, key_st, query_index_st, key_index_st, weights_st, sparse_indices_st, softmax_max_st, softmax_sum_st, 0.0, query_rope=None, key_rope=None, actual_seq_qlen=None, actual_seq_klen=None, layout='BSND', sparse_mode=3, pre_tokens=9223372036854775807, next_tokens=9223372036854775807)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_moe_token_unpermute_grad_fwd(self):
        """[graph_capture] npu::npu_moe_token_unpermute_grad"""
        op_name = "npu::npu_moe_token_unpermute_grad"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_moe_token_unpermute_grad")

            for trial in range(3):
                permuted_tokens = torch.randn([4, 16], dtype=torch.float16, device="npu")
                grad_unpermuted_tokens = torch.randn([4, 16], dtype=torch.float16, device="npu")
                sorted_indices = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(permuted_tokens, grad_unpermuted_tokens, sorted_indices, None, False, None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(permuted_tokens, grad_unpermuted_tokens, sorted_indices, None, False, None)
                torch.npu.synchronize()
                permuted_tokens_st = permuted_tokens.clone()
                grad_unpermuted_tokens_st = grad_unpermuted_tokens.clone()
                sorted_indices_st = sorted_indices.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(permuted_tokens_st, grad_unpermuted_tokens_st, sorted_indices_st, None, False, None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_moe_token_unpermute_with_routing_map_fwd(self):
        """[graph_capture] npu::npu_moe_token_unpermute_with_routing_map"""
        op_name = "npu::npu_moe_token_unpermute_with_routing_map"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_moe_token_unpermute_with_routing_map")

            for trial in range(3):
                permuted_tokens = torch.randn([4, 16], dtype=torch.float16, device="npu")
                sorted_indices = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(permuted_tokens, sorted_indices, [0], probs=None, routing_map=None, drop_and_pad=False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(permuted_tokens, sorted_indices, [0], probs=None, routing_map=None, drop_and_pad=False)
                torch.npu.synchronize()
                permuted_tokens_st = permuted_tokens.clone()
                sorted_indices_st = sorted_indices.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(permuted_tokens_st, sorted_indices_st, [0], probs=None, routing_map=None, drop_and_pad=False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu__npu_moe_token_unpermute_with_routing_map_fwd_bwd(self):
        """[graph_capture_bwd] npu::_npu_moe_token_unpermute_with_routing_map"""
        op_name = "npu::_npu_moe_token_unpermute_with_routing_map"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("_npu_moe_token_unpermute_with_routing_map")

            for trial in range(3):
                permuted_tokens = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                sorted_indices = torch.randn([4, 16], dtype=torch.float16, device="npu", requires_grad=True)
                out_e = op_fn(permuted_tokens, sorted_indices, [0], probs=None, routing_map=None, drop_and_pad=False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(permuted_tokens, sorted_indices, [0], probs=None, routing_map=None, drop_and_pad=False)
                torch.npu.synchronize()
                permuted_tokens_st = permuted_tokens.clone().requires_grad_(True)
                sorted_indices_st = sorted_indices.clone().requires_grad_(True)
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(permuted_tokens_st, sorted_indices_st, [0], probs=None, routing_map=None, drop_and_pad=False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

                # Backward comparison
                grad_out = torch.ones_like(out_e, device="npu")
                out_e.backward(grad_out.clone())
                out_st.backward(grad_out.clone())
                if permuted_tokens.grad is not None and permuted_tokens_st.grad is not None:
                    self.assertEqual(permuted_tokens_st.grad.cpu(), permuted_tokens.grad.cpu(), atol=1e-3, rtol=1e-3)
                if sorted_indices.grad is not None and sorted_indices_st.grad is not None:
                    self.assertEqual(sorted_indices_st.grad.cpu(), sorted_indices.grad.cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture_bwd", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture_bwd", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_moe_token_unpermute_with_routing_map_grad_fwd(self):
        """[graph_capture] npu::npu_moe_token_unpermute_with_routing_map_grad"""
        op_name = "npu::npu_moe_token_unpermute_with_routing_map_grad"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_moe_token_unpermute_with_routing_map_grad")

            for trial in range(3):
                unpermuted_tokens_grad = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_index = torch.randn([4, 16], dtype=torch.float16, device="npu")
                permuted_token_id = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(unpermuted_tokens_grad, out_index, permuted_token_id, None, None, None, False, [0])
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(unpermuted_tokens_grad, out_index, permuted_token_id, None, None, None, False, [0])
                torch.npu.synchronize()
                unpermuted_tokens_grad_st = unpermuted_tokens_grad.clone()
                out_index_st = out_index.clone()
                permuted_token_id_st = permuted_token_id.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(unpermuted_tokens_grad_st, out_index_st, permuted_token_id_st, None, None, None, False, [0])
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_dynamic_block_quant_fwd(self):
        """[graph_capture] npu::npu_dynamic_block_quant"""
        op_name = "npu::npu_dynamic_block_quant"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_dynamic_block_quant")

            for trial in range(3):
                x = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(x, min_scale=0.0, round_mode="rint", dst_type=1, row_block_size=1, col_block_size=128)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x, min_scale=0.0, round_mode="rint", dst_type=1, row_block_size=1, col_block_size=128)
                torch.npu.synchronize()
                x_st = x.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x_st, min_scale=0.0, round_mode="rint", dst_type=1, row_block_size=1, col_block_size=128)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_grouped_dynamic_block_quant_fwd(self):
        """[graph_capture] npu::npu_grouped_dynamic_block_quant"""
        op_name = "npu::npu_grouped_dynamic_block_quant"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_grouped_dynamic_block_quant")

            for trial in range(3):
                x = torch.randn([4, 16], dtype=torch.float16, device="npu")
                group_list = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(x, group_list, min_scale=0.0, round_mode="rint", dst_type=291, row_block_size=1, col_block_size=128, group_list_type=0)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(x, group_list, min_scale=0.0, round_mode="rint", dst_type=291, row_block_size=1, col_block_size=128, group_list_type=0)
                torch.npu.synchronize()
                x_st = x.clone()
                group_list_st = group_list.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(x_st, group_list_st, min_scale=0.0, round_mode="rint", dst_type=291, row_block_size=1, col_block_size=128, group_list_type=0)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_recurrent_gated_delta_rule_fwd(self):
        """[graph_capture] npu::npu_recurrent_gated_delta_rule"""
        op_name = "npu::npu_recurrent_gated_delta_rule"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_recurrent_gated_delta_rule")

            for trial in range(3):
                query = torch.randn([4, 16], dtype=torch.float16, device="npu")
                key = torch.randn([4, 16], dtype=torch.float16, device="npu")
                value = torch.randn([4, 16], dtype=torch.float16, device="npu")
                state = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(query, key, value, state, beta=None, scale=None, actual_seq_lengths=None, ssm_state_indices=None, num_accepted_tokens=None, g=None, gk=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(query, key, value, state, beta=None, scale=None, actual_seq_lengths=None, ssm_state_indices=None, num_accepted_tokens=None, g=None, gk=None)
                torch.npu.synchronize()
                query_st = query.clone()
                key_st = key.clone()
                value_st = value.clone()
                state_st = state.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(query_st, key_st, value_st, state_st, beta=None, scale=None, actual_seq_lengths=None, ssm_state_indices=None, num_accepted_tokens=None, g=None, gk=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_recurrent_gated_delta_rule_functional_fwd(self):
        """[graph_capture] npu::npu_recurrent_gated_delta_rule_functional"""
        op_name = "npu::npu_recurrent_gated_delta_rule_functional"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_recurrent_gated_delta_rule_functional")

            for trial in range(3):
                query = torch.randn([4, 16], dtype=torch.float16, device="npu")
                key = torch.randn([4, 16], dtype=torch.float16, device="npu")
                value = torch.randn([4, 16], dtype=torch.float16, device="npu")
                state = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(query, key, value, state, beta=None, scale=None, actual_seq_lengths=None, ssm_state_indices=None, num_accepted_tokens=None, g=None, gk=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(query, key, value, state, beta=None, scale=None, actual_seq_lengths=None, ssm_state_indices=None, num_accepted_tokens=None, g=None, gk=None)
                torch.npu.synchronize()
                query_st = query.clone()
                key_st = key.clone()
                value_st = value.clone()
                state_st = state.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(query_st, key_st, value_st, state_st, beta=None, scale=None, actual_seq_lengths=None, ssm_state_indices=None, num_accepted_tokens=None, g=None, gk=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_fused_linear_online_max_sum_fwd(self):
        """[graph_capture] npu::fused_linear_online_max_sum"""
        op_name = "npu::fused_linear_online_max_sum"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("fused_linear_online_max_sum")

            for trial in range(3):
                t_input = torch.randn([4, 16], dtype=torch.float16, device="npu")
                weight = torch.randn([32, 16], dtype=torch.float16, device="npu")
                target = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_input, weight, target, 0, 0, False)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_input, weight, target, 0, 0, False)
                torch.npu.synchronize()
                t_input_st = t_input.clone()
                weight_st = weight.clone()
                target_st = target.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_input_st, weight_st, target_st, 0, 0, False)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_fused_cross_entropy_loss_with_max_sum_fwd(self):
        """[graph_capture] npu::fused_cross_entropy_loss_with_max_sum"""
        op_name = "npu::fused_cross_entropy_loss_with_max_sum"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("fused_cross_entropy_loss_with_max_sum")

            for trial in range(3):
                logits_max = torch.randn([4, 16], dtype=torch.float16, device="npu")
                sum_exp_logits = torch.randn([4, 16], dtype=torch.float16, device="npu")
                predicted_logits = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(logits_max, sum_exp_logits, predicted_logits, label_smoothing=0.0, input=None, weight=None, vocab_parallel_logits=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(logits_max, sum_exp_logits, predicted_logits, label_smoothing=0.0, input=None, weight=None, vocab_parallel_logits=None)
                torch.npu.synchronize()
                logits_max_st = logits_max.clone()
                sum_exp_logits_st = sum_exp_logits.clone()
                predicted_logits_st = predicted_logits.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(logits_max_st, sum_exp_logits_st, predicted_logits_st, label_smoothing=0.0, input=None, weight=None, vocab_parallel_logits=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_fused_linear_cross_entropy_loss_with_max_sum_grad_fwd(self):
        """[graph_capture] npu::fused_linear_cross_entropy_loss_with_max_sum_grad"""
        op_name = "npu::fused_linear_cross_entropy_loss_with_max_sum_grad"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("fused_linear_cross_entropy_loss_with_max_sum_grad")

            for trial in range(3):
                grad = torch.randn([4, 16], dtype=torch.float16, device="npu")
                t_input = torch.randn([4, 16], dtype=torch.float16, device="npu")
                weight = torch.randn([32, 16], dtype=torch.float16, device="npu")
                target_mask = torch.randn([4, 16], dtype=torch.float16, device="npu")
                masked_target = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(grad, t_input, weight, target_mask, masked_target, 0.0, None, None, None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(grad, t_input, weight, target_mask, masked_target, 0.0, None, None, None)
                torch.npu.synchronize()
                grad_st = grad.clone()
                t_input_st = t_input.clone()
                weight_st = weight.clone()
                target_mask_st = target_mask.clone()
                masked_target_st = masked_target.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(grad_st, t_input_st, weight_st, target_mask_st, masked_target_st, 0.0, None, None, None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_dense_lightning_indexer_softmax_lse_fwd(self):
        """[graph_capture] npu::npu_dense_lightning_indexer_softmax_lse"""
        op_name = "npu::npu_dense_lightning_indexer_softmax_lse"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_dense_lightning_indexer_softmax_lse")

            for trial in range(3):
                query_index = torch.randn([4, 16], dtype=torch.float16, device="npu")
                key_index = torch.randn([4, 16], dtype=torch.float16, device="npu")
                weights = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(query_index, key_index, weights, actual_seq_qlen=None, actual_seq_klen=None, layout='BSND', sparse_mode=3, pre_tokens=9223372036854775807, next_tokens=9223372036854775807)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(query_index, key_index, weights, actual_seq_qlen=None, actual_seq_klen=None, layout='BSND', sparse_mode=3, pre_tokens=9223372036854775807, next_tokens=9223372036854775807)
                torch.npu.synchronize()
                query_index_st = query_index.clone()
                key_index_st = key_index.clone()
                weights_st = weights.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(query_index_st, key_index_st, weights_st, actual_seq_qlen=None, actual_seq_klen=None, layout='BSND', sparse_mode=3, pre_tokens=9223372036854775807, next_tokens=9223372036854775807)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_dense_lightning_indexer_grad_kl_loss_fwd(self):
        """[graph_capture] npu::npu_dense_lightning_indexer_grad_kl_loss"""
        op_name = "npu::npu_dense_lightning_indexer_grad_kl_loss"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_dense_lightning_indexer_grad_kl_loss")

            for trial in range(3):
                query = torch.randn([4, 16], dtype=torch.float16, device="npu")
                key = torch.randn([4, 16], dtype=torch.float16, device="npu")
                query_index = torch.randn([4, 16], dtype=torch.float16, device="npu")
                key_index = torch.randn([4, 16], dtype=torch.float16, device="npu")
                weights = torch.randn([4, 16], dtype=torch.float16, device="npu")
                softmax_max = torch.randn([4, 16], dtype=torch.float16, device="npu")
                softmax_sum = torch.randn([4, 16], dtype=torch.float16, device="npu")
                softmax_max_index = torch.randn([4, 16], dtype=torch.float16, device="npu")
                softmax_sum_index = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(query, key, query_index, key_index, weights, softmax_max, softmax_sum, softmax_max_index, softmax_sum_index, 1, query_rope=None, key_rope=None, actual_seq_qlen=None, actual_seq_klen=None, layout='BSND', sparse_mode=3, pre_tokens=9223372036854775807, next_tokens=9223372036854775807)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(query, key, query_index, key_index, weights, softmax_max, softmax_sum, softmax_max_index, softmax_sum_index, 1, query_rope=None, key_rope=None, actual_seq_qlen=None, actual_seq_klen=None, layout='BSND', sparse_mode=3, pre_tokens=9223372036854775807, next_tokens=9223372036854775807)
                torch.npu.synchronize()
                query_st = query.clone()
                key_st = key.clone()
                query_index_st = query_index.clone()
                key_index_st = key_index.clone()
                weights_st = weights.clone()
                softmax_max_st = softmax_max.clone()
                softmax_sum_st = softmax_sum.clone()
                softmax_max_index_st = softmax_max_index.clone()
                softmax_sum_index_st = softmax_sum_index.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(query_st, key_st, query_index_st, key_index_st, weights_st, softmax_max_st, softmax_sum_st, softmax_max_index_st, softmax_sum_index_st, 1, query_rope=None, key_rope=None, actual_seq_qlen=None, actual_seq_klen=None, layout='BSND', sparse_mode=3, pre_tokens=9223372036854775807, next_tokens=9223372036854775807)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_add_quant_gmm_fwd(self):
        """[graph_capture] npu::npu_add_quant_gmm"""
        op_name = "npu::npu_add_quant_gmm"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_add_quant_gmm")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                x1 = torch.randn([4, 16], dtype=torch.float16, device="npu")
                x2 = torch.randn([4, 16], dtype=torch.float16, device="npu")
                x2_scale = torch.randn([4, 16], dtype=torch.float16, device="npu")
                group_list = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, x1, x2, x2_scale, group_list, x1_scale=None, group_list_type=0, group_sizes=None, x1_dtype=None, x2_dtype=None, x1_scale_dtype=None, x2_scale_dtype=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, x1, x2, x2_scale, group_list, x1_scale=None, group_list_type=0, group_sizes=None, x1_dtype=None, x2_dtype=None, x1_scale_dtype=None, x2_scale_dtype=None)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                x1_st = x1.clone()
                x2_st = x2.clone()
                x2_scale_st = x2_scale.clone()
                group_list_st = group_list.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, x1_st, x2_st, x2_scale_st, group_list_st, x1_scale=None, group_list_type=0, group_sizes=None, x1_dtype=None, x2_dtype=None, x1_scale_dtype=None, x2_scale_dtype=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()

    def test_aclgraph_npu_npu_add_quant_matmul_fwd(self):
        """[graph_capture] npu::npu_add_quant_matmul"""
        op_name = "npu::npu_add_quant_matmul"
        g = None
        try:
            torch.npu.set_device(0)
            op_fn = _npu_op("npu_add_quant_matmul")

            for trial in range(3):
                t_self = torch.randn([4, 16], dtype=torch.float16, device="npu")
                x1 = torch.randn([4, 16], dtype=torch.float16, device="npu")
                x2 = torch.randn([4, 16], dtype=torch.float16, device="npu")
                x2_scale = torch.randn([4, 16], dtype=torch.float16, device="npu")
                out_e = op_fn(t_self, x1, x2, x2_scale, x1_scale=None, group_sizes=None, x1_dtype=None, x2_dtype=None, x1_scale_dtype=None, x2_scale_dtype=None)
                s = torch.npu.Stream()
                with torch.npu.stream(s):
                    for _ in range(3):
                        _ = op_fn(t_self, x1, x2, x2_scale, x1_scale=None, group_sizes=None, x1_dtype=None, x2_dtype=None, x1_scale_dtype=None, x2_scale_dtype=None)
                torch.npu.synchronize()
                t_self_st = t_self.clone()
                x1_st = x1.clone()
                x2_st = x2.clone()
                x2_scale_st = x2_scale.clone()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g):
                    out_st = op_fn(t_self_st, x1_st, x2_st, x2_scale_st, x1_scale=None, group_sizes=None, x1_dtype=None, x2_dtype=None, x1_scale_dtype=None, x2_scale_dtype=None)
                g.replay()
                self.assertEqual(out_st.detach().cpu(), out_e.detach().cpu(), atol=1e-3, rtol=1e-3)

            _report.record(op_name, "custom", "graph_capture", "PASS")
        except Exception as e:
            _report.record(op_name, "custom", "graph_capture", "FAIL", traceback.format_exc())
            raise
        finally:
            # 资源清理：释放 graph 对象和缓存，防止显存泄漏
            if g is not None:
                del g
            gc.collect()
            torch.npu.empty_cache()


if __name__ == "__main__":
    run_tests()
