import torch
import torch_npu
from torch_npu.testing.common_utils import SupportedDevices
from torch_npu.testing.testcase import TestCase, run_tests


class TestFA3ForwardAclgraphUpdate(TestCase):

    @staticmethod
    def _to_cumsum(seq_lens):
        return torch.cumsum(torch.tensor(seq_lens, dtype=torch.int64), dim=0)

    @SupportedDevices(["Ascend910B", "Ascend910_93"])
    def test_fa3_forward_update(self):
        torch.npu.set_device(0)
        N, D = 8, 128
        scale = 1.0 / D
        # TND constraint: sum(seq_qlen_old) == sum(seq_qlen_new) == T
        seq_qlen_old = [128, 128]
        seq_qlen_new = [64, 192]
        seq_kvlen_old = [128, 128]
        seq_kvlen_new = [192, 64]
        T = sum(seq_qlen_old)

        query = torch.randn(T, N, D, dtype=torch.float16, device="npu")
        key = torch.randn(T, N, D, dtype=torch.float16, device="npu")
        value = torch.randn(T, N, D, dtype=torch.float16, device="npu")
        qlen_old = self._to_cumsum(seq_qlen_old)
        kvlen_old = self._to_cumsum(seq_kvlen_old)
        qlen_new = self._to_cumsum(seq_qlen_new)
        kvlen_new = self._to_cumsum(seq_kvlen_new)

        res_src = torch_npu.npu_fusion_attention_v3(
            query, key, value, head_num=N, input_layout="TND",
            keep_prob=1.0, scale=scale,
            actual_seq_qlen=qlen_new, actual_seq_kvlen=kvlen_new)

        g = torch.npu.NPUGraph()
        event = torch.npu.ExternalEvent()
        update_stream = torch.npu.Stream()
        handle = None

        workspace = torch_npu._npu_fusion_attention_v3_get_max_workspace(
            query, key, value, head_num=N, input_layout="TND",
            keep_prob=1.0, scale=scale,
            actual_seq_qlen=qlen_old, actual_seq_kvlen=kvlen_old)

        attention_score, softmax_max, softmax_sum = (
            torch_npu._npu_fusion_attention_v3_infer_output(
                query, key, value, head_num=N, input_layout="TND"))
        print(f"attention_score:{attention_score.shape}, {attention_score}")

        softmax_out = torch.empty_like(softmax_max)
        seed = torch.empty(1, dtype=torch.int64, device="npu")
        offset = torch.empty(1, dtype=torch.int64, device="npu")

        with torch.npu.graph(g):
            stream = torch.npu.current_stream()
            event.wait(stream)
            event.reset(stream)
            torch.npu.graph_task_group_begin(stream)
            torch_npu.npu_fusion_attention_v3.out(
                query, key, value, head_num=N, input_layout="TND",
                keep_prob=1.0, scale=scale,
                actual_seq_qlen=qlen_old, actual_seq_kvlen=kvlen_old,
                workspace=workspace,
                out=[attention_score, softmax_max, softmax_sum, softmax_out, seed, offset])
            handle = torch.npu.graph_task_group_end(stream)

        with torch.npu.stream(update_stream):
            torch.npu.graph_task_update_begin(update_stream, handle)
            torch_npu.npu_fusion_attention_v3.out(
                query, key, value, head_num=N, input_layout="TND",
                keep_prob=1.0, scale=scale,
                actual_seq_qlen=qlen_new, actual_seq_kvlen=kvlen_new,
                workspace=workspace,
                out=[attention_score, softmax_max, softmax_sum, softmax_out, seed, offset])
            torch.npu.graph_task_update_end(update_stream)
            event.record(update_stream)

        g.replay()
        print(f"attention_score:{attention_score.shape}, {attention_score}")
        print(f"res_src[0]:{res_src[0]. shape}, {res_src[0]}")
        self.assertEqual(attention_score.cpu(), res_src[0].cpu())

    @SupportedDevices(["Ascend910B", "Ascend910_93"])
    def test_fa3_forward_update_with_auto_dispatch_capture(self):
        torch.npu.set_device(0)
        N, D = 8, 128
        scale = 1.0 / D
        seq_qlen_old = [128, 128]
        seq_qlen_new = [64, 192]
        seq_kvlen_old = [128, 128]
        seq_kvlen_new = [192, 64]
        T = sum(seq_qlen_old)

        query = torch.randn(T, N, D, dtype=torch.float16, device="npu")
        key = torch.randn(T, N, D, dtype=torch.float16, device="npu")
        value = torch.randn(T, N, D, dtype=torch.float16, device="npu")
        qlen_old = self._to_cumsum(seq_qlen_old)
        kvlen_old = self._to_cumsum(seq_kvlen_old)
        qlen_new = self._to_cumsum(seq_qlen_new)
        kvlen_new = self._to_cumsum(seq_kvlen_new)

        res_src = torch_npu.npu_fusion_attention_v3(
            query, key, value, head_num=N, input_layout="TND",
            keep_prob=1.0, scale=scale,
            actual_seq_qlen=qlen_new, actual_seq_kvlen=kvlen_new)

        workspace = torch_npu._npu_fusion_attention_v3_get_max_workspace(
            query, key, value, head_num=N, input_layout="TND",
            keep_prob=1.0, scale=scale,
            actual_seq_qlen=qlen_old, actual_seq_kvlen=kvlen_old)

        attention_score = torch.empty(T, N, D, dtype=torch.float16, device="npu")
        softmax_max = torch.empty(T, N, 8, dtype=torch.float32, device="npu")
        softmax_sum = torch.empty(T, N, 8, dtype=torch.float32, device="npu")
        softmax_out = torch.empty_like(softmax_max)
        seed = torch.empty(1, dtype=torch.int64, device="npu")
        offset = torch.empty(1, dtype=torch.int64, device="npu")

        g = torch.npu.NPUGraph()
        with torch.npu.graph(g, auto_dispatch_capture=True):
            torch_npu.npu_fusion_attention_v3.out(
                query, key, value, head_num=N, input_layout="TND",
                keep_prob=1.0, scale=scale,
                actual_seq_qlen=qlen_old, actual_seq_kvlen=kvlen_old,
                workspace=workspace,
                out=[attention_score, softmax_max, softmax_sum, softmax_out, seed, offset])

        g.update(cpu_update_input=[{
            "actual_seq_qlen": qlen_new,
            "actual_seq_kvlen": kvlen_new,
        }])
        g.replay()
        self.assertEqual(attention_score.cpu(), res_src[0].cpu())

    @SupportedDevices(["Ascend910B", "Ascend910_93"])
    def test_fa3_forward_update_with_non_out_and_auto_dispatch_capture(self):
        torch.npu.set_device(0)
        N, D = 8, 128
        scale = 1.0 / D
        seq_qlen_old = [128, 128]
        seq_qlen_new = [64, 192]
        seq_kvlen_old = [128, 128]
        seq_kvlen_new = [192, 64]
        T = sum(seq_qlen_old)

        query = torch.randn(T, N, D, dtype=torch.float16, device="npu")
        key = torch.randn(T, N, D, dtype=torch.float16, device="npu")
        value = torch.randn(T, N, D, dtype=torch.float16, device="npu")
        qlen_old = self._to_cumsum(seq_qlen_old)
        kvlen_old = self._to_cumsum(seq_kvlen_old)
        qlen_new = self._to_cumsum(seq_qlen_new)
        kvlen_new = self._to_cumsum(seq_kvlen_new)

        res_src = torch_npu.npu_fusion_attention_v3(
            query, key, value, head_num=N, input_layout="TND",
            keep_prob=1.0, scale=scale,
            actual_seq_qlen=qlen_new, actual_seq_kvlen=kvlen_new)

        g = torch.npu.NPUGraph()
        attention_score = None
        with torch.npu.graph(g, auto_dispatch_capture=True):
            attention_score, softmax_max, softmax_sum, softmax_out, seed, offset = (
                torch_npu.npu_fusion_attention_v3(
                    query, key, value, head_num=N, input_layout="TND",
                    keep_prob=1.0, scale=scale,
                    actual_seq_qlen=qlen_old, actual_seq_kvlen=kvlen_old))

        g.update(cpu_update_input=[{
            "actual_seq_qlen": qlen_new,
            "actual_seq_kvlen": kvlen_new,
        }])
        g.replay()
        self.assertEqual(attention_score.cpu(), res_src[0].cpu())

    @SupportedDevices(["Ascend910B", "Ascend910_93"])
    def test_fa3_forward_update_no_reset(self):
        torch.npu.set_device(0)
        N, D = 8, 128
        scale = 1.0 / D
        seq_qlen_old = [128, 128]
        seq_qlen_new = [64, 192]
        seq_kvlen_old = [128, 128]
        seq_kvlen_new = [192, 64]
        T = sum(seq_qlen_old)

        query = torch.randn(T, N, D, dtype=torch.float16, device="npu")
        key = torch.randn(T, N, D, dtype=torch.float16, device="npu")
        value = torch.randn(T, N, D, dtype=torch.float16, device="npu")
        qlen_old = self._to_cumsum(seq_qlen_old)
        kvlen_old = self._to_cumsum(seq_kvlen_old)
        qlen_new = self._to_cumsum(seq_qlen_new)
        kvlen_new = self._to_cumsum(seq_kvlen_new)

        res_src = torch_npu.npu_fusion_attention_v3(
            query, key, value, head_num=N, input_layout="TND",
            keep_prob=1.0, scale=scale,
            actual_seq_qlen=qlen_new, actual_seq_kvlen=kvlen_new)

        workspace = torch_npu._npu_fusion_attention_v3_get_max_workspace(
            query, key, value, head_num=N, input_layout="TND",
            keep_prob=1.0, scale=scale,
            actual_seq_qlen=qlen_old, actual_seq_kvlen=kvlen_old)

        attention_score, softmax_max, softmax_sum = (
            torch_npu._npu_fusion_attention_v3_infer_output(
                query, key, value, head_num=N, input_layout="TND"))
        softmax_out = torch.empty_like(softmax_max)
        seed = torch.empty(1, dtype=torch.int64, device="npu")
        offset = torch.empty(1, dtype=torch.int64, device="npu")

        g = torch.npu.NPUGraph()
        event = torch.npu.ExternalEvent()
        update_stream = torch.npu.Stream()
        handle = None

        with torch.npu.graph(g):
            stream = torch.npu.current_stream()
            event.wait(stream)
            torch.npu.graph_task_group_begin(stream)
            torch_npu.npu_fusion_attention_v3.out(
                query, key, value, head_num=N, input_layout="TND",
                keep_prob=1.0, scale=scale,
                actual_seq_qlen=qlen_old, actual_seq_kvlen=kvlen_old,
                workspace=workspace,
                out=[attention_score, softmax_max, softmax_sum, softmax_out, seed, offset])
            handle = torch.npu.graph_task_group_end(stream)

        with torch.npu.stream(update_stream):
            torch.npu.graph_task_update_begin(update_stream, handle)
            torch_npu.npu_fusion_attention_v3.out(
                query, key, value, head_num=N, input_layout="TND",
                keep_prob=1.0, scale=scale,
                actual_seq_qlen=qlen_new, actual_seq_kvlen=kvlen_new,
                workspace=workspace,
                out=[attention_score, softmax_max, softmax_sum, softmax_out, seed, offset])
            torch.npu.graph_task_update_end(update_stream)
            event.record(update_stream)

        g.replay()
        self.assertEqual(attention_score.cpu(), res_src[0].cpu())



class TestFA3BackwardAclgraphUpdate(TestCase):

    @staticmethod
    def _to_cumsum(seq_lens):
        return torch.cumsum(torch.tensor(seq_lens, dtype=torch.int64), dim=0)

    @SupportedDevices(["Ascend910B", "Ascend910_93"])
    def test_fa3_backward_update(self):
        torch.npu.set_device(0)
        N, D = 8, 128
        scale = 1.0 / D
        seq_qlen_old = [128, 128]
        seq_qlen_new = [64, 192]
        seq_kvlen_old = [128, 128]
        seq_kvlen_new = [192, 64]
        T = sum(seq_qlen_old)

        query = torch.randn(T, N, D, dtype=torch.float16, device="npu")
        key = torch.randn(T, N, D, dtype=torch.float16, device="npu")
        value = torch.randn(T, N, D, dtype=torch.float16, device="npu")
        dy = torch.randn(T, N, D, dtype=torch.float16, device="npu")
        qlen_old = self._to_cumsum(seq_qlen_old)
        kvlen_old = self._to_cumsum(seq_kvlen_old)
        qlen_new = self._to_cumsum(seq_qlen_new)
        kvlen_new = self._to_cumsum(seq_kvlen_new)

        # Run forward first to get real softmax_max/softmax_sum/attention_in
        with torch.no_grad():
            fw_result = torch_npu.npu_fusion_attention_v3(
                query, key, value, head_num=N, input_layout="TND",
                keep_prob=1.0, scale=scale,
                actual_seq_qlen=qlen_new, actual_seq_kvlen=kvlen_new)
        attention_in = fw_result[0]
        softmax_max = fw_result[1]
        softmax_sum = fw_result[2]

        res_src = torch_npu.npu_fusion_attention_grad_v3(
            query, key, value, dy, head_num=N, input_layout="TND",
            keep_prob=1.0, scale_value=scale,
            softmax_max=softmax_max, softmax_sum=softmax_sum,
            attention_in=attention_in,
            actual_seq_qlen=qlen_new, actual_seq_kvlen=kvlen_new)

        g = torch.npu.NPUGraph()
        event = torch.npu.ExternalEvent()
        update_stream = torch.npu.Stream()
        handle = None

        workspace = torch_npu._npu_fusion_attention_grad_v3_get_max_workspace(
            query, key, value, dy, head_num=N, input_layout="TND",
            keep_prob=1.0, scale_value=scale,
            softmax_max=softmax_max, softmax_sum=softmax_sum,
            attention_in=attention_in,
            actual_seq_qlen=qlen_old, actual_seq_kvlen=kvlen_old)

        dq_infer, dk_infer, dv_infer, dpse_infer, dsink_infer = (
            torch_npu._npu_fusion_attention_grad_v3_infer_output(query, key, value))
        dq = dq_infer
        dk = dk_infer
        dv = dv_infer
        dpse = torch.empty_like(dpse_infer)
        dsink = torch.empty_like(dsink_infer)

        with torch.npu.graph(g):
            stream = torch.npu.current_stream()
            event.wait(stream)
            event.reset(stream)
            torch.npu.graph_task_group_begin(stream)
            torch_npu.npu_fusion_attention_grad_v3.out(
                query, key, value, dy, head_num=N, input_layout="TND",
                keep_prob=1.0, scale_value=scale,
                softmax_max=softmax_max, softmax_sum=softmax_sum,
                attention_in=attention_in,
                actual_seq_qlen=qlen_old, actual_seq_kvlen=kvlen_old,
                workspace=workspace,
                out=[dq, dk, dv, dpse, dsink])
            handle = torch.npu.graph_task_group_end(stream)

        with torch.npu.stream(update_stream):
            torch.npu.graph_task_update_begin(update_stream, handle)
            torch_npu.npu_fusion_attention_grad_v3.out(
                query, key, value, dy, head_num=N, input_layout="TND",
                keep_prob=1.0, scale_value=scale,
                softmax_max=softmax_max, softmax_sum=softmax_sum,
                attention_in=attention_in,
                actual_seq_qlen=qlen_new, actual_seq_kvlen=kvlen_new,
                workspace=workspace,
                out=[dq, dk, dv, dpse, dsink])
            torch.npu.graph_task_update_end(update_stream)
            event.record(update_stream)

        g.replay()
        dq_cpu = dq.cpu()
        res0_cpu = res_src[0].cpu()
        self.assertEqual(dq_cpu, res0_cpu, prec=1e-2)

    @SupportedDevices(["Ascend910B", "Ascend910_93"])
    def test_fa3_backward_update_with_auto_dispatch_capture(self):
        torch.npu.set_device(0)
        N, D = 8, 128
        scale = 1.0 / D
        seq_qlen_old = [128, 128]
        seq_qlen_new = [64, 192]
        seq_kvlen_old = [128, 128]
        seq_kvlen_new = [192, 64]
        T = sum(seq_qlen_old)

        query = torch.randn(T, N, D, dtype=torch.float16, device="npu")
        key = torch.randn(T, N, D, dtype=torch.float16, device="npu")
        value = torch.randn(T, N, D, dtype=torch.float16, device="npu")
        dy = torch.randn(T, N, D, dtype=torch.float16, device="npu")
        qlen_old = self._to_cumsum(seq_qlen_old)
        kvlen_old = self._to_cumsum(seq_kvlen_old)
        qlen_new = self._to_cumsum(seq_qlen_new)
        kvlen_new = self._to_cumsum(seq_kvlen_new)

        # Run forward first to get real softmax_max/softmax_sum/attention_in
        with torch.no_grad():
            fw_result = torch_npu.npu_fusion_attention_v3(
                query, key, value, head_num=N, input_layout="TND",
                keep_prob=1.0, scale=scale,
                actual_seq_qlen=qlen_new, actual_seq_kvlen=kvlen_new)
        attention_in = fw_result[0]
        softmax_max = fw_result[1]
        softmax_sum = fw_result[2]

        res_src = torch_npu.npu_fusion_attention_grad_v3(
            query, key, value, dy, head_num=N, input_layout="TND",
            keep_prob=1.0, scale_value=scale,
            softmax_max=softmax_max, softmax_sum=softmax_sum,
            attention_in=attention_in,
            actual_seq_qlen=qlen_new, actual_seq_kvlen=kvlen_new)

        workspace = torch_npu._npu_fusion_attention_grad_v3_get_max_workspace(
            query, key, value, dy, head_num=N, input_layout="TND",
            keep_prob=1.0, scale_value=scale,
            softmax_max=softmax_max, softmax_sum=softmax_sum,
            attention_in=attention_in,
            actual_seq_qlen=qlen_old, actual_seq_kvlen=kvlen_old)

        dq = torch.empty(T, N, D, dtype=torch.float16, device="npu")
        dk = torch.empty(T, N, D, dtype=torch.float16, device="npu")
        dv = torch.empty(T, N, D, dtype=torch.float16, device="npu")
        dq_infer, dk_infer, dv_infer, dpse_infer, dsink_infer = (
            torch_npu._npu_fusion_attention_grad_v3_infer_output(query, key, value))
        dpse = torch.empty_like(dpse_infer)
        dsink = torch.empty_like(dsink_infer)

        g = torch.npu.NPUGraph()
        with torch.npu.graph(g, auto_dispatch_capture=True):
            torch_npu.npu_fusion_attention_grad_v3.out(
                query, key, value, dy, head_num=N, input_layout="TND",
                keep_prob=1.0, scale_value=scale,
                softmax_max=softmax_max, softmax_sum=softmax_sum,
                attention_in=attention_in,
                actual_seq_qlen=qlen_old, actual_seq_kvlen=kvlen_old,
                workspace=workspace,
                out=[dq, dk, dv, dpse, dsink])

        g.update(cpu_update_input=[{
            "actual_seq_qlen": qlen_new,
            "actual_seq_kvlen": kvlen_new,
        }])
        g.replay()
        self.assertEqual(dq.cpu(), res_src[0].cpu(), prec=1e-2)

    @SupportedDevices(["Ascend910B", "Ascend910_93"])
    def test_fa3_backward_update_with_non_out_and_auto_dispatch_capture(self):
        torch.npu.set_device(0)
        N, D = 8, 128
        scale = 1.0 / D
        seq_qlen_old = [128, 128]
        seq_qlen_new = [64, 192]
        seq_kvlen_old = [128, 128]
        seq_kvlen_new = [192, 64]
        T = sum(seq_qlen_old)

        query = torch.randn(T, N, D, dtype=torch.float16, device="npu")
        key = torch.randn(T, N, D, dtype=torch.float16, device="npu")
        value = torch.randn(T, N, D, dtype=torch.float16, device="npu")
        dy = torch.randn(T, N, D, dtype=torch.float16, device="npu")
        qlen_old = self._to_cumsum(seq_qlen_old)
        kvlen_old = self._to_cumsum(seq_kvlen_old)
        qlen_new = self._to_cumsum(seq_qlen_new)
        kvlen_new = self._to_cumsum(seq_kvlen_new)

        # Run forward first to get real softmax_max/softmax_sum/attention_in
        with torch.no_grad():
            fw_result = torch_npu.npu_fusion_attention_v3(
                query, key, value, head_num=N, input_layout="TND",
                keep_prob=1.0, scale=scale,
                actual_seq_qlen=qlen_new, actual_seq_kvlen=kvlen_new)
        attention_in = fw_result[0]
        softmax_max = fw_result[1]
        softmax_sum = fw_result[2]

        res_src = torch_npu.npu_fusion_attention_grad_v3(
            query, key, value, dy, head_num=N, input_layout="TND",
            keep_prob=1.0, scale_value=scale,
            softmax_max=softmax_max, softmax_sum=softmax_sum,
            attention_in=attention_in,
            actual_seq_qlen=qlen_new, actual_seq_kvlen=kvlen_new)

        g = torch.npu.NPUGraph()
        dq = None
        with torch.npu.graph(g, auto_dispatch_capture=True):
            dq, dk, dv, dpse, dsink = torch_npu.npu_fusion_attention_grad_v3(
                query, key, value, dy, head_num=N, input_layout="TND",
                keep_prob=1.0, scale_value=scale,
                softmax_max=softmax_max, softmax_sum=softmax_sum,
                attention_in=attention_in,
                actual_seq_qlen=qlen_old, actual_seq_kvlen=kvlen_old)

        g.update(cpu_update_input=[{
            "actual_seq_qlen": qlen_new,
            "actual_seq_kvlen": kvlen_new,
        }])
        g.replay()
        self.assertEqual(dq.cpu(), res_src[0].cpu(), prec=1e-2)


if __name__ == "__main__":
    run_tests()
