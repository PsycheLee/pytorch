import torch
import torch.fx as fx
from torch.fx.passes.shape_prop import ShapeProp
from torch.testing._internal.common_utils import run_tests, parametrize, instantiate_parametrized_tests
from testutils import TestUtils
import torch_npu
import torch_npu._inductor

class EmbeddingModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.emb_table = torch.nn.Embedding.from_pretrained(
                torch.normal(
                    mean=0, std=0.1, size=(30522, 768)
                )
            ).to('npu')
        
    def forward(self, input_ids):
        return self.emb_table(input_ids)

class TestEmbeddingIndiceI64ToI32Pass(TestUtils):
    def op_calc(self, input_ids):
        seed = 2026
        torch.manual_seed(seed)
        torch.npu.manual_seed_all(seed)
        emb_table = torch.nn.Embedding(30522, 768, padding_idx=0).to('npu')
        torch.nn.init.uniform_(emb_table.weight, a=-1.0, b=1.0)

        return torch.nn.functional.embedding(input_ids, emb_table.weight)

    @parametrize('shape', [(128, 300)])
    @parametrize('dtype', ['int64'])
    def test_compile_cases(self, shape, dtype):
        input_ids = self._generate_tensor(shape, dtype)
        std_result = self.op_calc(input_ids)
        compiled_op_calc = torch.compile(self.op_calc, backend="inductor")
        inductor_result = compiled_op_calc(input_ids)
        self.assertEqual(std_result, inductor_result, atol=1e-3, rtol=1e-3)
        
    @parametrize('shape', [(128, 300)])
    @parametrize('dtype', ['int64'])
    def test_ut_cases(self, shape, dtype):
        input_ids = self._generate_tensor(shape, dtype)
        model = EmbeddingModel()
        graph_module = fx.symbolic_trace(model)
        ShapeProp(graph_module).propagate(input_ids)
        
        # 应用优化 Pass
        from torch_npu._inductor.fx_passes.ascend_custom_passes.ascend_graph_pass import embedding_indice_i64_to_i32_pass
        embedding_indice_i64_to_i32_pass(graph_module.graph)
        graph_module.recompile()

        # 验证输出是否一致
        std_result = model(input_ids)
        inductor_result = graph_module(input_ids)

        self.assertEqual(std_result, inductor_result, atol=1e-3, rtol=1e-3)
          
          
instantiate_parametrized_tests(TestEmbeddingIndiceI64ToI32Pass)


if __name__ == "__main__":
    run_tests()