#include <torch/library.h>
#include <ATen/ATen.h>

namespace torch_npu {
namespace autograd {

at::Tensor matmul_autograd(const at::Tensor& self, const at::Tensor& other) {
    auto dim_self = self.dim();
    auto dim_other = other.dim();
    
    if (dim_self == 1 && dim_other == 1) {
        return at::dot(self, other);
    } else if (dim_self == 2 && dim_other == 1) {
        return at::mv(self, other);
    } else if (dim_self == 1 && dim_other == 2) {
        return at::squeeze(at::mm(at::unsqueeze(self, 0), other), 0);
    } else if (dim_self == 2 && dim_other == 2) {
        return at::mm(self, other);
    } else if (dim_self >= 3 || dim_other >= 3) {
        int64_t n = dim_self > 1 ? self.size(-2) : 1;
        int64_t m1 = self.size(-1);
        int64_t m2 = dim_other > 1 ? other.size(-2) : other.size(-1);
        int64_t p = dim_other > 1 ? other.size(-1) : 1;
        
        std::vector<int64_t> batch_tensor1(self.sizes().begin(), self.sizes().end() - 2);
        std::vector<int64_t> batch_tensor2(other.sizes().begin(), other.sizes().end() - 2);
        
        std::vector<int64_t> expand_batch_portion = at::infer_size(batch_tensor1, batch_tensor2);
        
        int64_t expand_batch_product = 1;
        for (auto s : expand_batch_portion) {
            expand_batch_product *= s;
        }
        
        std::vector<int64_t> tensor1_expand_size = expand_batch_portion;
        tensor1_expand_size.push_back(n);
        tensor1_expand_size.push_back(m1);
        
        at::Tensor tensor1_expanded = self.expand(tensor1_expand_size)
            .reshape({expand_batch_product, n, m1});
        
        std::vector<int64_t> tensor2_expand_size = expand_batch_portion;
        if (dim_other > 1) {
            tensor2_expand_size.push_back(m2);
            tensor2_expand_size.push_back(p);
            at::Tensor tensor2_expanded = other.expand(tensor2_expand_size)
                .reshape({expand_batch_product, m2, p});
        } else {
            tensor2_expand_size.push_back(m2);
            at::Tensor tensor2_expanded = other.expand(tensor2_expand_size)
                .reshape({expand_batch_product, m2})
                .unsqueeze(2);
        }
        
        std::vector<int64_t> output_shape = expand_batch_portion;
        if (dim_self > 1) {
            output_shape.push_back(n);
        }
        if (dim_other > 1) {
            output_shape.push_back(p);
        }
        
        if (dim_other == 1) {
            return tensor1_expanded.bmm(tensor2_expanded).squeeze(-1).view(output_shape);
        } else {
            return tensor1_expanded.bmm(tensor2_expanded).view(output_shape);
        }
    }
    TORCH_CHECK(false, "matmul: both arguments need to be at least 1D, but they are ", dim_self, "D and ", dim_other, "D");
}

}
}

TORCH_LIBRARY_IMPL(aten, AutogradPrivateUse1, m) {
    m.impl("matmul", torch_npu::autograd::matmul_autograd);
}
