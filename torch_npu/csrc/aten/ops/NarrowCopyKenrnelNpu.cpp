
#include "torch_npu/csrc/framework/utils/OpAdapter.h"
#include "torch_npu/csrc/aten/NPUNativeFunctions.h"

namespace at_npu {
namespace native {

at::Tensor& narrow_copy_npu_nocheck(at::Tensor& result,const at::Tensor& self, int64_t dim,int64_t start,int64_t length){
 OpCommand cmd;
 cmd.Name("NarrowCopy")
      .Input(self)
      .Output(result)
      .Attr("dim", dim)
      .Attr("start", start)
      .Attr("length", length)
      .Run();
  return result;
}

at::Tensor NPUNativeFunctions::narrow_copy(at::Tensor& result,const at::Tensor& self,int64_t dim,int64_t start,int64_t length){
  at::Tensor result = OpPreparation::ApplyTensor(self);
  narrow_copy_npu_nocheck(result,self,dim,start,length);
  return result;
}

at::Tensor& NPUNativeFunctions::narrow_copy_out(at::Tensor& result,const at::Tensor& self,int64_t dim,int64_t start,int64_t length){
OpPreparation::CheckOut(
      {self},
      result,
      self);
  narrow_copy_npu_nocheck(result,self,dim,start,length);
  return result;
}

} // namespace native
} // namespace at_npu