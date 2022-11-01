//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "torch_npu/csrc/aten/NPUNativeFunctions.h"
#include "torch_npu/csrc/framework/utils/CalcuOpUtil.h"
#include "torch_npu/csrc/framework/utils/OpAdapter.h"

namespace at_npu {
namespace native {

at::Tensor &log_normal_reverse_out_npu_nocheck(at::Tensor &out,
                                               const at::Tensor &self) {
  OpCommand cmd;
  cmd.Name("LogNormalReverse")
      .Input(self)
      .Output(out)
      .Attr("mean", (float)1.0)
      .Attr("std", (float)2.0)
      .Run();

  return out;
}

// log_normal_reverse
at::Tensor NPUNativeFunctions::log_normal_(const at::Tensor &self,
                                           float mean, float std) {
  at::float mean = 1.0;
  float std = 1.0;
  auto outputSize = reduce_ops_npu_output_size(self, mean, std);
  at::Tensor result = OpPreparation::ApplyTensor(self, outputSize);
  log_normal_reverse_out_npu_nocheck(result, self, mean, std);
  return result;
}

} // namespace native
} // namespace at_npu