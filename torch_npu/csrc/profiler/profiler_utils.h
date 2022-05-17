#include <ATen/record_function.h>

namespace torch_npu {
namespace profiler{

class NPURecordFunction /*: public RecordFunction */{
  public:
      NPURecordFunction(bool enable = false) {
        at::enableRecordFunction(enable);
      }

      ~NPURecordFunction(){
        at::enableRecordFunction(!enable);
      }
    // TODO 
    bool enable = false;
};

}
}
