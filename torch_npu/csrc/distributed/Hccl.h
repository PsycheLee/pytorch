
namespace c10d_npu {
#define HCCL_UNIQUE_ID_BYTES 128
// NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
typedef struct {
  char internal[HCCL_UNIQUE_ID_BYTES];
} hcclUniqueId;

struct AutoNcclGroup {
  AutoNcclGroup() {
    ;
  };
  ~AutoNcclGroup() noexcept(false) {
    ;
  };
};

}
