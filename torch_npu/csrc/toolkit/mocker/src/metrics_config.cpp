#define INTERVAL_NUM 3
#define TYPE_NUM 7

#ifdef __cplusplus
extern "C" {
#endif

static int kCosts[INTERVAL_NUM][TYPE_NUM] = {
    {0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0}};
void GetMockerCost(int type, int *before, int *inner, int *after) {
  if ((type >= TYPE_NUM) || (type < 0)) {
    return;
  }
  if (before != nullptr) {
    *before = kCosts[0][type] > 0 ? kCosts[0][type] : 0;
  }
  if (inner != nullptr) {
    *inner = kCosts[1][type] > 0 ? kCosts[1][type] : 0;
  }
  if (after != nullptr) {
    *after = kCosts[2][type] > 0 ? kCosts[2][type] : 0;
  }
}

#define MAKE_BEAN(V, i)                                                        \
  void SetCostOf##V(int before, int inner, int after) {                        \
    kCosts[0][i] = before;                                                     \
    kCosts[1][i] = inner;                                                      \
    kCosts[2][i] = after;                                                      \
  }

MAKE_BEAN(Default, 0)
MAKE_BEAN(CompileAndExecute, 1)
MAKE_BEAN(AsyncMemcpy, 2)
MAKE_BEAN(RecordEvent, 3)
MAKE_BEAN(WaitEvent, 4)
MAKE_BEAN(LazyDestroyEvent, 5)
MAKE_BEAN(ResetEvent, 6)

#ifdef __cplusplus
}
#endif