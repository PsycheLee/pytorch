#ifndef TORCH_NPU_CSRC_INDUCTOR_MLIR_RTS_RUNTIME_H
#define TORCH_NPU_CSRC_INDUCTOR_MLIR_RTS_RUNTIME_H

#include <stdint.h>

typedef int32_t rtError_t;
typedef char char_t;
const int32_t RT_ERROR_NONE = 0; // success
typedef void* rtStream_t;
struct tagRtSmCtrl;
typedef struct tagRtSmCtrl rtSmDesc_t;
struct MsprofApi;
typedef void* VOID_PTR;

// rts_runtime
#if defined(__cplusplus)
extern "C" {
#endif
#define RT_DEV_BINARY_MAGIC_ELF 0x43554245U
#define RT_DEV_BINARY_MAGIC_ELF_AICPU 0x41415243U
#define RT_DEV_BINARY_MAGIC_ELF_AIVEC 0x41415246U
#define RT_DEV_BINARY_MAGIC_ELF_AICUBE 0x41494343U

typedef struct tagRtDevBinary {
    uint32_t magic;   // magic number
    uint32_t version; // version of binary
    const void* data; // binary data
    uint64_t length;  // binary length
} rtDevBinary_t;

rtError_t rtDevBinaryRegister(const rtDevBinary_t* bin, void** hdl);
rtError_t rtDevBinaryUnRegister(void* hdl);
rtError_t rtFunctionRegister(void* binHandle, const void* stubFunc, const char_t* stubName, const void* kernelInfoExt,
                             uint32_t funcMode);
rtError_t rtKernelLaunch(const void* stubFunc, uint32_t blockDim, void* args, uint32_t argsSize, rtSmDesc_t* smDesc,
                         rtStream_t stm);
rtError_t rtGetC2cCtrlAddr(uint64_t* addr, uint32_t* len);
#if defined(__cplusplus)
}
#endif

#endif // TORCH_NPU_CSRC_INDUCTOR_MLIR_RTS_RUNTIME_H
