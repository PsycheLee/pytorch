
#include <exception>
#include <iostream>
#include <memory>
#include <random>
#include <vector>

#include <acl/acl.h>
#include <runtime/rt_ffts.h>
#include <tiling/platform/platform_ascendc.h>

#include <cstddef>
#include <cstdint>
#include <vector>

#include "catlass/catlass.hpp"
#include "tla/tensor.hpp"


// We compile all models with -fvisibility=hidden. Any symbols that need to be
// exposed in the final shared library must be declared with PT_EXPORT to make
// them visible.
#ifdef __GNUC__ // Applies to any compiler with GNU extensions (clang and g++)
#define PT_EXPORT __attribute__((__visibility__("default")))
#else
#ifdef _WIN32
#define PT_EXPORT __declspec(dllexport)
#else
#define PT_EXPORT
#endif
#endif

#define ACL_CHECK(status)                                                                    \
    do {                                                                                     \
        aclError error = status;                                                             \
        if (error != ACL_ERROR_NONE) {                                                       \
            std::cerr << __FILE__ << ":" << __LINE__ << " aclError:" << error << std::endl;  \
        }                                                                                    \
    } while (0)

// Macro function for unwinding rt errors.
#define RT_CHECK(status)                                                                     \
    do {                                                                                     \
        rtError_t error = status;                                                            \
        if (error != RT_ERROR_NONE) {                                                        \
            std::cerr << __FILE__ << ":" << __LINE__ << " rtError:" << error << std::endl;   \
        }                                                                                    \
    } while (0)

using namespace Catlass;
using namespace tla;

// Macro function for unwinding catlass errors.
#define CATLASS_CHECK(status)                                                                \
    do {                                                                                     \
        Catlass::Status error = status;                                                      \
        if (error != Catlass::Status::kSuccess) {                                            \
            std::cerr << __FILE__ << ":" << __LINE__ << " raise catlassError" << std::endl;  \
        }                                                                                    \
    } while (0)


#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif

#include "fai_kernel.cpp"
#include "fai_tiling.cpp"

namespace {
constexpr size_t kFaiAlignBytes = 64;
constexpr size_t kFaiMaskRows = 1024;
constexpr size_t kFaiMaskCols = 1024;
constexpr size_t kFaiMaskElements = kFaiMaskRows * kFaiMaskCols;
constexpr size_t kFaiMaskBytes = kFaiMaskElements * sizeof(half);
constexpr uint16_t kFp16OneBits = 0x3c00;

size_t AlignUpHost(size_t value, size_t align) {
    return (value + align - 1) / align * align;
}

size_t ReserveWorkspace(size_t &offset, size_t bytes) {
    offset = AlignUpHost(offset, kFaiAlignBytes);
    size_t current = offset;
    offset += bytes;
    return current;
}

uint8_t* MaybePackBhsdToShd(
    uint8_t* packed,
    uint8_t* src,
    int32_t numHeads,
    int32_t seqLen,
    int32_t headDim,
    int64_t strideH,
    int64_t strideS) {
    if (strideH == headDim && strideS == numHeads * headDim) {
        return src;
    }
    size_t rowBytes = static_cast<size_t>(headDim) * sizeof(half);
    for (int32_t s = 0; s < seqLen; ++s) {
        for (int32_t h = 0; h < numHeads; ++h) {
            size_t srcOffset = static_cast<size_t>(h * strideH + s * strideS) * sizeof(half);
            size_t dstOffset = static_cast<size_t>(s * numHeads * headDim + h * headDim) * sizeof(half);
            ACL_CHECK(aclrtMemcpy(
                packed + dstOffset,
                rowBytes,
                src + srcOffset,
                rowBytes,
                ACL_MEMCPY_DEVICE_TO_DEVICE));
        }
    }
    return packed;
}

size_t GetFaiMvpWorkspaceSize(uint32_t block_dim, int32_t numHeads, int32_t kvHeads, int32_t maskType) {
    size_t offset = 0;
    ReserveWorkspace(offset, sizeof(int64_t));   // q seq len
    ReserveWorkspace(offset, sizeof(int64_t));   // kv seq len
    ReserveWorkspace(offset, sizeof(int32_t));   // block table
    ReserveWorkspace(offset, sizeof(FATilingData));
    if (maskType != 0) {
        ReserveWorkspace(offset, kFaiMaskBytes);
    }

    ReserveWorkspace(offset, static_cast<size_t>(numHeads) * 128 * 128 * sizeof(half));
    ReserveWorkspace(offset, static_cast<size_t>(kvHeads) * 128 * 128 * sizeof(half));
    ReserveWorkspace(offset, static_cast<size_t>(kvHeads) * 128 * 128 * sizeof(half));

    ReserveWorkspace(offset, block_dim * FAInferTiling::WORKSPACE_BLOCK_SIZE_DB * sizeof(float) * FAInferTiling::NUM3);
    ReserveWorkspace(offset, block_dim * FAInferTiling::WORKSPACE_BLOCK_SIZE_DB * sizeof(half) * FAInferTiling::NUM3);
    ReserveWorkspace(offset, block_dim * FAInferTiling::WORKSPACE_BLOCK_SIZE_DB * sizeof(float) * FAInferTiling::NUM3);
    ReserveWorkspace(offset, block_dim * FAInferTiling::WORKSPACE_BLOCK_SIZE_DB * sizeof(float) * FAInferTiling::NUM3);
    return AlignUpHost(offset, kFaiAlignBytes);
}
} // namespace

extern "C" {
PT_EXPORT int catlass_fused_0(const half* X, const half* W, const half* Bias, half* Y, const int M, const int N, const int K, size_t* workspace_size, uint8_t* workspace, aclrtStream stream) {
    try {
        auto aicCoreNum = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
        uint32_t blockDim = static_cast<uint32_t>(aicCoreNum);

        constexpr int32_t batch = 1;
        constexpr int32_t qSeqlen = 128;
        constexpr int32_t kvSeqlen = 128;
        constexpr int32_t embeddingSize = 128;
        constexpr int32_t blockSize = 128;
        constexpr int32_t maskType = 2;
        constexpr float scoreScaleMultiplier = 0.5f;
        int32_t numHeads = 8;
        int32_t kvHeads = 8;
        int32_t numBlocks = 1;

        if (workspace_size) {
            *workspace_size = GetFaiMvpWorkspaceSize(blockDim, numHeads, kvHeads, maskType);
            return 0;
        }
        if (workspace == nullptr) {
            std::cerr << "CATLASS FAI MVP requires a non-null workspace." << std::endl;
            return -1;
        }

        uint8_t* deviceQ = (uint8_t*)(X);
        uint8_t* deviceK = (uint8_t*)(W);
        uint8_t* deviceV = (uint8_t*)(Bias);
        uint8_t* deviceO = (uint8_t*)(Y);

        size_t offset = 0;
        uint8_t* qSeqDevice = workspace + ReserveWorkspace(offset, sizeof(int64_t));
        uint8_t* kvSeqDevice = workspace + ReserveWorkspace(offset, sizeof(int64_t));
        uint8_t* blockTableDevice = workspace + ReserveWorkspace(offset, sizeof(int32_t));
        uint8_t* tilingDevice = workspace + ReserveWorkspace(offset, sizeof(FATilingData));
        uint8_t* maskDevice = nullptr;
        if (maskType != 0) {
            maskDevice = workspace + ReserveWorkspace(offset, kFaiMaskBytes);
        }

        uint64_t qPackedSize = static_cast<uint64_t>(numHeads) * qSeqlen * embeddingSize * sizeof(half);
        uint64_t kPackedSize = static_cast<uint64_t>(kvHeads) * kvSeqlen * embeddingSize * sizeof(half);
        uint64_t vPackedSize = static_cast<uint64_t>(kvHeads) * kvSeqlen * embeddingSize * sizeof(half);
        uint8_t* qPackedDevice = workspace + ReserveWorkspace(offset, qPackedSize);
        uint8_t* kPackedDevice = workspace + ReserveWorkspace(offset, kPackedSize);
        uint8_t* vPackedDevice = workspace + ReserveWorkspace(offset, vPackedSize);

        uint64_t mm1OutSize = blockDim * FAInferTiling::WORKSPACE_BLOCK_SIZE_DB * sizeof(float) * FAInferTiling::NUM3;
        uint64_t smOnlineOutSize = blockDim * FAInferTiling::WORKSPACE_BLOCK_SIZE_DB * sizeof(half) * FAInferTiling::NUM3;
        uint64_t mm2OutSize = blockDim * FAInferTiling::WORKSPACE_BLOCK_SIZE_DB * sizeof(float) * FAInferTiling::NUM3;
        uint64_t updateSize = blockDim * FAInferTiling::WORKSPACE_BLOCK_SIZE_DB * sizeof(float) * FAInferTiling::NUM3;

        uint8_t* sDevice = workspace + ReserveWorkspace(offset, mm1OutSize);
        uint8_t* pDevice = workspace + ReserveWorkspace(offset, smOnlineOutSize);
        uint8_t* oTempDevice = workspace + ReserveWorkspace(offset, mm2OutSize);
        uint8_t* oUpdateDevice = workspace + ReserveWorkspace(offset, updateSize);

        int64_t qSeqHost[batch] = {qSeqlen};
        int64_t kvSeqHost[batch] = {kvSeqlen};
        int32_t blockTableHost[1] = {0};

        FAInferTiling::FAInfo faInfo;
        faInfo.numTokens = qSeqlen;
        faInfo.numHeads = numHeads;
        faInfo.embeddingSize = embeddingSize;
        faInfo.numBlocks = numBlocks;
        faInfo.blockSize = blockSize;
        faInfo.kvHeads = kvHeads;
        faInfo.batch = batch;
        faInfo.maskType = static_cast<FAInferTiling::MaskType>(maskType);
        faInfo.qSeqlenList = qSeqHost;
        faInfo.kvSeqlenList = kvSeqHost;

        FATilingData faTilingData;
        if (FAInferTiling::GetFATilingParam(faInfo, blockDim, faTilingData) != 0) {
            std::cerr << "CATLASS FAI MVP tiling failed." << std::endl;
            return -1;
        }
        faTilingData.scaleValue *= scoreScaleMultiplier;

        if (maskDevice != nullptr) {
            std::vector<uint16_t> maskHost(kFaiMaskElements, 0);
            for (size_t row = 0; row < kFaiMaskRows; ++row) {
                for (size_t col = row + 1; col < kFaiMaskCols; ++col) {
                    maskHost[row * kFaiMaskCols + col] = kFp16OneBits;
                }
            }
            ACL_CHECK(aclrtMemcpy(maskDevice, kFaiMaskBytes, maskHost.data(), kFaiMaskBytes, ACL_MEMCPY_HOST_TO_DEVICE));
        }

        ACL_CHECK(aclrtMemcpy(qSeqDevice, sizeof(qSeqHost), qSeqHost, sizeof(qSeqHost), ACL_MEMCPY_HOST_TO_DEVICE));
        ACL_CHECK(aclrtMemcpy(kvSeqDevice, sizeof(kvSeqHost), kvSeqHost, sizeof(kvSeqHost), ACL_MEMCPY_HOST_TO_DEVICE));
        ACL_CHECK(aclrtMemcpy(blockTableDevice, sizeof(blockTableHost), blockTableHost, sizeof(blockTableHost), ACL_MEMCPY_HOST_TO_DEVICE));
        ACL_CHECK(aclrtMemcpy(tilingDevice, sizeof(FATilingData), &faTilingData, sizeof(FATilingData), ACL_MEMCPY_HOST_TO_DEVICE));

        uint8_t* faiQ = MaybePackBhsdToShd(
            qPackedDevice, deviceQ, numHeads, qSeqlen, embeddingSize, 16384, 128);
        uint8_t* faiK = MaybePackBhsdToShd(
            kPackedDevice, deviceK, kvHeads, kvSeqlen, embeddingSize, 16384, 128);
        uint8_t* faiV = MaybePackBhsdToShd(
            vPackedDevice, deviceV, kvHeads, kvSeqlen, embeddingSize, 16384, 128);

        uint64_t fftsAddr{0};
        uint32_t fftsLen{0};
        RT_CHECK(rtGetC2cCtrlAddr(&fftsAddr, &fftsLen));

        FAInferFp16<<<blockDim, nullptr, stream>>>(
            fftsAddr,
            faiQ,
            faiK,
            faiV,
            maskDevice,
            blockTableDevice,
            deviceO,
            qSeqDevice,
            kvSeqDevice,
            sDevice,
            pDevice,
            oTempDevice,
            oUpdateDevice,
            tilingDevice
        );
    }
    catch (std::exception& e) {
        std::cerr << "Runtime error: " << e.what() << std::endl;
        return -1;
    }
    catch (...) {
        return -1;
    }
    return 0;
}
}
