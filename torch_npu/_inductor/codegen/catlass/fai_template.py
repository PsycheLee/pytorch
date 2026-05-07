from __future__ import annotations

from dataclasses import dataclass
from typing import List

from torch._inductor.codegen.common import IndentedBuffer
from torch._inductor.ir import Buffer, ChoiceCaller, Layout

from .catlass_template import CATLASSTemplate


CATLASS_FAI_TEMPLATE = r"""
{{template.header().getvalue()}}
{{template.globals().getvalue()}}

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
PT_EXPORT {{kernel_call_signature}} {
    try {
        auto aicCoreNum = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
        uint32_t blockDim = static_cast<uint32_t>(aicCoreNum);

        constexpr int32_t batch = 1;
        constexpr int32_t qSeqlen = 128;
        constexpr int32_t kvSeqlen = 128;
        constexpr int32_t embeddingSize = 128;
        constexpr int32_t blockSize = 128;
        constexpr int32_t maskType = {{op.mask_type}};
        constexpr float scoreScaleMultiplier = {{op.score_scale_multiplier}}f;
        int32_t numHeads = {{kernel.size(Q, 1)}};
        int32_t kvHeads = {{kernel.size(K, 1)}};
        int32_t numBlocks = 1;

        if (workspace_size) {
            *workspace_size = GetFaiMvpWorkspaceSize(blockDim, numHeads, kvHeads, maskType);
            return 0;
        }
        if (workspace == nullptr) {
            std::cerr << "CATLASS FAI MVP requires a non-null workspace." << std::endl;
            return -1;
        }

        uint8_t* deviceQ = {{template.catlass_type_cast(Q, kernel.ptr(Q))}};
        uint8_t* deviceK = {{template.catlass_type_cast(K, kernel.ptr(K))}};
        uint8_t* deviceV = {{template.catlass_type_cast(V, kernel.ptr(V))}};
        uint8_t* deviceO = {{template.catlass_type_cast(Y, kernel.ptr(Y))}};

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
            qPackedDevice, deviceQ, numHeads, qSeqlen, embeddingSize, {{kernel.stride(Q, 1)}}, {{kernel.stride(Q, 2)}});
        uint8_t* faiK = MaybePackBhsdToShd(
            kPackedDevice, deviceK, kvHeads, kvSeqlen, embeddingSize, {{kernel.stride(K, 1)}}, {{kernel.stride(K, 2)}});
        uint8_t* faiV = MaybePackBhsdToShd(
            vPackedDevice, deviceV, kvHeads, kvSeqlen, embeddingSize, {{kernel.stride(V, 1)}}, {{kernel.stride(V, 2)}});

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
"""


@dataclass(frozen=True)
class _FAIOp:
    is_mix: bool = True
    mask_type: int = 0
    score_scale_multiplier: float = 1.0

    def get_kernel_name(self) -> str:
        return "catlass_fai_fp16_mvp"


class CATLASSFAITemplate(CATLASSTemplate):
    """CATLASS FlashAttention-Infer template for the FlexAttention MVP path."""

    def __init__(self, input_nodes: List[Buffer], layout: Layout) -> None:
        super().__init__("catlass_fai", input_nodes, layout)
        assert len(input_nodes) == 3

    @staticmethod
    def is_mixed_template(op: _FAIOp) -> bool:
        return True

    @staticmethod
    def epilogue_fusion_type(op: _FAIOp) -> int:
        return 0

    def header(self) -> IndentedBuffer:
        res = super().header()
        res.splice(
            """
                #include <cstddef>
                #include <cstdint>
                #include <vector>

                #include "catlass/catlass.hpp"
                #include "tla/tensor.hpp"
            """
        )
        return res

    def render(self, **kwargs) -> str:
        kernel = kwargs["kernel"]
        Y = kwargs.get("template_buffer_node", self.output_node)
        Q, K, V = self.input_nodes
        kernel_call_signature = kernel.def_kernel(
            inputs=[Q, K, V],
            outputs=[Y],
            names_str="X,W,Bias,Y",
        )
        return self._template_from_string(CATLASS_FAI_TEMPLATE).render(
            Q=Q,
            K=K,
            V=V,
            Y=Y,
            kernel=kernel,
            kernel_call_signature=kernel_call_signature,
            template=self,
            op=kwargs.get("op", _FAIOp()),
        )


def add_catlass_fai_choice(
    choices: List[ChoiceCaller],
    input_nodes: List[Buffer],
    layout: Layout,
    *,
    mask_type: int = 0,
    score_scale_multiplier: float = 1.0,
) -> None:
    template = CATLASSFAITemplate(input_nodes, layout)
    choices.append(
        template.generate(
            "catlass_fai_fp16_mvp",
            op=_FAIOp(
                mask_type=mask_type,
                score_scale_multiplier=score_scale_multiplier,
            ),
        )
    )
