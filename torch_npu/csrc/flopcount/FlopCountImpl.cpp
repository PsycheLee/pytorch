#include "torch_npu/csrc/flopcount/FlopCountImpl.h"

FlopCountImpl &FlopCountImpl::GetInstance()
{
    static FlopCountImpl instance;
    return instance;
}

void FlopCountImpl::enable()
{
    isEnabled = true;
}

void FlopCountImpl::disable()
{
    isEnabled = false;
}

void FlopCountImpl::pause()
{
    isPaused = true;
}

void FlopCountImpl::resume()
{
    isPaused = false;
}

void FlopCountImpl::reset()
{
    isEnabled = false;
    isPaused = false;
    recordedCount = 0;
    traversedCount = 0;
}
