#pragma once

#include <c10/util/generic_math.h>
#include <torch/csrc/inductor/aoti_runtime/interface.h>
#include <torch/csrc/inductor/aoti_runtime/model.h>
#include <torch/csrc/inductor/aoti_runtime/scalar_to_tensor.h>

#include <array>
#include <filesystem>
#include <optional>
using half = at::Half;
using bfloat16 = at::BFloat16;

// Round up to the nearest multiple of 64
[[maybe_unused]] inline int64_t align(int64_t nbytes) {
  constexpr int64_t alignment = 64;
  return (nbytes + alignment - 1) & -alignment;
}
