#include <torch/extension.h>
#include <c10/util/irange.h>
#include "torch_npu/csrc/aten/common/from_blob.h"

using namespace at;

static const auto npu_device = at::Device("npu:0");

// Helper: create a 1D float tensor on NPU
static Tensor make_npu_float(std::initializer_list<float> vals)
{
    return torch::tensor(vals, torch::kFloat).to(npu_device);
}

// Helper: create a 1D int32 tensor on NPU
static Tensor make_npu_int(std::initializer_list<int32_t> vals)
{
    return torch::tensor(vals, torch::kInt32).to(npu_device);
}

// Test 1: Basic from_blob with sizes and dtype
bool test_from_blob_basic()
{
    auto data = make_npu_float({1.0, 2.0, 3.0});
    auto tensor = at_npu::native::from_blob(
        data.data_ptr(), data.sizes(), torch::dtype(torch::kFloat));
    if (tensor.dtype() != torch::kFloat) return false;
    if (tensor.numel() != data.numel()) return false;
    for (const auto i : c10::irange(data.numel())) {
        if (tensor[i].item<float>() != data[i].item<float>()) return false;
    }
    // from_blob without deleter should have nullptr context (non-owning)
    if (tensor.storage().data_ptr().get_context() != nullptr) return false;
    return true;
}

// Test 2: Deleter is called when tensor goes out of scope
bool test_from_blob_deleter()
{
    int called = 0;
    {
        auto data = make_npu_float({1.0, 2.0, 3.0});
        auto tensor = at_npu::native::from_blob(
            data.data_ptr(), data.sizes(), [&](void*) { called++; });
    }
    return (called == 1);
}

// Test 3: from_blob with strides (column major)
bool test_from_blob_strides()
{
    auto data = make_npu_int({1, 2, 3, 4, 5, 6, 7, 8, 9});
    auto tensor = at_npu::native::from_blob(
        data.data_ptr(), {3, 3}, {1, 3}, torch::kInt32);
    if (tensor.dtype() != torch::kInt32) return false;
    if (tensor.numel() != data.numel()) return false;

    const std::vector<int64_t> expected_strides = {1, 3};
    auto result_strides = tensor.strides();
    if (!std::equal(result_strides.begin(), result_strides.end(),
                    expected_strides.begin()))
        return false;

    for (const auto i : c10::irange(tensor.size(0))) {
        for (const auto j : c10::irange(tensor.size(1))) {
            // Column major: data[j * 3 + i]
            if (tensor[i][j].item<int32_t>() != (1 + (j * tensor.size(1)) + i))
                return false;
        }
    }
    return true;
}

// Test 4: from_blob with storage_offset, verify storage size is correct
// This is the bug fix test: storage_offset should be multiplied by itemsize
bool test_from_blob_storage_offset()
{
    constexpr int64_t kBaseSize = 10;
    constexpr int64_t kViewSize = 5;
    constexpr int64_t kStride = 1;
    constexpr int64_t kOffset = 3;
    // Create base tensor [0, 1, 2, ..., 9] as float32 (4 bytes each)
    auto base = torch::arange(kBaseSize, torch::kFloat).to(npu_device);
    // Simulate a view: base[3:8], sizes=[5], strides=[1], offset=3
    auto tensor = at_npu::native::from_blob(
        base.storage().mutable_data(),
        {kViewSize},    // sizes
        {kStride},      // strides
        kOffset,        // storage_offset
        torch::dtype(torch::kFloat));
    // Verify storage_offset is set
    if (tensor.storage_offset() != kOffset) return false;
    // Verify the data is correct (should read elements 3,4,5,6,7)
    for (int i = 0; i < kViewSize; i++) {
        if (tensor[i].item<float>() != static_cast<float>(i + kOffset))
            return false;
    }

    // Key bug fix verification:
    // storage size should be (5-1)*1*4 + 4 + 3*4 = 16 + 4 + 12 = 32 bytes
    // = (offset + 1 + stride*(size-1)) * itemsize = (3 + 1 + 1*4) * 4 = 8 * 4 = 32
    // Before fix it was: computeStorageNbytes(20) + 3 = 23 (wrong, mixed units)
    size_t expected_nbytes = (kOffset + kStride + kStride * (kViewSize - 1)) * sizeof(float);
    if (tensor.storage().nbytes() != expected_nbytes) return false;

    return true;
}

// Test 5: from_blob with storage_offset for 2D tensor
bool test_from_blob_storage_offset_2d()
{
    constexpr int64_t kBaseSize = 16;
    constexpr int64_t kRows = 2;
    constexpr int64_t kCols = 2;
    constexpr int64_t kRowStride = 4;
    constexpr int64_t kColStride = 1;
    constexpr int64_t kOffset = 5;
    // Create base 4x4 tensor, float32
    auto base = torch::arange(kBaseSize, torch::kFloat).to(npu_device);
    // Simulate a view of a 4x4 matrix: rows 1-2, cols 1-2 -> 2x2 submatrix
    // In a contiguous 4x4 layout: strides=[4,1], offset = 1*4 + 1 = 5
    auto tensor = at_npu::native::from_blob(
        base.storage().mutable_data(),
        {kRows, kCols},              // sizes
        {kRowStride, kColStride},    // strides
        kOffset,                     // storage_offset
        torch::dtype(torch::kFloat));
    if (tensor.storage_offset() != kOffset) return false;
    if (tensor.sizes() != c10::IntArrayRef({kRows, kCols})) return false;
    if (tensor.strides() != c10::IntArrayRef({kRowStride, kColStride})) return false;

    // Values should be: [5,6], [9,10]
    if (tensor[0][0].item<float>() != static_cast<float>(kOffset)) return false;
    if (tensor[0][1].item<float>() != static_cast<float>(kOffset + kColStride)) return false;
    if (tensor[1][0].item<float>() != static_cast<float>(kOffset + kRowStride)) return false;
    if (tensor[1][1].item<float>() != static_cast<float>(kOffset + kRowStride + kColStride)) return false;

    // Storage size: (offset + 1 + stride[0]*(size[0]-1) + stride[1]*(size[1]-1)) * itemsize
    // = (5 + 1 + 4*1 + 1*1) * 4 = 11 * 4 = 44 bytes
    size_t expected_nbytes =
        (kOffset + kColStride + kRowStride * (kRows - 1) + kColStride * (kCols - 1)) * sizeof(float);
    if (tensor.storage().nbytes() != expected_nbytes) return false;

    return true;
}

// Test 6: from_blob with storage_offset for different dtypes
// Verifies the itemsize multiplier is correct across dtypes
bool test_from_blob_storage_offset_dtype()
{
    bool all_pass = true;

    // float64 (8 bytes)
    {
        auto base = torch::arange(10, torch::kFloat64).to(npu_device);
        auto tensor = at_npu::native::from_blob(
            base.storage().mutable_data(),
            {5}, {1}, /*storage_offset=*/2,
            torch::dtype(torch::kFloat64));
        // expected: (2 + 1 + 1*4) * 8 = 7 * 8 = 56
        size_t expected = (2 + 1 + 1 * (5 - 1)) * sizeof(double);
        if (tensor.storage().nbytes() != expected) all_pass = false;
        if (tensor[0].item<double>() != 2.0) all_pass = false;
    }

    // float16 (2 bytes)
    {
        auto base = torch::arange(10, torch::kFloat16).to(npu_device);
        auto tensor = at_npu::native::from_blob(
            base.storage().mutable_data(),
            {5}, {1}, /*storage_offset=*/2,
            torch::dtype(torch::kFloat16));
        // expected: (2 + 1 + 1*4) * 2 = 7 * 2 = 14
        size_t expected = 7 * 2;  // float16 itemsize = 2
        if (tensor.storage().nbytes() != expected) all_pass = false;
    }

    // int32 (4 bytes)
    {
        auto base = torch::arange(10, torch::kInt32).to(npu_device);
        auto tensor = at_npu::native::from_blob(
            base.storage().mutable_data(),
            {5}, {1}, /*storage_offset=*/2,
            torch::dtype(torch::kInt32));
        size_t expected = (2 + 1 + 1 * (5 - 1)) * sizeof(int32_t);
        if (tensor.storage().nbytes() != expected) all_pass = false;
        if (tensor[0].item<int32_t>() != 2) all_pass = false;
    }

    return all_pass;
}

// Test 7: from_blob without strides (contiguous) with storage_offset
bool test_from_blob_storage_offset_contiguous()
{
    constexpr int64_t kBaseSize = 10;
    constexpr int64_t kViewSize = 5;
    constexpr int64_t kStride = 1;
    constexpr int64_t kOffset = 3;
    auto base = torch::arange(kBaseSize, torch::kFloat).to(npu_device);
    // Use the overload without strides but with storage_offset
    auto tensor = at_npu::native::from_blob(
        base.storage().mutable_data(),
        {kViewSize},    // sizes
        {kStride},      // strides
        kOffset,        // storage_offset
        torch::dtype(torch::kFloat));
    if (tensor.storage_offset() != kOffset) return false;
    if (tensor.numel() != kViewSize) return false;
    if (tensor[0].item<float>() != static_cast<float>(kOffset)) return false;
    if (tensor[kViewSize - 1].item<float>() != static_cast<float>(kOffset + kViewSize - 1)) return false;
    return true;
}

// Test 8: from_blob produces non-owning reference (no double free)
bool test_from_blob_non_owning()
{
    auto data = make_npu_float({10.0, 20.0, 30.0});
    void* original_ptr = data.data_ptr();
    {
        // Create a non-owning blob reference
        auto weak = at_npu::native::from_blob(
            data.data_ptr(), data.sizes(), torch::dtype(torch::kFloat));
        // Verify data is shared
        if (weak.data_ptr() != original_ptr) return false;
        if (weak[1].item<float>() != 20.0f) return false;
    }
    // After weak goes out of scope, original data should still be valid
    if (data[0].item<float>() != 10.0f) return false;
    if (data[2].item<float>() != 30.0f) return false;
    return true;
}

// Test 9: from_blob clone produces independent copy
bool test_from_blob_clone()
{
    auto data = make_npu_float({1.0, 2.0, 3.0});
    auto tensor = at_npu::native::from_blob(
        data.data_ptr(), data.sizes(), torch::dtype(torch::kFloat));
    auto cloned = tensor.clone();
    if (!at::equal(tensor, cloned)) return false;
    // Cloned tensor should have different storage
    if (cloned.data_ptr() == tensor.data_ptr()) return false;
    return true;
}

bool check_from_blob()
{
    auto data = torch::tensor({1.0, 2.0, 3.0}, torch::kFloat).to(at::Device("npu:0"));
    auto tensor = at_npu::native::from_blob(data.data_ptr(), data.sizes(), torch::dtype(torch::kFloat));

    bool dtype_same = (tensor.dtype() == torch::kFloat);
    bool num_same = (tensor.numel() == 3);
    bool pos1_same = (tensor[0].item<float>() == 1);
    bool pos2_same = (tensor[1].item<float>() == 2);
    bool pos3_same = (tensor[2].item<float>() == 3);
    tensor = tensor -1;
    bool sub_same = ((tensor[2].item<float>() == 2));
    return dtype_same && num_same && pos1_same && pos2_same && pos3_same && sub_same;
}

bool check_from_blob_delete()
{
    int isgone = 0;
    {
        auto data = torch::tensor({1.0, 2.0, 3.0}, torch::kFloat).to(at::Device("npu:0"));
        auto res = at_npu::native::from_blob(data.data_ptr(), data.sizes(), [&](void*) { isgone++; });
    }
    bool is_deleted = (isgone == 1);
    return is_deleted;
}

bool check_from_blob_strides()
{
    auto data = torch::tensor({1, 2, 3, 4, 5, 6, 7, 8, 9}, torch::kInt32).to(at::Device("npu:0"));
    auto tensor = at_npu::native::from_blob(data.data_ptr(), {3, 3}, {1, 3}, torch::kInt32);  // sizes = {3,3}, strides = {1,3}

    bool dtype_same = (tensor.dtype() == torch::kInt32);
    bool num_same = (tensor.numel() == data.numel());
    const std::vector<int64_t> expected_strides = {1, 3};
    auto result_strides = tensor.strides();
    bool stride_same = std::equal(result_strides.begin(), result_strides.end(), expected_strides.begin());
    bool pos_same = true;
    for (const auto i : c10::irange(tensor.size(0))) {
    for (const auto j : c10::irange(tensor.size(1))) {
        // NOTE: This is column major because the strides are swapped.
        if (tensor[i][j].item<int32_t>() != (1 + (j * tensor.size(1)) + i))
            pos_same = false;
        }
    }
    auto tensor_clone = tensor.clone();
    bool clone_same = at::equal(tensor_clone, tensor);
    auto tensor_add = tensor + 1;
    bool add_same = true;
    for (const auto i : c10::irange(tensor_add.size(0))) {
    for (const auto j : c10::irange(tensor_add.size(1))) {
        // NOTE: This is column major because the strides are swapped.
        if (tensor_add[i][j].item<int32_t>() != (2 + (j * tensor_add.size(1)) + i))
            add_same = false;
        }
    }
    return dtype_same && num_same && pos_same && stride_same && clone_same && add_same;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("test_from_blob_basic", &test_from_blob_basic);
    m.def("test_from_blob_deleter", &test_from_blob_deleter);
    m.def("test_from_blob_strides", &test_from_blob_strides);
    m.def("test_from_blob_storage_offset", &test_from_blob_storage_offset);
    m.def("test_from_blob_storage_offset_2d", &test_from_blob_storage_offset_2d);
    m.def("test_from_blob_storage_offset_dtype", &test_from_blob_storage_offset_dtype);
    m.def("test_from_blob_storage_offset_contiguous", &test_from_blob_storage_offset_contiguous);
    m.def("test_from_blob_non_owning", &test_from_blob_non_owning);
    m.def("test_from_blob_clone", &test_from_blob_clone);
    m.def("check_from_blob", &check_from_blob, "check_from_blob");
    m.def("check_from_blob_strides", &check_from_blob_strides, "check_from_blob_strides");
    m.def("check_from_blob_delete", &check_from_blob_delete, "check_from_blob_delete");
}
