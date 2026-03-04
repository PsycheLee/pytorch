#include <torch/library.h>

TORCH_LIBRARY_IMPL(_, CompositeImplicitAutograd, m) {
    m.fallback(torch::CppFunction::makeFallthrough());
}
