#include <torch/extension.h>
#include "functions.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("add_custom", &add_custom);
}
