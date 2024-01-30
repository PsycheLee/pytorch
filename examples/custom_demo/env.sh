#!/bin/bash
SITE_PACKAGE_PATH=$(python -c "import site; print(site.getsitepackages()[0])")
CUSTOM_PAG_NAME="custom_demo"
ASCEND_CUSTOM_OPP_PATH=${SITE_PACKAGE_PATH}/${CUSTOM_PAG_NAME}/ops/kernels/op_kernel/packages/vendors/customize
if test -d "${ASCEND_CUSTOM_OPP_PATH}"; then
    export ASCEND_CUSTOM_OPP_PATH=${ASCEND_CUSTOM_OPP_PATH}
    export LD_LIBRARY_PATH=${ASCEND_CUSTOM_OPP_PATH}/op_api/lib/:$LD_LIBRARY_PATH
    echo "custom opp path:${ASCEND_CUSTOM_OPP_PATH}"
else
    echo "custom opp not exists"
fi
