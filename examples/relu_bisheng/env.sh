# 将毕昇C++版本cann安装目录设定为ASCEND_TOOLKIT_HOME_
# 配置毕昇C++环境变量BISHENG_CPP_HOME
export ASCEND_TOOLKIT_HOME_=/home/syf/workspace/cann/6.3.T100/ascend-toolkit/latest
export BISHENG_CPP_HOME=${ASCEND_TOOLKIT_HOME_}/x86_64-linux/bisheng_cpp
export BISHENG_ROOT=BISHENG_CPP_HOME
# export ASC_DIR=${ASCEND_TOOLKIT_HOME_}/fwkacllib/lib64
# export ASC_RUNTIME=${ASCEND_TOOLKIT_HOME_}/runtime/lib64
export LD_LIBRARY_PATH=${BISHENG_CPP_HOME}/lib:$LD_LIBRARY_PATH
# export PYTHONPATH=${ASCEND_TOOLKIT_HOME}/python/site-packages:${ASCEND_TOOLKIT_HOME}/opp/built-in/op_impl/ai_core/tbe:$PYTHONPATH
export PATH=${BISHENG_CPP_HOME}/bin:$PATH
# export ASCEND_AICPU_PATH=${ASCEND_TOOLKIT_HOME}
# export ASCEND_OPP_PATH=${ASCEND_TOOLKIT_HOME}/opp
# export TOOLCHAIN_HOME=${ASCEND_TOOLKIT_HOME}/toolkit
# export ASCEND_HOME_PATH=${ASCEND_TOOLKIT_HOME}
# 配置开启毕昇C++变量BSCPP_OPS_ENABLE和指定芯片版本变量BSCPP_SYCL_TARGET
export BSCPP_OPS_ENABLE=1
export BSCPP_SYCL_TARGET=ascend_910-cce
