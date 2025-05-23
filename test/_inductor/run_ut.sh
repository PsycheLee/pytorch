#!/bin/bash
set -ex

source /root/anaconda3/bin/activate inductor260
pip list

# 先编译tritonNpu
pip uninstall triton

mkdir -p ${WORKSPACE}TritonNpu
cd ${WORKSPACE}TritonNpu
git clone https://gitee.com/ascend/triton-ascend.git -b master

# clear inductor cache
rm -rf /tmp/torchinductor_*

if [ -d ${WORKSPACE}TritonNpu/triton-ascend/triton ];then
  rm -rf ${WORKSPACE}TritonNpu/triton-ascend/triton
fi

if [ -d ~/.triton/dump ];then
  rm -rf ~/.triton/dump
fi

if [ -d ~/.triton/cache ];then
  rm -rf ~/.triton/cache
fi

cd ${WORKSPACE}TritonNpu/triton-ascend
git clone --depth 1 https://gitee.com/shijingchang/triton.git
#cp -r /triton_depends/triton ${WORKSPACE}TritonNpu/triton-ascend/triton
#cd ${WORKSPACE}TritonNpu/triton-ascend/triton
#git apply ${WORKSPACE}TritonNpu/triton-ascend/build/patch/triton_ebce7f.patch
#git apply ${WORKSPACE}TritonNpu/triton-ascend/build/patch/0001-AttrDescriptor-fix-and-delete-power-of-two.patch
#cd ${WORKSPACE}TritonNpu/triton-ascend
echo ${pwd}

TRITON_PLUGIN_DIRS=${WORKSPACE}TritonNpu/triton-ascend/ascend \
LLVM_INCLUDE_DIRS=$LLVM_SYSPATH/include \
LLVM_LIBRARY_DIR=$LLVM_SYSPATH/lib \
LLVM_SYSPATH=$LLVM_SYSPATH  \
TRITON_BUILD_WITH_CLANG_LLD=true \
TRITON_BUILD_PROTON=OFF \
pip install -e ${WORKSPACE}TritonNpu/triton-ascend/triton/python --no-build-isolation -vvv

pip list

cd ${WORKSPACE}
echo ${PWD}
ls -al

# run inductor ut
export PYTHONPATH=${WORKSPACE}:$PYTHONPATH
export TORCHINDUCTOR_COMPILE_THREADS=1
export ASCEND_LAUNCH_BLOCKING=1
export CI=""
env

if [ -d ~/.triton/dump ];then
  rm -rf ~/.triton/dump
fi

if [ -d ~/.triton/cache ];then
  rm -rf ~/.triton/cache
fi

tree

cd test

pytest -svvv . --npu_indexing=True || { exit 1; }


