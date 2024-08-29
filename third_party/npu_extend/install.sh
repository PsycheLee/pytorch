set -e
set -o pipefail

SCRIPT_BASE=$(dirname $(readlink -f $0))
NPU_EXTEND_BASE=${SCRIPT_BASE}/npu_extend

cd ${NPU_EXTEND_BASE} && chmod +x install.sh && ./install.sh $1
