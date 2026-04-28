#!/bin/bash

set -e
set -o pipefail

SCRIPT_BASE=$(dirname $(readlink -f $0))
MFUSION_BASE=${SCRIPT_BASE}/mfusion/mfusion

cd ${MFUSION_BASE} && chmod +x build.sh && ./build.sh $1