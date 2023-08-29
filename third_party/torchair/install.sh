#!/bin/bash

set -e
set -o pipefail

SCRIPT_BASE=$(dirname $(readlink -f $0))
TORCHAIR_BASE=${SCRIPT_BASE}/torchair
cd ${TORCHAIR_BASE} && chmod +x build_and_install.sh && ./build_and_install.sh $1
pip3 install "protobuf>=3.15.0,<=3.17.3"
