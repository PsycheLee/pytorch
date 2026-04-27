#!/bin/bash
set -euo pipefail

CDIR="$(cd "$(dirname "$0")" ; pwd -P)"

cd "$CDIR"

python_execute="$1"
pytorch_version="$2"

IFS='.' read -ra version_parts <<< "$pytorch_version"

pytorch_dir="v${version_parts[0]}r${version_parts[1]}"

log() {
  echo "[torch_npu codegen] $*"
}

file="$CDIR/third_party/op-plugin/gencode.sh"

if [ -f "${file}" ]; then
  log "Generating op-plugin sources"
  bash "${file}" "${pytorch_version}" "${python_execute}"
fi

op_plugin_config_path="$CDIR/third_party/op-plugin/op_plugin/config/$pytorch_dir"
source_yaml="$CDIR/torch_npu/csrc/aten/npu_native_functions.yaml"
testing_source_yaml="$CDIR/test/ops_unsupport_list.yaml"

op_plugin_functions_yaml_path="$op_plugin_config_path/npu_native_functions.yaml"

log "Generating backend stubs"
"${python_execute}" -m torchnpugen.gen_backend_stubs  \
  --output_dir="torch_npu/csrc/aten" \
  --source_yaml="$source_yaml" \
  --impl_path="$CDIR/torch_npu/csrc/aten" \
  --op_plugin_impl_path="$CDIR/third_party/op-plugin/op_plugin/ops" \
  --op_plugin_yaml_path="$op_plugin_config_path/op_plugin_functions.yaml"

log "Generating autograd bindings"
"${python_execute}" -m torchnpugen.autograd.gen_autograd \
  --out_dir="$CDIR/torch_npu/csrc/aten" \
  --autograd_dir="$CDIR/torchnpugen/autograd" \
  --npu_native_function_dir="$source_yaml"

log "Generating OpInfo skip metadata"
"${python_execute}" -m torchnpugen.codegen_ops_info

if [ -f "$CDIR/third_party/op-plugin/codegen/templates/_op_plugin_docs.py" ]; then
  if [ -f "$CDIR/torch_npu/_op_plugin_docs.py" ]; then
      # remove _op_plugin_docs.py
      rm "$CDIR/torch_npu/_op_plugin_docs.py"
      log "Existing _op_plugin_docs.py in torch_npu deleted."
  fi
  cp -f "$CDIR/third_party/op-plugin/codegen/templates/_op_plugin_docs.py" "$CDIR/torch_npu/_op_plugin_docs.py"
fi

log "Code generation finished"
