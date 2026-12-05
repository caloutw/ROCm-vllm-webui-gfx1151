#!/bin/bash
# Container entry point for the vLLM web UI
# umask 000: new files are 666 and folders 777, so users outside Docker can read and write them
umask 000

export WORKSPACE_ROOT="${WORKSPACE_ROOT:-/root/workspace}"
export HF_HOME="${HF_HOME:-$WORKSPACE_ROOT/.hf_home}"
# vLLM / Triton / torch.compile caches live in the workspace, so a recreated container starts faster
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-$WORKSPACE_ROOT/.cache/vllm}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$WORKSPACE_ROOT/.cache/triton}"
mkdir -p "$WORKSPACE_ROOT/models" "$WORKSPACE_ROOT/jobs" "$HF_HOME" "$VLLM_CACHE_ROOT" "$TRITON_CACHE_DIR"

if [ "${fix_permissions:-1}" = "1" ]; then
    echo "系統訊息：正在開放 $WORKSPACE_ROOT 的讀寫權限..."
    python3 -c "import sys; sys.path.insert(0, '/opt/vllm-web'); from vllm_common import open_permissions; open_permissions('$WORKSPACE_ROOT')"
fi

echo "vLLM Web 介面已啟動：http://0.0.0.0:${port:-7890}"
exec python3 /opt/vllm-web/server.py
