# ROCm-vllm-webui-gfx1151

vLLM with a web UI for AMD Strix Halo (`gfx1151`), built on the official ROCm 10.2 PyTorch image (the same base as ROCm-Unsloth-gfx1151 and ROCm-llama.cpp-gfx1151). Manage models online and watch live request counts, throughput and KV cache usage.

| | Version |
|---|---|
| ROCm | 10.2.0 |
| PyTorch | 2.14.0 |
| vLLM | built from source for `gfx1151` only (commit pinned in the Dockerfile) |

## Prerequisites

* **GPU:** AMD Strix Halo (`gfx1151`)
* **Kernel:** Tested on `7.0.0-44-generic` (Ubuntu 24.04)
* **Docker:** Docker Engine (`docker-ce`) is required

Docker Desktop runs containers inside a virtual machine and cannot directly access the host's `/dev/kfd` and `/dev/dri` GPU devices. As a result, ROCm GPU passthrough will not work correctly with Docker Desktop.

## Setup

```bash
mkdir -p ~/Docker/rocm-vllm-webui-gfx1151
```

## Run

```bash
docker run -d \
    --name rocm-vllm-webui-gfx1151 \
    --restart unless-stopped \
    --device=/dev/kfd \
    --device=/dev/dri \
    --security-opt seccomp=unconfined \
    --group-add $(stat -c %g /dev/kfd) \
    --group-add $(stat -c %g /dev/dri/renderD128) \
    --ipc=host \
    -e PUID=$(id -u) -e PGID=$(id -g) \
    -e vllm_public=1 \
    -p 7890:7890 \
    -p 8090:8090 \
    -v ~/Docker/rocm-vllm-webui-gfx1151:/root/workspace \
    ghcr.io/caloutw/rocm-vllm-webui-gfx1151:latest
```

* `-p 8090:8090` and `-e vllm_public=1` expose vLLM's OpenAI-compatible API. Leave both out if only the web UI needs it.
* `--ipc=host` gives vLLM enough shared memory.
* `--group-add` takes numeric GIDs: on some hosts `/dev/kfd` belongs to a `render` group that does not exist inside the container.

## Use

Open the following URL in your browser:

```text
http://localhost:7890
```

| Page | What it does |
|---|---|
| 儀表板 (Dashboard) | Requests running and waiting, generation / prefill tokens/s, KV cache usage, time to first token, completed requests, GPU memory; charts of the last 30 minutes (from vLLM's `/metrics`) |
| 模型 (Models) | Local models with their quantization and size; load one into vLLM, delete, or download from Hugging Face |
| 服務設定 (Serving) | Start / stop / restart vLLM: context length, GPU memory share, max concurrent requests, KV cache dtype, reasoning and tool-call parsers, MTP speculative decoding, extra flags and environment variables; live log |
| 對話測試 (Chat) | Multi-turn chat test, with the reasoning shown separately, time to first token and tokens/s |

The OpenAI-compatible API (when exposed) is at `http://localhost:8090/v1`.

## Environment variables

| Variable | Description | Default |
|---|---|---|
| `port` | Web UI port | `7890` |
| `vllm_port` | vLLM API port | `8090` |
| `vllm_public` | `1` = vLLM listens on all interfaces (needed for `-p 8090:8090`) | `0` |
| `vllm_api_key` | Require this API key on vLLM's API | *None* |
| `password` | Ask for this password when opening the web UI (any username) | *None* |
| `PUID` / `PGID` | Give output files to this user | *None* |
| `fix_permissions` | Make the whole workspace readable and writable on startup | `1` |

## Workspace layout (`/root/workspace`)

```text
models/<owner>/<model>/    Hugging Face models (safetensors)
jobs/                      vLLM logs
.cache/                    vLLM / Triton compile caches (kept so restarts are faster)
serve.json                 last serving settings (used for auto-start)
```

## Build

```bash
docker build -t rocm-vllm-webui-gfx1151 .
```

| Build argument | Description | Default |
|---|---|---|
| `BASE_IMAGE` | ROCm PyTorch base image | `rocm/pytorch:rocm10.2.0_ubuntu24.04_py3.12_pytorch_release_2.14.0` |
| `VLLM_REF` | vLLM branch, tag or commit | pinned commit |
| `MAX_JOBS` | Parallel compile jobs (each HIP compile can take 2 GB+ of RAM) | number of CPUs |
| `APT_MIRROR` | Ubuntu mirror for local builds, e.g. `http://tw.archive.ubuntu.com/ubuntu` | *None* |
