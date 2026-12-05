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
    -p 7890:7890 \
    -v ~/Docker/rocm-vllm-webui-gfx1151:/root/workspace \
    ghcr.io/caloutw/rocm-vllm-webui-gfx1151:latest
```

* One port serves both: the web console at `/admin`, and vLLM's OpenAI-compatible API (`/v1/...`, plus `/health`, `/metrics` and the rest of vLLM's routes) at every other path.
* `--ipc=host` gives vLLM enough shared memory.
* `--group-add` takes numeric GIDs: on some hosts `/dev/kfd` belongs to a `render` group that does not exist inside the container.

## Use

Open the following URL in your browser:

```text
http://localhost:7890/admin
```

| Page | What it does |
|---|---|
| 儀表板 (Dashboard) | Requests running and waiting, generation / prefill tokens/s, KV cache usage, time to first token, completed requests, GPU memory; charts of the last 30 minutes (from vLLM's `/metrics`) |
| 模型 (Models) | Local models with their quantization and size; load one into vLLM, delete, or download from Hugging Face |
| 服務設定 (Serving) | Start / stop / restart vLLM: context length, GPU memory share, max concurrent requests, KV cache dtype, reasoning and tool-call parsers, MTP speculative decoding, extra flags and environment variables; live log |
| 對話測試 (Chat) | Multi-turn chat test, with the reasoning shown separately, time to first token and tokens/s |

The OpenAI-compatible API is on the same port, at `http://localhost:7890/v1`.

## Environment variables

| Variable | Description | Default |
|---|---|---|
| `port` | Port for the web console and the API | `7890` |
| `vllm_port` | Port vLLM listens on inside the container (not published) | `8090` |
| `vllm_api_key` | Require this API key on the API (`Authorization: Bearer ...`) | *None* |
| `cors_origins` | Origins allowed to call the API from a browser, comma-separated (`*` = any) | `*` |
| `password` | Ask for this password when opening `/admin` (any username). The API is not covered: use `vllm_api_key` | *None* |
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
