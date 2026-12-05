# ==========================================
# ROCm-vllm-webui-gfx1151: vLLM (ROCm) + Web UI for AMD Strix Halo (gfx1151)
# Build args:
#   BASE_IMAGE       ROCm PyTorch base image (same one as the Unsloth / llama.cpp images)
#   VLLM_REF         vLLM branch / tag / commit (default: the tested commit below)
#   VLLM_CACHE_BUST  any string; changing it re-clones vLLM (CI passes the date)
# ==========================================
ARG BASE_IMAGE=rocm/pytorch:rocm10.2.0_ubuntu24.04_py3.12_pytorch_release_2.14.0
FROM ${BASE_IMAGE}

# Tested commit (2026-12-05). Newer commits may need the patches in patches/ updated.
ARG VLLM_REF=c5d66f10adaba91a420ffc3ce999d65285cb4376
ARG VLLM_CACHE_BUST=""
ARG MAX_JOBS=""
# Optional Ubuntu mirror for local builds, e.g. http://tw.archive.ubuntu.com/ubuntu
ARG APT_MIRROR=""

LABEL org.opencontainers.image.title="ROCm-vllm-webui-gfx1151"
LABEL org.opencontainers.image.authors="calou code platform"
LABEL org.opencontainers.image.description="[CCP] vLLM web UI for gfx1151 (ROCm 10.2)."

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    HSA_OVERRIDE_GFX_VERSION=11.5.1 \
    HF_HUB_DISABLE_XET=1 \
    SHELL=/bin/bash \
    PYTORCH_ROCM_ARCH=gfx1151 \
    VLLM_TARGET_DEVICE=rocm \
    HIP_FORCE_DEV_KERNARG=1 \
    MIOPEN_FIND_MODE=FAST

USER root
WORKDIR /spc

RUN if [ -n "$APT_MIRROR" ]; then \
        sed -i "s|http://archive.ubuntu.com/ubuntu|$APT_MIRROR|g; s|http://security.ubuntu.com/ubuntu|$APT_MIRROR|g" \
            /etc/apt/sources.list.d/ubuntu.sources /etc/apt/sources.list 2>/dev/null; fi && \
    printf 'Acquire::Retries "5";\nAcquire::http::Timeout "30";\nAcquire::https::Timeout "30";\n' > /etc/apt/apt.conf.d/80-retries && \
    apt-get update -y && \
    apt-get install -y --no-install-recommends curl git ca-certificates build-essential cmake ninja-build \
        ffmpeg libnuma-dev rustc cargo && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

# Lock the ROCm torch stack from the base image so no dependency can swap it for a CUDA build
RUN pip freeze | grep -iE '^(torch|torchvision|torchaudio|pytorch-triton-rocm|triton)==' > /spc/constraints.txt && \
    cat /spc/constraints.txt

# ------------------------------------------
# vLLM from source, gfx1151 only
#   requirements/rocm.txt minus packages that are not needed for single-host serving
#   (multi-node transfer engine, remote model streaming, test tools)
# ------------------------------------------
RUN echo "cache bust: ${VLLM_CACHE_BUST}" && \
    git clone https://github.com/vllm-project/vllm.git /spc/vllm && \
    cd /spc/vllm && git checkout "${VLLM_REF}" && git log -1 --format='vLLM %h %cd' | tee /spc/vllm-commit.txt && \
    grep -vE '^\s*(mooncake|runai-model-streamer|tensorizer|pytest|datasets)' requirements/rocm.txt > requirements/rocm-slim.txt && \
    pip install --no-cache-dir -c /spc/constraints.txt -r requirements/rocm-slim.txt && \
    pip install --no-cache-dir -c /spc/constraints.txt "setuptools-scm>=8" "setuptools-rust>=1.9.0" "setuptools>=78.1.1,<80" ninja && \
    python3 -c "import torch; assert torch.version.hip, 'torch was replaced by a non-ROCm build'"

# Compile (gfx1151 only). Separate layer, so a failed compile does not re-download the dependencies.
RUN cd /spc/vllm && \
    ROOT="$(rocm-sdk path --root)" && \
    export ROCM_PATH="$ROOT" HIP_PATH="$ROOT" CMAKE_PREFIX_PATH="$(rocm-sdk path --cmake)" \
           MAX_JOBS="${MAX_JOBS:-$(nproc)}" && \
    pip wheel --no-build-isolation --no-deps -w /spc/dist -v . > /spc/vllm-build.log 2>&1 || \
        { tail -80 /spc/vllm-build.log; exit 1; } && \
    tail -5 /spc/vllm-build.log && \
    cd /spc && rm -rf /spc/vllm /spc/vllm-build.log

# Install the wheel without its dependency list: the dependencies were installed from
# requirements/rocm-slim.txt above, and this skips the packages left out on purpose.
# Separate layer, so a failed install does not throw the compiled wheel away.
RUN pip install --no-cache-dir --no-deps /spc/dist/vllm-*.whl && rm -rf /spc/dist && \
    python3 -c "import torch; assert torch.version.hip, 'torch was replaced by a non-ROCm build'" && \
    python3 -c "import vllm, vllm._C; print('vllm', vllm.__version__)"

# vLLM detects the GPU through amdsmi. The ROCm SDK in the base image ships the amdsmi
# Python bindings as sources only (share/amd_smi); put them on the path, where they
# load the SDK's own libamd_smi.
RUN SP="$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')" && \
    echo "$(rocm-sdk path --root)/share/amd_smi" > "$SP/rocm-amdsmi.pth" && \
    python3 -c "import amdsmi; print('amdsmi', amdsmi.__file__)"

# Fixes for vLLM bugs hit on gfx1151, applied to the installed Python sources
# (see patches/README.md). A patch that no longer applies fails the build on purpose.
COPY patches /spc/patches
RUN SP="$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')" && \
    for p in /spc/patches/*.patch; do echo "applying $p"; patch -d "$SP" -p1 --forward < "$p" || exit 1; done && \
    rm -rf /spc/patches && python3 -c "import vllm"

RUN pip install --no-cache-dir --retries 10 --timeout 60 -c /spc/constraints.txt \
        "fastapi>=0.115" "uvicorn>=0.30" "httpx>=0.27" "huggingface_hub>=0.34.0"

ENV WORKSPACE_ROOT=/root/workspace \
    port=7890 \
    vllm_port=8090 \
    vllm_public=0 \
    vllm_api_key="" \
    password="" \
    PUID="" \
    PGID=""

# ------------------------------------------
# Web UI
# ------------------------------------------
WORKDIR /opt/vllm-web
COPY vllm_common.py download.py server.py run.sh /opt/vllm-web/
COPY web /opt/vllm-web/web
RUN chmod +x /opt/vllm-web/run.sh && mkdir -p /root/workspace

WORKDIR /root/workspace
EXPOSE 7890 8090
CMD ["/opt/vllm-web/run.sh"]
