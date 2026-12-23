# syntax=docker/dockerfile:1
# Reproducible CUDA 13.2 container build for DeepSeek-V4.1-Flash-1214
# Target: SM89 TP8 (8x RTX 4090 D 48 GB, Ada Lovelace — Unified Rebaseline v3)
#
# Builds directly from our published public unified-ds41-20261222 fork branches
# (release tag: ds41-1214-unified-v3, pinned to exact silicon-verified SHAs):
#   - https://github.com/hughmadden/hyperflare-inference/tree/unified-ds41-20261222
#   - https://github.com/hughmadden/hyperflare-recipes/tree/unified-ds41-20261222
#   - https://github.com/hughmadden/flashinfer/tree/unified-ds41-20261222
#
# Build out of the box (no --build-arg overrides required):
#   docker build -t flare-ds41-1214-sm89:latest ./sm89-tp8

FROM nvidia/cuda:13.2.1-devel-ubuntu24.04

ARG FLASHINFER_REPO=https://github.com/hughmadden/flashinfer.git
ARG FLASHINFER_REF=41340752797f12a52b7647dfd7314d3dbf20d162
ARG HYPERFLARE_RECIPES_REPO=https://github.com/hughmadden/hyperflare-recipes.git
ARG HYPERFLARE_RECIPES_REF=c1ac089338146c1bc77f4a480f2adefd4b6890da
ARG HYPERFLARE_INFERENCE_REPO=https://github.com/hughmadden/hyperflare-inference.git
ARG HYPERFLARE_INFERENCE_REF=105fb60a1e5e1b093225a0be8a47796b4e8bb04f

ENV DEBIAN_FRONTEND=noninteractive \
    CUDA_HOME=/usr/local/cuda \
    RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo \
    UV_LINK_MODE=copy \
    UV_PYTHON=/usr/bin/python3.12 \
    VIRTUAL_ENV=/workspace/.venv \
    PATH=/workspace/.venv/bin:/usr/local/cargo/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        build-essential \
        cmake \
        ninja-build \
        nasm \
        pkg-config \
        libssl-dev \
        liburing-dev \
        protobuf-compiler \
        git \
        curl \
        numactl \
        libnuma-dev \
        pciutils \
        python3.12 \
        python3.12-dev \
        python3.12-venv \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.11.3 /uv /uvx /usr/local/bin/

RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
    | sh -s -- -y --profile minimal --default-toolchain 1.94.1 \
    && rustc --version && cargo --version && uv --version && nvcc --version

WORKDIR /workspace

RUN set -eu; \
    clone_ref() { \
        url="$1"; ref="$2"; dest="$3"; \
        if git clone --depth 1 --branch "$ref" "$url" "$dest" 2>/dev/null; then \
            return 0; \
        fi; \
        rm -rf "$dest"; \
        mkdir -p "$dest"; \
        git -C "$dest" init -q; \
        git -C "$dest" remote add origin "$url"; \
        if git -C "$dest" fetch --depth 1 origin "$ref" 2>/dev/null; then \
            git -C "$dest" checkout -q FETCH_HEAD; \
            return 0; \
        fi; \
        rm -rf "$dest"; \
        git clone "$url" "$dest"; \
        git -C "$dest" checkout "$ref"; \
    }; \
    clone_ref "$FLASHINFER_REPO" "$FLASHINFER_REF" /workspace/flashinfer; \
    git -C /workspace/flashinfer submodule update --init --recursive --depth 1; \
    clone_ref "$HYPERFLARE_RECIPES_REPO" "$HYPERFLARE_RECIPES_REF" /workspace/hyperflare-recipes; \
    clone_ref "$HYPERFLARE_INFERENCE_REPO" "$HYPERFLARE_INFERENCE_REF" /workspace/hyperflare-inference

RUN --mount=type=cache,target=/usr/local/cargo/registry \
    cargo build --locked --release \
        --manifest-path /workspace/hyperflare-inference/flare-cli/Cargo.toml \
        --bin flare \
    && install -Dm755 /workspace/hyperflare-inference/flare-cli/target/release/flare /usr/local/bin/flare \
    && strip /usr/local/bin/flare

RUN uv venv /workspace/.venv --python /usr/bin/python3.12 \
    && uv pip install \
        --extra-index-url https://download.pytorch.org/whl/cu132 \
        --index-strategy unsafe-best-match \
        "torch==2.14.1+cu132" \
        "torchvision==0.29.1+cu132" \
        "transformers[torch,vision,chat_template]==5.23.0" \
        "cuda-python==13.3.1" \
        "cuda-tile[tileiras]==1.6.0" \
        "safetensors==0.8.0" \
        "tokenizers==0.23.2" \
        "huggingface-hub[hf_xet]==1.33.0" \
        "accelerate==1.14.0" \
        "Pillow==12.3.0" \
        "cryptography>=46,<52" \
        "protobuf>=7.36.2,<8" \
        "rich>=13" \
        "apache-tvm-ffi>=0.1.11,<0.2" \
        "nvidia-cutlass-dsl[cu13]>=4.8.0" \
        "nvidia-cudnn-frontend>=1.32.0" \
        "einops" "filelock" "nccl-extensions>=0.1.0" "nccl4py>=0.4.1" \
        "ninja" "numpy" "nvidia-ml-py" "packaging>=24.2" \
        "requests" "tabulate" "tqdm" "click" "setuptools>=77" \
        "maturin>=1.9,<2" "pytest>=9,<10" "tiktoken>=0.12,<1"

RUN --mount=type=cache,target=/usr/local/cargo/registry \
    uv pip install --no-deps --no-build-isolation /workspace/hyperflare-inference/heliopause \
    && BUILD_NVEP=0 uv pip install --no-deps --no-build-isolation -e /workspace/flashinfer \
    && uv pip install --no-deps --no-build-isolation -e /workspace/hyperflare-inference \
    && uv pip install --no-deps --no-build-isolation -e /workspace/hyperflare-recipes

CMD ["/bin/bash"]
