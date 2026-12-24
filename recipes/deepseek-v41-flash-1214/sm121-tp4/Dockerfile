# syntax=docker/dockerfile:1
# Reproducible ARM64 (aarch64) container build for DeepSeek-V4.1-Flash-1214
# Target: SM121 TP4 (4x NVIDIA DGX Spark GB10 128 GB UMA, switched 200 GbE RoCEv2 — Unified v3)
#
# Builds directly from our published public unified-ds41-20261222 fork branches
# (release tag: ds41-1214-unified-v3.1, pinned to exact silicon-verified SHAs):
#   - https://github.com/hughmadden/hyperflare-inference/tree/unified-ds41-20261222
#   - https://github.com/hughmadden/hyperflare-recipes/tree/unified-ds41-20261222
#   - https://github.com/hughmadden/flashinfer/tree/unified-ds41-20261222
#
# Security hardening (Items 20 & 21):
#   - Digest-pinned base image; hash-verified rustup-init 1.29.4
#   - Non-root runtime user `flare` (UID 10001); pair with ../seccomp-io-uring.json and :ro mounts
#
# Build directly on an ARM64 DGX Spark host (no --build-arg overrides required):
#   docker build -t flare-ds41-1214-sm121:latest ./sm121-tp4

FROM nvcr.io/nvidia/pytorch:26.08-py3@sha256:237ecf9ac7373daf91b31bb4f86651ce1ce57b676366ed435aa1aba61dad81d5

ARG FLASHINFER_REPO=https://github.com/hughmadden/flashinfer.git
ARG FLASHINFER_REF=41340752797f12a52b7647dfd7314d3dbf20d162
ARG HYPERFLARE_RECIPES_REPO=https://github.com/hughmadden/hyperflare-recipes.git
ARG HYPERFLARE_RECIPES_REF=c1ac089338146c1bc77f4a480f2adefd4b6890da
ARG HYPERFLARE_INFERENCE_REPO=https://github.com/hughmadden/hyperflare-inference.git
ARG HYPERFLARE_INFERENCE_REF=99267482f902314d6e1f045a20eea647e0c97581

ENV DEBIAN_FRONTEND=noninteractive \
    CUDA_HOME=/usr/local/cuda \
    RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo \
    PATH=/usr/local/cargo/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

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
        libibverbs-dev \
        libibverbs1 \
        ibverbs-providers \
        rdma-core \
        protobuf-compiler \
        git \
        curl \
        numactl \
        libnuma-dev \
    && rm -rf /var/lib/apt/lists/*

ARG RUSTUP_INIT_VERSION=1.29.4
ARG RUSTUP_INIT_SHA256=62688ed6e38d7331725d3d7d6029811188350be85d74f07f6edf22929a8a9125
RUN curl --proto '=https' --tlsv1.2 -sSf \
        "https://static.rust-lang.org/rustup/archive/${RUSTUP_INIT_VERSION}/aarch64-unknown-linux-gnu/rustup-init" \
        -o /tmp/rustup-init \
    && echo "${RUSTUP_INIT_SHA256}  /tmp/rustup-init" | sha256sum -c - \
    && chmod 0755 /tmp/rustup-init \
    && /tmp/rustup-init -y --profile minimal --default-toolchain 1.94.1 \
    && rm -f /tmp/rustup-init \
    && rustc --version && cargo --version && nvcc --version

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

RUN pip install --no-cache-dir \
        "transformers[torch,vision,chat_template]==5.23.0" \
        "cuda-python==13.3.1" \
        "cuda-tile[tileiras]==1.6.0" \
        "safetensors==0.8.0" \
        "tokenizers==0.23.2" \
        "huggingface-hub[hf_xet]==1.33.0" \
        "accelerate==1.14.0" \
        "Pillow==12.3.0" \
        "aiohttp==3.14.5" \
        "cryptography>=46,<52" \
        "protobuf>=7.36.2,<8" \
        "rich==15.0.0" \
        "apache-tvm-ffi==0.1.12" \
        "nvidia-cutlass-dsl[cu13]==4.8.1" \
        "nvidia-cudnn-frontend>=1.32.0,<2" \
        "einops==0.8.2" "filelock==3.29.0" "nccl-extensions>=0.1.0,<1" "nccl4py>=0.4.1,<1" \
        "ninja==1.13.0" "nvidia-ml-py==13.610.43" "packaging==26.0" \
        "requests==2.33.1" "tabulate==0.10.0" "tqdm==4.67.3" "click==8.3.3" "setuptools==81.0.0" \
        "maturin>=1.9,<2" "pytest==9.1.1" "tiktoken>=0.12,<1"

RUN --mount=type=cache,target=/usr/local/cargo/registry \
    pip install --no-deps --no-build-isolation /workspace/hyperflare-inference/heliopause \
    && BUILD_NVEP=0 pip install --no-deps --no-build-isolation -e /workspace/flashinfer \
    && pip install --no-deps --no-build-isolation -e /workspace/hyperflare-inference \
    && pip install --no-deps --no-build-isolation -e /workspace/hyperflare-recipes

# Item 20: run serving processes as dedicated non-root user `flare` (UID 10001).
RUN groupadd --gid 10001 flare \
    && useradd --uid 10001 --gid 10001 --create-home --shell /bin/bash flare \
    && chown -R flare:flare /workspace

USER flare
CMD ["/bin/bash"]
