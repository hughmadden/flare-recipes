# syntax=docker/dockerfile:1
# Reproducible CUDA 13.2 container build for DeepSeek-V4.1-Flash-1214
# Target: SM89 TP8 (8x RTX 4090 D 48 GB, Ada Lovelace — Unified Rebaseline v3)
#
# Builds directly from our published public unified-ds41-20261222 fork branches
# (release tag: ds41-1214-unified-v3.1, pinned to exact silicon-verified SHAs):
#   - https://github.com/hughmadden/hyperflare-inference/tree/unified-ds41-20261222
#   - https://github.com/hughmadden/hyperflare-recipes/tree/unified-ds41-20261222
#   - https://github.com/hughmadden/flashinfer/tree/unified-ds41-20261222
#
# Security hardening (Items 20 & 21):
#   - Digest-pinned base image and uv >= 0.13.4; hash-verified rustup-init 1.29.4
#   - Non-root runtime user `flare` (UID 10001); pair with ../seccomp-io-uring.json and :ro mounts
#
# Build out of the box (no --build-arg overrides required):
#   docker build -t flare-ds41-1214-sm89:latest ./sm89-tp8

FROM nvidia/cuda:13.2.1-devel-ubuntu24.04@sha256:0e1f7b8e96fa9ec5e36d4709a38c62df7b5665977446081811c12b8234d874bf

ARG FLASHINFER_REPO=https://github.com/hughmadden/flashinfer.git
ARG FLASHINFER_REF=41340752797f12a52b7647dfd7314d3dbf20d162
ARG HYPERFLARE_RECIPES_REPO=https://github.com/hughmadden/hyperflare-recipes.git
ARG HYPERFLARE_RECIPES_REF=c1ac089338146c1bc77f4a480f2adefd4b6890da
ARG HYPERFLARE_INFERENCE_REPO=https://github.com/hughmadden/hyperflare-inference.git
ARG HYPERFLARE_INFERENCE_REF=0c64b5250b968ddbe3a1c3ba35efa1b0e8676ee0

ENV DEBIAN_FRONTEND=noninteractive \
    CUDA_HOME=/usr/local/cuda \
    RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo \
    UV_LINK_MODE=copy \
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

COPY --from=ghcr.io/astral-sh/uv:0.13.4@sha256:f0a9c230906ab004ce4786b6e0c60995e30b2bdf585c51377026838573720993 /uv /uvx /usr/local/bin/

ARG RUSTUP_INIT_VERSION=1.29.4
ARG RUSTUP_INIT_SHA256=dd881cd289f588cae10e098b675fe77e2dc66cba7246a2ef2381f33a0f363c13
RUN curl --proto '=https' --tlsv1.2 -sSf \
        "https://static.rust-lang.org/rustup/archive/${RUSTUP_INIT_VERSION}/x86_64-unknown-linux-gnu/rustup-init" \
        -o /tmp/rustup-init \
    && echo "${RUSTUP_INIT_SHA256}  /tmp/rustup-init" | sha256sum -c - \
    && chmod 0755 /tmp/rustup-init \
    && /tmp/rustup-init -y --profile minimal --default-toolchain 1.94.1 \
    && rm -f /tmp/rustup-init \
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
    && uv pip install --python /workspace/.venv/bin/python \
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
        "aiohttp==3.14.5" \
        "cryptography>=46,<52" \
        "protobuf>=7.36.2,<8" \
        "rich==15.0.0" \
        "apache-tvm-ffi==0.1.12" \
        "nvidia-cutlass-dsl[cu13]==4.8.1" \
        "nvidia-cudnn-frontend>=1.32.0,<2" \
        "einops==0.8.2" "filelock==3.29.0" "nccl-extensions>=0.1.0,<1" "nccl4py>=0.4.1,<1" \
        "ninja==1.13.0" "numpy==2.1.0" "nvidia-ml-py==13.610.43" "packaging==26.0" \
        "requests==2.33.1" "tabulate==0.10.0" "tqdm==4.67.3" "click==8.3.3" "setuptools==81.0.0" \
        "maturin>=1.9,<2" "pytest==9.1.1" "tiktoken>=0.12,<1"

RUN --mount=type=cache,target=/usr/local/cargo/registry \
    uv pip install --python /workspace/.venv/bin/python --no-deps --no-build-isolation /workspace/hyperflare-inference/heliopause \
    && BUILD_NVEP=0 uv pip install --python /workspace/.venv/bin/python --no-deps --no-build-isolation -e /workspace/flashinfer \
    && uv pip install --python /workspace/.venv/bin/python --no-deps --no-build-isolation -e /workspace/hyperflare-inference \
    && uv pip install --python /workspace/.venv/bin/python --no-deps --no-build-isolation -e /workspace/hyperflare-recipes

# Item 20: run serving processes as dedicated non-root user `flare` (UID 10001).
RUN groupadd --gid 10001 flare \
    && useradd --uid 10001 --gid 10001 --create-home --shell /bin/bash flare \
    && chown -R flare:flare /workspace

USER flare
CMD ["/bin/bash"]
