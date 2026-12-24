"""Declarative export and serve profile renderer for DeepSeek-V4.1-Flash-1214.

Renders a sanitized JSON plan for:
  - sm89-tp8  : 8x RTX 4090 D 48 GB (SM89 TP8, Unified v3 + 2x Independent TP8 scaling)
  - sm121-tp4 : 4x NVIDIA DGX Spark GB10 128 GB UMA (SM121 TP4, switched 200 GbE RoCEv2, Unified v3)

Purely declarative: never executes commands, mutates trust stores, or contacts
any remote service.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
from typing import Any


ROOT = Path(__file__).resolve().parent
LOCK_PATH = ROOT / "sources.lock.json"

STOCK_ALIAS = "DeepSeek-V4.1-Flash-1214"
WARMIND_ALIAS = "DeepSeek-V4.1-Flash-1214-Uncensored"
AUTO_ALIAS = "DeepSeek-V4.1-Flash-1214-Auto"
SERVED_ALIASES: dict[str, float] = {
    STOCK_ALIAS: 0.0,
    WARMIND_ALIAS: 1.0,
}

# Verified against jcartu/WARMIND-1214-Steering-Sidecar@5f0776ccd27039f81789e1ef899389462a1f0000.
SIDECAR_FILENAME = "warmind-1214-steering.safetensors"
SIDECAR_SHA256 = "eef3a7cb1d606a58d311ce4ec611592b12ca3ad417dbf4ea783d009582c21b3f"
SIDECAR_SIZE_BYTES = 684_164
SIDECAR_ACTIVE_LAYERS = range(4, 37)  # L4..L36 inclusive (33 layers x 3 tensors = 99 tensors)
SIDECAR_KEY_RE = re.compile(r"^layers\.([0-9]+)\.(alpha|attn_row_gain|direction)$")

CHECKPOINT_REPO = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
CHECKPOINT_REVISION = "1589ebaad349c28fa53ee02584ff0b48c1728522"
UPSTREAM_EXPORT_ALIAS = "deepseek-v4.1-flash-1214"

PUBLISHED_BRANCH = "unified-ds41-20261222"
PUBLISHED_TAG = "ds41-1214-unified-v3.1"
PUBLISHED_TAGS: dict[str, str] = {
    "hyperflare-inference": "ds41-1214-unified-v3.1",
    "hyperflare-recipes": "ds41-1214-unified-v3",
    "flashinfer": "ds41-1214-unified-v3",
}
PUBLISHED_COMMITS: dict[str, str] = {
    "hyperflare-inference": "0c64b5250b968ddbe3a1c3ba35efa1b0e8676ee0",
    "hyperflare-recipes": "c1ac089338146c1bc77f4a480f2adefd4b6890da",
    "flashinfer": "41340752797f12a52b7647dfd7314d3dbf20d162",
}

DEFAULT_PORTS: dict[str, int] = {
    "sm89-tp8": 18418,
    "sm121-tp4": 8000,
}

# 188.88 GiB RAM Engram + 113.6 GiB Selene RAM prefix cache both backed by 2 MiB MAP_HUGETLB
# (size >= 81,920 x 2 MiB pages per socket = 320.0 GiB total on 1 TiB hosts; 48,384/socket =
# 189.0 GiB covers RAM Engram alone with clean 4 KiB fallback for Selene on 512 GiB hosts).
ENGRAM_HUGEPAGES_2M_TOTAL = 163_840
ENGRAM_HUGEPAGES_2M_PER_SOCKET = ENGRAM_HUGEPAGES_2M_TOTAL // 2


@dataclass(frozen=True)
class ProfileSpec:
    name: str
    layer: str
    hardware: str
    deployment: str
    tensor_parallel: int
    multi_host_roce: bool
    default_port: int
    allowed_chunks: tuple[int, ...]
    default_chunk: int
    mla_compute_mode: str
    draft_head_quantization: str | None
    markov_head_quantization: str
    export_reserve: str
    serve_memory_limit: str
    engram_storage: str
    engram_workers: int | None
    engram_cache_size: str | None
    prefix_ram: str
    prefix_disk_default: str | None
    prefix_disk_allowed: tuple[str, ...]
    prefix_disk_drain: str
    use_hugetlb: bool
    explicit_max_connections: int | None
    speculative_token_capacity: int
    speculative_graph_budget: int
    pcie_dma_ring_order: str | None
    w13d_splitk: str | None
    judge_timeout_s: float
    composition_note: str


SPECS: dict[str, ProfileSpec] = {
    "sm89-tp8": ProfileSpec(
        name="sm89-tp8",
        layer="L2",
        hardware="8x RTX 4090 D 48 GB (SM89, Unified v3)",
        deployment="ad102-tp8",
        tensor_parallel=8,
        multi_host_roce=False,
        default_port=DEFAULT_PORTS["sm89-tp8"],
        allowed_chunks=(4096, 8192),
        default_chunk=8192,
        mla_compute_mode="auto",
        draft_head_quantization="mxfp8",  # Shared MXFP8 target+draft LM head on SM89 TP8.
        markov_head_quantization="fp8",
        export_reserve="0",
        serve_memory_limit="-2GiB",
        engram_storage="ram",
        engram_workers=None,
        engram_cache_size=None,
        prefix_ram="128GiB",
        prefix_disk_default="512GiB",
        prefix_disk_allowed=("64GiB", "256GiB", "320GiB", "512GiB", "1024GiB"),
        prefix_disk_drain="on",
        use_hugetlb=True,
        explicit_max_connections=32,
        speculative_token_capacity=128,
        speculative_graph_budget=64,
        pcie_dma_ring_order="0,3,1,2,7,4,6,5",
        w13d_splitk="auto",
        judge_timeout_s=3.5,
        composition_note=(
            "Single-node SM89 TP8 (branch unified-ds41-20261222, tag ds41-1214-unified-v3); "
            "scale 16x 4090 D as 2x Independent TP8 behind a prefix-sticky router "
            "(TP16 and PP2xTP8 rejected)."
        ),
    ),
    "sm121-tp4": ProfileSpec(
        name="sm121-tp4",
        layer="L3",
        hardware="4x NVIDIA DGX Spark GB10 128 GB UMA (SM121 TP4, switched 200 GbE RoCEv2, Unified v3)",
        deployment="gb10-tp4",
        tensor_parallel=4,
        multi_host_roce=True,
        default_port=DEFAULT_PORTS["sm121-tp4"],
        allowed_chunks=(4096, 8192),
        default_chunk=8192,
        mla_compute_mode="bf16",
        draft_head_quantization="nvfp4",  # Stock MXFP8 draft body + #570 norm-weighted MSE NVFP4 draft head.
        markov_head_quantization="fp8",
        export_reserve="4G",
        serve_memory_limit="-10GiB",
        engram_storage="disk",
        engram_workers=2,
        engram_cache_size="8GiB",
        prefix_ram="0",
        prefix_disk_default="192G",
        prefix_disk_allowed=("64G", "128G", "192G", "256G"),
        prefix_disk_drain="120s",
        use_hugetlb=False,
        explicit_max_connections=None,
        speculative_token_capacity=256,
        speculative_graph_budget=80,
        pcie_dma_ring_order=None,
        w13d_splitk=None,
        judge_timeout_s=5.0,
        composition_note=(
            "4-node switched 200 GbE RoCEv2 SM121 TP4 cluster (branch unified-ds41-20261222, "
            "tag ds41-1214-unified-v3); requires vm.nr_hugepages=0, --roce-switch-only, "
            "512 B O_DIRECT Disk Engram (--embedding-table-workers 2), and --prefix-cache-memory 0."
        ),
    ),
}


def load_sources_lock(path: Path = LOCK_PATH) -> dict[str, Any]:
    """Load and verify the pinned sources.lock.json."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema") != "flare-dsf-1214-sources-lock-v1":
        raise ValueError(f"unexpected sources.lock.json schema: {data.get('schema')!r}")
    if data.get("release_tag") != PUBLISHED_TAG:
        raise ValueError(f"sources.lock.json release_tag mismatch: {data.get('release_tag')!r}")
    sidecar = data["model"]["steering_sidecar"]
    if sidecar["sha256"] != SIDECAR_SHA256:
        raise ValueError("sources.lock.json steering sidecar SHA-256 mismatch")
    if data["model"]["checkpoint"]["vision"]["always_on"] is not True:
        raise ValueError("vision must remain always_on=True")
    forks = data.get("published_forks") or {}
    for repo, expected_sha in PUBLISHED_COMMITS.items():
        if forks.get(repo, {}).get("commit") != expected_sha:
            raise ValueError(f"sources.lock.json published_forks[{repo!r}] commit mismatch")
        if forks.get(repo, {}).get("branch") != PUBLISHED_BRANCH:
            raise ValueError(f"sources.lock.json published_forks[{repo!r}] branch mismatch")
        if forks.get(repo, {}).get("tag") != PUBLISHED_TAGS[repo]:
            raise ValueError(f"sources.lock.json published_forks[{repo!r}] tag mismatch")
    return data


def verify_steering_sidecar_bytes(
    raw: bytes,
    *,
    expected_sha256: str | None = SIDECAR_SHA256,
    hidden_size: int | None = None,
) -> dict[str, Any]:
    """Validate pure-data flare-runtime-steering-v1 safetensors bytes without torch."""
    if len(raw) < 16 or len(raw) > 4 << 20:
        raise ValueError(f"steering sidecar size out of bounds: {len(raw)} bytes")
    actual_sha = sha256(raw).hexdigest()
    if expected_sha256 is not None and actual_sha != expected_sha256:
        raise ValueError(f"steering sidecar SHA-256 mismatch: {actual_sha} != {expected_sha256}")
    header_len = int.from_bytes(raw[:8], "little")
    data_base = 8 + header_len
    if header_len == 0 or data_base > len(raw):
        raise ValueError("malformed safetensors header length")
    header = json.loads(raw[8:data_base].decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError("safetensors header must be a JSON object")

    seen_layers: dict[int, set[str]] = {}
    inferred_hidden: int | None = hidden_size
    tensor_count = 0
    for key, meta in header.items():
        if key == "__metadata__":
            continue
        match = SIDECAR_KEY_RE.fullmatch(key)
        if not match:
            raise ValueError(f"unexpected steering sidecar tensor key: {key!r}")
        layer = int(match.group(1))
        field = match.group(2)
        dtype = meta.get("dtype")
        shape = meta.get("shape")
        offsets = meta.get("data_offsets")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(type(x) is int for x in offsets)
            or not (0 <= offsets[0] < offsets[1] <= len(raw) - data_base)
        ):
            raise ValueError(f"invalid data_offsets for {key}")
        if field == "alpha":
            if dtype != "F32" or shape != [] or offsets[1] - offsets[0] != 4:
                raise ValueError(f"{key} must be scalar F32 (4 bytes)")
        else:
            if dtype != "BF16" or not isinstance(shape, list) or len(shape) != 1 or shape[0] <= 0:
                raise ValueError(f"{key} must be 1-D BF16[hidden_size]")
            if inferred_hidden is None:
                inferred_hidden = shape[0]
            elif shape[0] != inferred_hidden:
                raise ValueError(f"{key} hidden_size mismatch: {shape[0]} != {inferred_hidden}")
            if offsets[1] - offsets[0] != inferred_hidden * 2:
                raise ValueError(f"{key} byte length mismatch")
        seen_layers.setdefault(layer, set()).add(field)
        tensor_count += 1

    expected_layers = set(SIDECAR_ACTIVE_LAYERS)
    if set(seen_layers) != expected_layers:
        raise ValueError(
            f"expected active layers L{min(expected_layers)}..L{max(expected_layers)}, "
            f"got {sorted(seen_layers)}"
        )
    required_fields = {"alpha", "attn_row_gain", "direction"}
    for layer, fields in seen_layers.items():
        if fields != required_fields:
            raise ValueError(f"layer {layer} missing required steering tensors: {fields}")

    return {
        "sha256": actual_sha,
        "size_bytes": len(raw),
        "tensor_count": tensor_count,
        "active_layers": [min(expected_layers), max(expected_layers)],
        "hidden_size": inferred_hidden,
        "metadata": header.get("__metadata__", {}),
    }


def verify_steering_sidecar_file(path: Path, *, expected_sha256: str = SIDECAR_SHA256) -> dict[str, Any]:
    """Read and verify a local steering sidecar regular file."""
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"steering sidecar must be a regular file: {path}")
    return verify_steering_sidecar_bytes(path.read_bytes(), expected_sha256=expected_sha256)


def check_dual_socket_hugepages(
    node_pages: dict[int, int],
    *,
    per_socket: int = ENGRAM_HUGEPAGES_2M_PER_SOCKET,
) -> dict[str, Any]:
    """Verify balanced 2 MiB hugepage pools across node0+node1 for dual-socket 8x SM89."""
    missing = [n for n in (0, 1) if node_pages.get(n, 0) < per_socket]
    return {
        "ok": not missing,
        "required_per_socket": per_socket,
        "required_total": per_socket * 2,
        "observed": dict(sorted(node_pages.items())),
        "numa_policy": "MPOL_INTERLEAVE",
        "underprovisioned_nodes": missing,
    }


def _alias_lock_args(alias_flag: str) -> list[str]:
    """Build mandatory dual-alias lock CLI flags."""
    return [
        alias_flag, f"{STOCK_ALIAS}=steering_scale=0.0",
        alias_flag, f"{WARMIND_ALIAS}=steering_scale=1.0",
    ]


def render_profile(
    target: str = "sm89-tp8",
    *,
    prefill_chunk: int | None = None,
    disk_kv_limit: str | None = None,
    port: int | None = None,
    host: str = "127.0.0.1",
    core_path: str = "{core_safetensors}",
    sidecar_path: str = f"./inputs/sidecars/{SIDECAR_FILENAME}",
    global_kv_tap_path: str | None = None,
    rendezvous: str = "<RANK0_ROCE_IP>:29800",
    source_path: str | None = None,
    executable: str = "flare",
    alias_flag: str = "--model-alias",
    check_sidecar: bool = False,
) -> dict[str, Any]:
    """Render a declarative export + serve profile for sm89-tp8 or sm121-tp4."""
    if target not in SPECS:
        raise ValueError(f"unknown target {target!r}; expected one of {sorted(SPECS)}")
    spec = SPECS[target]

    chunk = spec.default_chunk if prefill_chunk is None else prefill_chunk
    if chunk not in spec.allowed_chunks:
        raise ValueError(f"{target} allows prefill_chunk in {spec.allowed_chunks}, got {chunk}")

    if disk_kv_limit is None:
        effective_disk_kv = spec.prefix_disk_default
    elif disk_kv_limit in ("0", "off"):
        effective_disk_kv = None
    elif disk_kv_limit in spec.prefix_disk_allowed:
        effective_disk_kv = disk_kv_limit
    else:
        raise ValueError(
            f"{target} disk_kv_limit {disk_kv_limit!r} not in allowed {spec.prefix_disk_allowed}"
        )

    effective_port = spec.default_port if port is None else port
    if not (1 <= effective_port <= 65535):
        raise ValueError(f"invalid port: {effective_port}")

    sidecar_info: dict[str, Any] | None = None
    if check_sidecar:
        sidecar_info = verify_steering_sidecar_file(Path(sidecar_path))

    lock = load_sources_lock()
    work_root = f"./{target}"
    config_path = f"{work_root}/config.toml"

    if spec.multi_host_roce:
        config_toml = (
            f"[paths]\n"
            f'hub_cache = "./inputs/hub"\n'
            f'core_cache = "{work_root}/cores"\n'
            f'kernel_cache = "{work_root}/kernels"\n\n'
            f"[memory]\n"
            f'reserve = "{spec.export_reserve}"\n\n'
            f"[roce]\n"
            f'devices = ["rocep1s0f1", "roceP2p1s0f1"]\n'
            f"traffic_class = 106\n"
        )
    else:
        config_toml = (
            f"[memory]\n"
            f'reserve = "{spec.export_reserve}"\n\n'
            f"[paths]\n"
            f'hub_cache = "./inputs/hub"\n'
            f'core_cache = "{work_root}/cores"\n'
            f'kernel_cache = "{work_root}/kernels"\n\n'
            f"[preparation]\n"
            f"compile_workers = 24\n"
            f'autotune_effort = "default"\n'
        )

    export_source = source_path if source_path is not None else UPSTREAM_EXPORT_ALIAS
    if spec.multi_host_roce:
        export_placement = [
            "--ranks", str(spec.tensor_parallel),
            "--rendezvous", rendezvous,
            "--gpus", "0",
        ]
    else:
        export_placement = ["--gpus", f"0-{spec.tensor_parallel - 1}"]

    export_argv = [
        "ignition", "export", export_source,
        "--config", config_path,
        *export_placement,
        "--max-concurrency", "32",
        "--image-concurrency", "4",
        "--prefill-chunk-size", str(chunk),
        "--expert-scale-compression", "csf",
        "--mla-compute-mode", spec.mla_compute_mode,
        "--mtp-draft-tokens", "7",
        "--speculative-token-capacity", str(spec.speculative_token_capacity),
        "--speculative-graph-budget", str(spec.speculative_graph_budget),
        "--vocabulary-parallel-sampling",
        "--markov-head-quantization", spec.markov_head_quantization,
        *(
            ["--draft-head-quantization", spec.draft_head_quantization]
            if spec.draft_head_quantization
            else []
        ),
        *(
            ["--global-kv-tap-checkpoint", global_kv_tap_path]
            if global_kv_tap_path
            else []
        ),
        "--steering-sidecar", sidecar_path,
        "--copy-drafting",
        "--packed-prefill",
        "--row-shard-prefill", "--row-shard-attention",
    ]
    if source_path is None:
        export_argv.extend(["--revision", CHECKPOINT_REVISION])

    trust_args = [
        "--config", config_path,
        "--publisher-keys", f"{work_root}/development-publisher.json",
        "--trust-store", f"{work_root}/approved/trust.toml",
    ]

    if spec.multi_host_roce:
        serve_placement = [
            "--rank", "0",
            "--rendezvous", rendezvous,
            "--gpus", "0",
            "--roce-switch-only",
        ]
    else:
        serve_placement = [
            "--deployment", spec.deployment,
            "--tensor-parallel", str(spec.tensor_parallel),
            "--gpus", ",".join(str(i) for i in range(spec.tensor_parallel)),
            # Consumer Ada hosts without ForceP2P RegistryDwords (stock driver or gpu-unlock-ada)
            # pass RmSetPCIERelaxedOrdering={1,2} in doctor.rs but still require this flag.
            "--bypass-performance-check",
        ]

    engram_args = ["--embedding-table-storage", spec.engram_storage]
    if spec.engram_storage == "disk":
        engram_args.extend(["--embedding-table-resident-scales"])
        if spec.engram_cache_size:
            engram_args.extend(["--embedding-table-cache-size", spec.engram_cache_size])
        if spec.engram_workers is not None:
            engram_args.extend(["--embedding-table-workers", str(spec.engram_workers)])

    disk_args: list[str] = []
    if effective_disk_kv:
        disk_args.extend([
            "--prefix-cache-disk", f"{work_root}/kv-cache",
            f"--prefix-cache-drain-on-shutdown={spec.prefix_disk_drain}",
        ])
        if spec.multi_host_roce:
            disk_args.extend(["--prefix-cache-max-age", "168h"])

    serve_argv = [
        executable, "run", core_path,
        *trust_args,
        *serve_placement,
        "--offline",
        "--verify-weights",
        "--host", host,
        "--port", str(effective_port),
        "--no-advertise",
        *_alias_lock_args(alias_flag),
        "--scheduler-policy", "balanced",
        "--max-concurrency", "32",
        f"--memory-limit={spec.serve_memory_limit}",
        "--kv-cache-limit", "memory",
        "--kv-cache-extend", "off",
        *engram_args,
        "--mtp-draft-tokens", "7",
        "--mtp-adaptive-verification",
        *(["--mtp-adaptive-verification-alpha", "1"] if not spec.multi_host_roce else []),
        "--prefix-cache-memory", spec.prefix_ram,
        "--lossless-kv-compression", "off",
        *(
            ["--prefix-cache-disk-limit", effective_disk_kv or "0"]
            if (effective_disk_kv or not spec.multi_host_roce)
            else []
        ),
        *disk_args,
    ]

    if spec.multi_host_roce:
        export_env: dict[str, str] = {
            "HF_HUB_OFFLINE": "1",
        }
        serve_env: dict[str, str] = {
            "HF_HUB_OFFLINE": "1",
        }
        host_prechecks: dict[str, Any] = {
            "self_export_operator_key_only": True,
            "allow_untrusted_forbidden": True,
            "publisher_keys_path": f"{work_root}/development-publisher.json",
            "trust_store_path": f"{work_root}/approved/trust.toml",
            "vm_nr_hugepages_must_be_zero": True,
            "cpuidle_lpi_states_disabled": [1, 2, 3],
            "roce_switch_only": True,
            "disk_kv_disabled": effective_disk_kv is None,
            "gb10_forbidden_tools": ["mstlink", "mlxlink", "mlxconfig", "mstflint"],
        }
    else:
        assert spec.pcie_dma_ring_order is not None and spec.w13d_splitk is not None
        export_env = {
            "HF_HUB_OFFLINE": "1",
            "CUDA_DEVICE_MAX_CONNECTIONS": str(spec.explicit_max_connections),
            "B12X_ONESHOT_HIER4X2_QUANT": "int7",
            "B12X_PCIE_HIER4X2_W12D_QUANT_MIN_BYTES": "40960",
            "B12X_PCIE_DMA_TWIN_PAIRS": "0:7,1:4,2:6,3:5",
            "B12X_PCIE_DMA_RING_ORDER": spec.pcie_dma_ring_order,
            "B12X_PCIE_DMA_FP8": "i4_ring",
            "B12X_PCIE_DMA_FUSED_WAIT": "0",
            "B12X_PCIE_DMA_HIER4X2_2PHASE_AG_MAX_WIRE_BYTES": "1048576",
            "B12X_PCIE_DMA_HIER4X2_2PHASE_RS_MAX_WIRE_BYTES": "0",
            "B12X_SM89_MOE_PREFILL_THRESHOLD": "256",
            "B12X_SM89_W13D_SPLITK": spec.w13d_splitk,
            "B12X_SM89_DSA_FUSED_RESIDENCY2": "1",
            "B12X_SM89_DSA_F16_MMA": "1",
            "B12X_SM89_MOE_PREFILL_BN96": "0",
            "B12X_SM89_MOE_PREFILL_FUSED_CAST": "0",
            "FLARE_SM89_EMBED_A2A": "auto",
            "FLARE_SM89_P2P_KV_GATHER": "sync",
            "FLARE_SM89_P2P_KV_GATHER_MAX_FACTOR": "1",
            "FLARE_SM89_ENGRAM_ALLGATHER_MIN_TOKENS": "64",
            "FLARE_SM89_PACKED_PROPOSAL_CAP": "auto",
            "FLARE_SM89_VERIFY_EXTEND_MIN_TOKENS": "auto",
            "FLARE_SM89_FFN_SHARED_PREQUANT": "auto",
            "FLARE_SM89_SHARED_MXFP8_HEAD": "1",
            "FLARE_EXPORT_RECORD_TEMPLATE": "1",
        }
        serve_env = {
            "HF_HUB_OFFLINE": "1",
            "CUDA_DEVICE_MAX_CONNECTIONS": str(spec.explicit_max_connections),
            "B12X_PCIE_DMA_RING_ORDER": spec.pcie_dma_ring_order,
            "B12X_PCIE_DMA_TWIN_PAIRS": "0:7,1:4,2:6,3:5",
            "B12X_PCIE_DMA_FP8": "i4_ring",
            "B12X_PCIE_DMA_FUSED_WAIT": "0",
            "B12X_PCIE_DMA_HIER4X2_2PHASE_AG_MAX_WIRE_BYTES": "1048576",
            "B12X_PCIE_DMA_HIER4X2_2PHASE_RS_MAX_WIRE_BYTES": "0",
            # Auto-gated on nv_get_compound_order in /proc/kallsyms with clean 4K/THP fallback.
            "FLARE_HOST_HUGETLB": "1",
            "FLARE_COPY_GATE_DEFER_ACTIVE_PCT": "25",
        }
        host_prechecks = {
            "self_export_operator_key_only": True,
            "allow_untrusted_forbidden": True,
            "publisher_keys_path": f"{work_root}/development-publisher.json",
            "trust_store_path": f"{work_root}/approved/trust.toml",
            "trust_enrollment_note": (
                "ignition export emits development-publisher.json beside config.toml; "
                "complete one-time interactive TTY trust approval (or one-time local "
                "fingerprint approval) to populate approved/trust.toml before unattended serve."
            ),
            "hugetlb_kallsyms_gate": "grep -q nv_get_compound_order /proc/kallsyms",
            "dual_socket_numa_interleave": True,
            "nr_hugepages_2m_per_socket": ENGRAM_HUGEPAGES_2M_PER_SOCKET,
            "cuda_device_max_connections": 32,
            "disk_kv_disabled": effective_disk_kv is None,
            "bypass_performance_check_reason": (
                "doctor.rs passes RmSetPCIERelaxedOrdering={1,2}, but stock-driver or "
                "gpu-unlock-ada consumer Ada hosts omit consumer ForceP2P RegistryDwords"
            ),
        }

    return {
        "schema": "flare-dsf-1214-profile-v1",
        "release_tag": PUBLISHED_TAG,
        "target": target,
        "layer": spec.layer,
        "hardware": spec.hardware,
        "deployment": spec.deployment,
        "tensor_parallel": spec.tensor_parallel,
        "composition_note": spec.composition_note,
        "published_forks": {
            repo: {
                "url": info["url"],
                "branch": info["branch"],
                "tag": info["tag"],
                "commit": info["commit"],
            }
            for repo, info in lock["published_forks"].items()
        },
        "upstream_baseline": {
            repo: info["commit"] for repo, info in lock["upstream_baseline"].items()
        },
        "checkpoint": {
            "repository": CHECKPOINT_REPO,
            "revision": CHECKPOINT_REVISION,
            "alias": UPSTREAM_EXPORT_ALIAS,
            "vision_always_on": True,
            "vision_encoder": "deepseek_v41_vision",
            "image_concurrency": 4,
        },
        "steering_sidecar": {
            "repository": lock["model"]["steering_sidecar"]["repository"],
            "revision": lock["model"]["steering_sidecar"]["revision"],
            "path": sidecar_path,
            "sha256": SIDECAR_SHA256,
            "size_bytes": SIDECAR_SIZE_BYTES,
            "verified": sidecar_info is not None,
            "verification": sidecar_info,
        },
        "alias_lock": {
            "mandatory": True,
            "client_core_parameters_policy": "reject_400_and_grpc_permission_denied",
            "aliases": dict(SERVED_ALIASES),
            "optional_auto_gateway": {
                "model_id": AUTO_ALIAS,
                "script": "./gateway/serve-gateway.sh",
                "judge_timeout_s": spec.judge_timeout_s,
            },
        },
        "knobs": {
            "prefill_chunk": chunk,
            "mla_compute_mode": spec.mla_compute_mode,
            "draft_head_quantization": spec.draft_head_quantization or "shared_bf16_target",
            "markov_head_quantization": spec.markov_head_quantization,
            "copy_drafting": True,
            "packed_prefill": True,
            "global_kv_tap": global_kv_tap_path or "optional",
            "engram_storage": spec.engram_storage,
            "engram_workers": spec.engram_workers,
            "prefix_ram": spec.prefix_ram,
            "prefix_disk": effective_disk_kv or "off",
            "kv_cache_extend": "off",
            "max_concurrency": 32,
            "mtp_draft_tokens": 7,
            "speculative_token_capacity": spec.speculative_token_capacity,
            "speculative_graph_budget": spec.speculative_graph_budget,
        },
        "host_prechecks": host_prechecks,
        "config_path": config_path,
        "config_toml": config_toml,
        "export_env": export_env,
        "export_argv": export_argv,
        "serve_env": serve_env,
        "serve_argv": serve_argv,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("target", nargs="?", default="sm89-tp8", choices=sorted(SPECS))
    parser.add_argument("--prefill-chunk", type=int, default=None)
    parser.add_argument("--disk-kv-limit", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--core", dest="core_path", default="{core_safetensors}")
    parser.add_argument("--sidecar", dest="sidecar_path", default=f"./inputs/sidecars/{SIDECAR_FILENAME}")
    parser.add_argument("--global-kv-tap", dest="global_kv_tap_path", default=None)
    parser.add_argument("--rendezvous", default="<RANK0_ROCE_IP>:29800")
    parser.add_argument("--source", dest="source_path", default=None)
    parser.add_argument("--executable", default="flare")
    parser.add_argument("--alias-flag", default="--model-alias")
    parser.add_argument("--check-sidecar", action="store_true")
    args = parser.parse_args(argv)
    try:
        rendered = render_profile(
            args.target,
            prefill_chunk=args.prefill_chunk,
            disk_kv_limit=args.disk_kv_limit,
            port=args.port,
            host=args.host,
            core_path=args.core_path,
            sidecar_path=args.sidecar_path,
            global_kv_tap_path=args.global_kv_tap_path,
            rendezvous=args.rendezvous,
            source_path=args.source_path,
            executable=args.executable,
            alias_flag=args.alias_flag,
            check_sidecar=args.check_sidecar,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(rendered, indent=2, sort_keys=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
