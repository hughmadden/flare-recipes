"""Declarative export and serve profile renderer for DeepSeek-V4.1-Flash-1214 (SM89 TP8).

Renders a sanitized JSON plan for:
  - sm89-tp8 : 8x RTX 4090 D 48 GB (SM89 Wave 2C RC, plus 2x Independent TP8 scaling)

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

PUBLISHED_BRANCH = "sm89-ds41-1214"
PUBLISHED_COMMITS: dict[str, str] = {
    "hyperflare-inference": "2835d1433c6e8c36792b7938401afc680c93f848",
    "hyperflare-recipes": "ebda05f8115fa3a3a93eb5ca303570e3fb34742f",
    "flashinfer": "31da676c3e76ebe80c8dbe10ecf09aec77ebed07",
}

DEFAULT_PORTS: dict[str, int] = {
    "sm89-tp8": 18418,
}

# 188.88 GiB RAM Engram backed by 2 MiB MAP_HUGETLB (96,704 pages = 48,352/socket observed;
# size >= 48,384 x 2 MiB pages per socket = 189.0 GiB total). Selene's 224.0 GiB split DRAM
# prefix cache uses 4 KiB-pinned host RAM, so keeping nr_hugepages at ~189 GiB prevents OOM
# on 512 GiB hosts (larger 1 TiB hosts may optionally pre-allocate more).
ENGRAM_HUGEPAGES_2M_TOTAL = 96_768
ENGRAM_HUGEPAGES_2M_PER_SOCKET = ENGRAM_HUGEPAGES_2M_TOTAL // 2


@dataclass(frozen=True)
class ProfileSpec:
    name: str
    layer: str
    hardware: str
    deployment: str
    tensor_parallel: int
    default_port: int
    allowed_chunks: tuple[int, ...]
    default_chunk: int
    mla_compute_mode: str
    draft_head_quantization: str | None
    markov_head_quantization: str
    export_reserve: str
    serve_memory_limit: str
    engram_storage: str
    prefix_ram: str
    prefix_disk_default: str | None
    prefix_disk_allowed: tuple[str, ...]
    use_hugetlb: bool
    explicit_max_connections: int | None
    speculative_token_capacity: int
    pcie_dma_ring_order: str
    w13d_splitk: str
    composition_note: str


SPECS: dict[str, ProfileSpec] = {
    "sm89-tp8": ProfileSpec(
        name="sm89-tp8",
        layer="L2",
        hardware="8x RTX 4090 D 48 GB (SM89, Wave 2C RC)",
        deployment="ad102-tp8",
        tensor_parallel=8,
        default_port=DEFAULT_PORTS["sm89-tp8"],
        allowed_chunks=(4096,),
        default_chunk=4096,
        mla_compute_mode="auto",
        draft_head_quantization=None,  # Ada shares BF16 target head with DSpark.
        markov_head_quantization="fp8",
        export_reserve="0",
        serve_memory_limit="-2GiB",
        engram_storage="ram",
        prefix_ram="256GiB",
        prefix_disk_default=None,  # Disk KV OFF on SM89 TP8 by default.
        prefix_disk_allowed=(),
        use_hugetlb=True,
        explicit_max_connections=32,
        speculative_token_capacity=128,
        pcie_dma_ring_order="0,1,2,3,5,7,6,4",
        w13d_splitk="auto",
        composition_note=(
            "Single-node SM89 TP8 (published branch sm89-ds41-1214); scale 16x 4090 D as "
            "2x Independent TP8 behind a prefix-sticky router (TP16 and PP2xTP8 rejected)."
        ),
    ),
}


def load_sources_lock(path: Path = LOCK_PATH) -> dict[str, Any]:
    """Load and verify the pinned sources.lock.json."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema") != "flare-dsf-1214-sources-lock-v1":
        raise ValueError(f"unexpected sources.lock.json schema: {data.get('schema')!r}")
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
    source_path: str | None = None,
    executable: str = "flare",
    alias_flag: str = "--model-alias",
    check_sidecar: bool = False,
) -> dict[str, Any]:
    """Render a declarative export + serve profile for sm89-tp8."""
    if target not in SPECS:
        raise ValueError(f"unknown target {target!r}; expected one of {sorted(SPECS)}")
    spec = SPECS[target]

    chunk = spec.default_chunk if prefill_chunk is None else prefill_chunk
    if chunk not in spec.allowed_chunks:
        raise ValueError(f"{target} allows prefill_chunk in {spec.allowed_chunks}, got {chunk}")

    if disk_kv_limit is None or disk_kv_limit in ("0", "off"):
        effective_disk_kv = None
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
    config_toml = (
        f"[memory]\n"
        f'reserve = "{spec.export_reserve}"\n\n'
        f"[paths]\n"
        f'hub_cache = "./inputs/hub"\n'
        f'core_cache = "{work_root}/cores"\n'
        f'kernel_cache = "{work_root}/kernels"\n'
    )

    export_source = source_path if source_path is not None else UPSTREAM_EXPORT_ALIAS
    export_argv = [
        "ignition", "export", export_source,
        "--config", config_path,
        "--gpus", f"0-{spec.tensor_parallel - 1}",
        "--max-concurrency", "32",
        "--image-concurrency", "4",
        "--prefill-chunk-size", str(chunk),
        "--expert-scale-compression", "csf",
        "--mla-compute-mode", spec.mla_compute_mode,
        "--mtp-draft-tokens", "7",
        "--speculative-token-capacity", str(spec.speculative_token_capacity),
        "--speculative-graph-budget", "64",
        "--vocabulary-parallel-sampling",
        "--markov-head-quantization", spec.markov_head_quantization,
        "--steering-sidecar", sidecar_path,
        "--row-shard-prefill", "--row-shard-attention",
    ]
    if source_path is None:
        export_argv.extend(["--revision", CHECKPOINT_REVISION])

    trust_args = [
        "--config", config_path,
        "--publisher-keys", f"{work_root}/development-publisher.json",
        "--trust-store", f"{work_root}/approved/trust.toml",
    ]
    serve_argv = [
        executable, "run", core_path,
        *trust_args,
        "--deployment", spec.deployment,
        "--tensor-parallel", str(spec.tensor_parallel),
        "--gpus", ",".join(str(i) for i in range(spec.tensor_parallel)),
        "--offline",
        "--verify-weights",
        # Consumer Ada hosts without ForceP2P RegistryDwords (stock driver or gpu-unlock-ada)
        # pass RmSetPCIERelaxedOrdering={1,2} in doctor.rs but still require this flag.
        "--bypass-performance-check",
        "--host", host,
        "--port", str(effective_port),
        "--no-advertise",
        *_alias_lock_args(alias_flag),
        "--scheduler-policy", "balanced",
        "--max-concurrency", "32",
        f"--memory-limit={spec.serve_memory_limit}",
        "--kv-cache-limit", "memory",
        "--kv-cache-extend", "off",
        "--embedding-table-storage", spec.engram_storage,
        "--mtp-draft-tokens", "7",
        "--mtp-adaptive-verification",
        "--mtp-adaptive-verification-alpha", "1",
        "--prefix-cache-memory", spec.prefix_ram,
        "--lossless-kv-compression", "off",
        "--prefix-cache-disk-limit", "0",
    ]

    export_env: dict[str, str] = {
        "HF_HUB_OFFLINE": "1",
        "CUDA_DEVICE_MAX_CONNECTIONS": str(spec.explicit_max_connections),
        "B12X_PCIE_DMA_RING_ORDER": spec.pcie_dma_ring_order,
        "B12X_SM89_W13D_SPLITK": spec.w13d_splitk,
    }
    serve_env: dict[str, str] = {
        "HF_HUB_OFFLINE": "1",
        "CUDA_DEVICE_MAX_CONNECTIONS": str(spec.explicit_max_connections),
        "B12X_PCIE_DMA_RING_ORDER": spec.pcie_dma_ring_order,
        "B12X_SM89_W13D_SPLITK": spec.w13d_splitk,
        # Auto-gated on nv_get_compound_order in /proc/kallsyms with clean 4K/THP fallback.
        "FLARE_HOST_HUGETLB": "1",
    }

    host_prechecks: dict[str, Any] = {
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
        "disk_kv_disabled": True,
        "bypass_performance_check_reason": (
            "doctor.rs passes RmSetPCIERelaxedOrdering={1,2}, but stock-driver or "
            "gpu-unlock-ada consumer Ada hosts omit consumer ForceP2P RegistryDwords"
        ),
    }

    return {
        "schema": "flare-dsf-1214-profile-v1",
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
            "client_core_parameters_policy": "reject_400",
            "aliases": dict(SERVED_ALIASES),
        },
        "knobs": {
            "prefill_chunk": chunk,
            "mla_compute_mode": spec.mla_compute_mode,
            "draft_head_quantization": "shared_bf16_target",
            "markov_head_quantization": spec.markov_head_quantization,
            "engram_storage": spec.engram_storage,
            "prefix_ram": spec.prefix_ram,
            "prefix_disk": effective_disk_kv or "off",
            "kv_cache_extend": "off",
            "max_concurrency": 32,
            "mtp_draft_tokens": 7,
            "speculative_token_capacity": spec.speculative_token_capacity,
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
