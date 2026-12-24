"""Offline unit tests for the sanitized DeepSeek-V4.1-Flash-1214 SM89 TP8 & SM121 TP4 profile renderer."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import struct
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import profiles  # noqa: E402


def _build_synthetic_sidecar(
    hidden_size: int = 16,
    *,
    extra_key: bool = False,
    drop_layer: int | None = None,
) -> bytes:
    header: dict[str, object] = {
        "__metadata__": {"format": "flare-runtime-steering-v1"}
    }
    payload = bytearray()
    for layer in profiles.SIDECAR_ACTIVE_LAYERS:
        if layer == drop_layer:
            continue
        start = len(payload)
        payload.extend(struct.pack("<f", 1.0))
        header[f"layers.{layer}.alpha"] = {
            "dtype": "F32",
            "shape": [],
            "data_offsets": [start, len(payload)],
        }
        for name in ("direction", "attn_row_gain"):
            start = len(payload)
            payload.extend(b"\x00\x3f" * hidden_size)
            header[f"layers.{layer}.{name}"] = {
                "dtype": "BF16",
                "shape": [hidden_size],
                "data_offsets": [start, len(payload)],
            }
    if extra_key:
        start = len(payload)
        payload.extend(struct.pack("<f", 0.5))
        header["layers.0.alpha"] = {
            "dtype": "F32",
            "shape": [],
            "data_offsets": [start, len(payload)],
        }
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack("<Q", len(header_bytes)) + header_bytes + bytes(payload)


def test_sources_lock_pins_match_published_unified_contract():
    lock = profiles.load_sources_lock()
    assert lock["release_tag"] == "ds41-1214-unified-v3.1"
    up = lock["upstream_baseline"]
    assert up["hyperflare-inference"]["commit"] == "6d336de60246c0ec262083c249ea340d1891505b"
    assert up["hyperflare-recipes"]["commit"] == "d89a0efe0251458229d691783758ecde8fe0d7f6"
    assert up["flashinfer"]["commit"] == "84fa0d615efcf8432e3884a4983c3f2909bc15b6"
    forks = lock["published_forks"]
    expected_tags = {
        "hyperflare-inference": "ds41-1214-unified-v3.1",
        "hyperflare-recipes": "ds41-1214-unified-v3",
        "flashinfer": "ds41-1214-unified-v3",
    }
    for repo, sha in profiles.PUBLISHED_COMMITS.items():
        assert forks[repo]["branch"] == "unified-ds41-20261222"
        assert forks[repo]["tag"] == expected_tags[repo]
        assert forks[repo]["commit"] == sha
        assert forks[repo]["url"] == f"https://github.com/hughmadden/{repo}/tree/unified-ds41-20261222"
    ckpt = lock["model"]["checkpoint"]
    assert ckpt["repository"] == "deepseek-ai/DeepSeek-V4.1-Flash-1214"
    assert ckpt["revision"] == "1589ebaad349c28fa53ee02584ff0b48c1728522"
    assert ckpt["vision"]["always_on"] is True
    sidecar = lock["model"]["steering_sidecar"]
    assert sidecar["revision"].startswith("5f0776ccd270")
    assert sidecar["sha256"] == profiles.SIDECAR_SHA256
    assert set(lock["layers"]) == {"L0", "L2", "L3"}


@pytest.mark.parametrize("target_dir", ["sm89-tp8", "sm121-tp4"])
def test_dockerfile_pins_match_sources_lock(target_dir: str):
    dockerfile = (Path(__file__).resolve().parent / target_dir / "Dockerfile").read_text(encoding="utf-8")
    lock = profiles.load_sources_lock()
    forks = lock["published_forks"]
    assert f"ARG FLASHINFER_REPO=https://github.com/{forks['flashinfer']['repository']}.git" in dockerfile
    assert f"ARG FLASHINFER_REF={forks['flashinfer']['commit']}" in dockerfile
    assert f"ARG HYPERFLARE_RECIPES_REPO=https://github.com/{forks['hyperflare-recipes']['repository']}.git" in dockerfile
    assert f"ARG HYPERFLARE_RECIPES_REF={forks['hyperflare-recipes']['commit']}" in dockerfile
    assert f"ARG HYPERFLARE_INFERENCE_REPO=https://github.com/{forks['hyperflare-inference']['repository']}.git" in dockerfile
    assert f"ARG HYPERFLARE_INFERENCE_REF={forks['hyperflare-inference']['commit']}" in dockerfile


def test_sm89_tp8_profile_invariants():
    p = profiles.render_profile("sm89-tp8")
    assert p["release_tag"] == "ds41-1214-unified-v3.1"
    assert p["layer"] == "L2"
    assert p["deployment"] == "ad102-tp8"
    assert p["tensor_parallel"] == 8
    assert p["checkpoint"]["vision_always_on"] is True
    assert p["knobs"]["prefill_chunk"] == 8192
    assert p["knobs"]["mla_compute_mode"] == "auto"
    assert p["knobs"]["draft_head_quantization"] == "mxfp8"
    assert p["knobs"]["copy_drafting"] is True
    assert p["knobs"]["packed_prefill"] is True
    assert 'autotune_effort = "default"' in p["config_toml"]
    didx = p["export_argv"].index("--draft-head-quantization")
    assert p["export_argv"][didx + 1] == "mxfp8"
    assert "--image-concurrency" in p["export_argv"]
    assert "--steering-sidecar" in p["export_argv"]
    assert "--copy-drafting" in p["export_argv"]
    assert "--packed-prefill" in p["export_argv"]
    assert p["knobs"]["prefix_ram"] == "128GiB"
    assert p["knobs"]["prefix_disk"] == "512GiB"
    assert "--prefix-cache-disk" in p["serve_argv"]
    assert "--prefix-cache-drain-on-shutdown=on" in p["serve_argv"]
    idx = p["serve_argv"].index("--prefix-cache-disk-limit")
    assert p["serve_argv"][idx + 1] == "512GiB"
    assert p["export_env"]["CUDA_DEVICE_MAX_CONNECTIONS"] == "32"
    assert p["serve_env"]["CUDA_DEVICE_MAX_CONNECTIONS"] == "32"
    assert p["export_env"]["B12X_PCIE_DMA_RING_ORDER"] == "0,3,1,2,7,4,6,5"
    assert p["serve_env"]["B12X_PCIE_DMA_RING_ORDER"] == "0,3,1,2,7,4,6,5"
    assert p["export_env"]["B12X_PCIE_DMA_FUSED_WAIT"] == "0"
    assert p["serve_env"]["B12X_PCIE_DMA_FUSED_WAIT"] == "0"
    assert p["export_env"]["B12X_SM89_DSA_F16_MMA"] == "1"
    assert p["export_env"]["FLARE_SM89_SHARED_MXFP8_HEAD"] == "1"
    assert p["export_env"]["FLARE_EXPORT_RECORD_TEMPLATE"] == "1"
    assert p["knobs"]["speculative_token_capacity"] == 128
    assert p["serve_env"]["FLARE_HOST_HUGETLB"] == "1"
    assert p["serve_env"]["FLARE_COPY_GATE_DEFER_ACTIVE_PCT"] == "25"
    assert p["host_prechecks"]["dual_socket_numa_interleave"] is True
    assert p["host_prechecks"]["nr_hugepages_2m_per_socket"] == 81_920
    assert p["host_prechecks"]["disk_kv_disabled"] is False
    assert "--bypass-performance-check" in p["serve_argv"]
    assert "ForceP2P" in p["host_prechecks"]["bypass_performance_check_reason"]
    assert "./sm89-tp8/development-publisher.json" in p["serve_argv"]
    assert "./sm89-tp8/approved/trust.toml" in p["serve_argv"]
    assert f"{profiles.STOCK_ALIAS}=steering_scale=0.0" in p["serve_argv"]
    assert f"{profiles.WARMIND_ALIAS}=steering_scale=1.0" in p["serve_argv"]
    assert p["alias_lock"]["optional_auto_gateway"]["model_id"] == profiles.AUTO_ALIAS
    assert "--served-model-name" not in p["serve_argv"]
    for forbidden in (
        "--max-overlays",
        "--overlay",
        "--allow-untrusted",
        "--language-model-only",
        "--qos",
        "--coupled-gumbel-speculation",
        "--certified-lm-head",
    ):
        assert forbidden not in p["export_argv"]
        assert forbidden not in p["serve_argv"]
    p_nodisk = profiles.render_profile("sm89-tp8", disk_kv_limit="0")
    assert p_nodisk["knobs"]["prefix_disk"] == "off"
    assert "--prefix-cache-disk" not in p_nodisk["serve_argv"]
    with pytest.raises(ValueError, match="prefill_chunk"):
        profiles.render_profile("sm89-tp8", prefill_chunk=16384)
    with pytest.raises(ValueError, match="disk_kv_limit"):
        profiles.render_profile("sm89-tp8", disk_kv_limit="999GiB")


def test_sm121_tp4_profile_invariants():
    p = profiles.render_profile("sm121-tp4", global_kv_tap_path="./inputs/localspark-stage1")
    assert p["release_tag"] == "ds41-1214-unified-v3.1"
    assert p["layer"] == "L3"
    assert p["deployment"] == "gb10-tp4"
    assert p["tensor_parallel"] == 4
    assert p["checkpoint"]["vision_always_on"] is True
    assert p["knobs"]["prefill_chunk"] == 8192
    assert p["knobs"]["mla_compute_mode"] == "bf16"
    assert p["knobs"]["draft_head_quantization"] == "nvfp4"
    assert p["knobs"]["copy_drafting"] is True
    assert p["knobs"]["packed_prefill"] is True
    assert p["knobs"]["engram_storage"] == "disk"
    assert p["knobs"]["engram_workers"] == 2
    assert p["knobs"]["prefix_ram"] == "0"
    assert p["knobs"]["prefix_disk"] == "192G"
    assert "--ranks" in p["export_argv"]
    assert "--copy-drafting" in p["export_argv"]
    assert "--packed-prefill" in p["export_argv"]
    assert "--global-kv-tap-checkpoint" in p["export_argv"]
    assert "--roce-switch-only" in p["serve_argv"]
    assert "--embedding-table-resident-scales" in p["serve_argv"]
    assert "--embedding-table-workers" in p["serve_argv"]
    assert "--memory-limit=-10GiB" in p["serve_argv"]
    assert "--prefix-cache-drain-on-shutdown=120s" in p["serve_argv"]
    assert p["host_prechecks"]["vm_nr_hugepages_must_be_zero"] is True
    assert p["host_prechecks"]["roce_switch_only"] is True
    assert f"{profiles.STOCK_ALIAS}=steering_scale=0.0" in p["serve_argv"]
    assert f"{profiles.WARMIND_ALIAS}=steering_scale=1.0" in p["serve_argv"]
    for forbidden in (
        "--roce-ring",
        "--roce-chain",
        "--allow-untrusted",
        "--language-model-only",
        "--coupled-gumbel-speculation",
        "--certified-lm-head",
    ):
        assert forbidden not in p["export_argv"]
        assert forbidden not in p["serve_argv"]


def test_steering_sidecar_validator():
    raw = _build_synthetic_sidecar(hidden_size=32)
    digest = sha256(raw).hexdigest()
    info = profiles.verify_steering_sidecar_bytes(raw, expected_sha256=digest)
    assert info["tensor_count"] == 99
    assert info["active_layers"] == [4, 36]
    assert info["hidden_size"] == 32

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        profiles.verify_steering_sidecar_bytes(raw, expected_sha256="0" * 64)

    bad_extra = _build_synthetic_sidecar(hidden_size=32, extra_key=True)
    with pytest.raises(ValueError, match="active layers"):
        profiles.verify_steering_sidecar_bytes(bad_extra, expected_sha256=None)

    bad_drop = _build_synthetic_sidecar(hidden_size=32, drop_layer=12)
    with pytest.raises(ValueError, match="active layers"):
        profiles.verify_steering_sidecar_bytes(bad_drop, expected_sha256=None)


def test_dual_socket_hugepages_helper():
    hp_ok = profiles.check_dual_socket_hugepages({0: 81_920, 1: 81_920})
    assert hp_ok["ok"] is True
    assert hp_ok["numa_policy"] == "MPOL_INTERLEAVE"

    hp_bad = profiles.check_dual_socket_hugepages({0: 81_920, 1: 0})
    assert hp_bad["ok"] is False
    assert hp_bad["underprovisioned_nodes"] == [1]


@pytest.mark.parametrize("target", ["sm89-tp8", "sm121-tp4"])
def test_cli_outputs_valid_json(capsys, target: str):
    rc = profiles.main([target])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["target"] == target
    assert out["release_tag"] == "ds41-1214-unified-v3.1"
    assert out["knobs"]["prefill_chunk"] == 8192
    assert out["published_forks"]["flashinfer"]["branch"] == "unified-ds41-20261222"
