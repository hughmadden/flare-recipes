# Shared Linux, CUDA, PCIe & DGX Spark Host-OS Tuning Playbook

Before tuning kernels or exporting cores, verify your host OS, NVIDIA kernel module parameters, hugepage backing, PCIe P2P fabric, and CPU idle states. Every optimization below is backed by measured `A/B/A` silicon experiments; proven negatives are listed at the end so you do not waste benchmark windows re-testing them.

---

## 1. Platform Applicability Matrix

| Host / Driver Tuning | Blackwell `SM120`<br/>(`4× RTX PRO 6000 96 GB`) | Ada `SM89`<br/>(`2× / 8× RTX 4090 D 48 GB`) | DGX Spark `SM121`<br/>(`1× / 4× GB10 128 GB UMA`) | Measured Impact |
|---|---|---|---|---|
| **1. ARM `cpuidle` WFI-only (`LPI-1,2,3` OFF)** | N/A | N/A | **MANDATORY** | **`+9.7–13.9%`** single-step `BlockingSync` (`9.00–9.34 → 8.20 ms`); **`1.73–2.86×`** faster 60-layer sync; **`1.84–2.64×`** faster post-idle wake. |
| **2. 2 MiB `MAP_HUGETLB` `cudaHostRegister`** (`FLARE_HOST_HUGETLB=1`) | **HIGH** *(auto-gated on `nv_get_compound_order`)* | **HIGH** *(dual-socket `MPOL_INTERLEAVE`)* | **DO NOT USE** (`vm.nr_hugepages=0`; UMA `cudaMalloc` already uses 2 MiB) | **`145–270×`** faster 189 GiB pin (`15.9–25.3 s → 93.6–109.9 ms`); **`236–381×`** faster unpin; recovers **`378.0 MiB` VRAM/GPU** (`+3.02 GiB` on 8-GPU, `+1.51 GiB` on 4-GPU); **`37.6×`** less host kernel RAM (`3,820 → 101.7 MiB`); `-18.3%` B8 scatter p99. |
| **3. PCIe Relaxed Ordering** (`RmSetPCIERelaxedOrdering=2`) | **HIGH** *(essential behind Gen5 switches advertising `RlxdOrd-`)* | **HIGH** *(`RO=1` works on direct EPYC root ports; `=2` works everywhere)* | N/A | **`+10.9%` D2H** (`23.71 → 26.30 GB/s`), **`+12.7%` bidir H2D+D2H** (`40.13 → 45.23 GB/s`), **`+6.7%` 3-stream H2D+D2H+P2P** (`33.53 → 35.77 GB/s`). |
| **4. PCIe ACS OFF + 64 GiB ReBAR + `MRRS=4096 B`** | Verify BIOS ReBAR & switch routing (`MRRS` test candidate) | **MANDATORY** on multi-GPU `8×` hosts | N/A | Unlocks full `56/56` direct GPU-to-GPU P2P without CPU IOMMU bounce on dual-socket `8×` PCIe Gen4 servers. |
| **5. `CUDA_DEVICE_MAX_CONNECTIONS=32`** | **YES** | **YES** | Optional | Prevents compute/collective stream false serialization during concurrent CUDA-graph execution. |
| **6. NOCOW NVMe Prefix Cache (`chattr +C`)** | **YES** *(on CoW filesystems like Btrfs)* | Optional *(if NVMe prefix cache enabled)* | **YES** *(for NVMe L3 prefix cache)* | Eliminates copy-on-write write amplification on large Selene KV cache slab files. |
| **7. Linux `≤ 6.8` `io_uring` Fix (`#1026`)** | **YES** *(in `L0` runtime)* | **YES** *(in `L0` runtime)* | Stock Spark uses newer kernel | Eliminates 530 s+ `io_uring` fixed-buffer startup hang on Ubuntu 24.04 HWE/GA `6.8.x` kernels. |

---

## 2. Detailed Playbook & Commands

### 2.1 NVIDIA DGX Spark (`GB10` / `SM121`) Host Preparation

> **CRITICAL GB10 HARDWARE SAFETY WARNING:**
> **NEVER** run `mstlink`, `mlxlink`, `mlxconfig`, or `mstflint` on an NVIDIA DGX Spark (GB10). Those tools can hang and force-reboot the SoC. Always inspect links and RDMA state strictly via `ethtool`, `rdma`, `ibv_devinfo`, and `/sys/class/infiniband/`.

1. **Disable ARM `cpuidle` Deep States `LPI-1, 2, 3` (WFI-Only):**
   Disabling only `LPI-2` and `LPI-3` is **not** sufficient on GB10 — Linux shifts wakeups onto `LPI-1`, still adding 250–400 µs of real `BlockingSync` wake latency. Disable `state1`, `state2`, and `state3` together while keeping `state0` (WFI) enabled:

   ```bash
   # Apply WFI-only (reversible immediately, no reboot required)
   for f in /sys/devices/system/cpu/cpu*/cpuidle/state{1,2,3}/disable; do
     echo 1 | sudo tee "$f" >/dev/null
   done

   # Verify (expect: 0 1 1 1)
   cat /sys/devices/system/cpu/cpu0/cpuidle/state{0,1,2,3}/disable | tr '\n' ' '; echo

   # Rollback
   for f in /sys/devices/system/cpu/cpu*/cpuidle/state{1,2,3}/disable; do
     echo 0 | sudo tee "$f" >/dev/null
   done
   ```

2. **Keep `vm.nr_hugepages = 0` on UMA:**
   On GB10 unified memory, `cudaMalloc` already uses 2 MiB pages end-to-end (`254 GB/s`, 97% of LPDDR5X peak). Pre-allocating static hugepages permanently steals unified memory from live GPU KV cache. Verify `sysctl -n vm.nr_hugepages` returns `0`.

3. **Disable Host RAM Prefix Buffering on UMA (`--prefix-cache-memory 0`):**
   On a 128 GB UMA node, allocating a DRAM prefix cache copies KV bytes from LPDDR5X back to the same LPDDR5X pool and shrinks live GPU KV. Always set `--prefix-cache-memory 0` and spill directly to local NVMe (`--prefix-cache-disk ... --prefix-cache-disk-limit 192G`) with `--memory-limit=-6GiB` and `--embedding-table-storage disk`.

4. **Multi-Spark RoCEv2 Topology (`--roce-switch-only`):**
   For 8 Sparks across two 200 GbE switches, prefer **`2× Switch-Local TP4`** cells over a cross-switch TP8 deployment to avoid cross-switch PFC/ECN jitter and sub-linear collective scaling.

---

### 2.2 Explicit 2 MiB `MAP_HUGETLB` Backing (`FLARE_HOST_HUGETLB=1`)

Large GPU-mapped host tables — notably DeepSeek-V4.1-Flash's `189 GiB` RAM-resident Engram table and large Selene DRAM prefix slabs — incur heavy 4 KiB GMMU page-table overhead (`378 MiB` VRAM per GPU) and multi-second `cudaHostRegister` stalls under standard anonymous mappings or THP.

Transparent Huge Pages (`THP`) do **not** trigger the NVIDIA open kernel module's fast path (`nv_hugetlb_fast_path_eligible` requires explicit `VM_HUGETLB` VMAs aligned to 2 MiB). With an open kernel module providing `nv_get_compound_order` (such as `aikitoria/open-gpu-kernel-modules` commit `43cb9fb7` or equivalent):

```bash
# 1. Check whether the loaded NVIDIA driver supports 2 MiB MAP_HUGETLB fast-path pinning
grep -q nv_get_compound_order /proc/kallsyms && echo "SUPPORTED" || echo "FALLBACK_TO_4K_THP"

# 2. Pre-allocate 2 MiB hugepages balanced across NUMA nodes
# Example: Dual-socket 8x RTX 4090 D host (Wave 4 RC puts BOTH 188.88 GiB RAM Engram AND Selene's 128 GiB
# host prefix cache into 2 MiB MAP_HUGETLB -> 81,920 x 2 MiB pages/socket = 320 GiB total on 1 TiB hosts;
# on 512 GiB hosts without HugeTLB prefix cache, 48,384/socket = 189 GiB covers RAM Engram alone)
echo 81920 | sudo tee /sys/devices/system/node/node0/hugepages/hugepages-2048kB/nr_hugepages
echo 81920 | sudo tee /sys/devices/system/node/node1/hugepages/hugepages-2048kB/nr_hugepages

# Example: Single-socket / NUMA-0 4x RTX PRO 6000 host (~192 GiB for Engram = 98,304 x 2 MiB pages)
# echo 98304 | sudo tee /sys/devices/system/node/node0/hugepages/hugepages-2048kB/nr_hugepages

# 3. Verify allocation
cat /sys/devices/system/node/node*/hugepages/hugepages-2048kB/nr_hugepages

# 4. Rollback (reclaim back to OS)
for f in /sys/devices/system/node/node*/hugepages/hugepages-2048kB/nr_hugepages; do
  echo 0 | sudo tee "$f" >/dev/null
done
```

**Why 2 MiB (not 1 GiB) hugepages:** Dynamic 1 GiB allocation can stall for minutes compacting memory on a live host, whereas 2 MiB pages allocate in seconds and already drop GPU VRAM GMMU page-table overhead from `378.0 MiB/GPU` to `0.00 MiB/GPU`.

**Runtime invariants enforced by `L0` (`FLARE_HOST_HUGETLB=1`):**
- Round `mmap`, `cudaHostRegister`, and `munmap` lengths up to 2 MiB boundaries.
- Never call `mprotect(PROT_READ)` before `cudaHostRegister` (avoids `FOLL_WRITE` pin failure).
- Use `MPOL_INTERLEAVE` + parallel prefault on dual-socket hosts.
- Auto-gate on `nv_get_compound_order` in `/proc/kallsyms` with a clean fallback to standard 4 KiB/THP mappings if absent.

---

### 2.3 PCIe Relaxed Ordering, ACS, ReBAR & Ada (`SM89`) Multi-GPU P2P

1. **Driver Module Options (`/etc/modprobe.d/99-flare-pcie-p2p.conf`):**
   On Blackwell workstations behind PCIe Gen5 switches whose upstream ports advertise `RlxdOrd-`, `NVreg_EnablePCIERelaxedOrderingMode=1` does not force Relaxed Ordering. Use `NVreg_RegistryDwords="RmSetPCIERelaxedOrdering=2"` (`FORCE_ENABLE`) to unlock `+10.9%` D2H / `+12.7%` bidirectional PCIe throughput:

   ```ini
   # /etc/modprobe.d/99-flare-pcie-p2p.conf
   options nvidia NVreg_EnableResizableBar=1 NVreg_EnablePCIERelaxedOrderingMode=1 NVreg_RegistryDwords="RmSetPCIERelaxedOrdering=2"
   ```

2. **BIOS Prerequisites (Multi-GPU `SM89` & `SM120`):**
   - Enable **Above 4G Decoding** and **Resizable BAR** (64 GiB BAR1 on 48 GB Ada cards; full BAR1 on 96 GB Blackwell cards).
   - Keep **ECC OFF** when maximum KV cache headroom is desired and validated for your cards (`+3.0 GiB/GPU` on 48 GB Ada cards = `+24 GiB` across 8 GPUs).

3. **Ada Lovelace (`SM89`) P2P & Tensor Unlock Note:**
   Stock consumer GeForce drivers disable direct GPU-to-GPU PCIe P2P (`cudaDeviceCanAccessPeer == 0`) and throttle FP32-accumulated FP8/BF16 Tensor Cores on RTX 4090 / 4090 D cards. Multi-GPU SM89 Flare deployments rely on a community open GPU kernel module build (such as `gpu-unlock-ada` / `aikitoria`) on the host plus disabling PCIe ACS on dedicated single-tenant hosts (`tune_pcie_host.sh` in [`hughmadden/flare-ds41-sm89`](https://github.com/hughmadden/flare-ds41-sm89)). Always preview ACS changes with `--dry-run` first and never disable ACS on multi-tenant machines.

4. **Dual-Socket `8× SM89` Collective Ring Order:**
   Inspect `nvidia-smi topo -m` and per-GPU NUMA nodes. On a balanced dual-socket `4+4` PCIe Gen4 chassis (`Socket 0 = GPUs 0–3`, `Socket 1 = GPUs 4–7`), set:

   ```bash
   export CUDA_DEVICE_MAX_CONNECTIONS=32
   export NCCL_P2P_LEVEL=SYS
   export B12X_PCIE_DMA_RING_ORDER=0,1,2,3,5,7,6,4
   ```

---

### 2.4 Recommended Docker Run Flags

Keep `core_cache`, `kernel_cache`, and `export_staging` on the **same fast local NVMe filesystem** so Ignition can zero-copy hardlink immutable weight payload blobs.

```bash
docker run --rm -it \
  --gpus all \
  --ipc=host \
  --network=host \
  --ulimit memlock=-1 \
  --ulimit nofile=65536:65536 \
  -v /path/to/models:/data/models:ro \
  -v /path/to/sidecars:/data/sidecars:ro \
  -v /path/to/flare-cache:/data/flare-cache \
  <image-tag>
```

For multi-host `SM121` DGX Spark RoCEv2 containers, also pass `--device=/dev/infiniband --cap-add=IPC_LOCK` and mount the host's `/etc/libibverbs.d` if required by the container image.

---

## 3. Proven Negative Results — Do Not Re-Test

Measured directly on live silicon; all tested flat, harmful, or unsupported:

| Optimization / Flag | Target Silicon | Proven Empirical Verdict |
|---|---|---|
| `RmCeExposeAllLce=1` (alone or + `RMDisableFeatureDisablement=1`) | **Ada (`AD102` / `SM89`)** | **Flat:** `asyncEngineCount` remained `2`, 3-stream overlap remained `5.628 ms`, `dmaBufAttr=0`. *(Only worth testing on Blackwell `GB202`.)* |
| `RML2MaxWaysSysmem=1` or `=0` | **Ada (`AD102` / `SM89`)** | **Flat (`evict=1.07–1.09×`):** AD102 hardware already protects hot VRAM L2 against sysmem streaming. |
| `RmFbhubRelaxedOrderingOverride=1` | **Ada (`AD102` / `SM89`)** | **Flat** on top of `RmSetPCIERelaxedOrdering=2`. |
| PCIe Requester Atomics (`kbifAllowGpuReqPcieAtomics`) | **Ada (`AD102` / `SM89`)** | **Impossible in HW/HAL** (`GH100`/`GB100`/`GB202+` only; `nvidia-smi topo -p2p a` reports `NS`). Focus atomics exclusively on Blackwell (`SM120`). |
| `--shard-hyperconnections` on PCIe Gen4 | **Ada (`2×` / `8× 4090 D`)** | **Severe regression (`-62.8%` to `-67.9%` prefill):** Adds 81 PCIe Gen4 AllReduces/forward and loses `-57K` KV to peer buffers; NVLink-only. |
| `MaxReadReq=4096 B` on single-socket 2-GPU Gen4 | **Single-socket `2× 4090 D`** | **Flat (`25.08 GB/s`).** Still beneficial on dual-socket `8×` hosts. |
| Spark `RmEnableLargePageSizeSysmemDefault` / `ZERO_FB` 2M patches | **DGX Spark (`GB10` / `SM121`)** | **Flat (`<1%` A/B/A):** `cudaMalloc` already uses 2 MiB pages end-to-end (`254 GB/s`). |
| Kernel-driver GB10 clock (`>2580 MHz`) or power (`>90 W`) unlock | **DGX Spark (`GB10` / `SM121`)** | **Impossible:** Hard-enforced inside signed GSP firmware. |
| `16× RTX 4090 D` `TP16` or `PP2×TP8` for DeepSeek-V4.1-Flash | **Dual `8× 4090 D`** | **Rejected:** `2304/16=144` breaks MX block alignment, `o_groups=8<16`, non-GDR CX5, L19 prefill bubble. Scale `16× 4090 D` as **`2× Independent TP8`** behind a prefix-sticky router. |
