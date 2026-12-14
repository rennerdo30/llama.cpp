# Enif Fork of llama.cpp

This branch (`enif`) is a minimal, rebasable fork of `ggml-org/llama.cpp` maintained for [Enif](https://github.com/rennerdo30/enif) to improve oversized MoE model hosting when expert weights are offloaded to host RAM (`-cmoe`, `-ncmoe N`, `-ot`).

## Differences from Upstream

1. **Prefill scratch buffer borrowing for MoE cache (upstream PR #33473)**
   - Cherry-picked from `ggml-org/llama.cpp#33473` (`moe_cache_borrow`, gaugarg-nv).
   - During decode (small ubatches), the MoE cache borrows the idle portion of the prefill compute buffer for additional expert cache slots.
   - Applies to backends without a per-buffer size limit (CUDA/HIP); Vulkan reports a compute buffer size limit and skips borrowing cleanly.
2. **Per-layer MoE expert profiling (`--moe-expert-stats`)**
   - Records exact per-layer expert selection counts across prefill and decode (works with or without `--moe-cache-mib`, across CPU, Vulkan, CUDA, and Metal).
   - Flushes atomically to disk every 1024 tokens, every 30 seconds (when new tokens arrive), and on context destruction.
3. **Hot-expert VRAM pinning (`--moe-pin`, `--moe-pin-mib`, `--moe-pin-warmup`)**
   - Permanently pins the globally hottest offloaded experts (normalized per layer within each cache group) into reserved non-evictable VRAM slots at the front of the MoE cache banks (`[0, n_pinned)`).
   - Supports three modes:
     - **Pure pinning (`--moe-pin-mib M`, `--moe-cache-mib 0`)**: preloads hot experts once, serves hits on GPU and misses on CPU with zero per-token weight uploads. On Vulkan, CUDA, and ROCm, frozen pure pinning uses static device slot maps (`slot_map_dev`) and static host CPU maps (`cpu_map_static`) with zero per-layer host syncs or copy callbacks.
     - **Hybrid pinning + dynamic LRU (`--moe-cache-mib N --moe-pin-mib M`)**: reserves `[0, n_pinned)` for permanent hot experts (immune to eviction in both host ClassLRU and CUDA in-graph `cache_move`) and manages `[n_pinned, n_slots)` with ClassLRU.
     - **Online warmup pinning (`--moe-pin-mib M` without `--moe-pin`)**: observes expert routing during prefill and decode for `--moe-pin-warmup` tokens, then preloads and freezes the top experts automatically.
   - Large batches (prefill) automatically copy pinned experts GPU-to-GPU via `copy_experts()` instead of re-uploading them from host RAM.
4. **`llama-bench` MoE cache and pinning flags**
   - Exposes `--moe-cache-mib`, `--moe-cache-cpu-share`, `--moe-pin-mib`, `--moe-pin`, `--moe-pin-warmup`, and `--moe-expert-stats` in `llama-bench`.

## CLI Flags and Environment Variables

Flag names and defaults are kept stable for automated generation by Enif.

| Flag | Value | Env Var | Default | Description |
|---|---|---|---|---|
| `--moe-expert-stats` | `<file>` | `LLAMA_ARG_MOE_EXPERT_STATS` | disabled | Record per-layer MoE expert selection counts to `<file>` (flushed periodically and on exit). |
| `--moe-pin` | `<file>` | `LLAMA_ARG_MOE_PIN` | none (online) | Load an expert stats file and preload/pin the hottest offloaded experts at startup. If `--moe-pin-mib` is 0 and `--moe-cache-mib > 0`, reserves 50% of `--moe-cache-mib` for pinned experts. |
| `--moe-pin-mib` | `N` | `LLAMA_ARG_MOE_PIN_MIB` | `0` | GPU VRAM budget in MiB for permanently pinned hot experts, added to `--moe-cache-mib` (total MoE VRAM = `moe-cache-mib + moe-pin-mib`). |
| `--moe-pin-warmup` | `N` | `LLAMA_ARG_MOE_PIN_WARMUP` | `256` | Number of tokens observed (prefill + decode) before freezing online-learned pinned experts when `--moe-pin-mib > 0` without `--moe-pin`. |

Existing upstream flags remain unchanged:

| Flag / Env Var | Default | Description |
|---|---|---|
| `--moe-cache-mib N` / `LLAMA_ARG_MOE_CACHE_MIB` | `0` | Dynamic ClassLRU MoE cache size in MiB. |
| `--moe-cache-cpu-share F` / `LLAMA_ARG_MOE_CACHE_CPU_SHARE` | `0.00` | Fraction of dynamic cache misses evaluated on CPU once full. |
| `LLAMA_MOE_CACHE_DIRECT_IO` | auto | `0` keeps mmap reads; `1` forces direct I/O staging. |
| `LLAMA_MOE_CACHE_IN_GRAPH` | `1` | `0` disables CUDA in-graph cache lookup/fill. |

## Expert Stats File Format

Plain UTF-8 text (v1), written atomically via `<file>.tmp` rename. Comment lines start with `#`; data lines are `<layer> <expert> <count>` for non-zero entries sorted by `(layer, expert)`:

```text
# llama-moe-expert-stats v1
# n_layer 48
# n_expert 512
# tokens 747
0 0 15
0 1 28
...
```

When loading with `--moe-pin <file>`, blank lines and `#` comments are ignored, out-of-range entries are skipped with a warning, and duplicate `(layer, expert)` lines are summed (so multiple stats files can be concatenated).

## Measured Results

### Test Environment

- **Hardware**: AMD Radeon RX 9070 XT (16 GiB VRAM, `Vulkan0`) + AMD Ryzen 9 9950X3D2 (16C/32T) + 64 GiB DDR5 RAM (~15-18 GiB free RAM available for OS page cache during runs), Windows 11.
- **Model**: `Qwen3-Coder-Next-Q4_K_M.gguf` (80B-A3B, 48 MoE layers, 512 experts/layer, 10 active/token, 45.19 GiB on disk).
- **Server args**: `-dev Vulkan0 -cmoe -ngl 99 -fit off -np 1 -c 4096 -t 16`, `LLAMA_MOE_CACHE_DIRECT_IO=0`, greedy decoding (`temperature=0`, `seed=42`, `cache_prompt=false`).
- **Offline profile (`qwen3-profile.txt`)**: collected across 4 unrelated prompts (Rust atomics, PostgreSQL MVCC, Python asyncio, Vulkan compute; 747 tokens, 357,190 selections). Expert routing skew: top 10% of experts cover 56.7% of selections, top 20% cover 76.0%, top 25% cover 82.3%.
- **Held-out prompts**: Prompt A (459 tokens, C++ NVMe storage review) and Prompt B (251 tokens, TypeScript compiler architecture), 192 tokens generated each.

### `llama-server` Throughput (Qwen3-Coder-Next Q4_K_M, `-cmoe`, 8 GiB VRAM budget)

| Configuration | Prompt A pp (t/s) | Prompt A tg (t/s) | Prompt B pp (t/s) | Prompt B tg (t/s) | Notes |
|---|---:|---:|---:|---:|---|
| Baseline (`-cmoe`, cache=0) | 4.85 | 5.81 | 4.89 | 9.15 | All experts evaluated on CPU |
| LRU 8 GiB (`cpu-share 0`) | 5.60 | 2.69 | 5.32 | 3.14 | PCIe miss-upload thrashing on 512 experts |
| Hybrid 2 GiB LRU + 6 GiB Pin (`cpu-share 0`) | 6.07 | 4.35 | 9.20 | 4.87 | +55-62% decode and +8-73% prefill vs LRU (`cpu-share 0`) |
| Pin 8 GiB static (`--moe-pin`, zero-sync) | 6.46 | 6.40 | 16.12 | 9.11 | 4,486 pinned experts, 98 graph splits (vs 146); +138-190% decode vs LRU (`cpu-share 0`), +33-230% prefill vs baseline |
| Pin 8 GiB online warmup (`--moe-pin-warmup 256`) | 5.33 | 3.21* | 7.73 | 8.99 | *Prompt A tg includes one-time 8 GiB pin preload right after prefill; Prompt B matches static pin |
| LRU 8 GiB (`cpu-share 0.95`) | 5.31 | 8.69 | 24.94 | 14.63 | Adapts dynamically to current prompt with only 5% miss uploads |
| Hybrid 2 GiB LRU + 6 GiB Pin (`cpu-share 0.95`) | 5.96 | 6.14 | 9.04 | 8.59 | Fixed 4-prompt static pin adapts less to Prompt B than full 8 GiB adaptive LRU+cpu-share |

### Observations

- **Default upload-on-miss cache (`cpu-share 0`, also used by CUDA in-graph)**: replacing 6 GiB of an 8 GiB LRU cache with pinned hot experts raises decode throughput by **+55-62%** (2.69 -> 4.35 t/s, 3.14 -> 4.87 t/s), and pure zero-sync static pinning raises decode by **+138-190%** (2.69 -> 6.40 t/s, 3.14 -> 9.11 t/s) while eliminating 48 per-layer graph splits (146 -> 98).
- **Prefill (`copy_experts`)**: static pinning speeds up Prompt A/B prefill from 4.85/4.89 t/s (baseline) to 6.46/16.12 t/s because pinned experts are copied GPU-to-GPU instead of re-read from host RAM/mmap.
- **Vulkan + fast CPU with `--moe-cache-cpu-share 0.95`**: on this Ryzen 9 9950X3D2 + RX 9070 XT host (where only ~16 GiB RAM was free for the 45 GiB mmap'd model), adaptive `--moe-cache-mib 8192 --moe-cache-cpu-share 0.95` reached 14.63 t/s on Prompt B by caching the active prompt's working set while routing 95% of misses to CPU. Static pinning is most beneficial when PCIe upload cost dominates (default `cpu-share 0`, slower CPUs, multi-request serving with cold LRU, or CUDA in-graph mode) or for immediate prefill/first-token hit rates without warmup thrashing.
- **CUDA testing**: CUDA compilation and `moe_cache_borrow` / CUDA in-graph pinning benchmarks were not run locally (no NVIDIA GPU on this host) and remain to be verified on CUDA hardware or GitHub Actions.

### Verification

- `test-llama-archs -a "^deepseek2$"`: 9/9 passed on Vulkan0 (`AMD Radeon RX 9070 XT`), including `MoE cache`, `MoE cache, no eviction`, `MoE cache, borrow`, `MoE cache, layer split`, and `MoE cache, borrow, layer split`.
- `test-moe-pin` (synthetic `deepseek2` MoE on Vulkan0): 10/10 passed with NMSE `8.90e-8` to `9.66e-8` vs CPU reference across stats profiling, pure static pinning, hybrid static pinning, pure online warmup pinning, and hybrid online warmup pinning.
