# SlipStream: Enabling HBF for GPU Systems by Mitigating the Latency and SRAM Overheads

Artifact for the HPCA 2027 paper. Archived at Zenodo: **DOI** `10.5281/zenodo.24958067`.

## Introduction

SlipStream is a software–hardware co-designed prefetcher that lets a GPU read LLM weights from
High-Bandwidth Flash (HBF), whose ~20 µs read latency is 20× that of HBM. Software profiles each kernel's
per-CTA weight-page demand order and a staging warp replays it with non-blocking STAGE requests; hardware
paces the staging stream with demand: each page's tracking entry (SSHR) is released at its first demand access,
and a staged page occupies the staging buffer only after it returns from flash.

The paper's results come from cycle-level simulation with **Accel-Sim** (GPGPU-Sim) interfaced with
**Ramulator2**, which we extend with an HBF model, a staging buffer, SlipStream's hardware, and the baselines  
(HBF-naive on-demand fetch, the H³ tensor prefetcher, and an ideal-HBF system). This artifact contains the  
modified simulators, the GPU kernel traces of seven dense LLMs (and of two MoE models in four configurations), and scripts to build, run, collect, compare, and plot.

**What this artifact reproduces**

| Figure | Content | Simulations |
|---|---|---|
| **Fig. 2** (key) | (a) on-demand HBF slowdown at 5/10/20 µs; (c) H³ stalls in VA vs demand order; (d) H³ vs buffer size | set `key` |
| **Fig. 8** (key) | HBF-naive, H³ (40–320 MB) and SlipStream (40/16 MB) per model; geomean vs buffer SRAM (8–40 MB) | set `key` |
| Fig. 9 (optional) | stall attribution | none beyond `key` |
| Fig. 10 (optional) | sustained HBF read bandwidth | none beyond `key` |
| Fig. 11 (optional) | page lifetime in the 16 MB buffer | none beyond `key` |
| Fig. 12 (optional) | contribution breakdown (ablation) | `key` + `opt12` |
| Fig. 13 (optional) | sensitivity to HBF latency (5/10/20 µs) | `key` + `opt13` |
| Fig. 14 (optional) | Mixture-of-Experts GEMMs | `opt14` |

Note that Fig. 2(b) is measured on a real GPU (profiled kernel access order) and Fig. 6 (real-GPU overhead of staging warps) needs A100/H100/Blackwell GPUs. These figures are outside the scope of this simulation artifact.

## System requirements

**Software.** Linux x86-64; `g++` with C++20 support (**tested: v12.3 (conda) and v13.3 (Ubuntu 24.04))**, CMake ≥ 3.17, make, bison, flex, zlib and libGL development files, xz; a CUDA toolkit (only `nvcc` and headers are needed to compile
GPGPU-Sim — **no GPU or driver is needed**, tested with CUDA 12.6); Python 3 with numpy, pandas and matplotlib
for analysis. All of these come from `env/environment.yml`. SLURM is optional (if testing on HPC cluster).

**Hardware.** A multi-core server; each simulation is single-threaded. Most runs need 1–5 GB of memory;
Llama-405B runs need up to ~13 GB. ~10 GB of free disk covers all sets (runs/ grows to ~4 GB).

**Time.** Estimates below are measured on two 2.2 GHz 12-core Intel Xeon Silver 4214 (24 cores, 48 hardware
threads, 187 GB), running ~40 simulations at once.

| Set        | Figures                  | Simulations | Core-hours | Wall time on this server                             |
| ---------- | ------------------------ | ----------- | ---------- | ---------------------------------------------------- |
| `pilot`    | setup test               | 4           | 1          | ~25 min (4 cores)                                    |
| `key`      | 2, 8 (and 9–11)          | 133         | ~160       | ~9.5 h (bound by the longest runs, Llama-405B, ~9 h) |
| `key-lite` | `key` without Llama-405B | 114         | ~80        | ~3.5 h                                               |
| `opt12`    | 12 (with `key`)          | 28          | ~20        | ~5 h                                                 |
| `opt13`    | 13 (with `key`)          | 28          | ~15        | ~2 h                                                 |
| `opt14`    | 14                       | 12          | ~5         | ~40 min                                              |

All four sets together (`--set key,opt12,opt13,opt14`, 201 simulations, ~198 core-hours) took 9.3 h on this server.

With limited compute, run `key-lite` (Figs. 2 and 8-11 over the six other models) or shard `key` over several
machines (see below). 

## Setup

### 1. Environment

```bash
micromamba env create -f env/environment.yml     # or: conda env create -f env/environment.yml
micromamba activate slipstream-ae                # or: conda activate slipstream-ae
./check_deps.sh
```

`check_deps.sh` prints OK / WARN / MISSING for every requirement and ends with
`ALL REQUIRED DEPENDENCIES FOUND`. Without conda, install the packages listed above with your system's
package manager and point `CUDA_INSTALL_PATH` at a CUDA toolkit.

*Common error:* `WARN C++ compiler ... (tested: 12.3, 13.3)`. Other compilers build and run correctly, but
cycle counts may differ slightly from the expected values (see *Expected results*). Use the conda environment
for bit-identical results.

### 2. Build (~5 minutes)

```bash
./build.sh                    # JOBS=8 ./build.sh to limit parallelism; ./build.sh clean to rebuild
```

Builds Ramulator2 (`sim/ramulator2/libramulator.so`), then Accel-Sim, and copies the simulator to
`bin/slipstream-sim`. It needs no network access. Success ends with `BUILD OK`; logs are in `build_logs/`.

*Common errors:*

- `no CUDA toolkit found`: activate the environment, or `export CUDA_INSTALL_PATH=/path/to/cuda`.
- `Ramulator2 was not found by CMake`: Ramulator2 must build first; see `build_logs/ramulator2.log`.
(`build.sh` stops here on purpose: GPGPU-Sim would otherwise silently fall back to its own DRAM model.)
- `Could NOT find OpenGL`, `cannot find -lGL` or `zlib.h: No such file`: install the libGL/zlib development
packages (conda `libgl-devel`, `zlib`; Ubuntu `libgl1-mesa-dev`, `zlib1g-dev`).
- `unresolved shared libraries` after moving the artifact directory: `./build.sh clean`.

### 3. Traces (22 MB download, 53 MB unpacked)

```bash
./download_traces.sh                                   # downloads from Zenodo, unpacks, verifies md5
./download_traces.sh --from slipstream-ae-traces.tar.xz # if you downloaded the tarball yourself
```

Success ends with `TRACES OK (59 files verified)`.

### 4. Test the setup (~25 minutes on 4 cores)

```bash
experiments/pilot.sh
```

Runs Llama-8B on the HBM-only system, ideal-HBF, SlipStream (40 MB), and H³ (40 MB), and checks each against
its expected cycle count. Success ends with:

```
  MATCH    hbm.llama8b                  cycles 753,436
  MATCH    ideal.llama8b                cycles 722,254
  MATCH    h3va.llama8b.40mb            cycles 3,501,754
  MATCH    ss.llama8b.40mb              cycles 891,248
SETUP TESTED SUCCESSFULLY
```

The three HBF runs also belong to the `key` set and are not repeated.

*Common errors:* a run shows `FAILED`: read the end of `runs/<id>/sim_output.txt`. A run shows `DIFF`: the
simulator works but was built with a different compiler/library version; see *Expected results*.

## Running the experiments

Every simulation is one row of `experiments/experiments.csv` and runs in its own directory `runs/<id>/`.
Finished runs are skipped, so any command below can be re-issued after an interruption.
Check progress at any time with:

```bash
experiments/status.sh --set key        # MATCH / DIFF / FAILED / RUNNING / PENDING counts; lists problems
```

### Option 1: one machine

```bash
nohup experiments/run_local.sh --set key -j 40 > key.log 2>&1 &                     # key figures
nohup experiments/run_local.sh --set key,opt12,opt13,opt14 -j 40 > all.log 2>&1 &   # or: key + optional figures
```

`-j` is the number of simulations at once (default: all hardware threads). Runs start longest-first, and a run starts only
if its estimated memory fits the budget (`--mem-gb`, default 90% of RAM). **Use one** `run_local.sh` **per
machine** (list several sets in `--set` instead of starting several launchers): each launcher assumes it owns
the memory budget, so two launchers on one machine can run it out of memory. Inside a container or a SLURM
allocation, pass `--mem-gb` explicitly: the default reads the host's RAM, not your memory limit.

### Option 2: several machines without a scheduler

With the artifact on a shared file system, start one shard per machine; shards are disjoint and balanced by
estimated run time:

```bash
machine1$ nohup experiments/run_local.sh --set key --shard 1/3 > key1.log 2>&1 &
machine2$ nohup experiments/run_local.sh --set key --shard 2/3 > key2.log 2>&1 &
machine3$ nohup experiments/run_local.sh --set key --shard 3/3 > key3.log 2>&1 &
```

### Option 3: SLURM

```bash
experiments/run_slurm.sh --set key --account <acct> --partition <part> --dry-run   # inspect runs/_slurm/*.sbatch
experiments/run_slurm.sh --set key --account <acct> --partition <part> \
    --setup "source ~/miniforge3/etc/profile.d/conda.sh && conda activate slipstream-ae"
```

One single-core job per simulation, with memory and time limits from `experiments.csv`
(`--time-factor` scales the limits for slower machines). `runs/` must be on a file system visible to the
compute nodes.

### Option 4: by hand

```bash
experiments/run_one.sh ss.llama70b.16mb                  # run one simulation
experiments/run_one.sh ss.llama70b.16mb --prepare-only   # only create runs/<id>/ and print the command
python3 experiments/exp.py config ss.llama70b.16mb       # print its full simulator configuration
python3 experiments/exp.py list --set key                # ids of a set (with est. hours and GB)
```

A run directory contains `gpgpusim.config` (base GPU config + design flags), `traces/` (links to the
inputs), `sim_output.txt` (simulator log; the last `gpu_tot_sim_cycle` line is the result),
`ramulator2_stats.txt`, `time.txt` (wall time and peak memory), and `STATUS`.

*Common errors:* `input file missing` → run `./download_traces.sh`. `bin/slipstream-sim not found` → run
`./build.sh`. A run killed by the out-of-memory killer shows `FAILED`; lower `-j` or `--mem-gb` and re-issue.

## Collecting results and plotting figures

```bash
python3 analysis/collect.py               # parse runs/ -> results/results.csv
python3 analysis/compare.py --set key     # per-run cycles and per-figure numbers vs the paper -> results/compare_report.txt, results/figure_values.csv
python3 analysis/plot_all.py --set key    # figures/fig2.pdf, figures/fig8.pdf (and figs 9-11 from the same runs)
python3 analysis/plot_all.py --set all    # every figure whose runs are complete
python3 analysis/plot_all.py --set key-lite  # Figs. 2, 8-11 without Llama-405B (geomeans over six models)
```

`analysis/expected_figures/` holds every figure plotted from the paper's own results, for side-by-side
comparison; `python3 analysis/plot_all.py --expected` regenerates them without any simulation.
Each plotting script also prints the numbers quoted in the paper next to the reproduced values.

## Expected results

Key numbers (normalized to ideal-HBF):

- **Fig. 2:** on-demand HBF fetch is 10.8× slower on average (up to 12.8×) at 20 µs; H³ with a 40 MB buffer
runs Llama-8B/70B at 4.8×/10.2× in VA order and 1.2×/5.9× in demand order; even at 320 MB, H³ in demand
order still takes 1.48× (up to 4.7×) the ideal-HBF time across the seven models.
- **Fig. 8:** SlipStream reaches 92.4% of ideal-HBF with 40 MB (78.0–107.2% per model) and 88.8% with 16 MB;
H³ reaches 10.6% at 40 MB and 43.1% at 320 MB; HBF-naive 9.2%; SlipStream at 8 MB reaches 81.4%.
- **Fig. 12:** 10.6% → 32.8% → 88.1% → 92.4% (40 MB); 73.7% → 88.8% (16 MB).
- **Fig. 13:** 92.4 / 100.7 / 103.8% (40 MB) and 88.8 / 101.2 / 103.8% (16 MB) at 20 / 10 / 5 µs.
- **Fig. 14:** 91.2% (40 MB) and 87.3% (16 MB) geometric mean.

With `--set key-lite` (six models, no Llama-405B), every geomean covers those six models, for your runs and for the
paper's runs alike (printed as `[paper runs: ...]`): HBF-naive 10.69× (max 12.75×); H³ demand order at 320 MB
1.22×; SlipStream 91.7% (40 MB), 86.9% (16 MB) and 79.0% (8 MB); H³ 10.9% (40 MB) and 53.7% (320 MB);
HBF-naive 9.4%.

With a different compiler or standard library, results can differ slightly from the expected counts
(`DIFF` in `status.sh`); `compare.py` reports the size of each difference, and the conclusions are unaffected.

## Experiment customization

- **Subsets:** `--set key-lite` drops Llama-405B; `compare.py`/`plot_all.py` then compute every geomean, for
your runs and for the paper's runs alike, over the six remaining models (`--models` selects any subset).
Any single run can be run with `run_one.sh`.
- **New configurations:** add a row to `experiments.csv` (copy an existing one, set `expected_cycles` to 0;
such runs show as `NEW` instead of MATCH/DIFF) or a new template in `experiments/designs/`; `lhb_kb` is the
staging-buffer size and `hbf_latency_ns` the HBF latency of the scaled system (see *Notes*). For SlipStream
at an HBF latency other than 20 µs use design `slipstream_lat` (as Fig. 13 does), which sizes SSHRMax for
that latency; design `slipstream` sizes it for 20 µs.
- **Other parameters:** any GPGPU-Sim/Accel-Sim option can be appended in the `extra_flags` column.

## Directory structure

```
README.md                  this file
LICENSE                    license summary (simulator: BSD/MIT; scripts: MIT; traces: CC BY 4.0)
check_deps.sh              checks software/hardware requirements
build.sh                   builds Ramulator2 and Accel-Sim -> bin/slipstream-sim
download_traces.sh         downloads and verifies traces/ (from Zenodo)
env/environment.yml        pinned conda environment (compiler, CUDA headers, CMake, Python packages)
sim/accel-sim-framework/   Accel-Sim + GPGPU-Sim with SlipStream, H3, HBF-naive and ideal-HBF
sim/ramulator2/            Ramulator2 with the HBF model (dependencies vendored in ext/)
sim/PATCH_*.diff           our changes vs upstream: GPGPU-Sim dev 6c3cf4ff, Accel-Sim dev f28591a, Ramulator2 5e58d25
traces/<model>/            per model: kernel trace + weight map + page lists + SlipStream staging streams
traces/moe/<config>/       MoE GEMM traces and per-CTA staging streams
experiments/experiments.csv  one row per simulation (sets, figure, model, design, sizes, expected cycles, ...)
experiments/designs/*.flags  simulator flags of each design (HBM, ideal-HBF, HBF-naive, H3, SlipStream, ...)
experiments/run_one.sh     runs one simulation (also prepares a run for manual debugging)
experiments/run_local.sh   runs a set of simulations on one machine (or one shard of a set per machine)
experiments/run_slurm.sh   submits a set of simulations to SLURM
experiments/pilot.sh       4-simulation setup test
experiments/status.sh      progress of a set
experiments/exp.py         helper used by the scripts above (list, config, check, status)
analysis/                  collect results, compare with the paper, plot figures
bin/  build_logs/          created by build.sh: the simulator binary and the build logs
runs/                      created at run time: one directory per simulation
results/  figures/         created by the analysis scripts
```

## Notes

- **Ground-truth and result CSVs**:
  - `analysis/paper_data/figure_values.csv`: every number behind Figs. 2 and 8–14 (341 values: figure, quantity, value),
  computed from the paper's runs.
  - `analysis/paper_data/run_metrics.csv`: per-run metrics of the paper's runs (cycles, per-sub-kernel spans, HBF pages,
  buffer residency); same columns as `results/results.csv`.
  - `experiments/experiments.csv`: the expected cycle count of every simulation (`expected_cycles`) and the original
  run behind it (`provenance`).

  Your experiments produce the matching files: `results/results.csv` (`collect.py`), and `results/figure_values.csv`

(figure, quantity, yours, paper, rel_diff_pct) plus `results/compare_report.txt` (`compare.py`). If a result does not
match, look up the quantity in `results/figure_values.csv`, or compare its run in `results/results.csv` with the same
`id` in `run_metrics.csv`.

- **Names in the code.** The simulator predates the paper's terminology:
SlipStream = `tactile`; STAGE request = touch (`TOUCH_ACC`); staging-buffer = `lhb` (`-gpgpu_lhb_*`);
SSHR = `HTA`; SSHRMax = `HTA_LIMIT`; demand-paced admission = `-gpgpu_tactile_pacing_enabled`; SSHRMax
weighting = `-gpgpu_tactile_hta_weighted`; consumption-aware eviction = `-gpgpu_lhb_live_evict 3`; staging per
kernel (no cross-kernel staging) = `-gpgpu_tactile_no_cross_stage`. In simulation, STAGE requests are issued by
a per-SM staging engine (one per cycle) that replays the stream in `traces/<model>/stream.txt`.
- **Fig. 10 metric.** HBF read bandwidth is measured while weights stream: HBF pages × 4 KB over the time spent
in the sub-kernels that read weights. This is the whole run for every model except Llama-8B, whose trace also
contains three attention sub-kernels that read no weights from HBF (`analysis/figdata.py`, `weight_time`).
- **Designs.** `experiments/designs/*.flags` documents each design; e.g. H³ "demand order" streams the
per-sub-kernel page list `pages.json` (tile-major order) instead of the tensor's VA order `pages_va.json`.
- **Provenance.** `experiments.csv` lists the original run behind each expected value. Six expected values
(HBF-naive on Llama-8B/70B at 5/10/20 µs) are recorded results whose original run outputs were not kept;
this artifact regenerates them.

## Contact

Please contact the authors through the AE HotCRP system with any questions or issues.

## License

See `LICENSE`. The simulator keeps the BSD license of Accel-Sim / GPGPU-Sim and the MIT license of
Ramulator2; our scripts and analysis code are MIT; the traces are CC BY 4.0.
