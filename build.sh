#!/usr/bin/env bash
# build.sh -- build the SlipStream simulator: Ramulator2 (with the HBF model), then Accel-Sim/GPGPU-Sim
# (with SlipStream, H3, ideal-HBF and HBF-naive). Output: bin/slipstream-sim
#
#   ./build.sh            # uses all cores up to 16 (override: JOBS=8 ./build.sh)
#   ./build.sh clean      # remove build directories first
#
# Logs: build_logs/{ramulator2,accelsim_env,accelsim_configure,accelsim_build}.log
# The build needs no network access: Ramulator2's dependencies (yaml-cpp, spdlog, argparse) are vendored
# in sim/ramulator2/ext and CMake's FetchContent is run fully disconnected.
set -eo pipefail

AE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RAM=$AE/sim/ramulator2
ACC=$AE/sim/accel-sim-framework/gpu-simulator
LOGS=$AE/build_logs
NPROC=$(nproc 2>/dev/null || echo 4)
JOBS=${JOBS:-$(( NPROC < 16 ? NPROC : 16 ))}
mkdir -p "$LOGS" "$AE/bin"

die() { echo "BUILD FAILED: $*" >&2; exit 1; }
step() { echo "[$(date +%H:%M:%S)] $*"; }

if [ "${1:-}" = clean ]; then
    step "removing previous build directories"
    rm -rf "$RAM/build" "$RAM/libramulator.so" "$ACC/build" "$AE/bin/slipstream-sim" "$AE/sim/.cuda_shim"
fi

# ---- toolchain -------------------------------------------------------------------------------------
# With the conda/micromamba environment from env/environment.yml active, compilers, CUDA headers, zlib
# and libGL all come from $CONDA_PREFIX.
if [ -n "${CONDA_PREFIX:-}" ]; then
    export CPATH=$CONDA_PREFIX/include${CPATH:+:$CPATH}
    export LIBRARY_PATH=$CONDA_PREFIX/lib${LIBRARY_PATH:+:$LIBRARY_PATH}
fi
export CC=${CC:-gcc} CXX=${CXX:-g++}
command -v "$CXX" >/dev/null || die "C++ compiler '$CXX' not found (run ./check_deps.sh)"
command -v cmake >/dev/null || die "cmake not found (run ./check_deps.sh)"
step "compiler: $($CXX --version | head -1)"
case "$($CXX -dumpfullversion 2>/dev/null)" in
    12.3*|13.3*) ;;
    *) echo "WARNING: tested with g++ 12.3 and 13.3; other versions may change cycle counts slightly (see README)." ;;
esac

# ---- CUDA toolkit (GPGPU-Sim's build needs nvcc + CUDA headers; no GPU is needed) --------------------
if [ -z "${CUDA_INSTALL_PATH:-}" ]; then
    if [ -n "${CONDA_PREFIX:-}" ] && [ -x "$CONDA_PREFIX/bin/nvcc" ] && \
       [ -f "$CONDA_PREFIX/targets/x86_64-linux/include/cuda.h" ]; then
        # conda keeps CUDA headers under targets/; GPGPU-Sim expects $CUDA_INSTALL_PATH/{bin/nvcc,include}
        SHIM=$AE/sim/.cuda_shim
        mkdir -p "$SHIM/bin"
        ln -sfn "$CONDA_PREFIX/bin/nvcc" "$SHIM/bin/nvcc"
        ln -sfn "$CONDA_PREFIX/targets/x86_64-linux/include" "$SHIM/include"
        ln -sfn "$CONDA_PREFIX/targets/x86_64-linux/lib" "$SHIM/lib64"
        export CUDA_INSTALL_PATH=$SHIM
    elif command -v nvcc >/dev/null; then
        CUDA_INSTALL_PATH=$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")
        export CUDA_INSTALL_PATH
    elif [ -x /usr/local/cuda/bin/nvcc ]; then
        export CUDA_INSTALL_PATH=/usr/local/cuda
    else
        die "no CUDA toolkit found: activate env/environment.yml or set CUDA_INSTALL_PATH"
    fi
fi
[ -f "$CUDA_INSTALL_PATH/include/cuda.h" ] || die "CUDA headers missing under CUDA_INSTALL_PATH=$CUDA_INSTALL_PATH"
step "CUDA_INSTALL_PATH=$CUDA_INSTALL_PATH ($("$CUDA_INSTALL_PATH/bin/nvcc" --version | awk '/release/{print $5$6}'))"

# ---- 1. Ramulator2 -----------------------------------------------------------------------------------
step "1/2 building Ramulator2 (log: build_logs/ramulator2.log)"
{
    cmake -S "$RAM" -B "$RAM/build" -DCMAKE_BUILD_TYPE=Release -DFETCHCONTENT_FULLY_DISCONNECTED=ON
    cmake --build "$RAM/build" -j "$JOBS"
} > "$LOGS/ramulator2.log" 2>&1 || die "Ramulator2 build failed; see build_logs/ramulator2.log"
[ -f "$RAM/libramulator.so" ] || die "sim/ramulator2/libramulator.so was not produced"

# ---- 2. Accel-Sim + GPGPU-Sim --------------------------------------------------------------------------
step "2/2 building Accel-Sim (log: build_logs/accelsim_build.log)"
cd "$ACC"
# use the GPGPU-Sim inside this artifact even if another Accel-Sim/GPGPU-Sim environment was sourced before
unset GPGPUSIM_ROOT GPGPUSIM_SETUP_ENVIRONMENT_WAS_RUN GPGPUSIM_CONFIG ACCELSIM_ROOT ACCELSIM_SETUP_ENVIRONMENT_WAS_RUN ACCELSIM_CONFIG
set +e  # the upstream environment script probes git metadata, which a source snapshot does not have
source ./setup_environment.sh > "$LOGS/accelsim_env.log" 2>&1
rc=$?
set -e
rm -f "$AE/sim/accel-sim-framework/compile_commands.json"
[ $rc -eq 0 ] && [ "${GPGPUSIM_ROOT:-}" = "$ACC/gpgpu-sim" ] || die "setup_environment.sh failed; see build_logs/accelsim_env.log"
cmake -S "$ACC" -B "$ACC/build" -DRAMULATOR2_ROOT="$RAM" > "$LOGS/accelsim_configure.log" 2>&1 \
    || die "CMake configure failed; see build_logs/accelsim_configure.log"
# GPGPU-Sim silently falls back to its built-in DRAM model if Ramulator2 is missing: refuse that.
grep -q 'Ramulator2 integration enabled' "$LOGS/accelsim_configure.log" \
    || die "Ramulator2 was not found by CMake (expected at $RAM); see build_logs/accelsim_configure.log"
cmake --build "$ACC/build" -j "$JOBS" --target accel-sim.out > "$LOGS/accelsim_build.log" 2>&1 \
    || die "compilation failed; see build_logs/accelsim_build.log (search for 'error:')"
cp "$ACC/build/accel-sim.out" "$AE/bin/slipstream-sim"

# ---- checks --------------------------------------------------------------------------------------------
LIBS=$(ldd "$AE/bin/slipstream-sim")
echo "$LIBS" | grep -q 'libramulator.so =>' || die "binary is not linked against libramulator.so"
echo "$LIBS" | grep -q 'libramulator2_wrapper.so =>' || die "binary is not linked against libramulator2_wrapper.so"
if echo "$LIBS" | grep -q 'not found'; then
    echo "$LIBS" | grep 'not found'
    die "unresolved shared libraries (if you moved this directory after building, run ./build.sh clean)"
fi
# C++ runtime of the compiler used (run_one.sh adds it to LD_LIBRARY_PATH in case the system one is older)
dirname "$($CXX -print-file-name=libstdc++.so.6)" > "$AE/bin/runtime_libdir"
step "bin/slipstream-sim built ($(( $(stat -c %s "$AE/bin/slipstream-sim") / 1048576 )) MB)"
echo "BUILD OK"
