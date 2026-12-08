#!/usr/bin/env bash
# check_deps.sh -- check software and hardware requirements before building/running the artifact.
# Prints OK / WARN / MISSING per item; exits 1 if anything required is missing.
# Easiest way to satisfy everything:  micromamba env create -f env/environment.yml
#                                     micromamba activate slipstream-ae
AE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
miss=0
ok()   { printf '  OK       %-26s %s\n' "$1" "$2"; }
warn() { printf '  WARN     %-26s %s\n' "$1" "$2"; }
bad()  { printf '  MISSING  %-26s %s\n' "$1" "$2"; miss=1; }
have() { command -v "$1" >/dev/null 2>&1; }

echo "Software (build)"
CXX=${CXX:-g++}
if have "$CXX"; then
    v=$($CXX -dumpfullversion 2>/dev/null)
    case "$v" in 12.3*|13.3*) ok "C++ compiler ($CXX)" "$v" ;;
        1[1-9].*) warn "C++ compiler ($CXX)" "$v (tested: 12.3, 13.3; cycle counts may differ slightly)" ;;
        *) bad "C++ compiler ($CXX)" "$v (need g++ >= 11 for C++20; tested 12.3, 13.3)" ;; esac
else bad "C++ compiler" "g++ not found"; fi
if have cmake; then
    v=$(cmake --version | awk 'NR==1{print $3}')
    if [ "$(printf '%s\n3.17\n' "$v" | sort -V | head -1)" = 3.17 ]; then ok cmake "$v"; else bad cmake "$v (need >= 3.17)"; fi
else bad cmake "not found"; fi
for t in make bison flex xz; do have $t && ok "$t" "$($t --version 2>&1 | head -1 | cut -c1-50)" || bad "$t" "not found"; done
if have nvcc || [ -n "${CUDA_INSTALL_PATH:-}" ] || [ -x /usr/local/cuda/bin/nvcc ]; then
    n=$(command -v nvcc || echo "${CUDA_INSTALL_PATH:-/usr/local/cuda}/bin/nvcc")
    ok "CUDA toolkit (nvcc)" "$($n --version 2>/dev/null | awk '/release/{print $5$6}') (headers only; no GPU needed)"
else bad "CUDA toolkit (nvcc)" "needed to compile GPGPU-Sim (no GPU needed); cuda-nvcc 12.x"; fi
hdr() {  # is a header found by the compiler?
    echo "#include <$1>" | $CXX -E -x c++ ${CONDA_PREFIX:+-I$CONDA_PREFIX/include} - >/dev/null 2>&1; }
hdr zlib.h && ok "zlib headers" "" || bad "zlib headers" "zlib.h not found (zlib-devel / zlib1g-dev / conda zlib)"
lib() { for d in ${CONDA_PREFIX:+$CONDA_PREFIX/lib} /usr/lib64 /usr/lib/x86_64-linux-gnu /usr/lib; do
            [ -e "$d/lib$1.so" ] && return 0; done; return 1; }
{ lib GL && hdr GL/gl.h; } && ok "libGL development files" "" \
    || bad "libGL development files" "CMake needs libGL.so + GL/gl.h (conda libgl-devel / libgl1-mesa-dev / mesa-libGL-devel)"

echo "Software (run + analysis)"
if have python3; then
    ok python3 "$(python3 --version 2>&1)"
    for p in numpy pandas matplotlib; do
        v=$(python3 -c "import $p; print($p.__version__)" 2>/dev/null) && ok "python: $p" "$v" \
            || bad "python: $p" "needed for analysis/plots only"
    done
else bad python3 "not found"; fi
have md5sum && ok md5sum "" || bad md5sum "not found"
have /usr/bin/time && ok "/usr/bin/time" "(records peak memory per run)" || warn "/usr/bin/time" "optional"
have sbatch && ok "SLURM (sbatch)" "optional" || ok "SLURM" "not found (optional: run_local.sh needs no scheduler)"

echo "Hardware"
cores=$(nproc); mem=$(awk '/MemTotal/{printf "%d", $2/1048576}' /proc/meminfo)
disk=$(df -Pk "$AE" | awk 'NR==2{printf "%d", $4/1048576}')
ok "hardware threads" "$cores"
[ "$mem" -ge 16 ] && ok "memory" "${mem} GB" || warn "memory" "${mem} GB (Llama-405B runs need up to ~12 GB each)"
[ "$disk" -ge 10 ] && ok "free disk" "${disk} GB" || warn "free disk" "${disk} GB (need ~10 GB for all sets)"
echo "Estimated work per set (core-hours on a 2.2 GHz Xeon Silver 4214):"
python3 "$AE/experiments/exp.py" sets 2>/dev/null | sed 's/^/  /'

[ $miss -eq 0 ] && echo "ALL REQUIRED DEPENDENCIES FOUND" || { echo "SOME DEPENDENCIES ARE MISSING (see above)"; exit 1; }
