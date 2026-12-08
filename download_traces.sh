#!/usr/bin/env bash
# download_traces.sh -- fetch and verify the simulation inputs (traces/ directory: 22 MB download, 53 MB unpacked).
#
#   ./download_traces.sh                 download slipstream-ae-traces.tar.xz from Zenodo, unpack, verify
#   ./download_traces.sh --from FILE     unpack a tarball you already downloaded, then verify
#   ./download_traces.sh --verify        only verify an existing traces/ directory
#
# traces/<model>/ holds, per dense model: trace.traceg.xz (the decode-layer kernel trace), weights.json
# (which address ranges are weights, i.e. live in HBF), pages.json / pages_va.json (per-sub-kernel weight
# page lists, in tile-major and in virtual-address order), stream.txt (SlipStream's per-SM staging
# streams). traces/moe/<config>/ holds the two MoE GEMM kernel traces and per-CTA staging streams.
set -eo pipefail
AE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ZENODO_URL=${ZENODO_URL:-https://zenodo.org/records/24958067/files/slipstream-ae-traces.tar.xz?download=1}
TARBALL_MD5=69655a39a6f1864e88a47ad05d993664

verify() {
    [ -f "$AE/traces/MD5SUMS" ] || { echo "traces/MD5SUMS not found: traces are not unpacked" >&2; exit 1; }
    ( cd "$AE/traces" && md5sum --quiet -c MD5SUMS ) \
        || { echo "TRACE VERIFICATION FAILED: re-download (some files are corrupt or missing)" >&2; exit 1; }
    echo "TRACES OK ($(grep -c . "$AE/traces/MD5SUMS") files verified)"
}

case "${1:-}" in
    --verify) verify; exit 0 ;;
    --from) TB=$2 ;;
    "")
        if [ -f "$AE/traces/MD5SUMS" ] && ( cd "$AE/traces" && md5sum --quiet -c MD5SUMS >/dev/null 2>&1 ); then
            echo "traces/ already present and verified; nothing to do"; exit 0
        fi
        case "$ZENODO_URL" in *ZENODO_RECORD_ID*)
            echo "This copy has no Zenodo record id yet: download slipstream-ae-traces.tar.xz from the" >&2
            echo "artifact's Zenodo page and run: ./download_traces.sh --from slipstream-ae-traces.tar.xz" >&2
            exit 1 ;; esac
        TB=$AE/slipstream-ae-traces.tar.xz
        echo "downloading $ZENODO_URL"
        if command -v wget >/dev/null; then wget -q --show-progress -O "$TB" "$ZENODO_URL"
        else curl -L --fail -o "$TB" "$ZENODO_URL"; fi ;;
    -h|--help) sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac

[ -f "$TB" ] || { echo "no such file: $TB" >&2; exit 1; }
if [ "$TARBALL_MD5" != TARBALL_MD5_PLACEHOLDER ]; then
    echo "$TARBALL_MD5  $TB" | md5sum --quiet -c - || { echo "tarball checksum mismatch: re-download" >&2; exit 1; }
fi
echo "unpacking $(basename "$TB")"
tar -xJf "$TB" -C "$AE"
verify
