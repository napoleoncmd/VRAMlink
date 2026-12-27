#!/usr/bin/env bash
# Run without arguments for local diagnostics, or use --worker for both hosts.
set -eu
PROJECT_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
inspect_host() {
    hostname
    if [[ ${1:-} == --build ]]; then
        grep '^PRETTY_NAME=' /etc/os-release
        nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv || true
        for tool in git cmake gcc g++ make ninja; do
            if command -v "$tool" >/dev/null; then
                "$tool" --version | head -1
            else
                echo "$tool missing from PATH"
            fi
        done
        found=no
        for compiler in "$(command -v nvcc || true)" /usr/local/cuda*/bin/nvcc /opt/cuda*/bin/nvcc; do
            [[ -x $compiler ]] || continue
            echo "$compiler"
            "$compiler" --version | tail -2
            found=yes
        done
        [[ $found == yes ]] || echo 'nvcc missing from PATH and common CUDA directories'
        df -h "$HOME" | tail -1
        return
    fi
    id -un
    nmcli device status || true
    ip -br addr || true
    ip -4 route || true
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true
    command -v iperf3 || echo 'iperf3 unavailable'
}
mode=
if [[ ${1:-} == --build ]]; then mode=--build; shift; fi
inspect_host "$mode"
if (( $# == 0 )); then exit 0; fi
[[ $# == 1 && $1 == --worker ]] || { echo "Usage: bash scripts/check-hosts.sh [--build] [--worker]" >&2; exit 2; }
target=$(python3 -m vramlink.worker)
peer=${target#*@}
route=$(ip -4 route get "$peer")
echo "$route"
source_ip=$(awk 'NR==1 {for(i=1;i<NF;i++) if($i=="src") print $(i+1)}' <<< "$route")
[[ -n $source_ip ]] || exit 1
ssh -o ConnectTimeout=8 -b "$source_ip" "$target" "set -e
$(declare -f inspect_host)
inspect_host '$mode'
echo 'Worker return route'
ip -4 route get '$source_ip' from '$peer'"
