#!/usr/bin/env bash
# 客户入口。三种命令共用同一套计算、通信、输入和绑核路径。
set -euo pipefail
cd "$(dirname "$0")/.."

mode=run
binary=./build/nw_bench_kml
spmv=acc
for option in "$@"; do
    case $option in
        --gemv)
            binary=./build/nw_bench_kml_gemv
            spmv=gemv
            ;;
        --validate | --timing)
            if [[ $mode != run ]]; then
                printf 'Choose one of --validate and --timing\n' >&2
                exit 2
            fi
            mode=${option#--}
            ;;
        *)
            printf 'Usage: bash %s [--gemv] [--validate|--timing]\n' "$0" >&2
            exit 2
            ;;
    esac
done

export OMP_WAIT_POLICY=ACTIVE UCX_TLS=rc,sm UCX_LOG_LEVEL=warn
hpckit_root=${HPCKIT_ROOT:-/opt/HPCKit/25.2.1}
mpirun=${MPIRUN:-"$hpckit_root/hmpi/gcc/release/hmpi/bin/mpirun"}
export NWB_SDMA_LIBRARY="$PWD/build/libdense_subd_sdma_dk.so"
export UNIGEMM_ROOT=${UNIGEMM_ROOT:-"$PWD/lib/unigemm"}
export UNIGEMM_RUNTIME=${UNIGEMM_RUNTIME:-"$UNIGEMM_ROOT/libgcc_s.so.1"}
export LD_LIBRARY_PATH="$UNIGEMM_ROOT:$(dirname "$UNIGEMM_RUNTIME")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
if [[ $spmv == acc ]]; then
    if [[ -z ${KML_LIBDIR:-} || ! -f $KML_LIBDIR/libkspblas.so ]]; then
        printf 'acc requires KML_LIBDIR pointing to the custom KML libkspblas.so. Use --gemv with standard KML.\n' >&2
        exit 2
    fi
    if ! grep -aFq NWB_KML_NO_CSRMV_THREAD_CAP "$KML_LIBDIR/libkspblas.so"; then
        printf 'The KML in %s does not expose NWB_KML_NO_CSRMV_THREAD_CAP.\n' "$KML_LIBDIR" >&2
        exit 2
    fi
    export KML_LIBDIR
    export NWB_KML_NO_CSRMV_THREAD_CAP=1
    export LD_LIBRARY_PATH="$KML_LIBDIR:$LD_LIBRARY_PATH"
fi
mkdir -p output
out=$(mktemp -d "$PWD/output/$mode-XXXXXXXX")
printf 'Results: %s\n' "$out"
printf '%s\n' "$spmv" > "$out/spmv.txt"

make "${binary#./}" > "$out/build.log" 2>&1 || {
    cat "$out/build.log" >&2
    exit 1
}
python3 scripts/plan-920f.py "${NWB_HBM_MAP:-configs/hbm-920f.txt}" "$out"

input=()
if [[ -e input || -L input ]]; then
    input=("$PWD/input")
fi
printf '%s\n' "${input[0]:-builtin}" > "$out/input.txt"

export NWB_DENSE_INPUT_DIR=${NWB_DENSE_INPUT_DIR:-}
if [[ -z $NWB_DENSE_INPUT_DIR && -n ${input[0]:-} && -f ${input[0]}/dense-index.bin ]]; then
    NWB_DENSE_INPUT_DIR=${input[0]}
fi
printf '%s\n' "${NWB_DENSE_INPUT_DIR:-builtin}" > "$out/dense-input.txt"
if [[ -n ${NWB_SUBD_SOURCE_WEIGHTS:-} ]]; then
    sha256sum "$NWB_SUBD_SOURCE_WEIGHTS" > "$out/subd-weights.sha256"
fi

sha256sum "$binary" build/libxkl_unigemm.so "$NWB_SDMA_LIBRARY" "$UNIGEMM_ROOT/libunigemm_sme.so" "$UNIGEMM_RUNTIME" > "$out/binary.sha256"
ldd "$binary" "$NWB_SDMA_LIBRARY" > "$out/libraries.txt"
if [[ $spmv == acc ]]; then
    kml_library=$(awk '
        $1 ~ /^libkspblas[.]so([.]|$)/ && $2 == "=>" {
            sub(/^.*=> /, "")
            sub(/ [(]0x[[:xdigit:]]+[)]$/, "")
            print
            exit
        }
    ' "$out/libraries.txt")
    if [[ ! -f $kml_library || ! $kml_library -ef $KML_LIBDIR/libkspblas.so ]]; then
        printf 'acc did not load the custom KML from %s. See %s/libraries.txt\n' "$KML_LIBDIR" "$out" >&2
        exit 2
    fi
    printf 'NWB_KML_NO_CSRMV_THREAD_CAP=%s\n' "$NWB_KML_NO_CSRMV_THREAD_CAP" > "$out/kml-env.txt"
    sha256sum "$kml_library" >> "$out/binary.sha256"
fi
if git rev-parse --verify HEAD > "$out/source-commit.txt" 2> /dev/null; then
    if [[ -n $(git status --porcelain -- Makefile configs scripts src) ]]; then
        printf 'working tree has source changes\n' >> "$out/source-commit.txt"
    fi
else
    printf 'source package\n' > "$out/source-commit.txt"
fi

read -r launch_cpu < "$out/launcher-cpu"
mpi_env=()
if [[ $spmv == acc ]]; then
    mpi_env=(-x NWB_KML_NO_CSRMV_THREAD_CAP)
fi
command=(taskset -c "$launch_cpu" "$mpirun" "${mpi_env[@]}" --bind-to numa
    --rankfile "$out/rankfile" -np 16 bash scripts/rank-wrapper.sh "$out/numa"
    "$binary" "$out" "$mode" "${input[@]}")
printf '%q ' "${command[@]}" > "$out/command.txt"
printf '\n' >> "$out/command.txt"

status=0
"${command[@]}" > "$out/launch.log" 2>&1 || status=$?
printf '%s\n' "$status" > "$out/exit-status.txt"
if ((status != 0)); then
    cat "$out/launch.log" >&2
    exit "$status"
fi
cat "$out/metrics.json"
if [[ $mode == timing ]]; then
    cat "$out/timing-summary.csv"
elif [[ $mode == validate ]]; then
    cat "$out/launch.log"
fi
