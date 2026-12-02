#!/usr/bin/env bash
# 将本 rank 的计算核、专用核和 HBM/DDR 节点传给计算进程。
set -euo pipefail
export OMP_NUM_THREADS=36 OMP_DYNAMIC=FALSE
export OMP_PROC_BIND=close OMP_PLACES=cores
rank=${OMPI_COMM_WORLD_RANK:?Open MPI rank environment is required}
read -r numa cpus hbm comm_cpu subd_cpu < <(sed -n "$((rank + 1))p" "$1")
shift
export NWB_HBM_NODE=$hbm NWB_DDR_NODE=$numa NWB_COMM_CPU=$comm_cpu NWB_SUBD_CPU=$subd_cpu
exec numactl --physcpubind="$cpus" --membind="$hbm" "$@"
