"""从双 920F 的 sysfs 拓扑生成 rankfile 和每个 rank 的核/内存位置。"""

import os
import sys
from pathlib import Path

SYSFS = Path("/sys/devices/system")


def cpu_list(text):
    cpus = []
    for item in text.strip().split(","):
        if item:
            first, separator, last = item.partition("-")
            cpus.extend(range(int(first), int(last if separator else first) + 1))
    return sorted(cpus)


def cpu_topology(cpu, field):
    return int((SYSFS / "cpu" / f"cpu{cpu}" / "topology" / field).read_text())


def read_hbm_map(path):
    mapping = {}
    for line in path.read_text().splitlines():
        if line.strip():
            numa, hbm = map(int, line.split())
            if numa in mapping:
                raise ValueError(f"Duplicate HBM mapping for NUMA {numa}")
            mapping[numa] = hbm
    return mapping


def select_numa_nodes():
    packages = {}
    for node in (SYSFS / "node").glob("node[0-9]*"):
        cpus = cpu_list((node / "cpulist").read_text())
        if cpus:
            numa = int(node.name[4:])
            package = cpu_topology(cpus[0], "physical_package_id")
            packages.setdefault(package, []).append((numa, cpus))
    if len(packages) != 2 or any(len(nodes) != 8 for nodes in packages.values()):
        raise ValueError("Expected two CPU sockets with eight compute NUMA nodes each")
    return [node for package in sorted(packages) for node in sorted(packages[package])]


def write_rank_plan(hbm_map, output):
    nodes = select_numa_nodes()
    allowed = os.sched_getaffinity(0)
    occupied = set()
    rankfile, mapping = [], []

    for rank, (numa, cpus) in enumerate(nodes):
        # 每 NUMA 的第 0 核通信、1 到 36 核计算。CPU0 的第 37 核抽取，
        # CPU1 最后一个 NUMA 的第 37 核留给 mpirun 启动器。
        cpu0 = rank < 8
        extra = cpu0 or rank == 15
        if len(cpus) < 37 + extra:
            raise ValueError(f"NUMA {numa} lacks the required dedicated CPU cores")
        selected = cpus[: 37 + extra]
        if not set(selected).issubset(allowed):
            raise ValueError(f"NUMA {numa} has CPU IDs outside the job affinity")
        cores = {
            (cpu_topology(cpu, "physical_package_id"), cpu_topology(cpu, "core_id"))
            for cpu in selected
        }
        if len(cores) != len(selected) or occupied.intersection(cores):
            raise ValueError(f"NUMA {numa} has overlapping physical cores")
        occupied.update(cores)

        compute = cpus[1:37]
        if compute != list(range(compute[0], compute[0] + 36)):
            raise ValueError(f"NUMA {numa} needs 36 consecutive compute CPU IDs")
        hbm = hbm_map.get(numa, -1)
        hbm_pages = SYSFS / "node" / f"node{hbm}" / "hugepages/hugepages-2048kB/free_hugepages"
        if hbm < 0 or hbm in hbm_map or not hbm_pages.is_file():
            raise ValueError(f"NUMA {numa} needs a mapped HBM node with 2 MiB hugepages")
        cpubind = f"{compute[0]}-{compute[-1]}"
        subd_cpu = cpus[37] if cpu0 else "-"
        rankfile.append(f"rank {rank}=localhost slot={cpubind}\n")
        mapping.append(f"{numa} {cpubind} {hbm} {cpus[0]} {subd_cpu}\n")

    (output / "rankfile").write_text("".join(rankfile))
    (output / "numa").write_text("".join(mapping))
    (output / "launcher-cpu").write_text(f"{nodes[-1][1][37]}\n")


if __name__ == "__main__":
    try:
        write_rank_plan(read_hbm_map(Path(sys.argv[1])), Path(sys.argv[2]))
    except (OSError, ValueError) as exc:
        sys.exit(f"Cannot plan 920F rank binding: {exc}")
