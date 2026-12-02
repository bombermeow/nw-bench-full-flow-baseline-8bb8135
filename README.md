# 920F 双 CPU 全流程

程序在两个 920F 插槽上运行 16 个 MPI rank，完成 70 万行、2 万个 S 点、80 轮稀疏递推和 Dense_T 装配。CPU0 同时从 DDR 抽取九份 FP16 子矩阵到 HBM。递推结束后，CPU0 用 SDMA 分发左值，完成 PHASE 3 的三批 GEMM，以及 PHASE 4 的 CSC SpMM、哈达玛积和组内归约，输出 `d.bin`。

## 运行

稀疏递推、抽取和 SDMA 适配器用 HPCKit GCC 构建，包装层 `src/unigemm_wrap.cpp` 用 `/opt/sme-toolchain/bin/aarch64-unknown-linux-gnu-g++`（GCC 14.3.0）从源码构建。UniGEMM `2cf6e45` 压缩包的 `sme_gemm/output` 提供头文件和内核库。同事的 `23e7810e` 包中 `lib/libgcc_s.so.1` 提供内核所需的 SME 运行时。若使用其他兼容 C++ 编译器，可配套设置 `UNIGEMM_CXX` 和 `UNIGEMM_CXXFLAGS`。

启动还需要 numactl、Python 3、已配置的 2 MiB HBM 大页和与设备驱动匹配的 SDMA DK 头文件及库。使用非系统 SDK 时，通过 `SDMA_CPPFLAGS` 提供包含路径，通过 `SDMA_LIBS` 提供库和运行路径。使用其他机器时按其拓扑填写 [HBM 映射](configs/hbm-920f.txt)，必要时用 `NWB_HBM_MAP` 传入。CPU0 继续承担递推的 f、beta 与装配，以及后续稠密流程，CPU1 继续承担 NP 和 alpha。

```bash
export HPCKIT_ROOT=/opt/HPCKit/25.2.1
source "$HPCKIT_ROOT/compiler/gcc/env/setvars.sh"
source "$HPCKIT_ROOT/hmpi/gcc/env/setvars.sh" --mode=release
export KML_LIBDIR="$HPCKIT_ROOT/kml/gcc/lib/sve512/kspblas/multi"
export LD_LIBRARY_PATH="$KML_LIBDIR:$HPCKIT_ROOT/kml/gcc/lib/sve512:$HPCKIT_ROOT/kml/gcc/lib/noarch${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export UNIGEMM_ROOT=/path/to/sme_gemm/output
export UNIGEMM_RUNTIME=/path/to/xkl_spmv_clean/lib/libgcc_s.so.1
bash scripts/run-920f-full-flow.sh --gemv
bash scripts/run-920f-full-flow.sh --gemv --validate
bash scripts/run-920f-full-flow.sh --gemv --timing
```

默认 `acc` 路径使用自编 KML 的 `scsrmv(beta=1)`。将 `KML_LIBDIR` 指向包含该库 `libkspblas.so` 的目录。启动器会检查实际加载的 KML，并向每个 MPI rank 导出 `NWB_KML_NO_CSRMV_THREAD_CAP=1`。

```bash
export KML_LIBDIR=/path/to/custom-kml/lib
bash scripts/run-920f-full-flow.sh
bash scripts/run-920f-full-flow.sh --validate
bash scripts/run-920f-full-flow.sh --timing
```

- **默认运行**输出 `metrics.json`。客户墙钟 `post_setup_s` 从两组 setup 完成后的全局同步起算，包含 SDMA、GEMM 和稀疏预热，直到 CPU0 完成最终 D 归约。计算墙钟 `job_s` 从所有预热结束开始，与客户墙钟同一终点。D 写盘另计。
- **--validate** 在同一计算流程结束后执行 80 轮 C 对拍、DDR 左值与 SDMA 的逐位校验、Dense_T 右值抽行核对、三批 GEMM 的 FP64 抽样，以及全量 SpMM、哈达玛积和最终 D 校验。
- **--timing** 在终端打印 `timing-summary.csv`，并保留逐 rank 明细。汇总覆盖 setup、预热、80 轮递推与通信、抽取、SDMA、`Dense_T` 右值抽行、PHASE 3 GEMM、PHASE 4 的 SpMM、哈达玛积和最终归约和 `d.bin` 写出。抽取、SDMA 和 GEMM 均记录三个批次。
- **--gemv** 全部稀疏乘法使用标准 KML `scsrgemv`。原累加步骤先写入预分配的 HBM 临时向量，再累加至目标向量，可直接使用官方 KML。此选项构建独立的 `nw_bench_kml_gemv`，可与校验或分段计时组合。结果目录的 `spmv.txt` 记录本次选择。默认累加步骤使用 `scsrmv(beta=1)`。

每次运行自动新建 `output/` 下的结果目录。放有 `input/` 时读取其中的全局 CSR 和向量文件，否则使用内建输入。文件规格见[输入与数据规格](docs/full-flow-file-input.md)。后半段的数据布局和就绪条件见[全流程计算规格](docs/full-computation-flow.md)。

抽取默认按 DDR 源列等分。发布包的内容、依赖和正确性覆盖见[交付源码清单](docs/delivery-source.md)。

## 从哪里读代码

从 [full_flow()](src/full_flow.c) 看运行顺序，从 `run_rounds()` 看 80 轮的三个阶段。稠密阶段入口是 [dense_compute()](src/full_flow_dense.c)。[阶段与通信速查](docs/dual-cpu-full-flow.md)给出函数关键词。

## 源码格式

```bash
bash scripts/check-source-style.sh
```

C 和 C++ 使用仓库的 clang-format 配置，Python 使用 Black（Python 3.9、100 列），Bash 使用 shfmt（4 空格）。
