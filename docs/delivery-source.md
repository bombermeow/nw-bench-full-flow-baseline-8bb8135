# 920F 交付源码清单

发布包包含 `Makefile`、`README.md`、`src/`、`scripts/`、`configs/hbm-920f.txt` 和本目录下的计算、文件格式、部署说明。配置文件给出参考 NUMA 映射，部署前按机器拓扑核对。每次运行保留 16 个 MPI rank，每 rank 36 个计算线程。

## 构建和运行依赖

| 依赖 | 用途 |
| --- | --- |
| HPCKit 25.2.1 GCC、HMPI GCC 版本及 OpenMP | 编译 C、启动 MPI。默认 C 编译器为 GCC 12.3.1。 |
| 支持 C++ `_Float16` 的 G++ | 编译 `unigemm_wrap.cpp`，默认使用 SME 工具链的 G++ 14.3.0。可用 `UNIGEMM_CXX` 指定安装路径。 |
| UniGEMM `2cf6e45` | `UNIGEMM_ROOT` 指向同时包含 `unigemm_sme.h` 和 `libunigemm_sme.so` 的目录。`UNIGEMM_RUNTIME` 指向配套 `libgcc_s.so.1`。 |
| KML | `--gemv` 使用标准 GCC 版 KML。默认 `acc` 要求自编 KML，通过 `KML_LIBDIR` 指定，其库需实现 `NWB_KML_NO_CSRMV_THREAD_CAP=1`。 |
| SDMA DK 和 NUMA | 使用与内核驱动一致的 SDK。非系统安装通过 `SDMA_CPPFLAGS` 和 `SDMA_LIBS` 给出头文件和库路径。适配器随主程序从源码构建。 |
| Python 3、numactl、2 MiB HBM 大页 | 生成 rank 拓扑与绑核，启动前由部署方按实际拓扑准备大页。 |

非系统安装的 SDMA SDK 可按下列方式配置，库文件名取实际 SDK 提供的版本。

```bash
export SDMA_CPPFLAGS='-I/path/to/sdma-sdk/include'
export SDMA_LIBS='-L/path/to/sdma-sdk/lib -Wl,-rpath,/path/to/sdma-sdk/lib -lsdma_dk -lnuma'
```

包内只含源码、脚本和公共配置示例。运行时生成的 `build/`、`output/` 在部署目录内使用。客户数据按[文件输入规格](full-flow-file-input.md)提供。

## 三种运行模式

```bash
bash scripts/run-920f-full-flow.sh --gemv
bash scripts/run-920f-full-flow.sh --gemv --timing
bash scripts/run-920f-full-flow.sh --gemv --validate
```

加载自编 KML 后可省略 `--gemv`。正式 CPU 分工按[部署与通信说明](dual-cpu-full-flow.md)。完整数学和数据布局见[全流程计算规格](full-computation-flow.md)。

## 校验覆盖

| 阶段 | 比较范围与参考来源 |
| --- | --- |
| PHASE 0–2 递推与装配 | rank 0 从全局输入独立重算 80 轮，覆盖 f、NP、alpha、beta、TV 和 Dense_T。 |
| DDR 左值抽取 | 每个 FP16 元素逐位对照原矩阵全局坐标。文件输入重新读原列，内建输入按同一源坐标重建参考。 |
| SDMA | 已核对的本地抽取块与共享目标块全量逐位对照。 |
| Dense_T 右值抽行 | Dense_T 行的持有者检查共享右值的每个选中项及全局 K 槽对应关系。 |
| PHASE 3 GEMM | 每个 rank、每批、每个副本对首/中/尾行列做独立 FP64 全 K 点积。本地 K 为零时检查输出零值。 |
| PHASE 4 SpMM 和哈达玛积 | 按输出行用 FP64 重算每组 Di 和本地 D，覆盖所有元素。 |
| PHASE 4 最终 D | 独立按 `(Cij × Aij) × B` 重算本地贡献，再用 FP64 归约，全量比较最终 D。 |

运行成功后检查 `output/` 中的 `metrics.json`、`d.bin` 和退出状态。计时模式另有阶段汇总及逐 rank CSV，校验模式保留逐 rank 日志与稀疏比较 CSV。墙钟和正确性检查的边界见[全流程计算规格](full-computation-flow.md)。
