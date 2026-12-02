# 双 CPU 8+8 流程与源码导读

程序完成 80 轮稀疏递推和 Dense_T 装配，并行完成 CPU0 的 DDR 子矩阵抽取。SDMA、三批 GEMM 与最终归约见[全流程计算规格](full-computation-flow.md)。

## 从入口读到 80 轮循环

| 搜索关键词 | 看什么 |
| --- | --- |
| `int main` | 在 [nw_bench.c](../src/nw_bench.c) 初始化 MPI，检查 16 rank、36 个计算线程和 KML。 |
| `SETUP` / `setup_flow` | 在 [full_flow.c](../src/full_flow.c) 依次准备输入、分片、本地矩阵、halo、递推缓冲和线程。 |
| `setup_builtin_layout` / `setup_builtin_matrices` | 内建路径生成 `generated_s`、`layout` 和 `local[]`。文件路径则读 `input` 并从全局 CSR 裁出同布局的本地矩阵。 |
| `setup_initial_vectors` / `setup_round_inputs` | 初始化 CPU0 的 `f` 和两组各自的 `state`，给 CPU1 准备每轮四路 B 的本地列段 `b`。 |
| `setup_workers` / `subd_prepare_shard` | 启动通信线程，生成 DDR 源块 `d[copy]`、抽样索引 `row_ids/col_ids` 和 HBM 输出 `subd[copy]`。 |
| `WALL CLOCK` / `time_job` | 预热之后启动抽取和 80 轮递推，计到 CPU0 完成最终 `D` 归约。 |
| `run_rounds` / `PHASE 0` / `PHASE 1` / `PHASE 2` | 主循环里的三个阶段。每个阶段的计算和等待顺序见下表。 |
| `VALIDATION` / `run_full_validation` / `subd_verify` | 正式计时结束后的 C 参考对拍和抽取逐位校验。 |

## 每轮的数据依赖

| 阶段 | CPU0 | CPU1 |
| --- | --- | --- |
| **PHASE 0 列切与组内归约** | `f_new = Nw × TV2_old + Mw × f_old`。 | `NP1 = N1S × B1 + N2S × B2`，`NP2 = N1S × B1′ + N2S × B2′`。 |
| **PHASE 1 行切** | 用已到齐的旧 TV2 做 M2 乘积，与 `f` 归约重叠。等 `f_new` 到齐，再累加 `Nf × f_new` 得 `beta`。 | 用旧 TV1 做第一次 M1 乘积，与 NP 归约重叠。取 NP1 算 `alpha1`，交换 alpha1 halo，再和 NP2 算 `alpha2`。 |
| **PHASE 2 装配与下一轮状态** | 等跨组 alpha。写 `Dense_T[:, 2*t] = (beta + TV2_old)/2 + alpha1`、`Dense_T[:, 2*t+1] = beta + alpha2`，更新 `TV2 = beta + I1_nonlocal .* alpha2`，交换 f 缓冲指针。 | 更新 `TV1 = I1_local .* alpha2`，把本分片 alpha1/alpha2 交给 CPU0。末轮排空两个发送槽。 |

其中 `t` 从 0 开始，S 外 alpha 为零。文件首轮 TV1 的 S 外贡献在 setup 预计算，且只加一次。

- **组内 halo** 搜 `exchange_halo` 和 `post_halo`。两组在 Phase 0 列切前就发旧 TV1/TV2 的 halo。CPU0 用直发连续段，CPU1 打包 S 槽。CPU1 在 Phase 1 再交换一次 alpha1。
- **组内 Allreduce** 搜 `reduce_phase0` 和 `wait_phase0_reduction`。旧状态 halo 到齐后，由专用通信线程发起归约。主线程先做 M2 或第一次 M1 乘积，实际读 f/NP 前才等待。
- **跨 CPU alpha** 搜 `post_alpha_receive`、`send_alpha` 和 `wait_alpha_slot`。CPU0 的全局 rank `p` 在每轮开头挂接收，CPU1 的 `p+8` 按轮号发两组 alpha。CPU1 在覆盖双缓冲槽前等待该槽之前的发送完成。

## 递推后的路径

CPU0 等待 DDR 左值抽取完成，通过 SDMA 把每个 rank 的 FP16 左值拷到共享 HBM。随后按各 rank 的 K 分片从 `Dense_T` 抽右值行。PHASE 3 执行三批 GEMM。PHASE 4 执行 CSC SpMM、哈达玛积和 CPU0 组内最终归约。 [尺寸与布局](full-computation-flow.md)

## 部署与运行记录

每个 CPU 有八个计算 NUMA，每个 NUMA 放一个 MPI rank。按 NUMA 内的 CPU 编号排序，第 0 个核用于通信，第 1 至 36 个核用于计算。CPU0 每个 NUMA 的第 37 个核用于抽取，CPU1 最后一个 NUMA 的第 37 个核用于启动器。启动器检查物理核冲突和 HBM 节点，生成 `rankfile` 和 `numa`。稀疏算子使用 KML `scsrgemv` 覆盖写入和 `scsrmv(beta=1)` 原地累加。稀疏递推通过 HMPI 的 GCC 包装器构建，抽取内核单独以 `-march=armv8.2-a+sve` 编译。UniGEMM C++ 包装层用支持 C++ `_Float16` 的 G++ 14.3.0 构建。

九份抽取源矩阵共占约 146.7 GB DDR，抽取输出和 SDMA 输出各占约 1.287 GB HBM。校验模式还需要约 1.08 GB 的逐轮快照，以及 rank 0 的全局参考输入和缓冲。

- `metrics.json` 的 `post_setup_s` 从两组 setup 完成后的全局同步计到正式终点，包含预热。`job_s` 是 16 个 rank 中最大的本地耗时，包含末轮发送收尾、CPU0 抽取、SDMA、采样、GEMM、稀疏后处理和最终归约。`subd-XX.csv` 的 `sparse_s` 止于该 rank 的递推收尾，校验和文件写出在计时区间外。
- `--timing` 输出 `timing-summary.csv`，每行以秒记录该阶段在参与 rank 中的最大耗时。它另存逐 rank 的 `stages-XX.csv` 和 CPU0 的 `subd-XX.csv`。三批抽取、SDMA 和 GEMM 各有分项。递推阶段继续单列 Phase 0 本地计算与归约等待，并保留 halo 和 alpha 等待。抽取与递推重叠，各行最大值也可能来自不同 rank，完整墙钟取 `job_s`。
- `--validate` 额外写 `validation-XX.csv` 和 rank 日志。每轮在主循环内保存结果，因此该模式的墙钟包含快照复制。计时结束后 rank 0 从全局 CSR 用 FP32 KML 重算 80 轮，各 rank 比自己的结果。字段含 f、NP、alpha、beta、TV 和 Dense_T 两列，另外逐位核对跨 CPU alpha、CPU0 的 f 副本和 CPU1 的 TV1 掩码。DDR 抽取按每个源坐标重算 FP16，与抽取输出和 SDMA 输出逐位比较。稠密校验独立以 FP64 重排乘法顺序计算。作业以退出状态报告是否通过。

每个本地字段必须是有限值，最大绝对误差上限为 `2e-5 × max(abs(参考字段)) + 32 × FLT_MIN`，相对 L2 误差上限为 `2e-5`。
