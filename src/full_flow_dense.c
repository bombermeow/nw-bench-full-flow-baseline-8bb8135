/* CPU0 的 DenseT 抽样、混合精度 GEMM、稀疏后处理与最终归约。 */
#include "full_flow_dense.h"
#include "dense_subd_columns.h"
#include "nw_bench.h"
#include "unigemm_wrap.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int *ptr;   // 0 基 CSC 列偏移，长度 cols+1；列号对应 Dij 批内行。
    int *row;   // Cij 输出行号，列内升序，与 val 一一对应。
    float *val; // 本 rank 持有的 FP32 系数。
    int cols, nnz;
} DenseCsc;

// CPU0 各 rank 独立持有；除 batches 借用的数组外，其余缓冲均由 dense_release 释放。
struct DenseRun {
    int length; // DenseT 和所有稠密结果的列数，正式运行为 2 * ROUNDS = 160。
    DenseBatch batches[DENSE_BATCHES]; // 借用 SubdWork 索引与 HBM 左值，校验结束前不得释放。
    DenseCsc weights[DENSE_COPIES][DENSE_BATCHES]; // Cij：250 × batch_rows[j]，各 rank 相同。
    float *w[DENSE_COPIES]; // Wi：250 × length 列主序，只读，各 rank 相同。
    MPI_Win sample_window[DENSE_BATCHES]; // 各 rank 拥有一段，DenseT 行所有者写入对应 K 槽。
    float *sample[DENSE_BATCHES][DENSE_SUBD_MAX_RANKS]; // 各段按 [列][本地 K] 排列。
    int ranks;                                          // CPU0 组内 rank 数。
    float *products[DENSE_BATCHES]; // HBM 列主序 [length][副本][batch_rows[j]]，本地 K 部分和。
    float *di, *partial, *result; // 各长 250*length：可复用 Di、本地加权和、仅组内 root 有效的 D。
    float *di_validation; // 仅校验模式保留三份列主序 Di，供计时后独立对拍。
};

static const int batch_rows[DENSE_BATCHES] = {DENSE_CD1_ROWS, DENSE_CD2_ROWS, DENSE_OUTPUT_ROWS};

// 分配普通堆工作区，零元素时仍返回可释放指针；不显式绑定 HBM。
static void *dense_alloc(size_t count, size_t size) {
    void *p = malloc((count ? count : 1) * size);
    if (!p)
        fail("cannot allocate dense postprocessing buffer");
    return p;
}

// LCG 更新调用方随机状态并返回 [0,1) 值；各 rank 使用同一种子重建相同系数。
static double dense_random(uint32_t *state) {
    *state = 12345u + *state * 1103515245u;
    return (double)(*state >> 1) / 2147483648.0;
}

// 与同事新版按行重放相同 LCG 流。首遍统计各列，次遍按列填入升序行号。
static void dense_generate_csc(DenseCsc *c, int cols, uint32_t seed) {
    c->cols = cols;
    c->ptr = dense_alloc(cols + 1, sizeof(int));
    memset(c->ptr, 0, ((size_t)cols + 1) * sizeof(int));
    int *next = dense_alloc(cols, sizeof(int));
    const double inv_log = 1.0 / log1p(-0.001);
    const uint32_t initial = seed * 2654435761u + 1u;
    for (int pass = 0; pass < 2; ++pass) {
        uint32_t state = initial;
        for (int r = 0; r < DENSE_OUTPUT_ROWS; ++r) {
            int col = -1;
            for (;;) {
                const double u = fmax(dense_random(&state), 1e-12);
                col += 1 + (int)(log(u) * inv_log);
                if (col >= cols)
                    break;
                const float value = (float)dense_random(&state);
                if (pass) {
                    const int pos = next[col]++;
                    c->row[pos] = r;
                    c->val[pos] = value;
                } else {
                    ++c->ptr[col + 1];
                }
            }
        }
        if (!pass) {
            for (int col = 0; col < cols; ++col)
                c->ptr[col + 1] += c->ptr[col];
            c->nnz = c->ptr[cols];
            c->row = dense_alloc(c->nnz, sizeof(int));
            c->val = dense_alloc(c->nnz, sizeof(float));
            memcpy(next, c->ptr, (size_t)cols * sizeof(int));
        }
    }
    free(next);
}

// 打开 CEXT0003/CEWT0003 系数文件并校验 8 字节 magic；调用方读取并检查 EOF 后关闭。
static FILE *dense_open(const char *directory, const char *name, const char magic[8]) {
    char path[4096], actual[8];
    if (snprintf(path, sizeof(path), "%s/%s", directory, name) >= (int)sizeof(path))
        fail("dense coefficient path too long");
    FILE *f = fopen(path, "rb");
    if (!f || fread(actual, 1, 8, f) != 8 || memcmp(actual, magic, 8)) {
        fprintf(stderr, "Invalid dense coefficient file: %s\n", path);
        fail("invalid Cij/Wi file header");
    }
    return f;
}

static void dense_read(FILE *file, void *p, size_t size, size_t count) {
    if (fread(p, size, count, file) != count)
        fail("truncated Cij/Wi file");
}

// 读取 CEXT0003 的一块 0 基 CSC，验证尺寸、非零元和各列升序行号。
static void dense_read_csc(FILE *file, DenseCsc *c, int cols) {
    int h[3];
    dense_read(file, h, sizeof(int), 3);
    if (h[0] != DENSE_OUTPUT_ROWS || h[1] != cols || h[2] < 0 || h[2] > h[0] * cols)
        fail("invalid Cij matrix dimensions");
    c->cols = cols;
    c->nnz = h[2];
    c->ptr = dense_alloc(cols + 1, sizeof(int));
    c->row = dense_alloc(c->nnz, sizeof(int));
    c->val = dense_alloc(c->nnz, sizeof(float));
    dense_read(file, c->ptr, sizeof(int), cols + 1);
    dense_read(file, c->row, sizeof(int), c->nnz);
    dense_read(file, c->val, sizeof(float), c->nnz);
    if (c->ptr[0] || c->ptr[cols] != c->nnz)
        fail("invalid Cij CSC column pointer");
    for (int col = 0; col < cols; ++col) {
        if (c->ptr[col + 1] < c->ptr[col] || c->ptr[col + 1] > c->nnz)
            fail("invalid Cij CSC column range");
        int previous = -1;
        for (int p = c->ptr[col]; p < c->ptr[col + 1]; ++p) {
            if (c->row[p] <= previous || c->row[p] >= DENSE_OUTPUT_ROWS || !isfinite(c->val[p]))
                fail("invalid Cij CSC row or coefficient");
            previous = c->row[p];
        }
    }
}

static void dense_close_input(FILE *file) {
    if (fgetc(file) != EOF || ferror(file) || fclose(file))
        fail("invalid Cij/Wi file size");
}

// setup 中各 CPU0 rank 独立读取相同 Cij/Wi，无 MPI 广播；无目录时用固定种子生成。
// Cij 按 [组][批] 存储，Wi 按 [组][列][输出行] 存储，直到稠密校验结束只读。
static void dense_load_weights(DenseRun *run, const char *directory) {
    FILE *c_input = NULL, *w_input = NULL;
    const size_t count = (size_t)DENSE_OUTPUT_ROWS * run->length;
    if (directory) {
        char c_name[64], w_name[64];
        snprintf(c_name, sizeof(c_name), "CijC_R%d_L%d.bin", DENSE_OUTPUT_ROWS, run->length);
        snprintf(w_name, sizeof(w_name), "WiC_R%d_L%d.bin", DENSE_OUTPUT_ROWS, run->length);
        c_input = dense_open(directory, c_name, "CEXT0003");
        w_input = dense_open(directory, w_name, "CEWT0003");
        int ch[6], wh[3];
        dense_read(c_input, ch, sizeof(int), 6);
        dense_read(w_input, wh, sizeof(int), 3);
        if (ch[0] != DENSE_BATCHES * DENSE_COPIES || ch[1] != DENSE_OUTPUT_ROWS ||
            ch[2] != run->length || ch[3] != batch_rows[0] || ch[4] != batch_rows[1] ||
            ch[5] != batch_rows[2] || wh[0] != DENSE_COPIES || wh[1] != DENSE_OUTPUT_ROWS ||
            wh[2] != run->length)
            fail("Cij/Wi file does not match dense shapes");
    }

    for (int i = 0; i < DENSE_COPIES; ++i) {
        for (int j = 0; j < DENSE_BATCHES; ++j) {
            DenseCsc *c = &run->weights[i][j];
            if (c_input)
                dense_read_csc(c_input, c, batch_rows[j]);
            else
                dense_generate_csc(c, batch_rows[j], 12345u + (i * DENSE_BATCHES + j) * 7919u);
        }

        float *w = run->w[i] = dense_alloc(count, sizeof(float));
        if (w_input) {
            dense_read(w_input, w, sizeof(float), count);
            for (size_t k = 0; k < count; ++k)
                if (!isfinite(w[k]))
                    fail("Wi contains non-finite values");
        } else {
            uint32_t state = 12345u + 1000u + i;
            for (int r = 0; r < DENSE_OUTPUT_ROWS; ++r)
                for (int col = 0; col < run->length; ++col)
                    w[(size_t)col * DENSE_OUTPUT_ROWS + r] = (float)dense_random(&state);
        }
    }
    if (directory) {
        dense_close_input(c_input);
        dense_close_input(w_input);
    }
}

// 正式计时前分配、触页和核对 HBM 工作缓冲，零 K 批仍有完整的 Dij 输出。
DenseRun *dense_prepare(const DenseBatch batches[DENSE_BATCHES], int length,
                        const char *input_directory, FILE *info, MPI_Comm comm) {
    DenseRun *run = dense_alloc(1, sizeof(*run));
    *run = (DenseRun){.length = length};
    memcpy(run->batches, batches, sizeof(run->batches));
    dense_load_weights(run, input_directory);
    MPI_Comm_size(comm, &run->ranks);

    for (int j = 0; j < DENSE_BATCHES; ++j) {
        const size_t bytes = (size_t)batches[j].k * length * sizeof(float);
        void *local = NULL;
        if (MPI_Win_allocate_shared((MPI_Aint)bytes, sizeof(float), MPI_INFO_NULL, comm, &local,
                                    &run->sample_window[j]) != MPI_SUCCESS ||
            MPI_Win_lock_all(0, run->sample_window[j]) != MPI_SUCCESS)
            fail("cannot allocate shared DenseT samples");
        if (bytes)
            memset(local, 0, bytes);
        for (int p = 0; p < run->ranks; ++p) {
            MPI_Aint size;
            int disp;
            if (MPI_Win_shared_query(run->sample_window[j], p, &size, &disp, &local) != MPI_SUCCESS)
                fail("cannot map shared DenseT samples");
            run->sample[j][p] = local;
        }
        MPI_Win_sync(run->sample_window[j]);
        MPI_Barrier(comm);
        const size_t count = (size_t)DENSE_COPIES * batch_rows[j] * length;
        run->products[j] = alloc(count, sizeof(float));
        memset(run->products[j], 0, count * sizeof(float));
        verify_hbm(info, "dense_products", run->products[j], count * sizeof(float));
    }

    const size_t count = (size_t)DENSE_OUTPUT_ROWS * length;
    run->di = dense_alloc(count, sizeof(float));
    run->partial = dense_alloc(count, sizeof(float));
    run->result = dense_alloc(count, sizeof(float));
    if (info)
        run->di_validation = dense_alloc(DENSE_COPIES * count, sizeof(float));
    return run;
}

// 用紧凑的 m×k 和 k×n 缓冲预热库的多线程路径，不污染正式输入与输出。
void dense_warm_up(void) {
    enum { M = 512, N = 160, K = 1024 };
    _Float16 *a = dense_alloc((size_t)M * K, sizeof(*a));
    float *b = dense_alloc((size_t)K * N, sizeof(*b));
    float *c = dense_alloc((size_t)M * N, sizeof(*c));
    for (int i = 0; i < M * K; ++i)
        a[i] = (_Float16)1;
    for (int i = 0; i < K * N; ++i)
        b[i] = 1.0f;

    xkl_unigemm_f32_a_fp16(a, K, b, K, c, M, M, N, K, 1, 0, 0, 1.0f, 0.0f);
    if (c[0] != K || c[M * N - 1] != K)
        fail("mixed-precision GEMM warmup returned wrong values");
    free(a);
    free(b);
    free(c);
}

// 在排序后的 K 域中找到第一个映射到 global_row 或其后的槽。
static int dense_row_slot(const int *right_rows, int lo, int hi, int global_row) {
    if (!right_rows)
        return global_row < lo ? lo : (global_row > hi ? hi : global_row);
    while (lo < hi) {
        const int mid = lo + (hi - lo) / 2;
        if (right_rows[mid] < global_row)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}

// 每个 DenseT 行所有者写窗口中对应的 K 槽；线程按 DenseT 列分工，目标无重叠。
// 各 rank 发布共享窗口写入后汇合，第二次 Win_sync 后消费者读自己的完整 K 段。
static void dense_sample_rows(DenseRun *run, const float *dense, int local_rows, int row_lo,
                              MPI_Comm comm) {
    for (int j = 0; j < DENSE_BATCHES; ++j) {
        const DenseBatch *plan = &run->batches[j];
        for (int owner = 0; owner < run->ranks; ++owner) {
            const int base = plan->offsets[owner], end = plan->offsets[owner + 1];
            const int first = dense_row_slot(plan->right_rows, base, end, row_lo);
            const int last = dense_row_slot(plan->right_rows, base, end, row_lo + local_rows);
            if (first == last)
                continue;
#pragma omp parallel for schedule(static)
            for (int col = 0; col < run->length; ++col) {
                float *dst = run->sample[j][owner] + (size_t)col * (end - base);
                const float *src = dense + (size_t)col * local_rows;
                if (!plan->right_rows)
                    memcpy(dst + first - base, src + first - row_lo,
                           (size_t)(last - first) * sizeof(float));
                else
                    for (int k = first; k < last; ++k)
                        dst[k - base] = src[plan->right_rows[k] - row_lo];
            }
        }
        MPI_Win_sync(run->sample_window[j]);
        MPI_Barrier(comm);
        MPI_Win_sync(run->sample_window[j]);
    }
}

// PHASE 3：每个 CPU0 rank 用本地 K 分片做三批 UniGEMM。
// A 是 SDMA 的行主序 M×K，等价于列主序 K×M；trans_a=1，避免重排左值。
// B 和输出 C 均列主序；C 的行域按三份副本连续堆叠。
static void dense_gemm(DenseRun *run, int rank, double *batch_s) {
    for (int j = 0; j < DENSE_BATCHES; ++j) {
        const DenseBatch *plan = &run->batches[j];
        const int m = DENSE_COPIES * batch_rows[j];
        if (!plan->k)
            continue;
        const double begin = batch_s ? monotonic_seconds() : 0;
        xkl_unigemm_f32_a_fp16(plan->left, plan->k, run->sample[j][rank], plan->k, run->products[j],
                               m, m, run->length, plan->k, 1, 0, 0, 1.0f, 0.0f);
        if (batch_s)
            batch_s[j] = monotonic_seconds() - begin;
    }
}

// 对齐同事新版 CSC SpMM。每个线程独占一个 DenseT 列的 Di 及栈上累加器。
static void dense_spmm(const DenseRun *run, int group, float *di) {
#pragma omp parallel for schedule(static)
    for (int col = 0; col < run->length; ++col) {
        float *out = di + (size_t)col * DENSE_OUTPUT_ROWS;
        memset(out, 0, DENSE_OUTPUT_ROWS * sizeof(float));
        for (int j = 0; j < DENSE_BATCHES; ++j) {
            const DenseCsc *c = &run->weights[group][j];
            const float *d = run->products[j] + ((size_t)col * DENSE_COPIES + group) * c->cols;
            float acc[DENSE_OUTPUT_ROWS] = {0};
            for (int k = 0; k < c->cols; ++k) {
                const float b = d[k];
                if (b != 0.0f)
                    for (int p = c->ptr[k]; p < c->ptr[k + 1]; ++p)
                        acc[c->row[p]] += c->val[p] * b;
            }
#pragma omp simd
            for (int r = 0; r < DENSE_OUTPUT_ROWS; ++r)
                out[r] += acc[r];
        }
    }
}

// 仅 CPU0 调用：抽取线程已 join，DenseT 已装配完，递推通信任务均已完成。
// rank 必须是 comm 内编号，comm 为 CPU0 的 8-rank 通信域；主线程发起阻塞 Reduce。
// 返回后仅 rank=0 的 result 有完整 D；分项按本 rank 顺序计时，reduce_s 含集合等待。
DenseTiming dense_compute(DenseRun *run, const float *dense, int local_rows, int row_lo, int rank,
                          MPI_Comm comm, int timing_batches) {
    DenseTiming timing = {0};
    const int count = DENSE_OUTPUT_ROWS * run->length;
    double start = monotonic_seconds();
    dense_sample_rows(run, dense, local_rows, row_lo, comm);
    timing.sample_s = monotonic_seconds() - start;

    start = monotonic_seconds();
    dense_gemm(run, rank, timing_batches ? timing.gemm_batch_s : NULL);
    timing.gemm_s = monotonic_seconds() - start;

    // PHASE 4：三组 CSC SpMM、哈达玛积和 CPU0 组内最终求和。
    const double phase4_begin = monotonic_seconds();
    memset(run->partial, 0, (size_t)count * sizeof(float));
    for (int i = 0; i < DENSE_COPIES; ++i) {
        start = monotonic_seconds();
        dense_spmm(run, i, run->di);
        timing.spmm_s += monotonic_seconds() - start;
        if (run->di_validation)
            memcpy(run->di_validation + (size_t)i * count, run->di, (size_t)count * sizeof(float));

        start = monotonic_seconds();
        const float *w = run->w[i];
        // partial[r,col] += Di[r,col] * Wi[r,col]；三组累加后才做 CPU0 组内求和。
#pragma omp parallel for simd schedule(static)
        for (int p = 0; p < count; ++p)
            run->partial[p] += run->di[p] * w[p];
        timing.hadamard_s += monotonic_seconds() - start;
    }

    start = monotonic_seconds();
    MPI_Reduce(run->partial, rank == 0 ? run->result : NULL, count, MPI_FLOAT, MPI_SUM, 0, comm);
    const double end = monotonic_seconds();
    timing.reduce_s = end - start;
    timing.phase4_s = end - phase4_begin;
    return timing;
}

// root 在计时后写 FP32 列主序矩阵。普通运行也检查最终结果均有限。
void dense_write_output(DenseRun *run, const char *directory) {
    char path[4096];
    if (snprintf(path, sizeof(path), "%s/d.bin", directory) >= (int)sizeof(path))
        fail("dense result path too long");
    const size_t count = (size_t)DENSE_OUTPUT_ROWS * run->length;
    for (size_t i = 0; i < count; ++i)
        if (!isfinite(run->result[i]))
            fail("final D contains non-finite values");
    FILE *file = fopen(path, "wb");
    if (!file || fwrite(run->result, sizeof(float), count, file) != count || fclose(file))
        fail("cannot write final d.bin");
}

// 按全局 K 槽扫描，直接从本 rank 的已装配 DenseT 核对每个属于本 rank 的源行。
static void dense_validate_samples(const DenseRun *run, const float *dense, int local_rows,
                                   int row_lo, int rank) {
    for (int j = 0; j < DENSE_BATCHES; ++j) {
        const DenseBatch *plan = &run->batches[j];
        for (int owner = 0; owner < run->ranks; ++owner) {
            const int first = plan->offsets[owner], count = plan->offsets[owner + 1] - first;
            size_t bad = (size_t)run->length * count;
            const size_t limit = bad;
#pragma omp parallel for schedule(static) reduction(min : bad)
            for (int col = 0; col < run->length; ++col)
                for (int k = 0; k < count; ++k) {
                    const int row = (plan->right_rows ? plan->right_rows[first + k] : first + k);
                    const size_t slot = (size_t)col * count + k;
                    if (row >= row_lo && row < row_lo + local_rows && slot < bad &&
                        run->sample[j][owner][slot] !=
                            dense[(size_t)col * local_rows + row - row_lo])
                        bad = slot;
                }
            if (bad != limit) {
                fprintf(stderr,
                        "Dense_T right sample: rank=%d batch=%d consumer=%d K=%zu col=%zu\n", rank,
                        j + 1, owner, first + bad % count, bad / count);
                fail("shared DenseT sample differs from its global row");
            }
        }
    }
}

// FP64 比对使用绝对项和限定舍入误差，能覆盖有正负抵消的输入。
static int dense_validation_differs(float actual, double expected, double scale) {
    return !isfinite(actual) || !isfinite(expected) ||
           fabs((double)actual - expected) > 2e-4 * scale + 32.0 * FLT_MIN;
}

// PHASE 3：每个 rank 单独核对每批、每副本首/中/尾行和列的完整 K 点积。
static void dense_validate_gemm(const DenseRun *run, int rank) {
    const int columns[] = {0, run->length / 2, run->length - 1};
    for (int j = 0; j < DENSE_BATCHES; ++j) {
        const DenseBatch *plan = &run->batches[j];
        const int rows[] = {0, batch_rows[j] / 2, batch_rows[j] - 1};
        const int m = batch_rows[j] * DENSE_COPIES;
        for (int copy = 0; copy < DENSE_COPIES; ++copy)
            for (int ri = 0; ri < 3; ++ri)
                for (int ci = 0; ci < 3; ++ci) {
                    const int row = copy * batch_rows[j] + rows[ri], col = columns[ci];
                    double dot = 0, scale = 0;
                    for (int k = 0; k < plan->k; ++k) {
                        const double term = (double)plan->left[(size_t)row * plan->k + k] *
                                            run->sample[j][rank][(size_t)col * plan->k + k];
                        dot += term;
                        scale += fabs(term);
                    }
                    const float actual = run->products[j][(size_t)col * m + row];
                    if (dense_validation_differs(actual, dot, scale)) {
                        fprintf(stderr,
                                "PHASE 3: rank=%d batch=%d copy=%d row=%d col=%d "
                                "actual=%.9g expected=%.9g scale=%.9g\n",
                                rank, j + 1, copy + 1, rows[ri], col, actual, dot, scale);
                        fail("GEMM differs from FP64 dot product");
                    }
                }
    }
}

// PHASE 4：按输出行重算 Di 三批贡献，在 FP64 中检查全量 Di 和本地哈达玛和。
// 使用已核对的 Dij 定位后处理错误；最终 D 另有绕过 Dij 的全量参考路径。
static void dense_validate_postprocess(const DenseRun *run, int rank) {
    const int n = run->length, count = DENSE_OUTPUT_ROWS * n;
    for (int row = 0; row < DENSE_OUTPUT_ROWS; ++row) {
        double partial[n], partial_scale[n];
        memset(partial, 0, sizeof(partial));
        memset(partial_scale, 0, sizeof(partial_scale));
        for (int group = 0; group < DENSE_COPIES; ++group) {
            double sum[n], scale[n];
            memset(sum, 0, sizeof(sum));
            memset(scale, 0, sizeof(scale));
            for (int j = 0; j < DENSE_BATCHES; ++j) {
                const DenseCsc *c = &run->weights[group][j];
                const float *d = run->products[j] + (size_t)group * c->cols;
                for (int k = 0; k < c->cols; ++k)
                    for (int p = c->ptr[k]; p < c->ptr[k + 1]; ++p) {
                        if (c->row[p] != row)
                            continue;
                        for (int col = 0; col < n; ++col) {
                            const double term =
                                (double)c->val[p] * d[(size_t)col * DENSE_COPIES * c->cols + k];
                            sum[col] += term;
                            scale[col] += fabs(term);
                        }
                    }
            }
            for (int col = 0; col < n; ++col) {
                const size_t p = (size_t)col * DENSE_OUTPUT_ROWS + row;
                const float actual = run->di_validation[(size_t)group * count + p];
                if (dense_validation_differs(actual, sum[col], scale[col])) {
                    fprintf(stderr,
                            "PHASE 4 SpMM: rank=%d group=%d row=%d col=%d "
                            "actual=%.9g expected=%.9g\n",
                            rank, group + 1, row, col, actual, sum[col]);
                    fail("Di differs from FP64 row reference");
                }
                const double w = run->w[group][p];
                partial[col] += sum[col] * w;
                partial_scale[col] += scale[col] * fabs(w);
            }
        }
        for (int col = 0; col < n; ++col) {
            const size_t p = (size_t)col * DENSE_OUTPUT_ROWS + row;
            if (dense_validation_differs(run->partial[p], partial[col], partial_scale[col])) {
                fprintf(stderr,
                        "PHASE 4 Hadamard: rank=%d row=%d col=%d actual=%.9g expected=%.9g\n", rank,
                        row, col, run->partial[p], partial[col]);
                fail("local D differs from FP64 weighted reference");
            }
        }
    }
}

// FP64 先计算 Cij × 左值，再乘已逐项验证的右值，独立对拍 GEMM 与后处理。
static void dense_reference_local(const DenseRun *run, int rank, double *reference) {
    const int length = run->length;
    int max_k = 0;
    for (int j = 0; j < DENSE_BATCHES; ++j)
        if (run->batches[j].k > max_k)
            max_k = run->batches[j].k;
#pragma omp parallel
    {
        double *weighted = dense_alloc(max_k, sizeof(double));
#pragma omp for schedule(static)
        for (int r = 0; r < DENSE_OUTPUT_ROWS; ++r) {
            for (int col = 0; col < length; ++col)
                reference[(size_t)col * DENSE_OUTPUT_ROWS + r] = 0.0;
            for (int i = 0; i < DENSE_COPIES; ++i) {
                const float *w = run->w[i];
                for (int j = 0; j < DENSE_BATCHES; ++j) {
                    const DenseBatch *plan = &run->batches[j];
                    const DenseCsc *c = &run->weights[i][j];
                    if (!plan->k)
                        continue;
                    const _Float16 *block = plan->left + (size_t)i * batch_rows[j] * plan->k;
                    memset(weighted, 0, (size_t)plan->k * sizeof(double));
                    int nonempty = 0;
                    for (int src_row = 0; src_row < c->cols; ++src_row)
                        for (int p = c->ptr[src_row]; p < c->ptr[src_row + 1]; ++p) {
                            if (c->row[p] != r)
                                continue;
                            nonempty = 1;
                            const _Float16 *left = block + (size_t)src_row * plan->k;
#pragma omp simd
                            for (int k = 0; k < plan->k; ++k)
                                weighted[k] += (double)c->val[p] * (double)left[k];
                        }
                    if (!nonempty)
                        continue;
                    for (int col = 0; col < length; ++col) {
                        const float *right = run->sample[j][rank] + (size_t)col * plan->k;
                        double dot = 0;
#pragma omp simd reduction(+ : dot)
                        for (int k = 0; k < plan->k; ++k)
                            dot += weighted[k] * (double)right[k];
                        const size_t dst = (size_t)col * DENSE_OUTPUT_ROWS + r;
                        reference[dst] += (double)w[dst] * dot;
                    }
                }
            }
        }
        free(weighted);
    }
}

// 调用方先逐位验证 DDR 抽取；本函数覆盖全部 250*length 个 D 元素，不重算稀疏递推。
// 主线程在 CPU0 comm 上归约 FP64 参考到 rank=0；max_abs 与 relative_l2 均须通过下列门限。
void dense_validate(const DenseRun *run, const float *dense, int local_rows, int row_lo, int rank,
                    MPI_Comm comm) {
    const int count = DENSE_OUTPUT_ROWS * run->length;
    double *local = dense_alloc(count, sizeof(double));
    double *expected = rank == 0 ? dense_alloc(count, sizeof(double)) : NULL;
    dense_validate_samples(run, dense, local_rows, row_lo, rank);
    dense_validate_gemm(run, rank);
    dense_validate_postprocess(run, rank);
    dense_reference_local(run, rank, local);
    MPI_Reduce(local, expected, count, MPI_DOUBLE, MPI_SUM, 0, comm);
    if (rank == 0) {
        double peak = 0, max_error = 0, error2 = 0, norm2 = 0;
        int worst = 0;
        for (int p = 0; p < count; ++p) {
            if (!isfinite(run->result[p]) || !isfinite(expected[p]))
                fail("non-finite result in dense validation");
            const double error = fabs(run->result[p] - expected[p]);
            if (error > max_error) {
                max_error = error;
                worst = p;
            }
            peak = fmax(peak, fabs(expected[p]));
            error2 += error * error;
            norm2 += expected[p] * expected[p];
        }

        const double floor = 32.0 * FLT_MIN;
        const double relative_l2 = sqrt(error2) / fmax(sqrt(norm2), floor);
        printf("Dense validation: elements=%d max_abs=%.9g peak=%.9g rel_l2=%.9g\n", count,
               max_error, peak, relative_l2);
        if (max_error > 2e-4 * peak + floor || relative_l2 > 2e-4) {
            fprintf(stderr, "PHASE 4 final D: rank=0 row=%d col=%d actual=%.9g expected=%.9g\n",
                    worst % DENSE_OUTPUT_ROWS, worst / DENSE_OUTPUT_ROWS, run->result[worst],
                    expected[worst]);
            fail("final D differs from FP64 reference");
        }
        printf(
            "Passed: Dense_T right sample, PHASE 3 GEMM samples, PHASE 4 SpMM, Hadamard and final D.\n");
    }
    free(local);
    free(expected);
}

// 稠密阶段的缓冲由 CPU0 各 rank 持有，借用的左值和索引由抽取阶段释放。
void dense_release(DenseRun *run) {
    for (int j = 0; j < DENSE_BATCHES; ++j) {
        MPI_Win_unlock_all(run->sample_window[j]);
        MPI_Win_free(&run->sample_window[j]);
        release(run->products[j], (size_t)DENSE_COPIES * batch_rows[j] * run->length,
                sizeof(float));
    }
    for (int i = 0; i < DENSE_COPIES; ++i) {
        for (int j = 0; j < DENSE_BATCHES; ++j) {
            free(run->weights[i][j].ptr);
            free(run->weights[i][j].row);
            free(run->weights[i][j].val);
        }
        free(run->w[i]);
    }
    free(run->di_validation);
    free(run->di);
    free(run->partial);
    free(run->result);
    free(run);
}
