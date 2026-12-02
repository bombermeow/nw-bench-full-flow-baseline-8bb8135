/* 正式规模 C 对拍。主循环保存逐轮快照，计时结束后 rank 0 重算并广播参考值。 */
#include <float.h>
#include <linux/mempolicy.h>
#include <sys/syscall.h>
#include <unistd.h>

// 字段顺序定义本 rank 的内存快照布局，CPU0 保存 f 到 Dense_T，CPU1 保存 NP 到 TV1。
enum {
    V_F,
    V_BETA,
    V_RECEIVED_A1,
    V_RECEIVED_A2,
    V_TV2,
    V_DENSE1,
    V_DENSE2,
    V_NP1,
    V_NP2,
    V_ALPHA1,
    V_ALPHA2,
    V_TV1,
    V_COUNT
};

static const char *const validation_names[V_COUNT] = {
    "f",   "beta", "received_alpha1", "received_alpha2", "tv2", "dense_col1", "dense_col2",
    "np1", "np2",  "alpha1",          "alpha2",          "tv1"};

typedef struct {
    float *snapshots; // 本 rank 持有的 FP32 快照，按轮和字段顺序连续保存。
    size_t stride;    // 相邻两轮的起点间距，以 float 元素为单位。
    size_t offsets[V_COUNT]; // 每个字段相对本轮起点的元素偏移。
    int counts[V_COUNT];     // 本 rank 保存的各字段元素数。
    int starts[V_COUNT]; // 对拍时各字段在全局参考向量中的起点，完整副本取 0。
    int first;           // 本 CPU 组保存的首个字段编号。
    int end;             // 本 CPU 组保存的字段终点，右端不包含。
} Validation;

static int validation_size(const Layout *l, int field) {
    if (field == V_F)
        return l->f_size;
    if (field == V_BETA || field == V_TV2 || field == V_DENSE1 || field == V_DENSE2)
        return l->rows;
    return l->slots;
}

// 复制字段保留完整向量，装配输出和 alpha 槽只保存本 rank 的区间。
static Validation prepare_validation(const Layout *l, int cpu, int shard) {
    Validation v = {.first = cpu == 0 ? V_F : V_NP1, .end = cpu == 0 ? V_NP1 : V_COUNT};
    for (int field = v.first; field < v.end; ++field) {
        const int replicated = field == V_F || field == V_NP1 || field == V_NP2;
        const int *bounds = validation_size(l, field) == l->rows ? l->row_bounds : l->slot_bounds;
        v.starts[field] = replicated ? 0 : bounds[shard];
        v.counts[field] =
            replicated ? validation_size(l, field) : bounds[shard + 1] - bounds[shard];
        v.offsets[field] = v.stride;
        v.stride += v.counts[field];
    }
    v.snapshots = calloc((size_t)l->rounds * v.stride, sizeof(float));
    if (!v.snapshots)
        fail("full-flow snapshot allocation failed");
    return v;
}

static float *validation_snapshot(const Validation *v, int round, int field) {
    return v->snapshots + (size_t)round * v->stride + v->offsets[field];
}

// 按轮保存输出，避免下一轮覆写递推状态或重用发送槽。
static void capture_validation(const Validation *v, int round, const float *const *values) {
    for (int field = v->first; field < v->end; ++field)
        memcpy(validation_snapshot(v, round, field), values[field],
               (size_t)v->counts[field] * sizeof(float));
}

typedef struct {
    Csr matrices[MATRIX_COUNT]; // rank 0 持有的完整参考 CSR，S 相关矩阵按公式抽行或列。
    float *values[V_COUNT]; // 本轮完整参考结果，各字段使用相应的全局行域或 S 槽域。
    float *b;               // 当前轮的四路完整 B，按路连续存放。
    float *scratch;          // 参考 SpMV 的临时输出，用于逐项累加。
    float *next_f;           // 新 f 的计算缓冲，算完和 values[V_F] 换位。
    float *first_m1_product; // 首轮 TV1 含 S 外值时，用完整 TV1 预计算的 S 行乘积。
} FullReference;

// 从文件或生成器建立单 rank 的完整参考输入，绕开 MPI 分片、halo 和并行装配。
static FullReference prepare_full_reference(const Layout *l, FILE *info, const FlowInput *input) {
    FullReference r = {0};
    for (int id = 0; id < MATRIX_COUNT; ++id) {
        if (input) {
            InputCsr a = open_input_csr(input->directory, l, id);
            if (id == M1S) {
                r.matrices[id] = cut_m1_input(l, &a, 0, l->slots, NULL, NULL);
                if (input->tv1_has_off_s) {
                    // 从原始 CSR 只抽行，用完整 TV1 独立计算首轮乘积。
                    Csr first_m1 =
                        extract_input_csr(&a, 0, l->slots, l->s, 0, a.cols, NULL, a.cols);
                    r.first_m1_product = alloc(l->slots, sizeof(*r.first_m1_product));
                    spmv_rows(&first_m1, l->slots, input->tv1, r.first_m1_product);
                    release_csr_rows(&first_m1, l->slots);
                }
            } else {
                r.matrices[id] = cut_input_matrix(l, id, &a, 0, matrix_rows(l, id), 0, a.cols);
            }
            unmap_input(&a.mapping);
        } else if (id <= N2S) {
            // Build the full Phase 0 input directly, bypassing slice_columns.
            r.matrices[id] = phase0_matrix(id);
            if (id == NW || id == MW) {
                Csr *a = &r.matrices[id];
                for (int i = 0; i < l->f_size; ++i) {
                    const int first = a->ptr[i] - INDEX_BASE;
                    const int end = a->ptr[i + 1] - INDEX_BASE;
                    const float scale = end > first ? 0.25f / (end - first) : 0.0f;
                    for (int k = first; k < end; ++k)
                        a->val[k] *= scale;
                }
            }
        } else {
            r.matrices[id] = generate_row_block(l, id, 0, matrix_rows(l, id));
        }
        log_matrix(info, id, &r.matrices[id], matrix_rows(l, id));
    }
    for (int field = 0; field < V_COUNT; ++field)
        r.values[field] = alloc(validation_size(l, field), sizeof(float));
    r.b = alloc((size_t)4 * l->b_size, sizeof(float));
    r.scratch = alloc(l->rows, sizeof(float));
    r.next_f = alloc(l->f_size, sizeof(float));
    for (int i = 0; i < l->rows; ++i)
        r.values[V_TV2][i] = input ? input->tv2[i] : initial_value(0, i);
    for (int i = 0; i < l->slots; ++i)
        r.values[V_TV1][i] = input ? input->tv1[l->s[i]] : initial_value(1, i);
    for (int i = 0; i < l->f_size; ++i)
        r.values[V_F][i] = input ? input->f[i] : initial_value(2, i);
    return r;
}

static void reference_add_product(const Csr *a, int rows, const float *x, float *y,
                                  float *scratch) {
    spmv_rows(a, rows, x, scratch);
    for (int i = 0; i < rows; ++i)
        y[i] += scratch[i];
}

static void fill_reference_b(const Layout *l, int round, float *b, const FlowInput *input) {
    if (input) {
        const size_t width = (size_t)4 * l->b_size;
        memcpy(b, input->b + round * width, width * sizeof(*b));
        return;
    }
    for (int stream = 0; stream < 4; ++stream)
        for (int i = 0; i < l->b_size; ++i)
            b[(size_t)stream * l->b_size + i] = b_value(stream, round, i);
}

// 用整张 CSR 完成一轮递推，Dense_T 和 TV2 由独立的串行行循环装配。
static void full_reference_round(FullReference *r, const Layout *l, int round,
                                 const FlowInput *input) {
    float **v = r->values;
    const Csr *a = r->matrices;
    fill_reference_b(l, round, r->b, input);
    spmv_rows(&a[NW], l->f_size, v[V_TV2], r->next_f);
    reference_add_product(&a[MW], l->f_size, v[V_F], r->next_f, r->scratch);
    float *previous_f = v[V_F];
    v[V_F] = r->next_f;
    r->next_f = previous_f;
    for (int pair = 0; pair < 2; ++pair) {
        float *np = v[pair == 0 ? V_NP1 : V_NP2];
        spmv_rows(&a[N1S], l->slots, r->b + (size_t)2 * pair * l->b_size, np);
        reference_add_product(&a[N2S], l->slots, r->b + (size_t)(2 * pair + 1) * l->b_size, np,
                              r->scratch);
    }
    const float *tv1_product = r->first_m1_product;
    if (round != 0 || !tv1_product) {
        spmv_rows(&a[M1S], l->slots, v[V_TV1], r->scratch);
        tv1_product = r->scratch;
    }
    for (int i = 0; i < l->slots; ++i)
        v[V_ALPHA1][i] = v[V_NP1][i] + tv1_product[i];
    memcpy(v[V_ALPHA2], v[V_NP2], (size_t)l->slots * sizeof(float));
    reference_add_product(&a[M1S], l->slots, v[V_ALPHA1], v[V_ALPHA2], r->scratch);
    spmv_rows(&a[M2], l->rows, v[V_TV2], v[V_BETA]);
    reference_add_product(&a[NF], l->rows, v[V_F], v[V_BETA], r->scratch);
    int slot = 0;
    for (int i = 0; i < l->rows; ++i) {
        const float old = v[V_TV2][i], beta = v[V_BETA][i];
        v[V_DENSE1][i] = 0.5f * (beta + old);
        v[V_DENSE2][i] = beta;
        v[V_TV2][i] = beta;
        if (slot < l->slots && l->s[slot] == i) {
            v[V_DENSE1][i] += v[V_ALPHA1][slot];
            v[V_DENSE2][i] += v[V_ALPHA2][slot];
            if (!mask_local(l, slot))
                v[V_TV2][i] += v[V_ALPHA2][slot];
            ++slot;
        }
    }
    for (int i = 0; i < l->slots; ++i)
        v[V_TV1][i] = mask_local(l, i) ? v[V_ALPHA2][i] : 0.0f;
    memcpy(v[V_RECEIVED_A1], v[V_ALPHA1], (size_t)l->slots * sizeof(float));
    memcpy(v[V_RECEIVED_A2], v[V_ALPHA2], (size_t)l->slots * sizeof(float));
}

// 以参考字段峰值缩放绝对误差门限，同时约束整体相对 L2 误差。
static void compare_validation(FILE *csv, FILE *info, const Validation *v, int round, int field,
                               const float *expected) {
    const float *actual = validation_snapshot(v, round, field);
    double scale = 0, max_abs = 0, squared_error = 0, squared_reference = 0;
    int worst = 0, actual_nonzero = 0, reference_nonzero = 0;
    const int count = v->counts[field], start = v->starts[field];
    for (int i = 0; i < count; ++i) {
        const double target = expected[start + i];
        if (!isfinite(actual[i]) || !isfinite(target))
            fail("nonfinite validation result");
        const double error = (double)actual[i] - target;
        if (fabs(error) > max_abs) {
            max_abs = fabs(error);
            worst = i;
        }
        scale = fmax(scale, fabs(target));
        squared_error += error * error;
        squared_reference += target * target;
        actual_nonzero += actual[i] != 0;
        reference_nonzero += target != 0;
    }
    const double tolerance = 2e-5 * scale + 32.0 * FLT_MIN;
    const double relative_inf = max_abs / fmax(scale, FLT_MIN);
    const double relative_l2 = sqrt(squared_error / fmax(squared_reference, DBL_MIN));
    fprintf(csv, "%d,%s,%d,%d,%.9g,%.9g,%.9g,%.9g,%.9g,%d,%d\n", round + 1, validation_names[field],
            start, count, max_abs, scale, relative_inf, relative_l2, tolerance, actual_nonzero,
            reference_nonzero);
    if (max_abs > tolerance || relative_l2 > 2e-5) {
        fprintf(info,
                "validation_failure round=%d field=%s global_index=%d actual=%.9g expected=%.9g\n",
                round + 1, validation_names[field], start + worst, actual[worst],
                expected[start + worst]);
        fflush(csv);
        fflush(info);
        fail("full-size FP32 reference comparison failed");
    }
}

// 复制、传输和掩码只搬运原始 FP32 位模式，因此这里逐位比较。
static void compare_exact_validation(FILE *info, int round, const char *field, const float *actual,
                                     const float *expected, int count, int start) {
    for (int i = 0; i < count; ++i) {
        if (float_bits(actual[i]) != float_bits(expected[i])) {
            fprintf(info,
                    "validation_failure kind=exact round=%d field=%s global_index=%d "
                    "actual=%.9g expected=%.9g actual_bits=%08x expected_bits=%08x\n",
                    round + 1, field, start + i, actual[i], expected[i], float_bits(actual[i]),
                    float_bits(expected[i]));
            fflush(info);
            fail("full-flow exact comparison failed");
        }
    }
}

static void release_full_reference(const Layout *l, FullReference *r) {
    for (int id = 0; id < MATRIX_COUNT; ++id)
        release_csr_rows(&r->matrices[id], matrix_rows(l, id));
    for (int field = 0; field < V_COUNT; ++field)
        release(r->values[field], validation_size(l, field), sizeof(float));
    release(r->b, (size_t)4 * l->b_size, sizeof(float));
    release(r->scratch, l->rows, sizeof(float));
    release(r->next_f, l->f_size, sizeof(float));
    if (r->first_m1_product)
        release(r->first_m1_product, l->slots, sizeof(float));
}

// rank 0 计算参考值，各 rank 对拍自己的快照并逐轮核对跨组传输。
static void run_full_validation(const Layout *l, const Validation *v, int rank,
                                const char *directory, FILE *info, const FlowInput *input) {
    const int cpu = rank / GROUP_SIZE;
    char path[4096];
    if (snprintf(path, sizeof(path), "%s/validation-%02d.csv", directory, rank) >=
        (int)sizeof(path))
        fail("validation path too long");
    FILE *csv = fopen(path, "w");
    if (!csv)
        fail("cannot open validation CSV");
    fputs(
        "round,field,global_start,count,max_abs,reference_inf,relative_inf,relative_l2,tolerance,actual_nonzero,reference_nonzero\n",
        csv);
    FullReference reference = {0};
    if (rank == 0) {
        fputs("validation_reference=single_rank_full_csr_fp32\n", info);
        reference = prepare_full_reference(l, info, input);
    }
    float *expected = calloc(l->rows, sizeof(float));
    float *received = calloc((size_t)2 * l->slots, sizeof(float));
    if (!expected || !received)
        fail("validation exchange allocation failed");
    for (int round = 0; round < l->rounds; ++round) {
        if (rank == 0)
            full_reference_round(&reference, l, round, input);
        for (int field = 0; field < V_COUNT; ++field) {
            const int count = validation_size(l, field);
            float *global = rank == 0 ? reference.values[field] : expected;
            MPI_Bcast(global, count, MPI_FLOAT, 0, MPI_COMM_WORLD);
            if (field >= v->first && field < v->end)
                compare_validation(csv, info, v, round, field, global);
        }
        const int alpha_field = cpu == 0 ? V_RECEIVED_A1 : V_ALPHA1;
        const int slots = v->counts[alpha_field];
        const float *alpha = validation_snapshot(v, round, alpha_field);
        MPI_Sendrecv(alpha, 2 * slots, MPI_FLOAT, cpu == 0 ? rank + GROUP_SIZE : rank - GROUP_SIZE,
                     17, received, 2 * slots, MPI_FLOAT,
                     cpu == 0 ? rank + GROUP_SIZE : rank - GROUP_SIZE, 17, MPI_COMM_WORLD,
                     MPI_STATUS_IGNORE);
        compare_exact_validation(info, round, "alpha1_transfer", alpha, received, slots,
                                 v->starts[alpha_field]);
        compare_exact_validation(info, round, "alpha2_transfer", alpha + slots, received + slots,
                                 slots, v->starts[alpha_field]);
        if (cpu == 1) {
            const float *tv1 = validation_snapshot(v, round, V_TV1);
            const float *alpha2 = validation_snapshot(v, round, V_ALPHA2);
            for (int i = 0; i < slots; ++i) {
                const float value = mask_local(l, v->starts[V_TV1] + i) ? alpha2[i] : 0.0f;
                compare_exact_validation(info, round, "tv1_mask", tv1 + i, &value, 1,
                                         v->starts[V_TV1] + i);
            }
        }
        float *global_f = rank == 0 ? validation_snapshot(v, round, V_F) : expected;
        MPI_Bcast(global_f, l->f_size, MPI_FLOAT, 0, MPI_COMM_WORLD);
        if (cpu == 0)
            compare_exact_validation(info, round, "f_replica", validation_snapshot(v, round, V_F),
                                     global_f, l->f_size, 0);
        fprintf(info, "validation_exact round=%d alpha=pass f=%s mask=%s\n", round + 1,
                cpu == 0 ? "pass" : "skip", cpu == 1 ? "pass" : "skip");
        fflush(csv);
        if (rank == 0) {
            fprintf(info, "validation_reference_round=%d\n", round + 1);
            fflush(info);
        }
    }
    if (rank == 0)
        release_full_reference(l, &reference);
    free(expected);
    free(received);
    if (fclose(csv))
        fail("cannot close validation CSV");
    fputs("full_validation=pass\n", info);
}
