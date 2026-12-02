/* 920F 全流程入口及共享 CSR、输入和归约工具。 */
#define _GNU_SOURCE
#include "nw_bench.h"
#include <errno.h>
#include <time.h>
#include <limits.h>
#include <linux/mempolicy.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <kspblas.h>

enum {
    MAX_ROW = 1000,
    HALF_BAND = 34000,
    N2_ACTIVE = ROWS * 2 / 7,
    N2_AVG_ALL_ROWS = 111,
    N2_MAX_ROW_NNZ = 1000
};
static int rank;
static int mpi_started;
static long memory_node;
static const size_t hugepage_size = 2 * 1024 * 1024;
#ifdef NWB_GEMV_ONLY
// GEMV 累加的临时乘积，由本 rank 主线程独占。预热前在 HBM 分配并触页。
static float *gemv_scratch;
#endif

_Noreturn void fail(const char *what) {
    fprintf(stderr, "rank %d: %s\n", rank, what);
    if (mpi_started)
        MPI_Abort(MPI_COMM_WORLD, 1);
    exit(1);
}

static size_t mapping_size(size_t bytes) {
    return (bytes + hugepage_size - 1) / hugepage_size * hugepage_size;
}

// 给映射绑定目标 NUMA 节点，让调用方首次写入时按该策略分配。
static void bind_memory_to_numa(void *ptr, size_t bytes, unsigned long node) {
    const size_t bits = sizeof(unsigned long) * CHAR_BIT;
    unsigned long mask[1024 / (sizeof(unsigned long) * CHAR_BIT)] = {0};
    mask[node / bits] = 1UL << (node % bits);
    if (syscall(SYS_mbind, ptr, bytes, MPOL_BIND, mask, 1024UL, MPOL_MF_MOVE | MPOL_MF_STRICT) !=
        0) {
        perror("mbind");
        fail("strict NUMA binding failed");
    }
}

// 用 2 MiB 大页分配计时输入缓冲并绑定 HBM。
static void *alloc_hugepage(size_t bytes) {
    const size_t length = mapping_size(bytes);
    // Linux encodes a request for 2 MiB hugetlb pages as log2(size) << 26.
    void *ptr = mmap(NULL, length, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | (21 << 26), -1, 0);
    if (ptr == MAP_FAILED) {
        perror("mmap 2 MiB hugetlb");
        fail("hugetlb allocation failed");
    }
    if ((uintptr_t)ptr % hugepage_size != 0)
        fail("hugetlb alignment failed");
    bind_memory_to_numa(ptr, length, (unsigned long)memory_node);
    return ptr; // 调用方在绑好 NUMA 后首次触页。
}

void *alloc(size_t n, size_t size) {
    const size_t bytes = (n ? n : 1) * size;
    return alloc_hugepage(bytes);
}

// 首次触页后逐页检查实际驻留位置。
void verify_hbm(FILE *info, const char *name, void *ptr, size_t bytes) {
    const size_t pages = mapping_size(bytes ? bytes : 1) / hugepage_size;
    for (size_t i = 0; i < pages; ++i) {
        void *page = (char *)ptr + i * hugepage_size;
        int node = -1;
        if (syscall(SYS_move_pages, 0, 1UL, &page, NULL, &node, 0) != 0) {
            perror("move_pages residency query");
            fail("cannot verify HBM placement");
        }
        if (node != memory_node) {
            fprintf(stderr, "rank %d: %s hugepage %zu at node %d, expected %ld\n", rank, name, i,
                    node, memory_node);
            fail("buffer is not resident on its assigned HBM node");
        }
    }
    if (info)
        fprintf(info, "hbm_residency buffer=%s node=%ld pages_2mib=%zu\n", name, memory_node,
                pages);
}

void release(void *ptr, size_t n, size_t size) {
    if (munmap(ptr, mapping_size((n ? n : 1) * size)) != 0)
        fail("munmap failed");
}

// 输入由索引和轮次派生，无需共享随机状态即可在各 rank 上重建。
uint64_t hash(uint64_t x) {
    x += UINT64_C(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)) * UINT64_C(0x94d049bb133111eb);
    return x ^ (x >> 31);
}

float sample(uint64_t key) {
    return (float)(hash(key) >> 40) * 0x1p-23f - 1.0f;
}

static int compare_int(const void *a, const void *b) {
    return (*(const int *)a > *(const int *)b) - (*(const int *)a < *(const int *)b);
}

// One deterministic row per 35-row stratum, common to N1S and N2S.
int source_row(int row) {
    const int stride = SOURCE_ROWS / ROWS;
    return row * stride + (int)(hash(UINT64_C(861637) + row) % stride);
}

int capped_row_count(int position, int average, int maximum) {
    if (position == 0)
        return maximum;
    return average - (position <= maximum - average);
}

// 按矩阵模式生成全局列号，然后排序，便于列切和 CSR 构建。
static int make_row(enum Matrix matrix, int columns, int row, int *col) {
    int count, lo = 0, hi = columns;
    if (matrix == NW) {
        count = row < 3 ? 641 : row < 9 ? 2 : 215;
    } else if (matrix == MW) {
        count = capped_row_count(row, 55, 102);
    } else {
        // Synthetic rectangular diagonal: map the original row into column space.
        const int center = (int)((int64_t)source_row(row) * columns / SOURCE_ROWS);
        lo = center > HALF_BAND ? center - HALF_BAND : 0;
        hi = center + HALF_BAND + 1 < columns ? center + HALF_BAND + 1 : columns;
        if (matrix == N1S) {
            count = capped_row_count(row, 78, 1000);
        } else {
            // 7919 is coprime to 20000; select exactly floor(20000 * 2/7) slots.
            const int position = (row * 7919 + 1237) % ROWS;
            // 111 is averaged over all retained row slots, including empty rows.
            // Set one active row to the cap and distribute the remaining nnz evenly.
            const int remaining = ROWS * N2_AVG_ALL_ROWS - N2_MAX_ROW_NNZ;
            count = 0;
            if (position == 0) {
                count = N2_MAX_ROW_NNZ;
            } else if (position < N2_ACTIVE) {
                count = remaining / (N2_ACTIVE - 1) + (position <= remaining % (N2_ACTIVE - 1));
            }
        }
    }
    for (int i = 0; i < count; ++i) {
        uint64_t key = ((uint64_t)row << 32) + (unsigned)i + UINT64_C(20251112) +
                       (uint64_t)matrix * UINT64_C(971308357);
        int j = lo + (int)(hash(key) % (hi - lo));
        for (int k = 0; k < i;) {
            if (j == col[k]) {
                j = (j + 1 == hi) ? lo : j + 1;
                k = 0;
            } else {
                ++k;
            }
        }
        col[i] = j;
    }
    qsort(col, count, sizeof(*col), compare_int);
    return count;
}

Csr allocate_csr_rows(int rows, int lo, int hi, int nnz) {
    Csr a = {.lo = lo, .hi = hi};
    a.ptr = alloc(rows + 1, sizeof(*a.ptr));
    a.col = alloc(nnz, sizeof(*a.col));
    a.val = alloc(nnz, sizeof(*a.val));
    a.ptr[0] = INDEX_BASE;
    return a;
}

void release_csr_rows(Csr *a, int rows) {
    const int nnz = a->ptr[rows] - INDEX_BASE;
    release(a->ptr, rows + 1, sizeof(*a->ptr));
    release(a->col, nnz, sizeof(*a->col));
    release(a->val, nnz, sizeof(*a->val));
}

// 先确定每行非零元数，再分配一次 CSR 并写入值与列号。
Csr phase0_matrix(enum Matrix id) {
    static const int widths[] = {SOURCE_ROWS, ROWS, 300000, 300000};
    static const int averages[] = {215, 55, 78, N2_AVG_ALL_ROWS};
    const int columns = widths[id];
    const int expected_nnz = ROWS * averages[id];
    Csr a = allocate_csr_rows(ROWS, 0, columns, expected_nnz);
    int pos = 0;
    for (int i = 0; i < ROWS; ++i) {
        int cols[MAX_ROW];
        const int n = make_row(id, columns, i, cols);
        if (n > expected_nnz - pos)
            fail("full CSR exceeds expected nnz");
        for (int k = 0; k < n; ++k) {
            a.col[pos] = cols[k] + INDEX_BASE;
            a.val[pos++] = sample(UINT64_C(328912730000) + (uint64_t)i * columns + cols[k]);
        }
        a.ptr[i + 1] = pos + INDEX_BASE;
    }
    if (pos != expected_nnz)
        fail("unexpected full CSR nnz");
    return a;
}

// 保留整行域，只选 owned 列区间；列号重定位到本地向量。
Csr slice_columns(const Csr *full, int rows, int lo, int hi) {
    int nnz = 0;
    for (int k = full->ptr[0] - INDEX_BASE; k < full->ptr[rows] - INDEX_BASE; ++k) {
        const int j = full->col[k] - INDEX_BASE;
        nnz += j >= lo && j < hi;
    }
    Csr a = allocate_csr_rows(rows, lo, hi, nnz);
    int pos = 0;
    for (int i = 0; i < rows; ++i) {
        for (int k = full->ptr[i] - INDEX_BASE; k < full->ptr[i + 1] - INDEX_BASE; ++k) {
            const int j = full->col[k] - INDEX_BASE;
            if (j < lo || j >= hi)
                continue;
            a.col[pos] = j - lo + INDEX_BASE;
            a.val[pos++] = full->val[k];
        }
        a.ptr[i + 1] = pos + INDEX_BASE;
    }
    return a;
}

uint64_t digest(uint64_t state, uint64_t word) {
    return (state ^ word) * UINT64_C(1099511628211);
}

uint32_t float_bits(float x) {
    uint32_t bits;
    memcpy(&bits, &x, sizeof(bits));
    return bits;
}

void spmv_rows(const Csr *a, int rows, const float *x, float *y) {
    if (rows == 0)
        return;
    if (a->ptr[rows] == a->ptr[0]) {
        memset(y, 0, (size_t)rows * sizeof(*y));
        return;
    }
    if (kml_sparse_scsrgemv(KML_SPARSE_OPERATION_NON_TRANSPOSE, rows, a->val, a->ptr, a->col, x,
                            y) != KML_SPARSE_STATUS_SUCCESS)
        fail("KML scsrgemv failed");
}

// y 已保存基底。空矩阵的乘积为零，原样保留 y。
void spmv_add_rows(const Csr *a, int rows, const float *x, float *y) {
    if (rows == 0 || a->ptr[rows] == a->ptr[0])
        return;
#ifdef NWB_GEMV_ONLY
    // rows 属于当前矩阵的输出行域；固定全局规格的最大行数为 SOURCE_ROWS。
    if (rows > SOURCE_ROWS)
        fail("GEMV accumulation exceeds workspace");
    spmv_rows(a, rows, x, gemv_scratch);
    accumulate(y, gemv_scratch, rows);
#else
    // G 表示一般矩阵，F 表示 1 基 CSR。列宽与重编号后的输入向量一致。
    const char descriptor[] = "G  F  ";
    if (kml_sparse_scsrmv(KML_SPARSE_OPERATION_NON_TRANSPOSE, rows, a->hi - a->lo, 1.0f, descriptor,
                          a->val, a->col, a->ptr, a->ptr + 1, x, 1.0f,
                          y) != KML_SPARSE_STATUS_SUCCESS)
        fail("KML scsrmv accumulation failed");
#endif
}

static int parse_number(const char *str, int max) {
    char *end;
    errno = 0;
    const long value = strtol(str, &end, 10);
    if (errno || end == str || *end || value < 0 || value > max)
        fail("invalid numeric configuration");
    return (int)value;
}

double monotonic_seconds(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t) != 0)
        fail("clock_gettime failed");
    const uint64_t ns = (uint64_t)t.tv_sec * UINT64_C(1000000000) + (uint64_t)t.tv_nsec;
    return ns * 1e-9;
}

// Phase 0 的六项按对归并：Nw/Mw 得 f，两个 N1S/N2S 对得 NP1 和 NP2。

void accumulate(float *dest, const float *partial, int rows) {
#pragma omp simd
    for (int i = 0; i < rows; ++i)
        dest[i] += partial[i];
}

// 启动脚本传入结果目录、唯一运行模式和可选的输入目录。
int main(int argc, char **argv) {
    int provided, ranks;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_SERIALIZED, &provided);
    mpi_started = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    if (provided < MPI_THREAD_SERIALIZED || ranks != 16)
        fail("full flow requires 16 ranks and MPI_THREAD_SERIALIZED");
    if (argc != 3 && argc != 4)
        fail("use scripts/run-920f-full-flow.sh");

    FlowMode mode = FLOW_RUN;
    if (strcmp(argv[2], "validate") == 0)
        mode = FLOW_VALIDATE;
    else if (strcmp(argv[2], "timing") == 0)
        mode = FLOW_TIMING;
    else if (strcmp(argv[2], "run") != 0)
        fail("unsupported run mode");
    const char *node = getenv("NWB_HBM_NODE");
    if (!node)
        fail("missing local HBM NUMA node, use the 920F launch script");
    memory_node = parse_number(node, 1023);
    if (omp_get_max_threads() != 36)
        fail("full flow requires 36 compute threads per rank");
    if (kml_set_thread_num(36) != KML_SPARSE_STATUS_SUCCESS)
        fail("kml_set_thread_num failed");

#ifdef NWB_GEMV_ONLY
    gemv_scratch = alloc(SOURCE_ROWS, sizeof(float));
    memset(gemv_scratch, 0, (size_t)SOURCE_ROWS * sizeof(float));
#endif
    full_flow(mode, argv[1], argc == 4 ? argv[3] : NULL);
#ifdef NWB_GEMV_ONLY
    release(gemv_scratch, SOURCE_ROWS, sizeof(float));
#endif
    MPI_Finalize();
    return 0;
}
