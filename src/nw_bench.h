#ifndef NW_BENCH_H
#define NW_BENCH_H

#include <mpi.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

// KML 接收 1 基 CSR。本地重编号后的列也遵循此约定。
#define INDEX_BASE 1

enum { ROWS = 20000, SOURCE_ROWS = 700000, ROUNDS = 80 };
enum Matrix { NW, MW, N1S, N2S };

// 内存 CSR 使用 KML 的 1 基索引。列索引相对本矩阵的 SpMV 输入向量。
typedef struct {
    int *ptr;   // 行指针，长度为行数加一，首项为 1，末项为 nnz + 1。
    int *col;   // 每个非零项对应的 1 基列索引，建 halo 后可指向远端段。
    float *val; // FP32 非零值，val[k] 和 col[k] 对应同一项。
    int lo;     // 逻辑列区间的左端，列切时为全局起点，建 halo 后为 0。
    int hi;     // 逻辑列区间的右端，hi - lo 即 SpMV 输入向量长度。
} Csr;

typedef enum { FLOW_RUN, FLOW_VALIDATE, FLOW_TIMING } FlowMode;

_Noreturn void fail(const char *what);
void *alloc(size_t n, size_t size);
void release(void *ptr, size_t n, size_t size);
void verify_hbm(FILE *info, const char *name, void *ptr, size_t bytes);

// 输入生成与位级摘要。
float sample(uint64_t key);
uint64_t hash(uint64_t key);
uint64_t digest(uint64_t state, uint64_t word);
uint32_t float_bits(float x);
int source_row(int slot);
int capped_row_count(int position, int average, int maximum);

// CSR 的生成、局部列切和乘积计算。
Csr phase0_matrix(enum Matrix id);
Csr allocate_csr_rows(int rows, int lo, int hi, int nnz);
void release_csr_rows(Csr *a, int rows);
Csr slice_columns(const Csr *full, int rows, int lo, int hi);
void spmv_rows(const Csr *a, int rows, const float *x, float *y);
void spmv_add_rows(const Csr *a, int rows, const float *x, float *y);
void accumulate(float *dest, const float *partial, int rows);

// 共用单调时钟。
double monotonic_seconds(void);

void full_flow(FlowMode mode, const char *directory, const char *input_directory);

#endif
