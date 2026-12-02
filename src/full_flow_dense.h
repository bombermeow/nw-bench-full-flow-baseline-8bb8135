#ifndef FULL_FLOW_DENSE_H
#define FULL_FLOW_DENSE_H

#include <mpi.h>
#include <stdio.h>

enum {
    DENSE_BATCHES = 3,
    DENSE_COPIES = 3,
    DENSE_OUTPUT_ROWS = 250,
    DENSE_CD1_ROWS = 3700,
    DENSE_CD2_ROWS = 420,
};

typedef struct {
    int k;                 // 本 rank 在全局抽样顺序中持有的连续 K 槽数。
    const int *right_rows; // 全局 K 槽到 DenseT 全局行，NULL 表示恒等映射。
    const int *offsets;    // 借用抽取计划的各 rank 全局 K 槽边界。
    const _Float16 *left;  // SDMA 完成后可读，紧凑行主序 [3][批内选行数][k]。
} DenseBatch;

typedef struct {
    // 本 rank 的顺序调用耗时；sample 含 OpenMP 完成，gemm 含库计算，reduce 含 MPI 等待。
    // spmm/hadamard 分别累计三组；不含 partial 清零，不能据此完整还原 job_s。
    double sample_s, gemm_s, spmm_s, hadamard_s, reduce_s, phase4_s;
    double gemm_batch_s[DENSE_BATCHES]; // 分段模式下逐批 UniGEMM 调用耗时。
} DenseTiming;

typedef struct DenseRun DenseRun;

DenseRun *dense_prepare(const DenseBatch batches[DENSE_BATCHES], int length,
                        const char *input_directory, FILE *info, MPI_Comm comm);
void dense_warm_up(void);
DenseTiming dense_compute(DenseRun *run, const float *dense, int local_rows, int row_lo, int rank,
                          MPI_Comm comm, int timing_batches);
void dense_write_output(DenseRun *run, const char *directory);
void dense_validate(const DenseRun *run, const float *dense, int local_rows, int row_lo, int rank,
                    MPI_Comm comm);
void dense_release(DenseRun *run);

#endif
