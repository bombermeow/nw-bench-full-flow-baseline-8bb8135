#ifndef DENSE_SUBD_REDISTRIBUTE_H
#define DENSE_SUBD_REDISTRIBUTE_H

#include <mpi.h>
#include <stddef.h>
#include <stdint.h>
#include "dense_subd_columns.h"

// 原始抽取窗口由 CPU0 各 rank 分段拥有；仅抽取线程写自己的 local。
typedef struct {
    MPI_Comm communicator;
    MPI_Win window;
    int rank, ranks, rows, epoch_open;
    void *local;
    void *base[DENSE_SUBD_MAX_RANKS];         // 当前进程看到的各 rank 段地址。
    size_t stride[DENSE_SUBD_MAX_RANKS];      // 一行的 FP16 元素数。
    size_t valid_bytes[DENSE_SUBD_MAX_RANKS]; // 仅这些字节参加 SDMA。
    size_t mapped_bytes[DENSE_SUBD_MAX_RANKS];
    int columns[DENSE_SUBD_MAX_RANKS];
    int numa_node[DENSE_SUBD_MAX_RANKS];
} dense_subd_shared_matrix;

int dense_subd_shared_create(MPI_Comm shared_communicator, int rows, const int *columns, int node,
                             dense_subd_shared_matrix *matrix, char *error, size_t error_capacity);
void dense_subd_shared_free(dense_subd_shared_matrix *matrix);
// 每批一个共享 HBM 窗口，块内按 [副本][选行][本地 K] 紧凑排列。
// rank 0 拥有底层内存；每个 rank 在自己的映射上读取 base + block_offset[rank]。
typedef struct {
    MPI_Comm communicator;
    MPI_Win window;
    int epoch_open;
    void *local, *base;
    int rows, node, ranks;
    size_t valid_bytes, mapped_bytes;
    int block_columns[DENSE_SUBD_MAX_RANKS];       // 本地 K 槽数。
    int block_col_begin[DENSE_SUBD_MAX_RANKS];     // 该批全局 K 槽起点。
    size_t block_offset[DENSE_SUBD_MAX_RANKS + 1]; // 字节偏移，最后一项为有效区长度。
} dense_subd_gather_buffer;

int dense_subd_gather_create(MPI_Comm comm, int rows, int total_columns, int destination_node,
                             const int *block_columns, dense_subd_gather_buffer *buffer,
                             char *error, size_t error_capacity);
void dense_subd_gather_free(dense_subd_gather_buffer *buffer);

typedef struct {
    void *library_handle, *context;
    const void *api;
    uint64_t source_cookie, destination_cookie; // 当前 rank 的 DMA 注册。
    int active;
} dense_subd_gather_session;

int dense_subd_gather_begin(const dense_subd_column_plan *plan, dense_subd_shared_matrix *source,
                            dense_subd_gather_buffer *buffer, const char *sdma_library,
                            dense_subd_gather_session *session, char *error, size_t error_capacity);
int dense_subd_gather_copy(dense_subd_shared_matrix *source, dense_subd_gather_buffer *buffer,
                           dense_subd_gather_session *session, size_t *transferred, char *error,
                           size_t error_capacity);
void dense_subd_gather_end(dense_subd_gather_session *session);

#endif
