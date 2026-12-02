#ifndef DENSE_SUBD_COLUMNS_H
#define DENSE_SUBD_COLUMNS_H

#include <stddef.h>

#define DENSE_SUBD_MAX_RANKS 16
#define DENSE_SUBD_NUMA_NODES 32
#define DENSE_SUBD_HBM_FIRST_NODE 16

typedef struct {
    int ranks;                                   // CPU0 组内大小。
    int source_begin[DENSE_SUBD_MAX_RANKS];      // 原矩阵全局源列起点。
    int source_cols[DENSE_SUBD_MAX_RANKS];       // 本 rank 持有的连续 DDR 源列数。
    int actual_cols[DENSE_SUBD_MAX_RANKS];       // 本地抽取和 GEMM 的 K 长度。
    int actual_offset[DENSE_SUBD_MAX_RANKS + 1]; // 全局 K 槽的半开区间边界。
} dense_subd_column_plan;

// 将升序选中列映射到按 8 列对齐的 DDR 源分片，保留全局 K 槽边界。
int dense_subd_plan_columns(int d_cols, const int *selected_columns, int sub_cols, int ranks,
                            const int *weights, dense_subd_column_plan *plan, char *error,
                            size_t error_capacity);

#endif
