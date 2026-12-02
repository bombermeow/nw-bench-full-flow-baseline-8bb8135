#include "subd_gather_rows.h"

#include <arm_neon.h>
#include <string.h>

// CD1 和 CD2 每次复用同一选列索引写四个目标行，末尾逐行处理。
static void gather(const _Float16 *restrict src, _Float16 *restrict dst, const int *rows,
                   const int *cols, int m, int source_cols, int k) {
    int r = 0;
    for (; r + 4 <= m; r += 4) {
        const _Float16 *s0 = src + (size_t)rows[r] * source_cols;
        const _Float16 *s1 = src + (size_t)rows[r + 1] * source_cols;
        const _Float16 *s2 = src + (size_t)rows[r + 2] * source_cols;
        const _Float16 *s3 = src + (size_t)rows[r + 3] * source_cols;
        _Float16 *d0 = dst + (size_t)r * k;
        _Float16 *d1 = d0 + k, *d2 = d1 + k, *d3 = d2 + k;
        for (int c = 0; c < k; ++c) {
            const int col = cols[c];
            d0[c] = s0[col];
            d1[c] = s1[col];
            d2[c] = s2[col];
            d3[c] = s3[col];
        }
    }
    for (; r < m; ++r) {
        const _Float16 *in = src + (size_t)rows[r] * source_cols;
        _Float16 *out = dst + (size_t)r * k;
        for (int c = 0; c < k; ++c)
            out[c] = in[cols[c]];
    }
}

// CD3 每组读取 8 个 FP16，自 shuffle 表压紧字节。末尾只写有效字节，不越过目标行。
static void compact(const _Float16 *restrict src, _Float16 *restrict dst, const int *rows, int m,
                    int source_cols, int k, const uint8_t *masks, const uint8_t shuffle[256][16],
                    const uint8_t pop[256]) {
    for (int r = 0; r < m; ++r) {
        const uint8_t *in = (const uint8_t *)(src + (size_t)rows[r] * source_cols);
        uint8_t *out = (uint8_t *)(dst + (size_t)r * k);
        const uint8_t *end = out + (size_t)k * 2;
        int g = 0;
        for (; g + 8 <= source_cols / 8 && end - out >= 128; g += 8) {
            uint8x16_t data[8];
            for (int i = 0; i < 8; ++i)
                data[i] = vld1q_u8(in + (size_t)(g + i) * 16);
            for (int i = 0; i < 8; ++i) {
                const uint8_t mask = masks[g + i];
                vst1q_u8(out, vqtbl1q_u8(data[i], vld1q_u8(shuffle[mask])));
                out += 2 * pop[mask];
            }
        }
        for (; g < source_cols / 8; ++g) {
            const uint8_t mask = masks[g];
            if (!mask)
                continue;
            const uint8x16_t data = vld1q_u8(in + (size_t)g * 16);
            const uint8x16_t packed = vqtbl1q_u8(data, vld1q_u8(shuffle[mask]));
            if (end - out >= 16) {
                vst1q_u8(out, packed);
            } else {
                uint8_t tail[16];
                vst1q_u8(tail, packed);
                memcpy(out, tail, (size_t)2 * pop[mask]);
            }
            out += 2 * pop[mask];
        }
    }
}

// 抽取线程独占 dst。源行是全局行，cols 是本地 DDR 列，输出以 k 为行距。
void subd_extract_rows(int batch, const _Float16 *restrict src, _Float16 *restrict dst,
                       const int *rows, const int *cols, int m, int source_cols, int k,
                       const uint8_t *masks, const uint8_t shuffle[256][16],
                       const uint8_t pop[256]) {
    if (batch == 2)
        compact(src, dst, rows, m, source_cols, k, masks, shuffle, pop);
    else
        gather(src, dst, rows, cols, m, source_cols, k);
}
