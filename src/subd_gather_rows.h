#ifndef SUBD_GATHER_ROWS_H
#define SUBD_GATHER_ROWS_H

#include <stdint.h>

void subd_extract_rows(int batch, const _Float16 *restrict src, _Float16 *restrict dst,
                       const int *rows, const int *cols, int m, int source_cols, int k,
                       const uint8_t *masks, const uint8_t shuffle[256][16],
                       const uint8_t pop[256]);

#endif
