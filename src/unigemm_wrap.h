#ifndef UNIGEMM_WRAP_H
#define UNIGEMM_WRAP_H

#ifdef __cplusplus
extern "C" {
#endif
void xkl_unigemm_f32_a_fp16(const void *a, long lda, const float *b, long ldb, float *c, long ldc,
                            long m, long n, long k, int trans_a, int trans_b, int row_major,
                            float alpha, float beta);
#ifdef __cplusplus
}
#endif

#endif
