/* ============================================================================
 * unigemm_wrap.cpp —— unigemm_sme 的 C ABI 包装（唯一保留的接口）
 *
 * 为什么需要：unigemm_sme.h 的接口是 C++（名字修饰），C 代码无法直接链接；
 * 这里用 extern "C" 提供一层薄包装，只做类型 cast 与参数转发。
 *
 * 本工程只用到 A=fp16、B=fp32、C=fp32 的混合精度 GEMM：
 *   阶段3：C(rows×L) = Mi(fp16) · V(fp32)
 * ==========================================================================*/
#include "unigemm_wrap.h"

#include <unigemm_sme.h>

/* xkl_unigemm_f32_a_fp16 —— C 版 unigemm_sme_f32_a_fp16
 * 参数：
 *   a, lda     A 矩阵（_Float16），lda 以 fp16 元素计；row-major 下 lda = k
 *   b, ldb     B 矩阵（float），ldb 以 float 元素计；row-major 下 ldb = n
 *   c, ldc     C 矩阵（float），ldc = n
 *   m, n, k    维度：op(A) m×k，op(B) k×n，C m×n
 *   transA/transB  是否转置 A/B（0/1）
 *   rowMajor       1=行主序，0=列主序
 *   alpha, beta    标量：C = alpha*op(A)*op(B) + beta*C（beta=0 时不读 C）
 * 返回：无
 */
extern "C" void xkl_unigemm_f32_a_fp16(const void *a, long lda, const float *b, long ldb, float *c,
                                       long ldc, long m, long n, long k, int transA, int transB,
                                       int rowMajor, float alpha, float beta) {
    unigemm_sme_f32_a_fp16((const _Float16 *)a, lda, b, ldb, c, ldc, m, n, k, transA != 0,
                           transB != 0, rowMajor != 0, alpha, beta);
}
