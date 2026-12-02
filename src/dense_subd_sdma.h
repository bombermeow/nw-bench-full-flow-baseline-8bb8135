#ifndef DENSE_SUBD_SDMA_H
#define DENSE_SUBD_SDMA_H

#include <stddef.h>
#include <stdint.h>

#define DENSE_SUBD_SDMA_ABI_VERSION 2u
// 项目内部适配器 ABI。源和目标都是调用进程自身的共享窗口映射。
// copy_contiguous 成功返回时，设备已完成且 CPU 可读目标缓冲。
typedef struct {
    uint32_t abi_version;
    uint32_t struct_size;
    int (*open)(int destination_numa_node, void **context, char *error, size_t error_capacity);
    void (*close)(void *context); /* must not leave asynchronous work running */
    /* Register [address, address+bytes) for DMA. bytes must not exceed
     * UINT32_MAX. Returns 0 and a cookie, or -1 with a message. */
    int (*pin)(void *context, void *address, size_t bytes, int numa_node, uint64_t *cookie,
               char *error, size_t error_capacity);
    /* Copy `bytes` from `source` to `destination` as ONE descriptor. Both
     * ranges must lie inside ranges registered with pin() on this context,
     * must not overlap, and bytes must not exceed UINT32_MAX. */
    int (*copy_contiguous)(void *context, void *destination, const void *source, size_t bytes,
                           int source_numa_node, int destination_numa_node, char *error,
                           size_t error_capacity);
    /* Undo one pin(). Must not leave asynchronous work running. */
    int (*unpin)(void *context, uint64_t cookie, char *error, size_t error_capacity);
} dense_subd_sdma_api;

typedef const dense_subd_sdma_api *(*dense_subd_sdma_get_api_fn)(uint32_t version);

#ifdef __cplusplus
extern "C" {
#endif
const dense_subd_sdma_api *dense_subd_sdma_get_api(uint32_t version);
#ifdef __cplusplus
}
#endif

#endif
