// openEuler SDMA DK 适配器。描述符的地址均属于当前进程的共享窗口映射。
// 页注册和通道由当前进程拥有；提交或等待失败时立即退出，避免复用仍由设备写入的内存。
#define _GNU_SOURCE
#include "dense_subd_sdma.h"
#include <mdk_sdma.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <linux/mempolicy.h>
#include <sys/syscall.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define DK_FATAL_EXIT 70

/* Registered ranges for the pin / copy_contiguous / unpin interface. A copy is
 * only accepted when both addresses lie inside a registered range: the SDK
 * pins page tables, and copying into a range whose pages have not been pinned
 * is exactly the kind of silent corruption the adapter must prevent. */
#define DK_MAX_PINS 40

struct dk_pin {
    int used;
    uintptr_t begin, end; /* [begin, end) in THIS process */
    uint64_t cookie;
    int numa_node;
};

struct dk_context {
    int fd, destination_node;
    uint32_t process_id;
    void *channel;
    struct dk_pin pins[DK_MAX_PINS];
    int pin_count;
};

static int dk_error(char *error, size_t capacity, const char *what, int rc) {
    if (error && capacity)
        snprintf(error, capacity, "sdma-dk %s failed: rc=%d errno=%d (%s)", what, rc, errno,
                 strerror(errno));
    return -1;
}

static void dk_fail_stop(const char *what, int rc) {
    fprintf(stderr,
            "[dense-subd-sdma-dk] FATAL: %s rc=%d errno=%d; "
            "DMA completion is not guaranteed. Refusing unpin/buffer reuse; "
            "terminating process with code %d. No CPU fallback.\n",
            what, rc, errno, DK_FATAL_EXIT);
    fflush(stderr);
    _Exit(DK_FATAL_EXIT);
}

// 提交前公布 CPU 写入，设备完成后再让 CPU 访问目标。
static void dk_dma_barrier(void) {
    atomic_thread_fence(memory_order_seq_cst);
#if defined(__aarch64__)
    __asm__ volatile("dsb sy" ::: "memory");
#endif
}

// 用当前 rank 最近的设备创建独占通道，记录此 FD 对应的进程 ID。
static int dk_open(int destination_node, void **out, char *error, size_t capacity) {
    if (!out || destination_node < 16 || destination_node > 31) {
        errno = EINVAL;
        return dk_error(error, capacity, "open arguments (HBM node must be 16..31)", -1);
    }
    *out = NULL;
    // 确认 SDK 的入口设备可用，再选择当前 rank 最近的设备。
    struct stat bootstrap;
    if (stat("/dev/sdma0", &bootstrap) || !S_ISCHR(bootstrap.st_mode))
        return dk_error(error, capacity, "missing SDMA bootstrap device /dev/sdma0", -1);
    const int nearest = sdma_nearest_id();
    if (nearest < 0)
        return dk_error(error, capacity, "sdma_nearest_id", nearest);
    char device[PATH_MAX];
    snprintf(device, sizeof(device), "/dev/sdma%d", nearest);
    struct stat st;
    if (stat(device, &st) || !S_ISCHR(st.st_mode)) {
        if (error && capacity)
            snprintf(error, capacity,
                     "SDMA device %s is missing or not a character device; no CPU fallback",
                     device);
        return -1;
    }
    struct dk_context *ctx = calloc(1, sizeof(*ctx));
    if (!ctx)
        return dk_error(error, capacity, "context allocation", -1);
    ctx->fd = -1;
    ctx->destination_node = destination_node;
    ctx->fd = open(device, O_RDWR | O_CLOEXEC);
    if (ctx->fd < 0) {
        int saved = errno;
        free(ctx);
        errno = saved;
        return dk_error(error, capacity, "device open", -1);
    }
    int rc = sdma_get_process_id(ctx->fd, &ctx->process_id);
    if (rc != SDMA_SUCCESS) {
        close(ctx->fd);
        free(ctx);
        return dk_error(error, capacity, "sdma_get_process_id", rc);
    }
    ctx->channel = sdma_alloc_chn(ctx->fd);
    if (!ctx->channel) {
        close(ctx->fd);
        free(ctx);
        return dk_error(error, capacity, "sdma_alloc_chn (exclusive channel)", -1);
    }
    if (error && capacity)
        error[0] = '\0';
    *out = ctx;
    return 0;
}

/* Pin the page-aligned enclosing span, including row gaps. Public SDK pin
 * length is uint32_t, so reject larger ranges rather than narrowing them.
 * The caller must own valid mappings for these enclosing pages (MPI shared
 * payloads are page-aligned with reserved padding). */
static int dk_pin_span(struct dk_context *ctx, const void *base, size_t span, uint64_t *cookie,
                       char *error, size_t capacity) {
    long page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0)
        return dk_error(error, capacity, "page-size query", -1);
    uintptr_t address = (uintptr_t)base;
    size_t page = (size_t)page_size;
    size_t before = address % page;
    if (span > SIZE_MAX - before || span + before > SIZE_MAX - (page - 1)) {
        errno = EOVERFLOW;
        return dk_error(error, capacity, "pin range overflow", -1);
    }
    size_t rounded = ((span + before + page - 1) / page) * page;
    if (rounded > UINT32_MAX || address - before > UINTPTR_MAX - rounded) {
        errno = EOVERFLOW;
        return dk_error(error, capacity, "pin range exceeds sdma-dk uint32_t size", -1);
    }
    int rc = sdma_pin_umem(ctx->fd, (void *)(address - before), (uint32_t)rounded, cookie);
    return rc == SDMA_SUCCESS ? 0 : dk_error(error, capacity, "sdma_pin_umem", rc);
}

static int dk_node(const void *address, int expected) {
    int actual = -1;
    return syscall(SYS_get_mempolicy, &actual, NULL, 0, (void *)address,
                   MPOL_F_NODE | MPOL_F_ADDR) == 0 &&
           actual == expected;
}

// 注册本进程映射内的 FP16 块，校对物理 NUMA 节点与传输计划一致。
static int dk_pin(void *opaque, void *address, size_t bytes, int numa_node, uint64_t *cookie,
                  char *error, size_t error_capacity) {
    struct dk_context *ctx = opaque;
    if (!ctx || !ctx->channel || !address || !bytes || !cookie || numa_node < 16 ||
        numa_node > 31 || ctx->pin_count >= DK_MAX_PINS) {
        errno = EINVAL;
        return dk_error(error, error_capacity, bytes ? "pin arguments" : "pin of an empty range",
                        -1);
    }
    /* Every page must already be on the node the caller claims: the pages are
     * allocated by first touch, which the SDK cannot do anything about. */
    long page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0)
        return dk_error(error, error_capacity, "page-size query", -1);
    for (size_t off = 0; off < bytes; off += (size_t)page_size)
        if (!dk_node((const char *)address + off, numa_node)) {
            errno = EINVAL;
            return dk_error(error, error_capacity, "pin range is not on the stated NUMA node", -1);
        }
    uint64_t c = 0;
    if (dk_pin_span(ctx, address, bytes, &c, error, error_capacity))
        return -1;
    struct dk_pin *p = &ctx->pins[ctx->pin_count++];
    p->used = 1;
    p->begin = (uintptr_t)address;
    p->end = p->begin + bytes;
    p->cookie = c;
    p->numa_node = numa_node;
    *cookie = c;
    return 0;
}

/* Is [address, address+bytes) inside ONE registered range? */
static int dk_covered(const struct dk_context *ctx, uintptr_t address, size_t bytes,
                      int numa_node) {
    if (address > UINTPTR_MAX - bytes)
        return 0;
    uintptr_t end = address + bytes;
    for (int i = 0; i < ctx->pin_count; i++) {
        const struct dk_pin *p = &ctx->pins[i];
        if (p->used && p->numa_node == numa_node && address >= p->begin && end <= p->end)
            return 1;
    }
    return 0;
}

// 核对两段地址均已锁页且范围不重叠。
static int dk_check_range(struct dk_context *ctx, uintptr_t src, uintptr_t dst, size_t bytes,
                          int source_node, int destination_node, char *error,
                          size_t error_capacity) {
    if (!bytes || bytes > UINT32_MAX || (src <= dst + bytes - 1 && dst <= src + bytes - 1)) {
        errno = EINVAL;
        return dk_error(error, error_capacity,
                        "copy range arguments (empty, too large or overlapping)", -1);
    }
    if (!dk_covered(ctx, src, bytes, source_node) ||
        !dk_covered(ctx, dst, bytes, destination_node)) {
        errno = EINVAL;
        return dk_error(error, error_capacity, "copy range was not registered with pin()", -1);
    }
    return 0;
}

/* Fill ONE descriptor for a contiguous copy. */
static void dk_fill_task(sdma_sqe_task_t *task, uintptr_t src, uintptr_t dst, size_t bytes,
                         uint32_t process_id) {
    memset(task, 0, sizeof(*task));
    task->src_addr = (uint64_t)src;
    task->dst_addr = (uint64_t)dst;
    task->src_process_id = process_id;
    task->dst_process_id = process_id;
    task->length = (uint32_t)bytes;
    task->opcode = 0; /* normal copy */
    task->stride_num = 0;
    task->next_sqe = NULL;
}

// 同步提交一个连续块。返回后调用方才可公布目标窗口。
static int dk_copy_contiguous(void *opaque, void *destination, const void *source, size_t bytes,
                              int source_node, int destination_node, char *error,
                              size_t error_capacity) {
    struct dk_context *ctx = opaque;
    if (!ctx || !ctx->channel || !source || !destination || !bytes || bytes > UINT32_MAX ||
        source_node < 16 || source_node > 31 || destination_node != ctx->destination_node) {
        errno = EINVAL;
        return dk_error(error, error_capacity, "copy_contiguous arguments", -1);
    }
    if (dk_check_range(ctx, (uintptr_t)source, (uintptr_t)destination, bytes, source_node,
                       destination_node, error, error_capacity))
        return -1;
    /* ONE descriptor for the whole range: submit + wait for the requested bytes. */
    sdma_sqe_task_t task;
    dk_fill_task(&task, (uintptr_t)source, (uintptr_t)destination, bytes, ctx->process_id);
    dk_dma_barrier();
    int rc = sdma_copy_data(ctx->channel, &task, 1);
    if (rc != SDMA_SUCCESS)
        dk_fail_stop("sdma_copy_data", rc);
    rc = sdma_wait_chn(ctx->channel, 1);
    if (rc != SDMA_SUCCESS)
        dk_fail_stop("sdma_wait_chn", rc);
    dk_dma_barrier();
    if (error && error_capacity)
        error[0] = '\0';
    return 0;
}

static int dk_unpin_one(void *opaque, uint64_t cookie, char *error, size_t error_capacity) {
    struct dk_context *ctx = opaque;
    if (!ctx || !ctx->channel) {
        errno = EINVAL;
        return dk_error(error, error_capacity, "unpin arguments", -1);
    }
    for (int i = 0; i < ctx->pin_count; i++) {
        struct dk_pin *p = &ctx->pins[i];
        if (p->used && p->cookie == cookie) {
            int rc = sdma_unpin_umem(ctx->fd, cookie);
            if (rc != SDMA_SUCCESS)
                return dk_error(error, error_capacity, "sdma_unpin_umem", rc);
            p->used = 0;
            return 0;
        }
    }
    errno = EINVAL;
    return dk_error(error, error_capacity, "unpin of a cookie that is not registered", -1);
}

// 已等待全部设备任务；释放注册区、通道和设备 FD。
static void dk_close(void *opaque) {
    struct dk_context *ctx = opaque;
    if (!ctx)
        return;
    /* Ranges left registered through the optional interface are released
     * here too, so close() never leaves a registration behind. */
    for (int i = 0; i < ctx->pin_count; i++) {
        if (ctx->pins[i].used) {
            int rc = sdma_unpin_umem(ctx->fd, ctx->pins[i].cookie);
            if (rc != SDMA_SUCCESS)
                dk_fail_stop("close/unpin registered range", rc);
            ctx->pins[i].used = 0;
        }
    }
    /* On paths which return normally every submitted batch was waited. */
    int rc = sdma_free_chn(ctx->channel);
    if (rc != SDMA_SUCCESS)
        dk_fail_stop("sdma_free_chn", rc);
    close(ctx->fd);
    free(ctx);
}

__attribute__((visibility("default"))) const dense_subd_sdma_api *
dense_subd_sdma_get_api(uint32_t version) {
    static const dense_subd_sdma_api api = {.abi_version = DENSE_SUBD_SDMA_ABI_VERSION,
                                            .struct_size = sizeof(dense_subd_sdma_api),
                                            .open = dk_open,
                                            .close = dk_close,
                                            .pin = dk_pin,
                                            .copy_contiguous = dk_copy_contiguous,
                                            .unpin = dk_unpin_one};
    return version == DENSE_SUBD_SDMA_ABI_VERSION ? &api : NULL;
}