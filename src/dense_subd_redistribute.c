#define _GNU_SOURCE
#include "dense_subd_redistribute.h"
#include "dense_subd_sdma.h"
#include <dlfcn.h>
#include <errno.h>
#include <limits.h>
#include <linux/mempolicy.h>
#include <sys/syscall.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

static int message(char *error, size_t capacity, const char *text) {
    if (error && capacity)
        snprintf(error, capacity, "%s", text);
    return -1;
}

int dense_subd_check_pages(const void *base, size_t bytes, int node, size_t step, char *error,
                           size_t capacity) {
    if (!bytes)
        return 0;
    if (!base || !step)
        return message(error, capacity, "invalid page audit range");
    for (size_t offset = 0; offset < bytes;) {
        int actual = -1;
        const char *address = (const char *)base + offset;
        if (syscall(SYS_get_mempolicy, &actual, NULL, 0, (void *)address,
                    MPOL_F_NODE | MPOL_F_ADDR) != 0 ||
            actual != node) {
            if (error && capacity)
                snprintf(error, capacity,
                         "NUMA audit at offset %zu: expected %d, actual %d, errno %d", offset, node,
                         actual, errno);
            return -1;
        }
        if (step >= bytes - offset)
            break;
        offset += step;
    }
    return 0;
}

/* Read-only report on the PHYSICAL layout of [base, base+bytes): the memory
 * the SDMA actually reads and writes.
 *
 *   segments        physically contiguous runs of 4 KiB pages (adjacent PFNs
 *                   join the same run); 1 means the whole range is one
 *                   contiguous physical block
 *   longest_bytes   size of the largest such run
 *   huge_kb         kB backed by huge pages: ShmemPmdMapped (reserved
 *                   hugetlb / shared memory) plus AnonHugePages (THP)
 *   pfn_visible     0 when the kernel hides frame numbers (no CAP_SYS_ADMIN);
 *                   then segments/longest are meaningless and are reported 0
 *
 * Reads /proc/self/pagemap and /proc/self/smaps only. Changes nothing. */
typedef struct {
    size_t segments, longest_bytes, huge_kb;
    int pfn_visible;
} dense_subd_phys_layout;

static void phys_layout(const void *base, size_t bytes, dense_subd_phys_layout *out) {
    memset(out, 0, sizeof(*out));
    if (!bytes)
        return;
    long ps = sysconf(_SC_PAGESIZE);
    if (ps <= 0)
        return;
    const size_t page = (size_t)ps, pages = (bytes + page - 1) / page;
    int fd = open("/proc/self/pagemap", O_RDONLY);
    if (fd >= 0) {
        uint64_t *entries = malloc(pages * sizeof(uint64_t));
        if (entries) {
            off_t off = (off_t)(((uintptr_t)base / page) * (off_t)sizeof(uint64_t));
            size_t got = pread(fd, entries, pages * sizeof(uint64_t), off) / sizeof(uint64_t);
            uint64_t prev = 0;
            int have = 0;
            size_t run = 0, seen = 0, hidden = 0;
            for (size_t i = 0; i < got; i++) {
                uint64_t e = entries[i];
                if (!(e & (1ULL << 63))) { /* not present */
                    if (run) {
                        out->segments++;
                        if (run * page > out->longest_bytes)
                            out->longest_bytes = run * page;
                    }
                    run = 0;
                    have = 0;
                    continue;
                }
                seen++;
                uint64_t pfn = e & ((1ULL << 55) - 1);
                if (!pfn) {
                    hidden++;
                    run = 0;
                    have = 0;
                    continue;
                } /* PFN hidden */
                if (have && pfn == prev + 1)
                    run++;
                else {
                    if (run) {
                        out->segments++;
                        if (run * page > out->longest_bytes)
                            out->longest_bytes = run * page;
                    }
                    run = 1;
                }
                prev = pfn;
                have = 1;
            }
            if (run) {
                out->segments++;
                if (run * page > out->longest_bytes)
                    out->longest_bytes = run * page;
            }
            /* Visible only if EVERY present page reported a frame number. How
             * many segments those frames form is independent of this check. */
            out->pfn_visible = seen && !hidden;
            if (!out->pfn_visible) {
                out->segments = 0;
                out->longest_bytes = 0;
            }
            free(entries);
        }
        close(fd);
    }
    FILE *f = fopen("/proc/self/smaps", "r");
    if (!f)
        return;
    char line[256];
    uintptr_t lo = (uintptr_t)base, hi = lo + bytes, start = 0, end = 0;
    int in_range = 0;
    while (fgets(line, sizeof(line), f)) {
        if (line[0] >= '0' && line[0] <= '9' && sscanf(line, "%lx-%lx", &start, &end) == 2)
            in_range = end > lo && start < hi;
        else if (in_range &&
                 (!strncmp(line, "ShmemPmdMapped:", 15) || !strncmp(line, "AnonHugePages:", 14))) {
            unsigned long v = 0;
            if (sscanf(strchr(line, ':') + 1, "%lu kB", &v) == 1) {
                double frac = (double)((end < hi ? end : hi) - (start > lo ? start : lo)) /
                              (double)(end - start);
                out->huge_kb += (size_t)((double)v * frac + 0.5);
            }
        }
    }
    fclose(f);
}

int dense_subd_shared_create(MPI_Comm comm, int rows, const int *columns, int node,
                             dense_subd_shared_matrix *m, char *error, size_t capacity) {
    memset(m, 0, sizeof(*m));
    m->window = MPI_WIN_NULL;
    m->communicator = comm;
    MPI_Comm_rank(comm, &m->rank);
    MPI_Comm_size(comm, &m->ranks);
    m->rows = rows;
    MPI_Allgather(&node, 1, MPI_INT, m->numa_node, 1, MPI_INT, comm);
    int bad = !columns || rows < 1 || m->ranks < 1 || m->ranks > DENSE_SUBD_MAX_RANKS;
    const size_t page_rounding = 2UL * 1024 * 1024;
    long system_page = sysconf(_SC_PAGESIZE);
    if (system_page <= 0)
        bad = 1;
    if (!bad)
        for (int r = 0; r < m->ranks; r++) {
            m->columns[r] = columns[r];
            m->stride[r] = (size_t)columns[r];
            if (columns[r] < 0 || m->stride[r] > SIZE_MAX / 2 / (size_t)rows) {
                bad = 1;
                break;
            }
            size_t n = m->stride[r] * (size_t)rows * 2;
            if (n > SIZE_MAX - page_rounding || n > (size_t)PTRDIFF_MAX - page_rounding) {
                bad = 1;
                break;
            }
            m->valid_bytes[r] = n;
            m->mapped_bytes[r] = n ? (n + page_rounding - 1) / page_rounding * page_rounding : 0;
        }
    int global_bad = 0;
    MPI_Allreduce(&bad, &global_bad, 1, MPI_INT, MPI_MAX, comm);
    if (global_bad)
        return message(error, capacity, "shared matrix size overflow or invalid shape");
    MPI_Info info;
    MPI_Info_create(&info);
    MPI_Info_set(info, "alloc_shared_noncontig", "true");
    /* MPI shared allocations need not begin on a system-page boundary,
     * even with alloc_shared_noncontig. Reserve a full extra page and align
     * each queried segment INSIDE its own allocation before mbind. */
    size_t local_allocation =
        m->mapped_bytes[m->rank] ? m->mapped_bytes[m->rank] + (size_t)system_page : 0;
    int rc =
        MPI_Win_allocate_shared((MPI_Aint)local_allocation, 1, info, comm, &m->local, &m->window);
    MPI_Info_free(&info);
    if (rc != MPI_SUCCESS)
        return message(error, capacity, "MPI_Win_allocate_shared failed");
    MPI_Win_set_errhandler(m->window, MPI_ERRORS_RETURN);
    for (int r = 0; r < m->ranks; r++) {
        MPI_Aint size = 0;
        int disp = 0;
        void *raw_base = NULL;
        MPI_Win_shared_query(m->window, r, &size, &disp, &raw_base);
        if (m->mapped_bytes[r]) {
            size_t padding = ((size_t)system_page - (uintptr_t)raw_base % (size_t)system_page) %
                             (size_t)system_page;
            if (!raw_base || size < 0 || (size_t)size < padding + m->mapped_bytes[r] || disp != 1) {
                bad = 1;
                message(error, capacity,
                        "MPI shared segment is too small for page-aligned payload");
            } else
                m->base[r] = (char *)raw_base + padding;
        }
    }
    m->local = m->base[m->rank];
    size_t n = m->mapped_bytes[m->rank];
    if (n) {
        unsigned long mask = 1UL << m->numa_node[m->rank];
        if (system_page <= 0 || (uintptr_t)m->local % (size_t)system_page ||
            syscall(SYS_mbind, m->local, n, MPOL_BIND, &mask, 64, 0) != 0) {
            if (error && capacity)
                snprintf(error, capacity, "mbind shared output to node %d failed: %s",
                         m->numa_node[m->rank], strerror(errno));
            bad = 1;
        } else {
            madvise(m->local, n, MADV_HUGEPAGE);
            /* Only the owning rank first-touches its page-aligned segment. */
            memset(m->local, 0, m->valid_bytes[m->rank]);
            if (dense_subd_check_pages(m->local, m->valid_bytes[m->rank], m->numa_node[m->rank],
                                       (size_t)system_page, error, capacity) != 0)
                bad = 1;
        }
    }
    MPI_Allreduce(&bad, &global_bad, 1, MPI_INT, MPI_MAX, comm);
    if (global_bad) {
        MPI_Win_free(&m->window);
        m->local = NULL;
        if (bad && error && *error)
            return -1;
        return message(error, capacity, "shared allocation placement failed on another rank");
    }
    rc = MPI_Win_lock_all(0, m->window);
    if (rc != MPI_SUCCESS)
        return message(error, capacity, "MPI_Win_lock_all failed");
    m->epoch_open = 1;
    MPI_Win_sync(m->window);
    MPI_Barrier(comm);
    dense_subd_phys_layout layout;
    phys_layout(m->local, n, &layout);
    fprintf(
        stdout,
        "[column-placement] buffer=%s rank=%d expected_node=%d payload_bytes=%zu checked_base_pages=%zu wrong=0 "
        "row_stride_elements=%zu packed=%s hugepage_kib=%zu of_mapped_kib=%zu "
        "phys_segments=%zu phys_longest_bytes=%zu pfn_visible=%d\n",
        "raw", m->rank, m->numa_node[m->rank], m->valid_bytes[m->rank],
        (m->valid_bytes[m->rank] + (size_t)system_page - 1) / (size_t)system_page,
        m->stride[m->rank],
        m->stride[m->rank] == (size_t)(m->columns[m->rank] > 0 ? m->columns[m->rank] : 0) ? "yes"
                                                                                          : "no",
        layout.huge_kb, n / 1024, layout.segments, layout.longest_bytes, layout.pfn_visible);
    fflush(stdout);
    if (error && capacity)
        error[0] = '\0';
    return 0;
}

void dense_subd_shared_free(dense_subd_shared_matrix *m) {
    if (!m || m->window == MPI_WIN_NULL)
        return;
    if (m->epoch_open)
        MPI_Win_unlock_all(m->window);
    MPI_Win_free(&m->window);
    m->epoch_open = 0;
    m->local = NULL;
}

// 每个 rank 的 FP16 块按 2 MiB 对齐，独占 SDK 需要锁定的页。
// block_offset 是字节偏移；block_col_begin 是该批全局 K 槽偏移。
static int layout_blocks(dense_subd_gather_buffer *g, int total_columns, const int *columns,
                         size_t align) {
    if (g->rows < 1 || total_columns < 1 || !columns || g->ranks < 1 ||
        g->ranks > DENSE_SUBD_MAX_RANKS)
        return 1;
    int remaining = total_columns;
    for (int r = 0; r < g->ranks; ++r) {
        const int cols = columns[r];
        if (cols < 0 || cols > remaining || (size_t)cols > SIZE_MAX / 2 / (size_t)g->rows)
            return 1;
        const size_t bytes = (size_t)cols * g->rows * 2;
        if (bytes > SIZE_MAX - g->block_offset[r] ||
            g->block_offset[r] + bytes > SIZE_MAX - (align - 1))
            return 1;
        g->block_columns[r] = cols;
        g->block_col_begin[r] = total_columns - remaining;
        remaining -= cols;
        const size_t end = g->block_offset[r] + bytes;
        g->block_offset[r + 1] = r + 1 < g->ranks ? (end + align - 1) & ~(align - 1) : end;
    }
    return remaining != 0;
}

// CPU0 组内集体创建共享窗口。rank 0 分配和触页，全部 rank 映射同一份 HBM。
int dense_subd_gather_create(MPI_Comm comm, int rows, int total_columns, int destination_node,
                             const int *block_columns, dense_subd_gather_buffer *g, char *error,
                             size_t capacity) {
    memset(g, 0, sizeof(*g));
    g->window = MPI_WIN_NULL;
    g->communicator = comm;
    g->rows = rows;
    g->node = destination_node;
    const long system_page = sysconf(_SC_PAGESIZE);
    const size_t two_mib = 2UL * 1024 * 1024;
    int rank;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &g->ranks);
    int bad = system_page <= 0 || layout_blocks(g, total_columns, block_columns, two_mib);
    if (!bad) {
        g->valid_bytes = g->block_offset[g->ranks];
        g->mapped_bytes = (g->valid_bytes + two_mib - 1) & ~(two_mib - 1);
        bad = g->mapped_bytes > SIZE_MAX - (size_t)system_page - two_mib ||
              g->mapped_bytes > (size_t)PTRDIFF_MAX;
    }
    int global_bad = 0;
    MPI_Allreduce(&bad, &global_bad, 1, MPI_INT, MPI_MAX, comm);
    if (global_bad)
        return message(error, capacity, "gather buffer size overflow or invalid block layout");
    /* (allocation, alignment, binding and audit follow, unchanged) */
    /* Rank 0 owns the one segment; every other rank contributes nothing and
     * obtains its own mapping of that segment through MPI_Win_shared_query. */
    size_t allocation = rank == 0 ? g->mapped_bytes + (size_t)system_page + two_mib : 0;
    int rc = MPI_Win_allocate_shared((MPI_Aint)allocation, 1, MPI_INFO_NULL, comm, &g->local,
                                     &g->window);
    /* From here on every rank owns a window. Any check that follows only sets
     * a local flag; ALL ranks then decide together and free the window
     * together. Returning early from one rank would leave the others inside
     * a collective on a window that no longer exists. */
    if (rc != MPI_SUCCESS) {
        g->window = MPI_WIN_NULL;
        MPI_Allreduce(&bad, &global_bad, 1, MPI_INT, MPI_MAX, comm); /* keep everyone aligned */
        return message(error, capacity, "MPI_Win_allocate_shared failed for gather buffer");
    }
    MPI_Win_set_errhandler(g->window, MPI_ERRORS_RETURN);
    MPI_Aint size = 0;
    int disp = 0;
    void *raw = NULL;
    rc = MPI_Win_shared_query(g->window, 0, &size, &disp, &raw);
    /* ONE offset for every rank.
     *
     * MPI_Win_shared_query returns the address of rank 0's segment IN THIS
     * PROCESS. That address differs per process, so rounding it up to 2 MiB
     * per rank gives a DIFFERENT offset inside the shared memory in each
     * process: ranks then write to different places and see different bytes.
     * Only rank 0 computes the offset (from its own address); it is broadcast
     * so that every rank uses base = own_raw + the_same_offset. */
    size_t owner_padding = 0;
    if (rank == 0 && raw)
        owner_padding =
            (size_t)((((uintptr_t)raw + two_mib - 1) & ~(uintptr_t)(two_mib - 1)) - (uintptr_t)raw);
    MPI_Bcast(&owner_padding, sizeof(owner_padding), MPI_BYTE, 0, comm);
    /* Align the payload to 2 MiB in the OWNER's address space, so the first
     * byte of the matrix sits on a hugepage boundary there and the mbind
     * range covers whole hugepages. Other processes map the same memory at
     * other virtual addresses; for them this is simply a fixed offset. */
    const size_t padding = owner_padding;
    bad = rc != MPI_SUCCESS || !raw || size < 0 || disp != 1 ||
          (size_t)size < padding + g->mapped_bytes;
    if (bad)
        message(error, capacity, "gather segment is too small for a 2 MiB-aligned payload");
    g->base = bad ? NULL : (char *)raw + padding;
    {
        /* Diagnostic: prove all ranks agree on the offset into the shared
         * segment. Disagreement here means the ranks address different bytes. */
        unsigned long long mine[3] = {bad ? 1 : 0, (unsigned long long)padding,
                                      (unsigned long long)(uintptr_t)raw % two_mib};
        unsigned long long mx[3] = {0, 0, 0};
        MPI_Allreduce(mine, mx, 3, MPI_UNSIGNED_LONG_LONG, MPI_MAX, comm);
        if (mx[0])
            bad = 1;
        fprintf(
            stdout,
            "[gather-placement] rank=%d raw_mod_2MiB=%llu offset_into_segment=%zu segment_bytes=%lld base_mod_2MiB=%zu\n",
            rank, mine[2], padding, (long long)size, (size_t)((uintptr_t)g->base % two_mib));
        fflush(stdout);
    }
    if (!bad && rank == 0) {
        unsigned long mask = 1UL << destination_node;
        if (syscall(SYS_mbind, g->base, g->mapped_bytes, MPOL_BIND, &mask, 64, 0) != 0) {
            bad = 1;
            snprintf(error, capacity, "mbind gather buffer to node %d failed: %s", destination_node,
                     strerror(errno));
        } else {
            /* First touch by the owner only, so every page is allocated on
             * the bound node. */
            memset(g->base, 0, g->valid_bytes);
        }
    }
    MPI_Allreduce(&bad, &global_bad, 1, MPI_INT, MPI_MAX, comm);
    if (global_bad) {
        MPI_Win_free(&g->window);
        g->window = MPI_WIN_NULL;
        g->base = NULL;
        g->local = NULL;
        if (!bad)
            message(error, capacity, "gather buffer could not be placed on the destination node");
        return -1;
    }
    rc = MPI_Win_lock_all(0, g->window);
    bad = rc != MPI_SUCCESS;
    if (bad)
        message(error, capacity, "MPI_Win_lock_all failed for gather buffer");
    MPI_Allreduce(&bad, &global_bad, 1, MPI_INT, MPI_MAX, comm);
    if (global_bad) {
        if (rc == MPI_SUCCESS)
            MPI_Win_unlock_all(g->window);
        MPI_Win_free(&g->window);
        g->window = MPI_WIN_NULL;
        g->base = NULL;
        g->local = NULL;
        return -1;
    }
    g->epoch_open = 1;
    MPI_Win_sync(g->window);
    MPI_Barrier(comm);
    /* Only the OWNER audits page placement. The pages were allocated by the
     * owner's first touch, so the owner's page tables are the authority. A
     * non-owner that queries get_mempolicy(MPOL_F_NODE|MPOL_F_ADDR) on an
     * address it has not touched is asking about an entry in ITS OWN page
     * table that the kernel may still have to materialise for this mapping;
     * with address reuse that answered "node 1/5/6" for page 0 on some ranks
     * (ENOMEM) although the memory itself was on the right node. */
    char audit_error[256] = "";
    if (rank == 0 &&
        dense_subd_check_pages(g->base, g->valid_bytes, destination_node, (size_t)system_page,
                               audit_error, sizeof(audit_error)) != 0)
        bad = 1;
    else
        bad = 0;
    MPI_Allreduce(&bad, &global_bad, 1, MPI_INT, MPI_MAX, comm);
    if (global_bad) {
        MPI_Win_unlock_all(g->window);
        MPI_Win_free(&g->window);
        g->window = MPI_WIN_NULL;
        g->epoch_open = 0;
        g->base = NULL;
        g->local = NULL;
        message(error, capacity,
                bad && audit_error[0] ? audit_error
                                      : "gather buffer placement failed on the owner rank");
        return -1;
    }
    MPI_Win_sync(g->window);
    MPI_Barrier(comm);
    if (error && capacity)
        error[0] = '\0';
    return 0;
}

void dense_subd_gather_free(dense_subd_gather_buffer *g) {
    if (!g || g->window == MPI_WIN_NULL)
        return;
    if (g->epoch_open)
        MPI_Win_unlock_all(g->window);
    MPI_Win_free(&g->window);
    g->epoch_open = 0;
    g->base = NULL;
    g->local = NULL;
}

/* ---- gather in three steps: begin / copy / end ------------------------ */

static void *gather_open_adapter(const char *library, const void **api_out, void **context,
                                 int destination_node, char *error, size_t capacity) {
    /* Returns the dlopen handle (or NULL on failure) and fills *api_out and
     * *context. The adapter must offer synchronous contiguous copy. */
    *api_out = NULL;
    *context = NULL;
    if (!library || !*library) {
        message(error, capacity, "gather needs NWB_SDMA_LIBRARY; no CPU fallback");
        return NULL;
    }
    void *handle = dlopen(library, RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
        message(error, capacity, dlerror());
        return NULL;
    }
    dense_subd_sdma_get_api_fn get_api =
        (dense_subd_sdma_get_api_fn)dlsym(handle, "dense_subd_sdma_get_api");
    const dense_subd_sdma_api *api = get_api ? get_api(DENSE_SUBD_SDMA_ABI_VERSION) : NULL;
    if (!api || api->abi_version != DENSE_SUBD_SDMA_ABI_VERSION ||
        api->struct_size < sizeof(*api) || !api->open || !api->close || !api->pin ||
        !api->copy_contiguous || !api->unpin) {
        dlclose(handle);
        message(error, capacity, "SDMA adapter ABI mismatch; rebuild the delivery adapter");
        return NULL;
    }
    if (api->open(destination_node, context, error, capacity)) {
        dlclose(handle);
        return NULL;
    }
    *api_out = api;
    return handle;
}

// 每个 rank 注册自己的源块和目标块，首次预热和正式拷贝复用注册。
int dense_subd_gather_begin(const dense_subd_column_plan *plan, dense_subd_shared_matrix *source,
                            dense_subd_gather_buffer *g, const char *sdma_library,
                            dense_subd_gather_session *session, char *error, size_t capacity) {
    memset(session, 0, sizeof(*session));
    const int rank = source->rank;
    int bad = !g->base || rank < 0 || rank >= g->ranks || plan->ranks != g->ranks ||
              source->rows != g->rows || source->columns[rank] != g->block_columns[rank] ||
              plan->actual_cols[rank] != g->block_columns[rank] ||
              plan->actual_offset[rank] != g->block_col_begin[rank];
    if (bad)
        message(error, capacity, "gather block layout does not match its column plan");
    if (!bad) {
        session->library_handle = gather_open_adapter(sdma_library, &session->api,
                                                      &session->context, g->node, error, capacity);
        bad = session->library_handle == NULL;
    }
    if (!bad && source->valid_bytes[rank]) {
        const dense_subd_sdma_api *api = session->api;
        const size_t bytes = source->valid_bytes[rank];
        bad = api->pin(session->context, source->local, bytes, source->numa_node[rank],
                       &session->source_cookie, error, capacity) != 0;
        if (!bad)
            bad = api->pin(session->context, (char *)g->base + g->block_offset[rank], bytes,
                           g->node, &session->destination_cookie, error, capacity) != 0;
    }
    int global_bad = 0;
    MPI_Allreduce(&bad, &global_bad, 1, MPI_INT, MPI_MAX, g->communicator);
    if (global_bad) {
        dense_subd_gather_end(session);
        if (!bad)
            message(error, capacity, "gather_begin failed on another rank");
        return -1;
    }
    session->active = 1;
    MPI_Win_sync(source->window);
    MPI_Win_sync(g->window);
    MPI_Barrier(g->communicator);
    if (error && capacity)
        error[0] = '\0';
    return 0;
}

// 主线程提交连续拷贝，设备完成后组内汇合，返回本 rank 已拷贝的字节数。
int dense_subd_gather_copy(dense_subd_shared_matrix *source, dense_subd_gather_buffer *g,
                           dense_subd_gather_session *session, size_t *transferred, char *error,
                           size_t error_capacity) {
    *transferred = 0;
    if (!session->active) {
        message(error, error_capacity, "gather_copy called without a successful gather_begin");
        return -1;
    }
    const dense_subd_sdma_api *api = session->api;
    const int rank = source->rank;
    const size_t bytes = (size_t)g->block_columns[rank] * (size_t)g->rows * 2;
    int bad = 0;
    if (bytes > 0) {
        if (api->copy_contiguous(session->context, (char *)g->base + g->block_offset[rank],
                                 source->local, bytes, source->numa_node[rank], g->node, error,
                                 error_capacity) != 0)
            bad = 1;
        else
            *transferred = bytes;
    }
    int global_bad = 0;
    MPI_Allreduce(&bad, &global_bad, 1, MPI_INT, MPI_MAX, g->communicator);
    MPI_Barrier(g->communicator);
    if (global_bad) {
        if (!bad)
            message(error, error_capacity,
                    "gather SDMA transfer failed on another rank; results are invalid");
        return -1;
    }
    if (error && error_capacity)
        error[0] = '\0';
    return 0;
}

void dense_subd_gather_end(dense_subd_gather_session *session) {
    if (!session)
        return;
    const dense_subd_sdma_api *api = session->api;
    /* Registered ranges are released only while the adapter is open. After a
     * failed begin, only what was actually registered gets released: a pin
     * that failed leaves its cookie at 0, and the SDK never hands out 0. */
    if (api && session->context) {
        if (session->destination_cookie)
            api->unpin(session->context, session->destination_cookie, NULL, 0);
        if (session->source_cookie)
            api->unpin(session->context, session->source_cookie, NULL, 0);
        api->close(session->context);
    }
    if (session->library_handle)
        dlclose(session->library_handle);
    memset(session, 0, sizeof(*session));
}
