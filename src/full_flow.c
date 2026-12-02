/* 8+8 rank 全流程。CPU0 递推 f 和 TV2 并装配 Dense_T，
 * CPU1 递推 TV1，并把本轮 alpha 交给同分片的 CPU0 rank。
 */
#define _GNU_SOURCE
#include "nw_bench.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <linux/mempolicy.h>
#include <math.h>
#include <omp.h>
#include <pthread.h>
#include <stdatomic.h>
#include <sched.h>
#include <semaphore.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

enum {
    GROUP_SIZE = 8,
    M1S = N2S + 1,
    M2,
    NF,
    MATRIX_COUNT,
    B_WIDTH = 300000,
    ROW_BAND = 34000,
    MAX_ROW_NNZ = 600
};
enum { TAG_HALO = 1, TAG_ALPHA = 100, ALPHA_BUFFERS = 2 };
static const char *matrix_names[MATRIX_COUNT] = {"nw", "mw", "n1s", "n2s", "m1s", "m2", "nf"};
static const uint64_t digest_basis = UINT64_C(14695981039346656037);

// 每个 rank 保存同一份全局规格与分片表，setup_partition() 再取本地范围。
typedef struct {
    int rows;   // 原始全局行数，正式规模为 700000。
    int slots;  // 全局 S 槽数，正式规模为 20000。
    int f_size; // 完整 f 向量长度。
    int b_size; // 每轮每一路 B 的完整向量长度。
    int rounds; // 递推总轮数。

    int row_bounds[GROUP_SIZE + 1]; // 8 个分片在全局行域的边界，右端不包含。
    int slot_bounds[GROUP_SIZE + 1]; // 对应行边界在升序 s[] 中的位置，右端不包含。
    const int *s; // s[k] 是全局 S 槽 k 对应的原始行号，借用输入或内建数组。
    const int *mask; // S 槽掩码，1 留给 TV1。内建时为空，按 k % 3 == 0 取值。
} Layout;

// SpMV 输入由本地拥有段和按邻居排列的 ghost 段组成。
typedef struct {
    int send_counts[GROUP_SIZE]; // 按组内对端 rank 记录要发送的元素数。
    int send_offsets[GROUP_SIZE]; // 发送起点，直发时相对自有段，打包时相对 send_values。
    int recv_counts[GROUP_SIZE];  // 按组内对端 rank 记录要接收的元素数。
    int recv_offsets[GROUP_SIZE]; // 接收起点，相对 x 的远端段起点 x + own_count。

    int own_count;  // x 前段的自有元素数，CPU0 按本地行，CPU1 按本地 S 槽。
    int send_count; // 所有对端的发送元素数之和。
    int recv_count; // 所有对端的接收元素数之和，也是 x 的远端段长度。
    int direct;     // 为 1 时从自有段发连续区间，为 0 时先打包所需元素。

    int *send_indices;  // 打包时每个发送元素在自有段中的下标。
    float *send_values; // 打包发送缓冲，等 halo 请求完成后可复用。
    float *x; // 本 rank 的 SpMV 输入，先自有段后远端段，等待接收完成后可读远端值。
} Halo;

// 找到第一个大于或等于行边界的 S 槽。左右边界都用此规则划分半开区间。
static int lower_bound(const int *indices, int count, int row) {
    int lo = 0, hi = count;
    while (lo < hi) {
        const int mid = lo + (hi - lo) / 2;
        if (indices[mid] < row)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}

// 两个 CPU 组共用这份行划分，跨组交换 alpha 时无需重新分配槽位。
static void set_bounds(Layout *layout) {
    for (int p = 0; p <= GROUP_SIZE; ++p) {
        layout->row_bounds[p] = (int)((int64_t)layout->rows * p / GROUP_SIZE);
        layout->slot_bounds[p] = lower_bound(layout->s, layout->slots, layout->row_bounds[p]);
    }
}

// 组内 halo 建表。setup 在 comm 上用 Alltoall/Alltoallv 交换数量和索引，按对端整理远端列。
// TV2 直发路径为每个对端选一段连续行，TV1/alpha1 路径只打包实际引用的 S 槽。
static Halo plan_halo(Csr *a, int rows, const int *bounds, int shard, MPI_Comm comm, int direct) {
    const int width = bounds[GROUP_SIZE];
    const int lo = bounds[shard], hi = bounds[shard + 1];
    Halo h = {.own_count = hi - lo, .direct = direct};
    int *map = alloc(width, sizeof(*map));
    int *wanted = direct ? NULL : alloc(width, sizeof(*wanted));
    int requested_offsets[GROUP_SIZE] = {0};
    for (int j = 0; j < width; ++j)
        map[j] = -1;
    const int nnz = a->ptr[rows] - INDEX_BASE;
    for (int k = 0; k < nnz; ++k)
        map[a->col[k] - INDEX_BASE] = -2;
    for (int p = 0; p < GROUP_SIZE; ++p) {
        h.recv_offsets[p] = h.recv_count;
        if (p == shard) {
            for (int j = lo; j < hi; ++j)
                map[j] = j - lo;
            continue;
        }
        int first = bounds[p], last = bounds[p + 1];
        if (direct) {
            while (first < last && map[first] != -2)
                ++first;
            while (last > first && map[last - 1] != -2)
                --last;
            requested_offsets[p] = first - bounds[p];
        }
        for (int j = first; j < last; ++j) {
            if (direct || map[j] == -2) {
                map[j] = h.own_count + h.recv_count;
                if (!direct)
                    wanted[h.recv_count] = j - bounds[p];
                ++h.recv_count;
                ++h.recv_counts[p];
            }
        }
    }
    for (int k = 0; k < nnz; ++k)
        a->col[k] = map[a->col[k] - INDEX_BASE] + INDEX_BASE;
    MPI_Alltoall(h.recv_counts, 1, MPI_INT, h.send_counts, 1, MPI_INT, comm);
    for (int p = 0; p < GROUP_SIZE; ++p) {
        h.send_offsets[p] = h.send_count;
        h.send_count += h.send_counts[p];
    }
    if (direct) {
        MPI_Alltoall(requested_offsets, 1, MPI_INT, h.send_offsets, 1, MPI_INT, comm);
        for (int p = 0; p < GROUP_SIZE; ++p)
            if (h.send_offsets[p] < 0 || h.send_offsets[p] + h.send_counts[p] > h.own_count)
                fail("invalid direct halo send range");
    } else {
        h.send_indices = alloc(h.send_count, sizeof(*h.send_indices));
        MPI_Alltoallv(wanted, h.recv_counts, h.recv_offsets, MPI_INT, h.send_indices, h.send_counts,
                      h.send_offsets, MPI_INT, comm);
        h.send_values = alloc(h.send_count, sizeof(*h.send_values));
        release(wanted, width, sizeof(*wanted));
    }
    h.x = alloc(h.own_count + h.recv_count, sizeof(*h.x));
    a->lo = 0;
    a->hi = h.own_count + h.recv_count;
    release(map, width, sizeof(*map));
    return h;
}

// 组内 halo 收发。只向同一 CPU 组内有依赖的分片发送向量片段，使用 comm 和 TAG_HALO。
// 调用方等待请求完成后才能读取 halo.x 的远端段或复用发送源。
static int post_halo(Halo *h, const float *owned, MPI_Comm comm, MPI_Request *requests) {
    int count = 0;
    for (int p = 0; p < GROUP_SIZE; ++p) {
        if (h->recv_counts[p])
            MPI_Irecv(h->x + h->own_count + h->recv_offsets[p], h->recv_counts[p], MPI_FLOAT, p,
                      TAG_HALO, comm, &requests[count++]);
    }
    const float *send_base = owned;
    if (!h->direct) {
        memcpy(h->x, owned, (size_t)h->own_count * sizeof(*owned));
        for (int i = 0; i < h->send_count; ++i)
            h->send_values[i] = owned[h->send_indices[i]];
        send_base = h->send_values;
    }
    for (int p = 0; p < GROUP_SIZE; ++p) {
        if (h->send_counts[p])
            MPI_Isend(send_base + h->send_offsets[p], h->send_counts[p], MPI_FLOAT, p, TAG_HALO,
                      comm, &requests[count++]);
    }
    return count;
}

// 所有邻居交换结束后释放 halo 缓冲。
static void release_halo(Halo *h) {
    if (!h->direct) {
        release(h->send_indices, h->send_count, sizeof(*h->send_indices));
        release(h->send_values, h->send_count, sizeof(*h->send_values));
    }
    release(h->x, h->own_count + h->recv_count, sizeof(*h->x));
}

// 先触页，再检查新缓冲的实际 NUMA 驻留位置。
static void prepare_buffer(FILE *info, const char *name, void *ptr, size_t bytes) {
    memset(ptr, 0, bytes ? bytes : 1);
    verify_hbm(info, name, ptr, bytes);
}

static void verify_matrix(FILE *info, const Csr *a, int rows) {
    const int nnz = a->ptr[rows] - INDEX_BASE;
    verify_hbm(info, "csr_ptr", a->ptr, (size_t)(rows + 1) * sizeof(*a->ptr));
    if (nnz > 0) {
        verify_hbm(info, "csr_col", a->col, (size_t)nnz * sizeof(*a->col));
        verify_hbm(info, "csr_val", a->val, (size_t)nnz * sizeof(*a->val));
    }
}

// 统一矩阵维度口径，区别全行域、f 域和 S 槽域。
static int matrix_rows(const Layout *l, int id) {
    if (id == NW || id == MW)
        return l->f_size;
    if (id == M2 || id == NF)
        return l->rows;
    return l->slots;
}

static int matrix_cols(const Layout *l, int id) {
    switch (id) {
    case NW:
    case M2:
        return l->rows;
    case MW:
    case NF:
        return l->f_size;
    case M1S:
        return l->slots;
    default:
        return l->b_size;
    }
}

// 内建 M1、M2 和 Nf 的原始行 nnz，与文件输入规格使用同一口径。
static int row_nnz(int id, int row) {
    if (id == M1S)
        return capped_row_count(row, 160, 410);
    if (id == M2)
        return capped_row_count(row, 180, 600);
    const int position = row % 5;
    return position < 3 ? capped_row_count(row / 5 * 3 + position, 20, 42) : 0;
}

static int compare_column(const void *a, const void *b) {
    const int x = *(const int *)a, y = *(const int *)b;
    return (x > y) - (x < y);
}

// 用全局行号作标记检测列号重复，避免每生成一行都清空 seen。
static void generate_columns(int id, int row, int width, int count, int *seen, int *columns) {
    const int lo = id != NF && row > ROW_BAND ? row - ROW_BAND : 0;
    const int hi = id != NF && row + ROW_BAND + 1 < width ? row + ROW_BAND + 1 : width;
    const uint64_t seed = UINT64_C(80963041) + (uint64_t)id * UINT64_C(8589934592);
    for (int k = 0; k < count; ++k) {
        int col = lo + (int)(hash(seed + (uint64_t)row * 1024 + k) % (hi - lo));
        while (seen[col] == row + 1)
            col = col + 1 == hi ? lo : col + 1;
        seen[col] = row + 1;
        columns[k] = col;
    }
}

// 按全局行号生成本地 CSR，保证独立生成的分片与整矩阵使用同一组值。
// M1S 直接生成筛过 S 列的行块，M2 和 Nf 保留完整列域。
static Csr generate_row_block(const Layout *l, int id, int lo, int hi) {
    const int compact_m1 = id == M1S;
    const int width = id == NF ? l->f_size : l->rows;
    int *seen = calloc(width, sizeof(*seen));
    int *slot_of = compact_m1 ? malloc((size_t)width * sizeof(*slot_of)) : NULL;
    if (!seen || (compact_m1 && !slot_of))
        fail("row-block generator allocation failed");
    int nnz = 0;
    if (compact_m1) {
        for (int i = 0; i < width; ++i)
            slot_of[i] = -1;
        for (int k = 0; k < l->slots; ++k)
            slot_of[l->s[k]] = k;
        for (int i = lo; i < hi; ++i) {
            const int row = l->s[i], n = row_nnz(id, row);
            int columns[MAX_ROW_NNZ];
            generate_columns(id, row, width, n, seen, columns);
            for (int k = 0; k < n; ++k)
                nnz += slot_of[columns[k]] >= 0;
        }
        memset(seen, 0, (size_t)width * sizeof(*seen));
    } else {
        for (int i = lo; i < hi; ++i)
            nnz += row_nnz(id, i);
    }

    Csr a = allocate_csr_rows(hi - lo, 0, compact_m1 ? l->slots : width, nnz);
    int pos = 0;
    for (int i = lo; i < hi; ++i) {
        const int row = compact_m1 ? l->s[i] : i;
        const int n = row_nnz(id, row);
        int columns[MAX_ROW_NNZ];
        generate_columns(id, row, width, n, seen, columns);
        qsort(columns, n, sizeof(*columns), compare_column);
        const float scale = n ? 0.25f / n : 0.0f;
        for (int k = 0; k < n; ++k) {
            const int col = columns[k];
            const int local_col = compact_m1 ? slot_of[col] : col;
            if (local_col < 0)
                continue;
            a.col[pos] = local_col + INDEX_BASE;
            a.val[pos++] = scale * sample(UINT64_C(39230703902) * id + (uint64_t)row * width + col);
        }
        a.ptr[i - lo + 1] = pos + INDEX_BASE;
    }
    if (pos != nnz)
        fail("incorrect generated row-block nnz");
    free(slot_of);
    free(seen);
    return a;
}

static Csr generate_phase0_input(int id) {
    Csr global = phase0_matrix(id);
    if (id == NW || id == MW) {
        for (int i = 0; i < ROWS; ++i) {
            const int start = global.ptr[i] - INDEX_BASE;
            const int stop = global.ptr[i + 1] - INDEX_BASE;
            const float scale = 0.25f / (stop - start);
            for (int k = start; k < stop; ++k)
                global.val[k] *= scale;
        }
    }
    return global;
}

// Cut columns after scaling Nw/Mw with the nnz of each original row.
static Csr generate_column_block(int id, int lo, int hi) {
    Csr global = generate_phase0_input(id);
    Csr part = slice_columns(&global, ROWS, lo, hi);
    release_csr_rows(&global, ROWS);
    return part;
}

// 摘要保留 CSR 形状、非零元分布和位级输入身份，便于跨运行确认输入相同。
static void log_matrix(FILE *info, int id, const Csr *a, int rows) {
    if (!info)
        return;
    const int nnz = a->ptr[rows] - INDEX_BASE;
    int nonempty = 0, max_nnz = 0;
    uint64_t sig = digest_basis;
    for (int i = 0; i <= rows; ++i) {
        sig = digest(sig, a->ptr[i] - INDEX_BASE);
        if (i == rows)
            break;
        const int count = a->ptr[i + 1] - a->ptr[i];
        nonempty += count > 0;
        if (count > max_nnz)
            max_nnz = count;
    }
    for (int k = 0; k < nnz; ++k) {
        sig = digest(sig, a->col[k] - INDEX_BASE);
        sig = digest(sig, float_bits(a->val[k]));
    }
    fprintf(info,
            "matrix=%s rows=%d cols=[%d,%d) nnz=%d nonempty=%d max_row_nnz=%d digest=%016llx\n",
            matrix_names[id], rows, a->lo, a->hi, nnz, nonempty, max_nnz, (unsigned long long)sig);
}

// 固定种子生成 f、TV1 或 TV2 的内建初值；i 是全局行号或全局 S 槽。
static float initial_value(int stream, int i) {
    return sample(UINT64_C(8125330) + (uint64_t)stream * 800009 + i);
}

// 生成第 round 轮、第 stream 路 B 的全局列 i。
static float b_value(int stream, int round, int i) {
    return sample(UINT64_C(3465542) + (uint64_t)(round * 4 + stream) * 415031 + i);
}

// 掩码用全局 S 槽编号，避免进入下一个 rank 后重新从零计数。
static int mask_local(const Layout *l, int slot) {
    return l->mask ? l->mask[slot] : slot % 3 == 0;
}

#include "full_flow_inputs.h"

#include "full_flow_subd.h"

// 把本 rank 的 alpha 散加到 S 对应行。alpha 前半段为 alpha1，后半段为 alpha2。
// l->s 给出全局行号，减 row_lo 得到本地行号。TV2 只加 I1_nonlocal 对应的 alpha2。
static void assemble_alpha(const Layout *l, int row_lo, int slot_lo, int slots, int first, int end,
                           const float *alpha, float *tv2, float *dense_col1, float *dense_col2) {
    for (int k = first; k < end; ++k) {
        const int row = l->s[slot_lo + k] - row_lo;
        dense_col1[row] += alpha[k];         // 第 2*t 列在基底上加本槽的 alpha1。
        dense_col2[row] += alpha[slots + k]; // 第 2*t+1 列在 beta 上加本槽的 alpha2。

        // I1_local 为 0 时，alpha2 留给 TV2。此行完成 TV2_new = beta + alpha2。
        if (!mask_local(l, slot_lo + k))
            tv2[row] += alpha[slots + k];
    }
}

// 每个线程独占一段本地行。先用 beta 和旧 TV2 写装配基底，再散加 S 点的贡献。
// 第一列先读取旧 TV2，同一行随后才能把 TV2 覆写成下一轮的值。
static void assemble(const Layout *l, int row_lo, int rows, int slot_lo, int slots, float *beta,
                     const float *alpha, float *tv2, float *dense_col1, float *dense_col2) {
#pragma omp parallel if (rows >= 4096)
    {
        const int thread = omp_get_thread_num();
        const int team = omp_get_num_threads();
        const int first_row = rows * thread / team;
        const int end_row = rows * (thread + 1) / team;
#pragma omp simd
        for (int i = first_row; i < end_row; ++i) {
            dense_col1[i] = 0.5f * (beta[i] + tv2[i]); // 用旧 TV2 写第 2*t 列的基底。
            dense_col2[i] = beta[i];                   // 第 2*t+1 列的基底。
            tv2[i] = beta[i]; // 旧 TV2 已用完，写新 TV2 的基底。
        }
        // 用全局行边界找出当前线程负责的本地 S 槽区间。
        const int *local_s = l->s + slot_lo;
        const int first = lower_bound(local_s, slots, row_lo + first_row);
        const int end = lower_bound(local_s, slots, row_lo + end_row);
        assemble_alpha(l, row_lo, slot_lo, slots, first, end, alpha, tv2, dense_col1, dense_col2);
    }
}

#include "full_flow_validation.h"

// 每 rank 一个专用核推进 MPI。同一时刻只在主线程或通信线程中调用 MPI。
enum { PROGRESS_STARTING, PROGRESS_IDLE, PROGRESS_BUSY, PROGRESS_DONE, PROGRESS_STOP };

typedef struct {
    pthread_t thread; // 本 rank 的专用 MPI 通信线程。
    atomic_int state; // 主线程发布 BUSY，通信线程发布 DONE，交接参数与结果。
    void (*work)(void *); // 当前交给通信线程的任务入口。
    void *arg;            // 当前任务的借用参数，finish_work() 返回前保持有效。
    int cpu;              // 线程绑定的 Linux 逻辑 CPU 编号。
    int error;            // 通信线程的绑核返回码，进入 IDLE 后由主线程检查。
} FlowProgress;

static int progress_state(const FlowProgress *progress) {
    return atomic_load_explicit(&progress->state, memory_order_acquire);
}

// 发布任务参数，或让主线程在观察到完成后读取 MPI 结果。
static void publish_progress(FlowProgress *progress, int state) {
    atomic_store_explicit(&progress->state, state, memory_order_release);
}

static void progress_pause(void) {
    __asm__ volatile("yield");
}

// 独占通信核执行任务。完成前，主线程只计算或等待，不进入 MPI。
static void *progress_main(void *arg) {
    FlowProgress *progress = arg;
    cpu_set_t cpus;
    CPU_ZERO(&cpus);
    CPU_SET(progress->cpu, &cpus);
    progress->error = pthread_setaffinity_np(pthread_self(), sizeof(cpus), &cpus);
    publish_progress(progress, PROGRESS_IDLE);

    for (;;) {
        const int state = progress_state(progress);
        if (state == PROGRESS_STOP)
            return NULL;
        if (state == PROGRESS_BUSY) {
            progress->work(progress->arg);
            publish_progress(progress, PROGRESS_DONE);
        } else {
            progress_pause();
        }
    }
}

// 通信核必须避开 rank 计算绑核和 OpenMP places。
static void start_progress(FlowProgress *progress, int cpu) {
    cpu_set_t compute;
    if (sched_getaffinity(0, sizeof(compute), &compute) || CPU_ISSET(cpu, &compute))
        fail("communication CPU overlaps rank compute affinity");
    for (int place = 0; place < omp_get_num_places(); ++place) {
        const int count = omp_get_place_num_procs(place);
        int ids[count > 0 ? count : 1];
        omp_get_place_proc_ids(place, ids);
        for (int i = 0; i < count; ++i)
            if (ids[i] == cpu)
                fail("communication CPU overlaps an OpenMP place");
    }

    progress->cpu = cpu;
    atomic_init(&progress->state, PROGRESS_STARTING);
    if (pthread_create(&progress->thread, NULL, progress_main, progress))
        fail("cannot create communication thread");
    while (progress_state(progress) == PROGRESS_STARTING)
        progress_pause();
    if (progress->error)
        fail("cannot bind communication thread");
}

// 参数由本轮主线程持有，必须等 finish_work() 返回后才能修改或复用。
static void submit_work(FlowProgress *progress, void (*work)(void *), void *arg) {
    progress->work = work;
    progress->arg = arg;
    publish_progress(progress, PROGRESS_BUSY);
}

static void finish_work(FlowProgress *progress) {
    while (progress_state(progress) != PROGRESS_DONE)
        progress_pause();
}

static void stop_progress(FlowProgress *progress) {
    publish_progress(progress, PROGRESS_STOP);
    if (pthread_join(progress->thread, NULL))
        fail("cannot join communication thread");
}

typedef struct {
    double phase0_local_s;     // 本 rank 80 轮列切乘积的累计秒数。
    double phase1_s;           // 本 rank Phase 1 的累计秒数，含阶段内等待。
    double phase2_s;           // 本 rank Phase 2 的累计秒数，含阶段内等待。
    double state_halo_wait_s;  // 主线程累计等待旧 TV1/TV2 halo 的秒数。
    double reduce_wait_s;      // 主线程在使用 f/NP 前累计等待组内归约的秒数。
    double alpha1_halo_wait_s; // CPU1 提交并等 alpha1 halo 完成的累计秒数。
    double alpha_transfer_wait_s; // CPU0 累计等接收，CPU1 累计等槽复用和发送任务返回。
} StageTiming;

// 每个 MPI rank 有一份，贯穿 setup、80 轮递推和收尾。
typedef struct {
    Layout layout;    // 全局尺寸、S 和所有分片的边界。
    FlowInput input;  // 文件输入映射，保留到收尾供 C 参考对拍读取。
    int *generated_s; // 此 rank 分配的内建 S，layout.s 借用它。
    int has_input;    // 为 1 时读取文件，为 0 时使用内建数据。

    int rank;    // MPI_COMM_WORLD 中的全局 rank 编号。
    int cpu;     // 当前 rank 属于哪一组，0 为 CPU0，1 为 CPU1。
    int shard;   // 组内 rank 编号，也是当前分片的编号。
    int row_lo;  // 当前分片的全局行起点。
    int row_hi;  // 当前分片的全局行终点，右端不包含。
    int slot_lo; // 当前分片在全局 S 数组中的起点。
    int slot_hi; // 当前分片在全局 S 数组中的终点，右端不包含。
    int f_lo;    // 当前分片负责的 Mw 全局列起点。
    int f_hi;    // 当前分片负责的 Mw 全局列终点，右端不包含。
    int b_lo;    // 当前分片负责的 B 全局列起点。
    int b_hi;    // 当前分片负责的 B 全局列终点，右端不包含。

    int rows;         // 当前分片的原始行数，即 row_hi - row_lo。
    int slots;        // 当前分片的 S 槽数，即 slot_hi - slot_lo。
    int owned;        // 本地状态向量长度，CPU0 取 rows，CPU1 取 slots。
    int b_width;      // 每一路 B 的本地列数，即 b_hi - b_lo。
    int reduce_count; // 组内归约的元素数，CPU0 为完整 f，CPU1 为完整 NP1 和 NP2。
    int alpha_count; // 一条跨 CPU 消息的元素数，即本地 alpha1 和 alpha2 的总长度。
    int alpha_capacity; // alpha_buffer 容量，CPU0 一个接收槽，CPU1 两个发送槽。
    MPI_Comm comm;      // 当前 CPU 组的 MPI 通信域，用于 Allreduce 和 halo。

    Csr local[MATRIX_COUNT]; // 本 rank 持有的 CSR，Phase 0 按列切，Phase 1 按行切。
    Halo halo;               // 本 rank 的组内 halo 计划和 SpMV 输入缓冲。
    float *f;       // CPU0 的完整 f 副本，装配后与 reduced 交换以提交新 f。
    float *state;   // CPU0 为本地 TV2 并借用 halo.x，CPU1 为本地 TV1 的 S 槽。
    float *b;       // CPU1 的本地 B，按 [轮][四路][本地列] 排列。
    float *partial; // 本 rank 的 Phase 0 贡献，也是组内归约的发送源。
    float *reduced; // 组内归约结果，通信线程完成后读取，CPU0 随后与 f 换位。
    float *scratch; // CPU1 首次 M1 乘积的本地 S 槽临时结果。
    float *beta;    // CPU0 本地行的 beta，先写入 M2 项再累加 Nf 项。
    float *alpha_buffer; // 两组本地 alpha 连续保存，CPU1 在发送完成后才能覆盖旧槽。
    float *dense;        // CPU0 按列保存的本地 Dense_T，每轮写入两列。
    float *initial_tv1_off_s; // CPU1 预计算的 M1 与首轮 TV1 在 S 外的乘积贡献。

    MPI_Request sends[ALPHA_BUFFERS]; // CPU1 两个跨 CPU alpha 发送槽的未完成请求。
    FlowProgress progress;            // 当前 rank 的专用通信线程和任务交接状态。
    SubdWork subd;                    // CPU0 的 DDR 抽取数据、线程及 HBM 输出。
    DenseRun *dense_run;              // CPU0 拥有的采样、乘积和最终 D。
    Validation validation;            // 校验模式保留的逐轮本地快照。
    StageTiming timing;               // 分段模式在 80 轮中累计的本地耗时。
    FILE *info;                       // 校验模式的 rank 日志文件，其他模式为空。
} FlowRun;

// 每轮在主线程栈上建立，提交给通信线程后等任务完成才改动或离开本轮。
typedef struct {
    FlowRun *run;  // 借用当前 rank 的跨轮状态。
    int t;         // 从 0 开始的轮号，也用于跨 CPU alpha 消息标签。
    int send_slot; // CPU1 的发送槽编号 t % ALPHA_BUFFERS，CPU0 使用接收槽 0。
    float *alpha;  // 当前槽的起点，连续存放本地 alpha1 和 alpha2。
    const float *halo_source; // 当前要交换的自有数据，先是旧 TV，CPU1 随后切到 alpha1。
    MPI_Request alpha_receive; // CPU0 轮首挂出的跨 CPU 接收请求，装配前等待完成。
    const StageTiming *timing; // 仅 --timing 指向本 rank 的阶段累计数据，其余模式为空。
} FlowRound;

// 只有 --timing 在轮内读时钟。等待量单列，可与阶段总耗时或其他 rank 重叠。
static double start_stage(const StageTiming *timing) {
    return timing ? monotonic_seconds() : 0;
}

static void record_stage(const StageTiming *timing, double *total, double start) {
    if (timing)
        *total += monotonic_seconds() - start;
}

// 只在 setup 读启动器传入的本 rank 专用核编号。
static int read_cpu(const char *name) {
    const char *value = getenv(name);
    if (!value)
        fail("missing dedicated CPU, use the 920F launch script");
    char *end;
    const long cpu = strtol(value, &end, 10);
    if (end == value || *end || cpu < 0 || cpu >= CPU_SETSIZE)
        fail("invalid dedicated CPU");
    return (int)cpu;
}

// 内建 S 使用固定种子的选行规则。generated_s 由本 rank 持有，layout.s 借用它。
static void setup_builtin_layout(FlowRun *run) {
    run->generated_s = malloc((size_t)ROWS * sizeof(*run->generated_s));
    if (!run->generated_s)
        fail("S allocation failed");
    for (int k = 0; k < ROWS; ++k)
        run->generated_s[k] = source_row(k);
    run->layout = formal_layout(run->generated_s);
}

// 文件路径映射 input 中的 S、掩码、初始 f/TV1/TV2 和逐轮 B，直到 C 对拍结束才解除映射。
static void setup_input_layout(FlowRun *run, const char *input_directory) {
    if (input_directory) {
        run->has_input = 1;
        run->layout = formal_layout(NULL);
        run->input = open_flow_input(input_directory, &run->layout);
        run->layout.s = run->input.s;
        run->layout.mask = run->input.mask;
        validate_input_vectors(&run->layout, &run->input);
    } else {
        setup_builtin_layout(run);
    }
    set_bounds(&run->layout);
}

// comm 包含本 CPU 的八个 rank。row_* 属于全局行域，slot_* 属于 S 槽域。
static void setup_partition(FlowRun *run) {
    const Layout *l = &run->layout;
    MPI_Comm_rank(MPI_COMM_WORLD, &run->rank);
    run->cpu = run->rank / GROUP_SIZE;
    run->shard = run->rank % GROUP_SIZE;
    const int p = run->shard;
    run->row_lo = l->row_bounds[p];
    run->row_hi = l->row_bounds[p + 1];
    run->slot_lo = l->slot_bounds[p];
    run->slot_hi = l->slot_bounds[p + 1];
    run->rows = run->row_hi - run->row_lo;
    run->slots = run->slot_hi - run->slot_lo;
    run->b_lo = l->b_size * p / GROUP_SIZE;
    run->b_hi = l->b_size * (p + 1) / GROUP_SIZE;
    run->b_width = run->b_hi - run->b_lo;
    run->f_lo = l->f_size * p / GROUP_SIZE;
    run->f_hi = l->f_size * (p + 1) / GROUP_SIZE;
    run->owned = run->cpu == 0 ? run->rows : run->slots;
    run->reduce_count = run->cpu == 0 ? l->f_size : 2 * l->slots;
    run->alpha_count = 2 * run->slots;
    run->alpha_capacity = run->cpu == 0 ? run->alpha_count : ALPHA_BUFFERS * run->alpha_count;
    MPI_Comm_split(MPI_COMM_WORLD, run->cpu, p, &run->comm);
}

// 根据分片边界生成 local CSR。内建初始 TV1 在 S 外为零。
static void setup_builtin_matrices(FlowRun *run) {
    Csr *a = run->local;
    const Layout *l = &run->layout;
    if (run->cpu == 0) {
        a[NW] = generate_column_block(NW, run->row_lo, run->row_hi);
        a[MW] = generate_column_block(MW, run->f_lo, run->f_hi);
        a[M2] = generate_row_block(l, M2, run->row_lo, run->row_hi);
        a[NF] = generate_row_block(l, NF, run->row_lo, run->row_hi);
    } else {
        a[N1S] = generate_column_block(N1S, run->b_lo, run->b_hi);
        a[N2S] = generate_column_block(N2S, run->b_lo, run->b_hi);
        a[M1S] = generate_row_block(l, M1S, run->slot_lo, run->slot_hi);
    }
}

// 按矩阵的列切或行切规则从源文件裁出 local CSR。
static Csr cut_rank_matrix(FlowRun *run, int id, const InputCsr *source) {
    const Layout *l = &run->layout;
    switch (id) {
    case NW:
        return cut_input_matrix(l, id, source, 0, l->f_size, run->row_lo, run->row_hi);
    case MW:
        return cut_input_matrix(l, id, source, 0, l->f_size, run->f_lo, run->f_hi);
    case N1S:
    case N2S:
        return cut_input_matrix(l, id, source, 0, l->slots, run->b_lo, run->b_hi);
    case M1S:
        // 文件初始 TV1 在 S 外非零时，预计算首轮需要的本地额外贡献。
        if (run->input.tv1_has_off_s)
            run->initial_tv1_off_s = alloc(run->slots, sizeof(float));
        return cut_m1_input(l, source, run->slot_lo, run->slot_hi, run->input.tv1,
                            run->initial_tv1_off_s);
    default:
        return cut_input_matrix(l, id, source, run->row_lo, run->row_hi, 0, source->cols);
    }
}

// 每个 rank 一次映射一张本组的源矩阵，local CSR 拷入本地 HBM 后解除映射。
static void setup_file_matrices(FlowRun *run) {
    const Layout *l = &run->layout;
    for (int id = 0; id < MATRIX_COUNT; ++id) {
        const int cpu0_matrix = id == NW || id == MW || id == M2 || id == NF;
        if ((run->cpu == 0) != cpu0_matrix)
            continue;

        InputCsr source = open_input_csr(run->input.directory, l, id);
        run->local[id] = cut_rank_matrix(run, id, &source);
        unmap_input(&source.mapping);
    }
}

// Phase 0 的矩阵按列切，Phase 1 的矩阵按输出行或 S 槽切，所有本地 CSR 都放在本地 HBM。
static void setup_matrices(FlowRun *run) {
    if (run->has_input)
        setup_file_matrices(run);
    else
        setup_builtin_matrices(run);
    for (int id = 0; id < MATRIX_COUNT; ++id) {
        if (run->local[id].ptr) {
            const int rows = id == M1S  ? run->slots
                             : id >= M2 ? run->rows
                                        : matrix_rows(&run->layout, id);
            verify_matrix(run->info, &run->local[id], rows);
        }
    }
}

// 建本 CPU 组内 halo，重编号 local[M2/M1S] 的列。CPU0 直发 TV2，CPU1 打包 TV1/alpha1。
static void setup_halo(FlowRun *run) {
    const Layout *l = &run->layout;
    run->halo =
        run->cpu == 0
            ? plan_halo(&run->local[M2], run->rows, l->row_bounds, run->shard, run->comm, 1)
            : plan_halo(&run->local[M1S], run->slots, l->slot_bounds, run->shard, run->comm, 0);
    prepare_buffer(run->info, "halo_x", run->halo.x,
                   (size_t)(run->owned + run->halo.recv_count) * sizeof(float));
    if (!run->halo.direct)
        prepare_buffer(run->info, "halo_send", run->halo.send_values,
                       (size_t)run->halo.send_count * sizeof(float));
}

// 分配并触页：partial/reduced 是归约缓冲，dense 是 CPU0 本地的列主序 Dense_T。
static void setup_buffers(FlowRun *run) {
    const Layout *l = &run->layout;
    run->partial = alloc(run->reduce_count, sizeof(float));
    run->reduced = alloc(run->reduce_count, sizeof(float));
    run->alpha_buffer = alloc(run->alpha_capacity, sizeof(float));
    prepare_buffer(run->info, "partial", run->partial, (size_t)run->reduce_count * sizeof(float));
    prepare_buffer(run->info, "reduced", run->reduced, (size_t)run->reduce_count * sizeof(float));
    prepare_buffer(run->info, "alpha", run->alpha_buffer,
                   (size_t)run->alpha_capacity * sizeof(float));

    if (run->cpu == 0) {
        // Nw 和装配访问 halo.x 的同一段 TV2 自有数据。
        run->state = run->halo.x;
        run->f = alloc(l->f_size, sizeof(float));
        run->beta = alloc(run->rows, sizeof(float));
        run->dense = alloc((size_t)2 * l->rounds * run->rows, sizeof(float));
        prepare_buffer(run->info, "beta", run->beta, (size_t)run->rows * sizeof(float));
        prepare_buffer(run->info, "dense_t", run->dense,
                       (size_t)2 * l->rounds * run->rows * sizeof(float));
    } else {
        run->state = alloc(run->owned, sizeof(float));
        run->scratch = alloc(run->slots, sizeof(float));
        prepare_buffer(run->info, "state", run->state, (size_t)run->owned * sizeof(float));
        prepare_buffer(run->info, "scratch", run->scratch, (size_t)run->slots * sizeof(float));
        for (int i = 0; i < ALPHA_BUFFERS; ++i)
            run->sends[i] = MPI_REQUEST_NULL;
    }
}

// 填初始 f 和 state。state 在 CPU0 是本地 TV2 行块，在 CPU1 是本地 TV1 的 S 槽块。
static void setup_initial_vectors(FlowRun *run) {
    if (run->cpu == 0) {
        for (int i = 0; i < run->layout.f_size; ++i)
            run->f[i] = run->has_input ? run->input.f[i] : initial_value(2, i);
        for (int i = 0; i < run->rows; ++i)
            run->state[i] = run->has_input ? run->input.tv2[run->row_lo + i]
                                           : initial_value(0, run->row_lo + i);
        verify_hbm(run->info, "initial_f", run->f, (size_t)run->layout.f_size * sizeof(float));
    } else {
        for (int i = 0; i < run->slots; ++i) {
            const int k = run->slot_lo + i;
            run->state[i] = run->has_input ? run->input.tv1[run->layout.s[k]] : initial_value(1, k);
        }
    }
}

// CPU1 的 b 按 [轮][B1/B2/B1'/B2'][本地列] 布置。内建数据按同一全局列号生成。
static void setup_round_inputs(FlowRun *run) {
    if (run->cpu == 0)
        return;
    const Layout *l = &run->layout;
    const size_t count = (size_t)4 * l->rounds * run->b_width;
    run->b = alloc(count, sizeof(float));
    for (int t = 0; t < l->rounds; ++t)
        for (int stream = 0; stream < 4; ++stream)
            for (int i = 0; i < run->b_width; ++i) {
                const int col = run->b_lo + i;
                run->b[((size_t)t * 4 + stream) * run->b_width + i] =
                    run->has_input ? run->input.b[((size_t)t * 4 + stream) * l->b_size + col]
                                   : b_value(stream, t, col);
            }
    verify_hbm(run->info, "b", run->b, count * sizeof(float));
}

// 启动 progress；CPU0 另生成 DDR 源矩阵、抽样行列号和 HBM 输出，抽取线程等计时入口唤醒。
static void setup_workers(FlowRun *run) {
    const int comm_cpu = read_cpu("NWB_COMM_CPU");
    start_progress(&run->progress, comm_cpu);
    if (run->cpu == 0) {
        const int subd_cpu = read_cpu("NWB_SUBD_CPU");
        cpu_set_t compute;
        if (subd_cpu == comm_cpu || sched_getaffinity(0, sizeof(compute), &compute) ||
            CPU_ISSET(subd_cpu, &compute))
            fail("subD CPU overlaps a compute or communication core");
        const char *dense_input = getenv("NWB_DENSE_INPUT_DIR");
        if (dense_input && !*dense_input)
            dense_input = NULL;
        DenseBatch batches[DENSE_BATCHES];
        subd_prepare(&run->subd, dense_input, subd_cpu, run->shard, run->comm, run->info, batches);
        run->dense_run =
            dense_prepare(batches, 2 * run->layout.rounds, dense_input, run->info, run->comm);
    }
}

// 校验模式保存逐 rank 的参考对拍细节。普通运行的错误写到启动日志。
static FILE *open_validation_log(int rank, const char *directory) {
    char path[4096];
    if (snprintf(path, sizeof(path), "%s/rank-%02d.txt", directory, rank) >= (int)sizeof(path))
        fail("rank log path too long");
    FILE *out = fopen(path, "w");
    if (!out)
        fail("cannot open rank validation log");
    return out;
}

// SETUP：完成输入、分片、递推缓冲和线程准备。正式计时由调用方开始。
static void setup_flow(FlowRun *run, FlowMode mode, const char *directory,
                       const char *input_directory) {
    setup_input_layout(run, input_directory);
    setup_partition(run);
    if (mode == FLOW_VALIDATE)
        run->info = open_validation_log(run->rank, directory);
    setup_matrices(run);
    setup_halo(run);
    setup_buffers(run);
    setup_initial_vectors(run);
    setup_round_inputs(run);
    if (mode == FLOW_VALIDATE)
        run->validation = prepare_validation(&run->layout, run->cpu, run->shard);
    setup_workers(run);
}

// PHASE 0 局部列切：CPU0 的 partial 是 f 贡献；CPU1 连续存放 NP1 和 NP2 两份贡献。
static void phase0_local(FlowRun *run, int t) {
    const Csr *a = run->local;
    if (run->cpu == 0) {
        const int n = run->layout.f_size;

        // Nw 列块乘旧 TV2 的本地段，覆盖写入 partial。
        spmv_rows(&a[NW], n, run->state, run->partial);

        // 再加 Mw 列块乘旧 f 的对应列段，得到本 rank 对 f_new 的完整贡献。
        spmv_add_rows(&a[MW], n, run->f + run->f_lo, run->partial);
    } else {
        const int n = run->layout.slots;
        for (int pair = 0; pair < 2; ++pair) {
            // pair=0 选 B1/B2 并写 NP1 贡献，pair=1 选 B1'/B2' 并写 NP2 贡献。
            const float *b1 = run->b + ((size_t)t * 4 + 2 * pair) * run->b_width;
            float *np = run->partial + pair * n;

            spmv_rows(&a[N1S], n, b1, np); // N1S 乘本对第一路 B 的本地列段。
            spmv_add_rows(&a[N2S], n, b1 + run->b_width, np); // 原地加 N2S 乘第二路 B 的贡献。
        }
    }
}

// CPU 组内 Allreduce。通信线程返回后主线程才能读 reduced 或复写 partial。
static void reduce_phase0(void *arg) {
    FlowRun *run = arg;
    MPI_Request request;

    // 组内逐元素相加，CPU0 得到完整 f_new，CPU1 得到连续的 [NP1 | NP2]。
    MPI_Iallreduce(run->partial, run->reduced, run->reduce_count, MPI_FLOAT, MPI_SUM, run->comm,
                   &request);
    MPI_Wait(&request, MPI_STATUS_IGNORE);
}

// 用第一轮输入预热内核和组内归约。缓冲里的 f/TV1/TV2 初值保持到正式轮循环。
static void warm_up_phase0(FlowRun *run) {
    MPI_Barrier(MPI_COMM_WORLD);
    phase0_local(run, 0);
    reduce_phase0(run);
    MPI_Barrier(MPI_COMM_WORLD);
}

// CPU 组内 halo。state 或 alpha1 的远端段到齐后，主线程才能读 halo.x。
static void exchange_halo(void *arg) {
    FlowRound *round = arg;
    FlowRun *run = round->run;
    MPI_Request requests[2 * GROUP_SIZE];
    const int count = post_halo(&run->halo, round->halo_source, run->comm, requests);
    MPI_Waitall(count, requests, MPI_STATUSES_IGNORE);
}

// 跨 CPU alpha 的接收提前挂好，发送方为 CPU1 的配对 rank。
static void post_alpha_receive(FlowRound *round) {
    FlowRun *run = round->run;
    MPI_Irecv(round->alpha, run->alpha_count, MPI_FLOAT, run->rank + GROUP_SIZE,
              TAG_ALPHA + round->t, MPI_COMM_WORLD, &round->alpha_receive);
}

// 阶段间等旧 TV1/TV2 halo。计算下一阶段的第一项时，通信线程同时推进本组归约。
static void run_phase0(FlowRound *round) {
    FlowRun *run = round->run;
    submit_work(&run->progress, exchange_halo, round);
    const double local_begin = start_stage(round->timing);
    phase0_local(run, round->t);
    record_stage(round->timing, &run->timing.phase0_local_s, local_begin);

    const double halo_begin = start_stage(round->timing);
    finish_work(&run->progress);
    record_stage(round->timing, &run->timing.state_halo_wait_s, halo_begin);
    submit_work(&run->progress, reduce_phase0, run);
}

// PHASE 1 消费 f/NP 前完成组内 Allreduce，随后本 rank 的主线程可再次使用 MPI。
static void wait_phase0_reduction(FlowRound *round) {
    FlowRun *run = round->run;
    const double begin = start_stage(round->timing);
    finish_work(&run->progress);
    record_stage(round->timing, &run->timing.reduce_wait_s, begin);
}

// CPU0 行切结果 beta = M2 * TV2_old + Nf * f_new；第一项与 f 归约重叠。
static void compute_beta(FlowRound *round) {
    FlowRun *run = round->run;

    // halo.x 里的旧 TV2 已到齐，先把本地行的 M2 * TV2_old 写入 beta。
    spmv_rows(&run->local[M2], run->rows, run->halo.x, run->beta);

    // Nf 需要新 f。等 reduced 可读，再把 Nf * f_new 原地加到 beta。
    wait_phase0_reduction(round);
    spmv_add_rows(&run->local[NF], run->rows, run->reduced, run->beta);
}

// CPU1 只有等旧的非阻塞跨 CPU 发送完成后，才能写同一 alpha 槽。
static void wait_alpha_slot(void *arg) {
    FlowRound *round = arg;
    MPI_Wait(&round->run->sends[round->send_slot], MPI_STATUS_IGNORE);
}

// CPU1 两次行切乘加产生本 rank 的 [alpha1, alpha2]；中间通信只在 CPU1 组内。
static void compute_alpha(FlowRound *round) {
    FlowRun *run = round->run;
    const int slots = run->slots;
    const Csr *m1 = &run->local[M1S];

    // 第一次 M1 乘积：halo.x 里是旧 TV1，scratch 先存本地行的 M1[S,S] * TV1_old[S]。
    spmv_rows(m1, slots, run->halo.x, run->scratch);

    // 文件首轮若有 S 外非零值，把 setup 算好的 S 外列贡献补进 scratch。
    if (round->t == 0 && run->initial_tv1_off_s)
        accumulate(run->scratch, run->initial_tv1_off_s, slots);

    // 上面的乘积可与 NP 归约重叠。接下来要读 reduced，先等归约完成。
    wait_phase0_reduction(round);

    // 本轮要覆盖双缓冲中的一个槽，等这个槽上一次的跨 CPU 发送完成。
    const double slot_begin = start_stage(round->timing);
    submit_work(&run->progress, wait_alpha_slot, round);
    finish_work(&run->progress);
    record_stage(round->timing, &run->timing.alpha_transfer_wait_s, slot_begin);

    const float *np1 = run->reduced + run->slot_lo; // NP1 的本地 S 槽段。
    const float *np2 = np1 + run->layout.slots; // 跳过一个完整 S 向量，到 NP2 的本地段。
    memcpy(round->alpha, np1, (size_t)slots * sizeof(float)); // 前半槽先写本地 NP1。
    memcpy(round->alpha + slots, np2, (size_t)slots * sizeof(float)); // 后半槽先写本地 NP2。

    // 只给发送槽的前半段加第一次 M1 乘积：alpha1 = NP1 + scratch，后半段仍是 NP2。
    accumulate(round->alpha, run->scratch, slots);

    // CPU1 组内 alpha1 halo，复用第二次 M1S 乘积的输入缓冲 halo.x。
    const double halo_begin = start_stage(round->timing);
    round->halo_source = round->alpha;
    submit_work(&run->progress, exchange_halo, round);
    finish_work(&run->progress);
    record_stage(round->timing, &run->timing.alpha1_halo_wait_s, halo_begin);

    // halo.x 已拼好本地和远端 alpha1。把 M1[S,S] * alpha1 加到缓冲后半段的 NP2。
    // 完成后整个发送槽是 [alpha1 | alpha2]。
    spmv_add_rows(m1, slots, run->halo.x, round->alpha + slots);
}

// PHASE 1 汇总本 rank 行切及数据等待的耗时，计算逻辑由两侧各自的函数负责。
static void run_phase1(FlowRound *round) {
    FlowRun *run = round->run;
    const double begin = start_stage(round->timing);
    if (run->cpu == 0)
        compute_beta(round);
    else
        compute_alpha(round);
    record_stage(round->timing, &run->timing.phase1_s, begin);
}

// 通信线程从 CPU1 向 CPU0 发 [alpha1, alpha2]。末轮等两个发送槽完成。
static void send_alpha(void *arg) {
    FlowRound *round = arg;
    FlowRun *run = round->run;
    MPI_Isend(round->alpha, run->alpha_count, MPI_FLOAT, run->rank - GROUP_SIZE,
              TAG_ALPHA + round->t, MPI_COMM_WORLD, &run->sends[round->send_slot]);
    if (round->t == run->layout.rounds - 1)
        MPI_Waitall(ALPHA_BUFFERS, run->sends, MPI_STATUSES_IGNORE);
}

// PHASE 2：CPU0 等跨 CPU alpha 再装配，CPU1 更新 TV1 后提交跨 CPU 发送。
static void assemble_round(FlowRound *round) {
    FlowRun *run = round->run;
    const Layout *l = &run->layout;
    const double alpha_begin = start_stage(round->timing);
    if (run->cpu == 0) {
        MPI_Wait(&round->alpha_receive, MPI_STATUS_IGNORE);
        record_stage(round->timing, &run->timing.alpha_transfer_wait_s, alpha_begin);
        float *col1 = run->dense + (size_t)2 * round->t * run->rows;

        // Dense_T 第 2*t 列 = (beta + TV2_old) / 2 + alpha1，第 2*t+1 列 = beta + alpha2。
        // TV2_new = beta + I1_nonlocal .* alpha2。先读旧 TV2 再覆写，alpha 在 S 外视为零。
        assemble(l, run->row_lo, run->rows, run->slot_lo, run->slots, run->beta, round->alpha,
                 run->state, col1, col1 + run->rows);

        // 指针交换提交本轮 f_new，原 f 缓冲留给下一轮归约写入。
        float *previous_f = run->f;
        run->f = run->reduced;
        run->reduced = previous_f;
    } else {
        // TV1_new = I1_local .* alpha2。state 保存本地 S 槽。
        for (int k = 0; k < run->slots; ++k)
            run->state[k] = mask_local(l, run->slot_lo + k) ? round->alpha[run->slots + k] : 0.0f;
        const double send_begin = start_stage(round->timing);
        submit_work(&run->progress, send_alpha, round);
        finish_work(&run->progress);
        record_stage(round->timing, &run->timing.alpha_transfer_wait_s, send_begin);
    }
}

// PHASE 2 汇总跨 CPU 交接、装配和本轮状态更新的耗时。
static void run_phase2(FlowRound *round) {
    const double begin = start_stage(round->timing);
    assemble_round(round);
    record_stage(round->timing, &round->run->timing.phase2_s, begin);
}

// 校验入口才保存快照。此处只复制，正式循环结束后才执行 C 参考重算和对拍。
static void save_round_snapshot(const FlowRound *round) {
    const FlowRun *run = round->run;
    const float *values[V_COUNT] = {0};
    if (run->cpu == 0) {
        values[V_F] = run->f;
        values[V_BETA] = run->beta;
        values[V_RECEIVED_A1] = round->alpha;
        values[V_RECEIVED_A2] = round->alpha + run->slots;
        values[V_TV2] = run->state;
        values[V_DENSE1] = run->dense + (size_t)2 * round->t * run->rows;
        values[V_DENSE2] = values[V_DENSE1] + run->rows;
    } else {
        values[V_NP1] = run->reduced;
        values[V_NP2] = run->reduced + run->layout.slots;
        values[V_ALPHA1] = round->alpha;
        values[V_ALPHA2] = round->alpha + run->slots;
        values[V_TV1] = run->state;
    }
    capture_validation(&run->validation, round->t, values);
}

// 正式 80 轮主循环。三阶段共用同一套算子、绑定和通信顺序。
static void run_rounds(FlowRun *run, FlowMode mode) {
    const StageTiming *timing = mode == FLOW_TIMING ? &run->timing : NULL;
    for (int t = 0; t < run->layout.rounds; ++t) {
        const int slot = run->cpu == 0 ? 0 : t % ALPHA_BUFFERS;
        FlowRound round = {
            .run = run,
            .t = t,
            .send_slot = slot,
            .alpha = run->alpha_buffer + slot * run->alpha_count,
            .halo_source = run->state,
            .timing = timing,
        };
        if (run->cpu == 0)
            post_alpha_receive(&round);

        // PHASE 0：列切乘积，CPU0 得到 f_new，CPU1 得到 NP1/NP2。组内归约与 PHASE 1 重叠。
        run_phase0(&round);

        // PHASE 1：行切乘积，CPU0 得到 beta，CPU1 得到 alpha1/alpha2。
        run_phase1(&round);

        // PHASE 2：跨 CPU alpha 交接、CPU0 装配 Dense_T，两组提交下一轮状态。
        run_phase2(&round);

        if (mode == FLOW_VALIDATE)
            save_round_snapshot(&round);
    }
}

typedef struct {
    double begin;        // 预热后记录的正式作业起点，使用本地单调时钟。
    double sparse_end;   // 本 rank 结束 80 轮递推的单调时钟读数。
    double elapsed;      // CPU0 计到最终 D 归约结束。
    double post_setup_s; // 两组 setup 汇合后到正式计时终点，包含全部预热。
    DenseTiming dense;   // 抽样、GEMM 和最后归约分项。
} JobTime;

// WALL CLOCK：预热后起算，CPU0 计到最终 D 归约结束。对拍和输出均在计时外。
static JobTime time_job(FlowRun *run, FlowMode mode, double setup_end) {
    JobTime time = {.begin = monotonic_seconds()};
    if (run->cpu == 0) {
        run->subd.measure_batches = mode == FLOW_TIMING;
        if (sem_post(&run->subd.start))
            fail("cannot start subD worker");
    }
    run_rounds(run, mode);
    time.sparse_end = monotonic_seconds();
    double end = time.sparse_end;
    // 双 CPU 都完成递推和末轮发送后，才允许 CPU0 提交 SDMA。
    MPI_Barrier(MPI_COMM_WORLD);
    if (run->cpu == 0) {
        subd_transfer(&run->subd);
        time.dense = dense_compute(run->dense_run, run->dense, run->rows, run->row_lo, run->shard,
                                   run->comm, mode == FLOW_TIMING);
        end = monotonic_seconds();
    }
    time.elapsed = end - time.begin;
    time.post_setup_s = end - setup_end;
    return time;
}

// rank 0 写 16 个 rank 持续时间的最大值。各地起止都使用本地单调时钟。
static void write_wall_result(const FlowRun *run, const char *directory, JobTime time) {
    const double local[] = {time.elapsed, time.post_setup_s};
    double maximal[2];
    MPI_Reduce(local, maximal, 2, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (run->rank != 0)
        return;

    char path[4096];
    if (snprintf(path, sizeof(path), "%s/metrics.json", directory) >= (int)sizeof(path))
        fail("wall result path too long");
    FILE *out = fopen(path, "w");
    if (!out)
        fail("cannot open wall result");
    if (fprintf(out, "{\n  \"rounds\": %d,\n  \"job_s\": %.9g,\n  \"post_setup_s\": %.9g\n}\n",
                run->layout.rounds, maximal[0], maximal[1]) < 0 ||
        fclose(out))
        fail("cannot write wall result");
}

// --timing 每 rank 只写一行累计值；等待列是分项，不与阶段总耗时相加。
static void write_stage_result(const FlowRun *run, const char *directory, JobTime time) {
    char path[4096];
    if (snprintf(path, sizeof(path), "%s/stages-%02d.csv", directory, run->rank) >=
        (int)sizeof(path))
        fail("stage timing path too long");
    FILE *out = fopen(path, "w");
    if (!out)
        fail("cannot open stage timing");
    const StageTiming *t = &run->timing;
    if (fprintf(
            out,
            "rank,cpu,phase0_local_s,phase1_s,phase2_s,state_halo_wait_s,"
            "reduce_wait_s,alpha1_halo_wait_s,alpha_transfer_wait_s,"
            "dense_sample_s,gemm_s,spmm_s,hadamard_s,d_reduce_s,"
            "gemm_batch1_s,gemm_batch2_s,gemm_batch3_s,phase4_s\n"
            "%d,%d,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f\n",
            run->rank, run->cpu, t->phase0_local_s, t->phase1_s, t->phase2_s, t->state_halo_wait_s,
            t->reduce_wait_s, t->alpha1_halo_wait_s, t->alpha_transfer_wait_s, time.dense.sample_s,
            time.dense.gemm_s, time.dense.spmm_s, time.dense.hadamard_s, time.dense.reduce_s,
            time.dense.gemm_batch_s[0], time.dense.gemm_batch_s[1], time.dense.gemm_batch_s[2],
            time.dense.phase4_s) < 0 ||
        fclose(out))
        fail("cannot write stage timing");
    if (run->cpu == 0)
        subd_write_stats(&run->subd, directory, run->rank, time.begin, time.sparse_end,
                         time.elapsed);
}

// 正式计时结束后，各阶段在其参与 rank 中独立取最大值，由全局 rank 0 写汇总。
// 抽取和递推并行，且各行的最大值可能来自不同 rank。
static void write_timing_summary(const FlowRun *run, const char *directory, JobTime time,
                                 double setup_s, double warmup_s, double output_s) {
    const SubdWork *subd = &run->subd;
    const StageTiming *t = &run->timing;
    const int cpu0 = run->cpu == 0;
    const struct {
        const char *name;
        double seconds;
    } stages[] = {
        {"setup", setup_s},
        {"warmup", warmup_s},
        {"sdma_warmup", subd->sdma_warmup_s},
        {"job", time.elapsed},
        {"post_setup", time.post_setup_s},
        {"sparse", time.sparse_end - time.begin},
        {"phase0_local", t->phase0_local_s},
        {"phase1", t->phase1_s},
        {"phase2", t->phase2_s},
        {"state_halo_wait", t->state_halo_wait_s},
        {"phase0_reduce_wait", t->reduce_wait_s},
        {"alpha1_halo_wait", t->alpha1_halo_wait_s},
        {"alpha_transfer_wait", t->alpha_transfer_wait_s},
        {"extract", subd->end - subd->begin},
        {"extract_batch1", subd->extract_batch_s[0]},
        {"extract_batch2", subd->extract_batch_s[1]},
        {"extract_batch3", subd->extract_batch_s[2]},
        {"post_sparse_wait", cpu0 ? subd->sdma_begin - time.sparse_end : 0},
        {"sdma", subd->sdma_end - subd->sdma_begin},
        {"sdma_batch1", subd->sdma_batch_s[0]},
        {"sdma_batch2", subd->sdma_batch_s[1]},
        {"sdma_batch3", subd->sdma_batch_s[2]},
        {"dense_sample", time.dense.sample_s},
        {"phase3_gemm", time.dense.gemm_s},
        {"gemm_batch1", time.dense.gemm_batch_s[0]},
        {"gemm_batch2", time.dense.gemm_batch_s[1]},
        {"gemm_batch3", time.dense.gemm_batch_s[2]},
        {"phase4", time.dense.phase4_s},
        {"spmm", time.dense.spmm_s},
        {"hadamard", time.dense.hadamard_s},
        {"d_reduce", time.dense.reduce_s},
        {"dense_total", cpu0 ? time.begin + time.elapsed - subd->sdma_end : 0},
        {"output", output_s},
    };
    enum { STAGE_COUNT = sizeof(stages) / sizeof(stages[0]) };
    double local[STAGE_COUNT], maximal[STAGE_COUNT];
    for (int i = 0; i < STAGE_COUNT; ++i)
        local[i] = stages[i].seconds;
    MPI_Reduce(local, maximal, STAGE_COUNT, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (run->rank != 0)
        return;

    char path[4096];
    if (snprintf(path, sizeof(path), "%s/timing-summary.csv", directory) >= (int)sizeof(path))
        fail("timing summary path too long");
    FILE *out = fopen(path, "w");
    if (!out || fprintf(out, "stage,max_rank_s\n") < 0)
        fail("cannot open timing summary");
    for (int i = 0; i < STAGE_COUNT; ++i)
        if (fprintf(out, "%s,%.9f\n", stages[i].name, maximal[i]) < 0)
            fail("cannot write timing summary");
    if (fclose(out))
        fail("cannot close timing summary");
}

// VALIDATION：正式循环结束后核对抽取，rank 0 用全局 CSR 独立重算 80 轮。
static void validate_flow(FlowRun *run, const char *directory) {
    if (run->cpu == 0) {
        subd_verify(&run->subd);
        dense_validate(run->dense_run, run->dense, run->rows, run->row_lo, run->shard, run->comm);
    }
    run_full_validation(&run->layout, &run->validation, run->rank, directory, run->info,
                        run->has_input ? &run->input : NULL);
    MPI_Barrier(MPI_COMM_WORLD);
    if (run->rank == 0)
        printf("Validation passed: %d rounds of sparse recurrence, DDR extraction and final D.\n",
               run->layout.rounds);
}

// 释放本 rank 拥有的缓冲；CPU0 的 state 由 halo 释放。
static void release_flow(FlowRun *run) {
    const Layout *l = &run->layout;
    if (run->cpu == 0) {
        dense_release(run->dense_run);
        subd_release(&run->subd);
        release(run->dense, (size_t)2 * l->rounds * run->rows, sizeof(float));
        release(run->beta, run->rows, sizeof(float));
        release(run->f, l->f_size, sizeof(float));
    } else {
        release(run->b, (size_t)4 * l->rounds * run->b_width, sizeof(float));
        release(run->scratch, run->slots, sizeof(float));
        release(run->state, run->owned, sizeof(float));
        if (run->initial_tv1_off_s)
            release(run->initial_tv1_off_s, run->slots, sizeof(float));
    }
    release(run->alpha_buffer, run->alpha_capacity, sizeof(float));
    release(run->reduced, run->reduce_count, sizeof(float));
    release(run->partial, run->reduce_count, sizeof(float));
    release_halo(&run->halo);
    for (int id = 0; id < MATRIX_COUNT; ++id) {
        if (run->local[id].ptr) {
            const int rows = id == M1S ? run->slots : id >= M2 ? run->rows : matrix_rows(l, id);
            release_csr_rows(&run->local[id], rows);
        }
    }
    free(run->validation.snapshots);
    unmap_input(&run->input.mapping);
    free(run->generated_s);
    MPI_Comm_free(&run->comm);
}

// 客户入口从 setup 顺序读到正式墙钟、可选诊断和资源释放。
void full_flow(FlowMode mode, const char *directory, const char *input_directory) {
    FlowRun run = {0};

    const int timing = mode == FLOW_TIMING;
    const double setup_begin = timing ? monotonic_seconds() : 0;
    setup_flow(&run, mode, directory, input_directory);
    // 所有 rank 都完成 setup 后才启动预热和客户墙钟。
    MPI_Barrier(MPI_COMM_WORLD);
    const double setup_end = monotonic_seconds();
    if (run.cpu == 0) {
        subd_warm_up(&run.subd);
        dense_warm_up();
    }
    warm_up_phase0(&run);
    const double warmup_end = timing ? monotonic_seconds() : 0;
    const JobTime time = time_job(&run, mode, setup_end);
    stop_progress(&run.progress);

    double output_s = 0;
    if (run.rank == 0) {
        const double output_begin = timing ? monotonic_seconds() : 0;
        dense_write_output(run.dense_run, directory);
        if (timing)
            output_s = monotonic_seconds() - output_begin;
    }
    write_wall_result(&run, directory, time);
    if (timing) {
        write_stage_result(&run, directory, time);
        write_timing_summary(&run, directory, time, setup_end - setup_begin, warmup_end - setup_end,
                             output_s);
    }
    if (mode == FLOW_VALIDATE)
        validate_flow(&run, directory);
    release_flow(&run);
    if (run.info && fclose(run.info))
        fail("cannot close rank validation log");
}
