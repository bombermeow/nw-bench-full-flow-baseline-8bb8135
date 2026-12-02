#include "full_flow_dense.h"
#include "subd_gather_rows.h"
#include "dense_subd_redistribute.h"

typedef struct {
    int rows, cols;               // DDR 原矩阵的全局尺寸。
    int picked_rows, picked_cols; // 全局选中的行数和列数。
} SubdShape;

typedef struct {
    SubdShape shape;    // 本批全局源尺寸和选取尺寸，三个副本共用。
    int k, source_cols; // 本 rank 的选中列数、DDR 驻留列数。
    int *row_ids;       // 所有选中源行，仍在全局行域（本地 DDR 保留全行）。
    int *col_ids;   // 选中列在本 rank DDR 行内的位置，顺序与 DenseT 抽样一致。
    uint8_t *masks; // CD3 每个 8 列组的选列掩码。
    uint8_t shuffle[256][16], pop[256]; // CD3 NEON 重排表和选中列数。
    int source_begin;            // DDR 分片的首个源全局列，驻留列由此连续编号。
    int *selected;               // 全局 K 槽到原始 DDR 列，保留给坐标参考。
    int *right_rows;             // 全局 K 槽到 DenseT 全局行，第三批为恒等映射。
    dense_subd_column_plan plan; // 归属按源列的 8 元素组切分。
    dense_subd_shared_matrix raw; // 本地 HBM 抽取缓冲，按 [副本][选行][本地 K]。
    dense_subd_gather_buffer gathered; // SDMA 目标按 rank 保留各自的紧凑 FP16 块。
    dense_subd_gather_session session; // setup 注册，预热和正式搬运共用。
    _Float16 *source[DENSE_COPIES]; // 本 rank 拥有的 DDR [全局源行][source_cols]，setup 后只读。
} SubdShard;

// CPU0 各 rank 持有一份，索引和 source/output 均由 subd_release 释放。
typedef struct {
    SubdShard shards[DENSE_BATCHES]; // 三批抽取计划；与 DenseBatch 共享 K 顺序，校验结束前保留。
    const char *input_directory; // 借用环境变量的目录字符串；NULL 表示使用内建 DDR 值。
    pthread_t thread; // 本进程专用抽取线程，不执行 MPI，不使用 OpenMP 计算线程池。
    sem_t start;                // 工作线程等待主线程在正式计时起点发信号。
    int cpu, node, output_node; // 抽取逻辑核、源 DDR NUMA 节点、目标 HBM NUMA 节点。
    double sdma_begin, sdma_end; // 全体递推结束且抽取 join 后，主线程记录传输区间。
    int measure_batches;         // 主线程在 sem_post 前设置，工作线程唤醒后读取。
    double extract_batch_s[DENSE_BATCHES]; // 抽取线程独占，join 后可读。
    double sdma_warmup_s; // 首次搬运使用相同地址，在正式计时外记录。
    double sdma_batch_s[DENSE_BATCHES]; // 正式各批搬运耗时，含组内汇合。
    uint64_t sdma_bytes;                // 本 rank 已由 SDMA 传输的有效字节数。
    double begin, end; // 抽取线程 sem_wait 后起止单调时钟，主线程 join 后读取。
} SubdWork;

static const SubdShape subd_shapes[DENSE_BATCHES] = {
    {70000, 70000, DENSE_CD1_ROWS, 5000},
    {25000, 350000, DENSE_CD2_ROWS, 50000},
    {10000, 1080000, DENSE_OUTPUT_ROWS, SOURCE_ROWS},
};

// 合成抽样使用 Floyd 位图，同一批各 rank 生成相同的升序全局索引。
static void subd_sample(int *ids, int n, int k, unsigned int seed) {
    uint8_t *bits = calloc(((size_t)n + 7) / 8, 1);
    if (!bits)
        fail("cannot allocate dense sampling bitmap");
    for (unsigned int j = n - k; j < (unsigned int)n; ++j) {
        const unsigned int i = rand_r(&seed) % (j + 1);
        const unsigned int chosen = bits[i / 8] & (1u << (i % 8)) ? j : i;
        bits[chosen / 8] |= 1u << (chosen % 8);
    }
    int count = 0;
    for (int i = 0; i < n; ++i)
        if (bits[i / 8] & (1u << (i % 8)))
            ids[count++] = i;
    free(bits);
}

// 外部索引文件以 NWBIDX01 开头。本函数读取一个固定长度的 0 基升序数组。
static int *subd_read_ids(FILE *file, int n, int k, unsigned int seed) {
    int *ids = malloc((size_t)k * sizeof(*ids));
    if (!ids)
        fail("cannot allocate dense sampling indices");
    if (file) {
        if (fread(ids, sizeof(*ids), k, file) != (size_t)k)
            fail("truncated dense-index.bin");
        for (int i = 0; i < k; ++i)
            if (ids[i] < 0 || ids[i] >= n || (i && ids[i - 1] >= ids[i]))
                fail("dense indices must be strictly increasing and in range");
    } else {
        subd_sample(ids, n, k, seed);
    }
    return ids;
}

// 先分配 DDR 匿名页，首次写入前绑定本地 DDR，覆盖启动器的默认 HBM 策略。
static _Float16 *subd_alloc_ddr(size_t bytes, int node) {
    const size_t bits = CHAR_BIT * sizeof(unsigned long);
    unsigned long mask[1024 / (CHAR_BIT * sizeof(unsigned long))] = {0};
    _Float16 *p = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED)
        fail("cannot map subD DDR buffer");
    mask[node / bits] = 1UL << (node % bits);
    if (syscall(SYS_mbind, p, bytes, MPOL_BIND, mask, 1024UL, 0) != 0)
        fail("cannot bind subD source to local DDR");
    // 与独立抽取程序一致，允许内核为连续 DDR 映射使用透明大页。
    (void)madvise(p, bytes, MADV_HUGEPAGE);
    return p;
}

// 从源全局坐标重放 FP16 合成值，三份矩阵使用相邻种子。
static _Float16 subd_value(uint32_t row, uint32_t col, unsigned int copy) {
    uint32_t x = col * 0x9e3779b1u + row * 0x85ebca77u + (0x1234abcdu + copy);
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return (_Float16)((float)(x >> 8) * (1.0f / 16777216.0f));
}

// NWBCOL16 文件以列为单位读取，避免每个 rank 映射并扫描完整矩阵。
static int subd_open_source(const char *directory, int batch, int copy, SubdShape shape) {
    char name[32], path[4096], header[16];
    snprintf(name, sizeof(name), "cd%d-%d.f16", batch + 1, copy + 1);
    input_path(path, sizeof(path), directory, name);
    const int fd = open(path, O_RDONLY);
    struct stat st;
    const size_t bytes = sizeof(header) + (size_t)shape.rows * shape.cols * sizeof(_Float16);
    uint32_t dims[2];
    if (fd < 0 || fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size != (off_t)bytes ||
        read(fd, header, sizeof(header)) != sizeof(header)) {
        fprintf(stderr, "Invalid DDR source: %s\n", path);
        fail("invalid FP16 DDR source size or header");
    }
    memcpy(dims, header + 8, sizeof(dims));
    if (memcmp(header, "NWBCOL16", 8) || dims[0] != (uint32_t)shape.rows ||
        dims[1] != (uint32_t)shape.cols)
        fail("invalid FP16 DDR source header");
    return fd;
}

// pread 不改变文件偏移，允许同一 rank 的 setup 线程各自读取源列。
static int subd_read_column(int fd, int col, int rows, _Float16 *column) {
    const size_t bytes = (size_t)rows * sizeof(*column);
    size_t done = 0;
    while (done < bytes) {
        const off_t at = (off_t)(16 + (size_t)col * bytes + done);
        const ssize_t n = pread(fd, (char *)column + done, bytes - done, at);
        if (n < 0 && errno == EINTR)
            continue;
        if (n <= 0)
            return 1;
        done += (size_t)n;
    }
    return 0;
}

// 每个线程用固定大小的列缓冲，将自己的源列转成 rank 内的行主序。
static void subd_read_source(const SubdShard *s, _Float16 *dst, int fd, int node) {
    enum { BLOCK_COLS = 32 };
    const int rows = s->shape.rows;
    const size_t capacity = (size_t)rows * BLOCK_COLS;
    const size_t bytes = (size_t)omp_get_max_threads() * capacity * sizeof(_Float16);
    _Float16 *scratch = subd_alloc_ddr(bytes, node);
    int failed = 0;
#pragma omp parallel reduction(| : failed)
    {
        _Float16 *block = scratch + (size_t)omp_get_thread_num() * capacity;
#pragma omp for schedule(static)
        for (int lo = 0; lo < s->source_cols; lo += BLOCK_COLS) {
            if (failed)
                continue;
            const int count = s->source_cols - lo < BLOCK_COLS ? s->source_cols - lo : BLOCK_COLS;
            for (int c = 0; c < count; ++c)
                failed |=
                    subd_read_column(fd, s->source_begin + lo + c, rows, block + (size_t)c * rows);
            if (failed)
                continue;
            for (int r = 0; r < rows; ++r)
                for (int c = 0; c < count; ++c)
                    dst[(size_t)r * s->source_cols + lo + c] = block[(size_t)c * rows + r];
        }
    }
    if (munmap(scratch, bytes) || failed)
        fail("cannot load FP16 DDR source columns");
}

// 按新版抽取的源列物理分片确定选中 K 槽，col_ids 则是本地 DDR 行内位置。
static void subd_plan_columns(SubdShard *s, const int *selected, int shard, const int *weights) {
    char error[256];
    if (dense_subd_plan_columns(s->shape.cols, selected, s->shape.picked_cols, GROUP_SIZE, weights,
                                &s->plan, error, sizeof(error)))
        fail(error);
    s->source_begin = s->plan.source_begin[shard];
    s->source_cols = s->plan.source_cols[shard];
    s->k = s->plan.actual_cols[shard];
    s->col_ids = malloc((size_t)(s->k ? s->k : 1) * sizeof(*s->col_ids));
    if (!s->col_ids)
        fail("cannot allocate local subD indices");
    for (int k = 0; k < s->k; ++k)
        s->col_ids[k] = selected[s->plan.actual_offset[shard] + k] - s->source_begin;
}

// 按计划完整加载本 rank 的源列，DDR 本地缓冲使用行主序，行距为 source_cols。
static void subd_load_source(SubdWork *work, SubdShard *s, int batch, FILE *info) {
    const size_t bytes = (size_t)s->shape.rows * s->source_cols * sizeof(_Float16);
    for (int copy = 0; copy < DENSE_COPIES; ++copy) {
        s->source[copy] = subd_alloc_ddr(bytes, work->node);
        if (work->input_directory) {
            const int fd = subd_open_source(work->input_directory, batch, copy, s->shape);
            subd_read_source(s, s->source[copy], fd, work->node);
            if (close(fd))
                fail("cannot close FP16 DDR source");
        } else {
#pragma omp parallel for schedule(static)
            for (int row = 0; row < s->shape.rows; ++row) {
                _Float16 *dst = s->source[copy] + (size_t)row * s->source_cols;
                for (int col = 0; col < s->source_cols; ++col)
                    dst[col] = subd_value(row, s->source_begin + col, copy);
            }
        }
    }
    if (info)
        fprintf(info, "dense_partition batch=%d ddr_cols=%d gemm_k=%d left_rows=%d\n", batch + 1,
                s->source_cols, s->k, s->shape.picked_rows);
}

// 抽取线程等待主线程 sem_post(start)，再顺序处理三批、每批三份 DDR→HBM。
// 每份输出 row-major picked_rows×k，三份上下堆叠；本线程独占写且不调用 MPI。
// begin/end 不含信号量等待；与稀疏递推重叠，主线程 pthread_join 后才允许 GEMM 读取。
static void *subd_run(void *arg) {
    SubdWork *work = arg;
    int status;
    do {
        status = sem_wait(&work->start);
    } while (status != 0 && errno == EINTR);
    if (status != 0)
        return NULL;

    work->begin = monotonic_seconds();
    for (int batch = 0; batch < DENSE_BATCHES; ++batch) {
        const SubdShard *s = &work->shards[batch];
        if (!s->k)
            continue;
        const double begin = work->measure_batches ? monotonic_seconds() : 0;
        for (int copy = 0; copy < DENSE_COPIES; ++copy) {
            _Float16 *dst = (_Float16 *)s->raw.local + (size_t)copy * s->shape.picked_rows * s->k;
            subd_extract_rows(batch, s->source[copy], dst, s->row_ids, s->col_ids,
                              s->shape.picked_rows, s->source_cols, s->k, s->masks, s->shuffle,
                              s->pop);
        }
        if (work->measure_batches)
            work->extract_batch_s[batch] = monotonic_seconds() - begin;
    }
    work->end = monotonic_seconds();
    return NULL;
}

// 可选部署配置依次列出三批各 8 个源列权重；缺省仍均分物理源列。
static int subd_read_weights(int weights[DENSE_BATCHES][GROUP_SIZE]) {
    const char *path = getenv("NWB_SUBD_SOURCE_WEIGHTS");
    if (!path || !*path)
        return 0;
    FILE *file = fopen(path, "r");
    if (!file)
        fail("cannot open subD source weights");
    for (int b = 0; b < DENSE_BATCHES; ++b)
        for (int r = 0; r < GROUP_SIZE; ++r)
            if (fscanf(file, "%d", &weights[b][r]) != 1)
                fail("subD source weights require three groups of eight integers");
    char extra;
    if (fscanf(file, " %c", &extra) != EOF || ferror(file) || fclose(file))
        fail("invalid trailing subD source weights");
    return 1;
}

// setup 依次读取/生成全局索引、建立 K 分片、加载本 rank 全部源列、分配 HBM 左值，最后建线程。
// CPU0 各 rank 解析同一输入，集体分配窗口。batches 借用 work 的索引和 SDMA 输出。
// 返回时源 DDR 已就绪，输出仅完成触页，抽取线程仍等 start；work 必须存活到 join/校验结束。
static void subd_prepare(SubdWork *work, const char *directory, int cpu, int shard, MPI_Comm comm,
                         FILE *info, DenseBatch batches[DENSE_BATCHES]) {
    work->cpu = cpu;
    work->input_directory = directory;
    const char *names[] = {"NWB_DDR_NODE", "NWB_HBM_NODE"};
    int *nodes[] = {&work->node, &work->output_node};
    for (int i = 0; i < 2; ++i) {
        const char *setting = getenv(names[i]);
        char *end;
        const long node = setting ? strtol(setting, &end, 10) : -1;
        if (node < 0 || node >= 1024 || end == setting || *end)
            fail("invalid DDR/HBM NUMA node, use the 920F launch script");
        *nodes[i] = (int)node;
    }
    if (work->node == work->output_node || work->output_node < DENSE_SUBD_HBM_FIRST_NODE ||
        work->output_node >= DENSE_SUBD_NUMA_NODES)
        fail("subD requires a separate SDMA HBM node in 16..31");

    int weights[DENSE_BATCHES][GROUP_SIZE];
    const int has_weights = subd_read_weights(weights);
    FILE *file = NULL;
    if (directory) {
        char path[4096], magic[8];
        input_path(path, sizeof(path), directory, "dense-index.bin");
        file = fopen(path, "rb");
        if (!file || fread(magic, 1, sizeof(magic), file) != sizeof(magic) ||
            memcmp(magic, "NWBIDX01", sizeof(magic)))
            fail("invalid dense-index.bin header");
    }
    for (int batch = 0; batch < DENSE_BATCHES; ++batch) {
        SubdShard *s = &work->shards[batch];
        s->shape = subd_shapes[batch];
        s->row_ids = subd_read_ids(file, s->shape.rows, s->shape.picked_rows, 0x5eed1234u);
        s->selected = subd_read_ids(file, s->shape.cols, s->shape.picked_cols, 0xc0ffee01u);
        s->right_rows =
            batch < 2 ? subd_read_ids(file, SOURCE_ROWS, s->shape.picked_cols, 12345u + 3u * batch)
                      : NULL;
        subd_plan_columns(s, s->selected, shard, has_weights ? weights[batch] : NULL);
        if (batch == DENSE_BATCHES - 1) {
            s->masks = calloc((size_t)(s->source_cols + 7) / 8, 1);
            if (!s->masks)
                fail("cannot allocate subD masks");
            for (int k = 0; k < s->k; ++k) {
                const int c = s->col_ids[k];
                s->masks[c / 8] |= 1u << (c % 8);
            }
            for (int mask = 0; mask < 256; ++mask) {
                int count = 0;
                for (int lane = 0; lane < 8; ++lane)
                    if (mask & (1u << lane)) {
                        s->shuffle[mask][2 * count] = 2 * lane;
                        s->shuffle[mask][2 * count + 1] = 2 * lane + 1;
                        ++count;
                    }
                s->pop[mask] = count;
            }
        }
    }
    if (file && (fgetc(file) != EOF || ferror(file) || fclose(file)))
        fail("invalid dense-index.bin size");

    const char *library = getenv("NWB_SDMA_LIBRARY");
    for (int b = 0; b < DENSE_BATCHES; ++b) {
        // 第三批沿用同事基准的汇聚位置，取 CPU0 组内 rank 3 的 HBM。
        // NUMA 编号从启动器映射取得。前两批继续使用组内 rank 0 的 HBM。
        int gather_node = work->output_node;
        const int gather_root = b == DENSE_BATCHES - 1 ? 3 : 0;
        MPI_Bcast(&gather_node, 1, MPI_INT, gather_root, comm);
        SubdShard *s = &work->shards[b];
        const int rows = DENSE_COPIES * s->shape.picked_rows;
        char error[256];
        subd_load_source(work, s, b, info);
        if (dense_subd_shared_create(comm, rows, s->plan.actual_cols, work->output_node, &s->raw,
                                     error, sizeof(error)) ||
            dense_subd_gather_create(comm, rows, s->shape.picked_cols, gather_node,
                                     s->plan.actual_cols, &s->gathered, error, sizeof(error)) ||
            dense_subd_gather_begin(&s->plan, &s->raw, &s->gathered, library, &s->session, error,
                                    sizeof(error)))
            fail(error);
        batches[b] = (DenseBatch){.k = s->k,
                                  .right_rows = s->right_rows,
                                  .offsets = s->plan.actual_offset,
                                  .left = (const _Float16 *)((const char *)s->gathered.base +
                                                             s->gathered.block_offset[shard])};
    }

    pthread_attr_t attr;
    cpu_set_t cpus;
    CPU_ZERO(&cpus);
    CPU_SET(cpu, &cpus);
    if (sem_init(&work->start, 0, 0) || pthread_attr_init(&attr) ||
        pthread_attr_setaffinity_np(&attr, sizeof(cpus), &cpus) ||
        pthread_create(&work->thread, &attr, subd_run, work))
        fail("cannot create subD worker on its dedicated CPU");
    pthread_attr_destroy(&attr);
}

// CPU0 主线程提交三批 SDMA，逐批等设备完成并同步组内窗口。
static uint64_t subd_copy(SubdWork *work, double batch_s[DENSE_BATCHES]) {
    uint64_t bytes = 0;
    for (int b = 0; b < DENSE_BATCHES; ++b) {
        const double begin = monotonic_seconds();
        SubdShard *s = &work->shards[b];
        size_t transferred;
        char error[256];
        if (dense_subd_gather_copy(&s->raw, &s->gathered, &s->session, &transferred, error,
                                   sizeof(error)))
            fail(error);
        bytes += transferred;
        MPI_Win_sync(s->gathered.window);
        batch_s[b] = monotonic_seconds() - begin;
    }
    return bytes;
}

// 正式起点前用已触页清零的 raw 预热同一组锁页地址和通道。
// 抽取线程仍等 start；预热数据随后由正式抽取和搬运完整覆盖。
static void subd_warm_up(SubdWork *work) {
    double batches[DENSE_BATCHES];
    const double begin = monotonic_seconds();
    subd_copy(work, batches);
    work->sdma_warmup_s = monotonic_seconds() - begin;
}

// 双 CPU 完成递推后，CPU0 等待抽取线程退出，再同步 raw 并提交正式 SDMA。
// subd_copy 返回后 GEMM 才读取 gathered，raw 可以复用。
static void subd_transfer(SubdWork *work) {
    if (pthread_join(work->thread, NULL) || work->end == 0)
        fail("subD worker did not complete");
    for (int b = 0; b < DENSE_BATCHES; ++b)
        MPI_Win_sync(work->shards[b].raw.window);
    MPI_Barrier(work->shards[0].raw.communicator);

    work->sdma_begin = monotonic_seconds();
    work->sdma_bytes = subd_copy(work, work->sdma_batch_s);
    work->sdma_end = monotonic_seconds();
}

// 报告第一个不一致的本地槽位，以及它在源矩阵中的全局行列。
static void subd_bad_value(const char *stage, const SubdShard *s, int batch, int copy,
                           size_t slot) {
    const size_t row = slot / s->k, k = slot % s->k;
    const int global_k = s->plan.actual_offset[s->raw.rank] + (int)k;
    fprintf(stderr, "%s: rank=%d batch=%d copy=%d row=%d col=%d K=%d\n", stage, s->raw.rank,
            batch + 1, copy + 1, s->row_ids[row], s->selected[global_k], global_k);
    fail(stage);
}

// 重新读磁盘上的全局源列；每个 OpenMP 线程独占 DDR 列暂存区。
static size_t subd_verify_file(const SubdShard *s, const _Float16 *raw, int fd, int node) {
    const size_t bytes = (size_t)omp_get_max_threads() * s->shape.rows * sizeof(_Float16);
    _Float16 *scratch = subd_alloc_ddr(bytes, node);
    size_t mismatch = SIZE_MAX;
    int read_failed = 0;
#pragma omp parallel reduction(min : mismatch) reduction(| : read_failed)
    {
        _Float16 *column = scratch + (size_t)omp_get_thread_num() * s->shape.rows;
#pragma omp for schedule(static)
        for (int c = 0; c < s->k; ++c) {
            const int global_col = s->selected[s->plan.actual_offset[s->raw.rank] + c];
            if (subd_read_column(fd, global_col, s->shape.rows, column)) {
                read_failed = 1;
                continue;
            }
            for (int r = 0; r < s->shape.picked_rows; ++r) {
                const size_t slot = (size_t)r * s->k + c;
                if (slot < mismatch &&
                    memcmp(raw + slot, &column[s->row_ids[r]], sizeof(*column)) != 0)
                    mismatch = slot;
            }
        }
    }
    if (munmap(scratch, bytes) || read_failed)
        fail("cannot reread DDR source columns for validation");
    return mismatch;
}

// CPU0 主线程在 join 和 SDMA 结束后校验；raw 和 gathered 均保留到校验结束。
// 先按全局源坐标验证 DDR 抽取，再逐位比较 SDMA 目标块与已验证的 raw。
static void subd_verify(const SubdWork *work) {
    for (int batch = 0; batch < DENSE_BATCHES; ++batch) {
        const SubdShard *s = &work->shards[batch];
        const size_t count = (size_t)s->shape.picked_rows * s->k;
        if (!count)
            continue;
        for (int copy = 0; copy < DENSE_COPIES; ++copy) {
            const _Float16 *raw = (const _Float16 *)s->raw.local + (size_t)copy * count;
            const _Float16 *dst = (const _Float16 *)((const char *)s->gathered.base +
                                                     s->gathered.block_offset[s->raw.rank]) +
                                  (size_t)copy * count;
            size_t mismatch = SIZE_MAX;
            if (work->input_directory) {
                const int fd = subd_open_source(work->input_directory, batch, copy, s->shape);
                mismatch = subd_verify_file(s, raw, fd, work->node);
                if (close(fd))
                    fail("cannot close FP16 DDR source");
            } else {
#pragma omp parallel for schedule(static) reduction(min : mismatch)
                for (int row = 0; row < s->shape.picked_rows; ++row)
                    for (int col = 0; col < s->k; ++col) {
                        const size_t slot = (size_t)row * s->k + col;
                        const int c = s->selected[s->plan.actual_offset[s->raw.rank] + col];
                        const _Float16 expected = subd_value(s->row_ids[row], c, copy);
                        if (slot < mismatch && memcmp(raw + slot, &expected, sizeof(expected)) != 0)
                            mismatch = slot;
                    }
            }
            if (mismatch != SIZE_MAX)
                subd_bad_value("DDR left extraction differs from source coordinates", s, batch,
                               copy, mismatch);
            if (memcmp(raw, dst, count * sizeof(*raw)) != 0)
                for (size_t slot = 0; slot < count; ++slot)
                    if (memcmp(raw + slot, dst + slot, sizeof(*raw)) != 0)
                        subd_bad_value("SDMA gathered block differs from raw extraction", s, batch,
                                       copy, slot);
        }
    }
}

// GEMM 和校验完成后释放 CPU0 本地的 DDR、HBM 和索引。
static void subd_release(SubdWork *work) {
    for (int b = 0; b < DENSE_BATCHES; ++b) {
        SubdShard *s = &work->shards[b];
        const size_t bytes = (size_t)s->shape.rows * s->source_cols * sizeof(_Float16);
        for (int copy = 0; copy < DENSE_COPIES; ++copy)
            if (munmap(s->source[copy], bytes))
                fail("cannot release subD input");
        dense_subd_gather_end(&s->session);
        dense_subd_gather_free(&s->gathered);
        dense_subd_shared_free(&s->raw);
        free(s->row_ids);
        free(s->col_ids);
        free(s->selected);
        free(s->masks);
        free(s->right_rows);
    }
    sem_destroy(&work->start);
}

// 主线程 join 后写同一 rank 的计时：sparse_s 含递推，抽取起止相对 begin，不含 sem_wait。
// job_s 还含 join 等待及稠密阶段；抽取与递推重叠，二者不可相加，文件写出在墙钟外。
static void subd_write_stats(const SubdWork *work, const char *directory, int rank, double begin,
                             double sparse_end, double elapsed) {
    char path[4096];
    if (snprintf(path, sizeof(path), "%s/subd-%02d.csv", directory, rank) >= (int)sizeof(path))
        fail("subD timing path is too long");

    FILE *csv = fopen(path, "w");
    if (!csv)
        fail("cannot open subD timing file");
    if (fprintf(
            csv,
            "rank,cpu,ddr_node,matrices,sparse_s,extract_start_s,extract_end_s,job_s,"
            "output_node,output_memory,sdma_start_s,sdma_end_s,sdma_bytes,"
            "sdma_warmup_s,sdma_batch1_s,sdma_batch2_s,sdma_batch3_s,"
            "extract_s,extract_batch1_s,extract_batch2_s,extract_batch3_s\n"
            "%d,%d,%d,%d,%.9f,%.9f,%.9f,%.9f,%d,%s,%.9f,%.9f,%llu,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f\n",
            rank, work->cpu, work->node, DENSE_BATCHES * DENSE_COPIES, sparse_end - begin,
            work->begin - begin, work->end - begin, elapsed, work->output_node, "hbm",
            work->sdma_begin - begin, work->sdma_end - begin, (unsigned long long)work->sdma_bytes,
            work->sdma_warmup_s, work->sdma_batch_s[0], work->sdma_batch_s[1],
            work->sdma_batch_s[2], work->end - work->begin, work->extract_batch_s[0],
            work->extract_batch_s[1], work->extract_batch_s[2]) < 0 ||
        fclose(csv))
        fail("cannot write subD timing file");
}
