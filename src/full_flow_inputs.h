/* 文件输入层负责映射全局数据和 setup 分片。
 * 磁盘 CSR 用 0 基索引，本地 CSR 转为 KML 的 1 基索引后写入 HBM。
 */

// 保存 mmap 的原始地址和长度，供释放完整映射使用。
typedef struct {
    void *data;   // 文件只读映射的起始地址，所有借用指针随 munmap 失效。
    size_t bytes; // 映射长度，单位为字节。
} InputMap;

// 向量和索引都借用 vectors.bin 的映射，作业收尾统一解除映射。
typedef struct {
    InputMap mapping;      // 持有整个 vectors.bin 的只读映射。
    const char *directory; // 借用调用方的输入目录路径，也是查找 CSR 文件的目录。
    const float *f;        // 完整的初始 f。
    const float *tv1;      // 按原始全局行排列的初始 TV1，含 S 外。
    const float *tv2;      // 按原始全局行排列的初始 TV2。
    const float *b;        // 全局 B，按 [轮][四路][全局列] 排列。
    const int *s;          // 从 S 槽到原始全局行号的升序索引。
    const int *mask;       // 按全局 S 槽排列的 TV1 掩码，取值为 0 或 1。
    int tv1_has_off_s;     // S 外的初始 TV1 存在非零项时为 1，只影响首轮。
} FlowInput;

// 磁盘上的全局矩阵视图。切分完成后可释放，局部 CSR 自己持有数组。
typedef struct {
    InputMap mapping; // 持有整个 CSR 文件的只读映射。
    const int *ptr;   // 磁盘 0 基行指针，按原始全局行排列。
    const int *col;   // 磁盘 0 基全局列号，与 val 逐项对齐。
    const float *val; // 磁盘 FP32 非零值，切分时复制到本地 CSR。
    int rows;         // 文件中的原始全局行数。
    int cols;         // 文件中的原始全局列数。
} InputCsr;

static const char *const input_matrix_names[MATRIX_COUNT] = {"nw.csr", "mw.csr", "n1.csr", "n2.csr",
                                                             "m1.csr", "m2.csr", "nf.csr"};

// 文件版和内建版共用同一组正式规模参数。
static Layout formal_layout(const int *s) {
    return (Layout){.rows = SOURCE_ROWS,
                    .slots = ROWS,
                    .f_size = ROWS,
                    .b_size = B_WIDTH,
                    .rounds = ROUNDS,
                    .s = s};
}

static void input_path(char *path, size_t size, const char *dir, const char *name) {
    const int length = snprintf(path, size, "%s/%s", dir, name);
    if (length < 0 || (size_t)length >= size)
        fail("full-flow input path too long");
}

// 文件由各 rank 只读映射，映射到同一文件的进程共用系统页缓存。
static InputMap map_input(const char *dir, const char *name) {
    char path[4096];
    input_path(path, sizeof(path), dir, name);
    int fd = open(path, O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size <= 0) {
        fprintf(stderr, "Invalid full-flow input file: %s\n", path);
        fail("cannot open full-flow input");
    }

    // 预读临时使用系统默认内存策略，让文件缓存走普通内存。
    // 真正用于 SpMV 的局部 CSR 会由 alloc 显式绑定到 HBM。
    int policy;
    unsigned long nodes[1024 / (8 * sizeof(unsigned long))] = {0};
    if (syscall(SYS_get_mempolicy, &policy, nodes, 1024UL, NULL, 0UL) ||
        syscall(SYS_set_mempolicy, MPOL_DEFAULT, NULL, 0UL))
        fail("cannot set input file memory policy");
    void *data = mmap(NULL, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    if (close(fd) || data == MAP_FAILED)
        fail("cannot map full-flow input");
    const long page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0)
        fail("cannot determine page size");
    // 在 setup 预读页面，避免首次读取时的缺页落入正式轮循环。
    const volatile unsigned char *pages = data;
    for (size_t i = 0; i < (size_t)st.st_size; i += (size_t)page_size)
        (void)pages[i];
    const unsigned long *restore = policy == MPOL_DEFAULT || policy == MPOL_LOCAL ? NULL : nodes;
    if (syscall(SYS_set_mempolicy, policy, restore, restore ? 1024UL : 0UL))
        fail("cannot restore rank memory policy");
    return (InputMap){data, (size_t)st.st_size};
}

static void unmap_input(InputMap *map) {
    if (map->data && munmap(map->data, map->bytes))
        fail("cannot unmap full-flow input");
}

// vectors.bin 顺序为 S、S 槽掩码、全长 TV1、TV2、f 和按轮排列的四路 B。
static FlowInput open_flow_input(const char *directory, const Layout *l) {
    _Static_assert(sizeof(int) == 4 && sizeof(float) == 4, "input uses 32-bit arrays");
    FlowInput input = {.directory = directory, .mapping = map_input(directory, "vectors.bin")};
    const size_t expected = 8 + sizeof(float) * ((size_t)2 * l->slots + 2 * l->rows + l->f_size +
                                                 (size_t)4 * l->rounds * l->b_size);
    if (input.mapping.bytes != expected || memcmp(input.mapping.data, "NWBVEC01", 8))
        fail("invalid vectors.bin layout");
    input.s = (const int *)((const char *)input.mapping.data + 8);
    input.mask = input.s + l->slots;
    input.tv1 = (const float *)(input.mask + l->slots);
    input.tv2 = input.tv1 + l->rows;
    input.f = input.tv2 + l->rows;
    input.b = input.f + l->f_size;
    return input;
}

// 检查 S 和掩码，并识别首轮是否需要计算 TV1 的 S 外贡献。
static void validate_input_vectors(const Layout *l, FlowInput *input) {
    int slot = 0;
    for (int row = 0; row < l->rows; ++row) {
        if (!isfinite(input->tv1[row]))
            fail("initial TV1 must contain finite values");
        if (slot < l->slots && input->s[slot] == row) {
            if (input->mask[slot] != 0 && input->mask[slot] != 1)
                fail("input mask must contain 0 or 1");
            ++slot;
        } else if (input->tv1[row] != 0.0f) {
            input->tv1_has_off_s = 1;
        }
    }
    if (slot != l->slots)
        fail("input S must be strictly increasing and inside the global row domain");
}

// N1、N2 和 M1 在文件里保留原始行域，setup 才抽出 S 行。
static int input_matrix_rows(const Layout *l, int id) {
    return id == N1S || id == N2S || id == M1S ? l->rows : matrix_rows(l, id);
}

static int input_matrix_cols(const Layout *l, int id) {
    return id == M1S ? l->rows : matrix_cols(l, id);
}

// 按 CSRBIN02 解析三个连续数组。检查头部形状和长度后才建立视图。
static InputCsr open_input_csr(const char *directory, const Layout *l, int id) {
    InputCsr a = {.mapping = map_input(directory, input_matrix_names[id]),
                  .rows = input_matrix_rows(l, id),
                  .cols = input_matrix_cols(l, id)};
    const void *data = a.mapping.data;
    uint64_t dims[3];
    if (a.mapping.bytes < 32 || memcmp(data, "CSRBIN02", 8))
        fail("invalid CSRBIN02 header");
    memcpy(dims, (const char *)data + 8, sizeof(dims));
    if (dims[0] != (uint64_t)a.rows || dims[1] != (uint64_t)a.cols || dims[2] >= INT_MAX ||
        a.mapping.bytes != 32 + sizeof(int) * ((size_t)a.rows + 1 + 2 * dims[2]))
        fail("invalid CSRBIN02 dimensions or size");
    a.ptr = (const int *)((const char *)data + 32);
    a.col = a.ptr + a.rows + 1;
    a.val = (const float *)(a.col + dims[2]);
    if (a.ptr[0] || a.ptr[a.rows] != (int)dims[2])
        fail("invalid CSRBIN02 row pointer endpoints");
    return a;
}

static int input_column(int col, int lo, int hi, const int *slot_of) {
    if (col < lo || col >= hi)
        return -1;
    return slot_of ? slot_of[col] : col - lo;
}

// row_ids 提供 S 行映射，slot_of 额外筛出 M1 的 S 列。两者为空时按连续区间切分。
static Csr extract_input_csr(const InputCsr *a, int lo, int hi, const int *row_ids, int col_lo,
                             int col_hi, const int *slot_of, int width) {
    int nnz = 0;
    for (int i = lo; i < hi; ++i) {
        const int row = row_ids ? row_ids[i] : i;
        const int begin = a->ptr[row], end = a->ptr[row + 1];
        if (begin < 0 || end < begin || end > a->ptr[a->rows])
            fail("invalid input CSR row pointer");
        for (int k = begin; k < end; ++k) {
            const int col = a->col[k];
            if (col < 0 || col >= a->cols || (k > begin && col <= a->col[k - 1]))
                fail("input CSR rows must have sorted unique in-range columns");
            nnz += input_column(col, col_lo, col_hi, slot_of) >= 0;
        }
    }

    // 第一遍确定容量，第二遍复制保留项并转换索引基。
    Csr result = allocate_csr_rows(hi - lo, col_lo, col_lo + width, nnz);
    int pos = 0;
    for (int i = lo; i < hi; ++i) {
        const int row = row_ids ? row_ids[i] : i;
        for (int k = a->ptr[row]; k < a->ptr[row + 1]; ++k) {
            const int col = input_column(a->col[k], col_lo, col_hi, slot_of);
            if (col >= 0) {
                result.col[pos] = col + INDEX_BASE;
                result.val[pos++] = a->val[k];
            }
        }
        result.ptr[i - lo + 1] = pos + INDEX_BASE;
    }
    return result;
}

// 迭代继续用 M1[S,S]。若首轮 TV1 的 S 外不为零，在释放全局 CSR 前补算各自负责行的贡献。
static Csr cut_m1_input(const Layout *l, const InputCsr *a, int slot_lo, int slot_hi,
                        const float *initial_tv1, float *off_s_product) {
    int *slot_of = malloc((size_t)l->rows * sizeof(*slot_of));
    if (!slot_of)
        fail("cannot allocate M1 S-column map");
    for (int i = 0; i < l->rows; ++i)
        slot_of[i] = -1;
    for (int k = 0; k < l->slots; ++k)
        slot_of[l->s[k]] = k;
    Csr result = extract_input_csr(a, slot_lo, slot_hi, l->s, 0, a->cols, slot_of, l->slots);
    if (off_s_product) {
        for (int slot = slot_lo; slot < slot_hi; ++slot) {
            const int row = l->s[slot];
            double sum = 0;
            for (int k = a->ptr[row]; k < a->ptr[row + 1]; ++k) {
                const int col = a->col[k];
                if (slot_of[col] < 0)
                    sum += (double)a->val[k] * initial_tv1[col];
            }
            off_s_product[slot - slot_lo] = (float)sum;
        }
    }
    free(slot_of);
    return result;
}

static Csr cut_input_matrix(const Layout *l, int id, const InputCsr *a, int row_lo, int row_hi,
                            int col_lo, int col_hi) {
    const int *row_ids = id == N1S || id == N2S ? l->s : NULL;
    return extract_input_csr(a, row_lo, row_hi, row_ids, col_lo, col_hi, NULL, col_hi - col_lo);
}
