#include "dense_subd_columns.h"
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static int fail(char *error, size_t capacity, const char *text) {
    if (error && capacity)
        snprintf(error, capacity, "%s", text);
    return -1;
}

int dense_subd_plan_columns(int d_cols, const int *selected, int sub_cols, int ranks,
                            const int *weights, dense_subd_column_plan *plan, char *error,
                            size_t capacity) {
    if (!plan || d_cols <= 0 || d_cols % 8 || sub_cols <= 0 || sub_cols > d_cols || !selected ||
        ranks < 1 || ranks > DENSE_SUBD_MAX_RANKS)
        return fail(error, capacity, "invalid source/selection dimensions or rank count");
    for (int c = 0; c < sub_cols; c++)
        if (selected[c] < 0 || selected[c] >= d_cols || (c && selected[c] <= selected[c - 1]))
            return fail(error, capacity,
                        "selected columns must be strictly ascending and in range");
    memset(plan, 0, sizeof(*plan));
    plan->ranks = ranks;
    int position = 0;
    int groups = d_cols / 8;
    int rate_total = ranks, rate_offset = 0;
    if (weights) {
        rate_total = 0;
        for (int r = 0; r < ranks; ++r) {
            if (weights[r] < 1 || weights[r] > 10000)
                return fail(error, capacity, "source column weights must be in 1..10000");
            rate_total += weights[r];
        }
    }
    for (int r = 0; r < ranks; r++) {
        int begin = (int)((int64_t)rate_offset * groups / rate_total) * 8;
        rate_offset += weights ? weights[r] : 1;
        int end = (int)((int64_t)rate_offset * groups / rate_total) * 8;
        if (begin == end)
            return fail(error, capacity, "source weights leave an empty DDR partition");
        plan->source_begin[r] = begin;
        plan->source_cols[r] = end - begin;
        plan->actual_offset[r] = position;
        while (position < sub_cols && selected[position] < end)
            position++;
        plan->actual_cols[r] = position - plan->actual_offset[r];
    }
    plan->actual_offset[ranks] = position;
    if (position != sub_cols)
        return fail(error, capacity, "selected columns do not cover the requested K range");
    if (error && capacity)
        error[0] = '\0';
    return 0;
}
