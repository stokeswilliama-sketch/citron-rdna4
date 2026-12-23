#ifndef CITRON_GPU_POLICY_H
#define CITRON_GPU_POLICY_H

#include <string.h>

typedef enum {
    CITRON_GPU_OTHER = 0,
    CITRON_GPU_XTX,
    CITRON_GPU_RDNA4_9070
} CitronGpuClass;

static inline CitronGpuClass citron_classify_gpu(unsigned vendor, unsigned device,
                                                  int discrete, const char *name) {
    if (vendor != 0x1002 || !discrete) return CITRON_GPU_OTHER;
    /* Navi 31 IDs are shared: preserve upstream board-name matching. */
    if (strstr(name, "7900 XTX")) return CITRON_GPU_XTX;
    if (device == 0x7550 || device == 0x7590 || strstr(name, "GFX1201") || strstr(name, "GFX1200") || strstr(name, "9070") || strstr(name, "9060"))
        return CITRON_GPU_RDNA4_9070;
    return CITRON_GPU_OTHER;
}

typedef struct {
    unsigned m, n, k, a, b, c, result, scope;
    int saturating;
} CitronMatrixShape;

static inline int citron_matrix_matches(CitronMatrixShape actual, CitronMatrixShape required) {
    return actual.m == required.m && actual.n == required.n && actual.k == required.k &&
           actual.a == required.a && actual.b == required.b && actual.c == required.c &&
           actual.result == required.result && actual.scope == required.scope &&
           actual.saturating == required.saturating;
}

#endif
