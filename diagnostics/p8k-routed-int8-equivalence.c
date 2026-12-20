// p8k-routed-int8-equivalence.c — Production routed INT8 coop-mat GPU equivalence harness.
// Dispatches build/qwen4_routed_int8_coop.spv (wave32) on packed GSQ-RCO/Swift IQ2/IQ3 blocks
// (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S) and validates against an independent CPU
// quantization reference (not DP4A) across:
//   - Single-matrix FP32 projection (second_format = 0)
//   - Paired gate/up + SwiGLU + Q8 projection (second_format = first_format)
//   - Active job counts covering partial and full 16-job tiles (1,15,16,17,31,32,33,63,64)
//   - Multiple K32 blocks (blocks = 2, 4) and multiple 64-row output tiles (rows = 64, 128)
//   - Out-of-bounds sentinel preservation for inactive slots
//
// Usage:
//   p8k-routed-int8-equivalence <qwen4_routed_int8_coop.spv>
//   p8k-routed-int8-equivalence --self-test-cpu
#include <vulkan/vulkan.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    G_IQ2XXS = 16u,
    G_IQ2XS  = 17u,
    G_IQ3XXS = 18u,
    G_IQ3S   = 21u,
    G_IQ2S   = 22u,
    FMT_IQ2XXS = 32u + G_IQ2XXS,
    FMT_IQ2XS  = 32u + G_IQ2XS,
    FMT_IQ3XXS = 32u + G_IQ3XXS,
    FMT_IQ3S   = 32u + G_IQ3S,
    FMT_IQ2S   = 32u + G_IQ2S,
    IQ2XXS_TABLE_OFFSET = 0u,
    IQ3S_TABLE_OFFSET   = 512u,
    IQ3XXS_TABLE_OFFSET = 1024u,
    IQ2S_TABLE_OFFSET   = 1280u,
    IQ2XS_TABLE_OFFSET  = 3328u,
    TABLES_WORDS        = 4352u
};

typedef struct {
    uint32_t x, qx, outvec, cols, a, b, residual, inv;
    uint32_t tables, rows, ids, first_stride, second_stride, slot_input, used, order;
} PushParams;

static void die(const char *msg) {
    fprintf(stderr, "FAIL: %s\n", msg);
    exit(2);
}

static void vk_check(VkResult r, const char *what) {
    if (r != VK_SUCCESS) {
        fprintf(stderr, "VkResult %d: %s\n", (int)r, what);
        exit(2);
    }
}

static void *xmalloc(size_t n) {
    void *p = malloc(n ? n : 1u);
    if (!p) die("out of memory");
    return p;
}

static void *xcalloc(size_t count, size_t size) {
    void *p = calloc(count ? count : 1u, size ? size : 1u);
    if (!p) die("out of memory");
    return p;
}

static uint32_t rng_state = 0xC17A0497u;
static uint32_t xrand(void) {
    uint32_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    rng_state = x;
    return x;
}

static uint32_t f32_to_u32(float v) {
    uint32_t u = 0;
    memcpy(&u, &v, sizeof(u));
    return u;
}

static float u32_to_f32(uint32_t u) {
    float v = 0.0f;
    memcpy(&v, &u, sizeof(v));
    return v;
}

static float fp16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp  = (h >> 10) & 31u;
    uint32_t mant = h & 1023u;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            exp = 1;
            while ((mant & 1024u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 1023u;
            out = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | (255u << 23) | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return u32_to_f32(out);
}

static uint16_t f32_to_fp16_simple(float v) {
    uint32_t u = f32_to_u32(v);
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = (int32_t)((u >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = (u >> 13) & 0x3ffu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7c00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | mant);
}

static int32_t round_even_i32(float x) {
    double r = nearbyint((double)x);
    return (int32_t)r;
}

static int is_iq3(uint32_t fmt_g) {
    return fmt_g == G_IQ3XXS || fmt_g == G_IQ3S;
}

static int is_split_k16(uint32_t fmt_g) {
    return fmt_g == G_IQ2XS || fmt_g == G_IQ2S;
}

// Populate deterministic IQ2/IQ3 tables spanning the exact signed-INT8-representable
// value domains of ggml's iq2xxs/iq2xs/iq2s ([8..43], strictly nonzero), iq3s ([1..15]), and iq3xxs ([4..62]).
static void fill_iq_tables(uint32_t *arena, uint32_t tables_base) {
    memset(arena + tables_base, 0, TABLES_WORDS * sizeof(uint32_t));
    for (uint32_t i = 0; i < 256u; i++) {
        for (uint32_t w = 0; w < 2u; w++) {
            uint32_t word = 0;
            for (uint32_t b = 0; b < 4u; b++) {
                uint32_t val = 8u + ((i * 5u + w * 13u + b * 7u) % 36u); // [8..43]
                word |= (val & 255u) << (8u * b);
            }
            arena[tables_base + IQ2XXS_TABLE_OFFSET + 2u * i + w] = word;
        }
    }
    for (uint32_t i = 0; i < 512u; i++) {
        uint32_t word = 0;
        for (uint32_t b = 0; b < 4u; b++) {
            uint32_t val = 1u + 2u * (((i * 7u + b * 3u + 1u) & 7u)); // [1..15]
            word |= (val & 255u) << (8u * b);
        }
        arena[tables_base + IQ3S_TABLE_OFFSET + i] = word;
    }
    for (uint32_t i = 0; i < 256u; i++) {
        uint32_t word = 0;
        for (uint32_t b = 0; b < 4u; b++) {
            uint32_t val = 4u + 2u * (((i * 11u + b * 5u) % 30u)); // [4..62]
            word |= (val & 255u) << (8u * b);
        }
        arena[tables_base + IQ3XXS_TABLE_OFFSET + i] = word;
    }
    for (uint32_t i = 0; i < 1024u; i++) {
        for (uint32_t w = 0; w < 2u; w++) {
            uint32_t word = 0;
            for (uint32_t b = 0; b < 4u; b++) {
                uint32_t val = 8u + ((i * 3u + w * 17u + b * 11u) % 36u); // [8..43]
                word |= (val & 255u) << (8u * b);
            }
            arena[tables_base + IQ2S_TABLE_OFFSET + 2u * i + w] = word;
        }
    }
    for (uint32_t i = 0; i < 512u; i++) {
        for (uint32_t w = 0; w < 2u; w++) {
            uint32_t word = 0;
            for (uint32_t b = 0; b < 4u; b++) {
                uint32_t val = 8u + ((i * 9u + w * 7u + b * 5u) % 36u); // [8..43]
                word |= (val & 255u) << (8u * b);
            }
            arena[tables_base + IQ2XS_TABLE_OFFSET + 2u * i + w] = word;
        }
    }
}

static uint32_t weight_tile_words(uint32_t fmt_g) {
    if (fmt_g == G_IQ2XXS) return 66u;
    if (fmt_g == G_IQ2XS)  return 74u;
    if (fmt_g == G_IQ2S)   return 82u;
    if (fmt_g == G_IQ3XXS) return 98u;
    return 110u; // G_IQ3S
}

static uint32_t weight_matrix_words(uint32_t fmt_g, uint32_t rows, uint32_t blocks) {
    uint32_t total_blocks = rows * blocks;
    uint32_t tiles = (total_blocks + 31u) / 32u;
    return tiles * weight_tile_words(fmt_g);
}

static void write_u16_word(uint32_t *arena, uint32_t base_word, uint32_t byte_off, uint16_t val) {
    uint32_t widx = base_word + byte_off / 4u;
    uint32_t shift = 8u * (byte_off % 4u);
    arena[widx] = (arena[widx] & ~(0xffffu << shift)) | ((uint32_t)val << shift);
}

static void write_u8_word(uint32_t *arena, uint32_t base_word, uint32_t byte_off, uint8_t val) {
    uint32_t widx = base_word + byte_off / 4u;
    uint32_t shift = 8u * (byte_off % 4u);
    arena[widx] = (arena[widx] & ~(0xffu << shift)) | ((uint32_t)val << shift);
}

static uint8_t read_u8_word(const uint32_t *arena, uint32_t base_word, uint32_t byte_off) {
    return (uint8_t)((arena[base_word + byte_off / 4u] >> (8u * (byte_off % 4u))) & 0xffu);
}

static uint16_t read_u16_word(const uint32_t *arena, uint32_t base_word, uint32_t byte_off) {
    return (uint16_t)((arena[base_word + byte_off / 4u] >> (8u * (byte_off % 4u))) & 0xffffu);
}

static void fill_packed_iq_matrix(uint32_t *arena, uint32_t base, uint32_t fmt_g,
                                  uint32_t rows, uint32_t blocks) {
    uint32_t size = weight_tile_words(fmt_g);
    uint32_t total_blocks = rows * blocks;
    uint32_t tiles = (total_blocks + 31u) / 32u;
    int three = is_iq3(fmt_g);
    memset(arena + base, 0, (size_t)tiles * size * sizeof(uint32_t));

    for (uint32_t idx = 0; idx < total_blocks; idx++) {
        uint32_t tile = base + (idx / 32u) * size;
        uint32_t lane = idx % 32u;
        uint32_t meta = tile + (three ? 96u : 64u);
        arena[tile + lane] = xrand();
        arena[tile + 32u + lane] = xrand();
        if (three) arena[tile + 64u + lane] = xrand();
        if ((lane % 8u) == 0u) {
            float d = 0.015625f * (float)(1u + (xrand() % 8u));
            write_u16_word(arena, meta, 2u * (lane / 8u), f32_to_fp16_simple(d));
        }
        if (fmt_g == G_IQ3S) {
            write_u8_word(arena, meta, 8u + lane, (uint8_t)(xrand() & 0xffu));
            uint8_t sc = (uint8_t)(xrand() & 15u);
            uint32_t soff = 40u + lane / 2u;
            uint8_t cur = read_u8_word(arena, meta, soff);
            if ((lane & 1u) == 0u) cur = (uint8_t)((cur & 0xf0u) | sc);
            else cur = (uint8_t)((cur & 0x0fu) | (sc << 4));
            write_u8_word(arena, meta, soff, cur);
        } else if (fmt_g == G_IQ2XS) {
            // Distinct low/high 4-bit subblock scales to exercise split K16 scaling.
            uint8_t sc0 = (uint8_t)(xrand() & 15u);
            uint8_t sc1 = (uint8_t)((sc0 + 1u + (xrand() % 14u)) & 15u);
            write_u8_word(arena, meta, 8u + lane, (uint8_t)(sc0 | (sc1 << 4)));
        } else if (fmt_g == G_IQ2S) {
            write_u8_word(arena, meta, 8u + lane, (uint8_t)(xrand() & 0xffu));
            uint8_t sc0 = (uint8_t)(xrand() & 15u);
            uint8_t sc1 = (uint8_t)((sc0 + 1u + (xrand() % 14u)) & 15u);
            write_u8_word(arena, meta, 40u + lane, (uint8_t)(sc0 | (sc1 << 4)));
        }
    }
}

static void fill_q8_activations(uint32_t *arena, uint32_t qx_base, uint32_t num_tokens, uint32_t blocks) {
    for (uint32_t tok = 0; tok < num_tokens; tok++) {
        for (uint32_t kb = 0; kb < blocks; kb++) {
            uint32_t q = qx_base + (tok * blocks + kb) * 10u;
            float scale = 0.01f + 0.005f * (float)(xrand() % 15u);
            arena[q] = f32_to_u32(scale);
            int32_t sum = 0;
            for (uint32_t j = 0; j < 8u; j++) {
                uint32_t packed = 0;
                for (uint32_t i = 0; i < 4u; i++) {
                    int8_t v = (int8_t)((int32_t)(xrand() % 255u) - 127);
                    sum += (int32_t)v;
                    packed |= ((uint32_t)(uint8_t)v) << (8u * i);
                }
                arena[q + 1u + j] = packed;
            }
            arena[q + 9u] = (uint32_t)sum;
        }
    }
}

// Independent CPU decoder for one K32 block of packed IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S.
static void cpu_decode_iq_block(const uint32_t *arena, uint32_t tables_base,
                                uint32_t weight_base, uint32_t fmt_g, uint32_t idx,
                                int8_t out_codes[32], float out_scale[2]) {
    uint32_t size = weight_tile_words(fmt_g);
    int three = is_iq3(fmt_g);
    uint32_t tile = weight_base + (idx / 32u) * size;
    uint32_t lane = idx % 32u;
    uint32_t meta = tile + (three ? 96u : 64u);

    uint32_t lo = arena[tile + lane];
    uint32_t signs = arena[tile + 32u + lane];
    uint32_t hi = three ? arena[tile + 64u + lane] : 0u;
    uint16_t d_half = read_u16_word(arena, meta, 2u * (lane / 8u));
    float d = fp16_to_f32(d_half);

    uint32_t header = (uint32_t)d_half;
    uint32_t table_off = 0;

    if (fmt_g == G_IQ3S || fmt_g == G_IQ2S) {
        uint32_t sc = three ? ((read_u8_word(arena, meta, 40u + lane / 2u) >> (4u * (lane % 2u))) & 15u)
                            : (uint32_t)read_u8_word(arena, meta, 40u + lane);
        uint32_t extra = read_u8_word(arena, meta, 8u + lane);
        header |= (sc << 16) | (extra << 24);
        table_off = tables_base + (three ? IQ3S_TABLE_OFFSET : IQ2S_TABLE_OFFSET);
    } else {
        uint32_t extra = (((signs >> 7) & 0x01010101u) * 0x01020408u) >> 24;
        signs &= 0x7f7f7f7fu;
        uint32_t parity = signs ^ (signs >> 4);
        parity ^= parity >> 2;
        parity ^= parity >> 1;
        signs |= (parity & 0x01010101u) << 7;
        if (fmt_g == G_IQ2XS) {
            extra = (extra | (extra << 2)) & 0x33u;
            extra = (extra | (extra << 1)) & 0x55u;
            header |= (extra << 24) | ((uint32_t)read_u8_word(arena, meta, 8u + lane) << 16);
            table_off = tables_base + IQ2XS_TABLE_OFFSET;
        } else {
            header |= extra * 0x110000u;
            table_off = tables_base + (three ? IQ3XXS_TABLE_OFFSET : IQ2XXS_TABLE_OFFSET);
        }
    }

    uint32_t sc0 = (header >> 16) & 15u;
    uint32_t sc1 = (header >> 20) & 15u;
    if (fmt_g == G_IQ3S) {
        out_scale[0] = out_scale[1] = d * (float)(1u + 2u * sc0);
    } else if (fmt_g == G_IQ3XXS) {
        out_scale[0] = out_scale[1] = d * (0.5f + (float)sc0) * 0.5f;
    } else if (fmt_g == G_IQ2XXS) {
        out_scale[0] = out_scale[1] = d * 0.25f * (0.5f + (float)sc0);
    } else {
        out_scale[0] = d * 0.25f * (0.5f + (float)sc0);
        out_scale[1] = d * 0.25f * (0.5f + (float)sc1);
    }

    for (uint32_t j = 0; j < 4u; j++) {
        uint32_t extra_bits = (header >> (24u + 2u * j)) & 3u;
        uint32_t a = 0, b = 0;
        if (three) {
            uint32_t pair = ((j < 2u ? lo : hi) >> (16u * (j % 2u))) & 65535u;
            a = arena[table_off + (pair & 255u) + ((extra_bits & 1u) << 8)];
            b = arena[table_off + (pair >> 8) + ((extra_bits & 2u) << 7)];
        } else {
            uint32_t code = ((lo >> (8u * j)) & 255u) | (extra_bits << 8);
            a = arena[table_off + 2u * code];
            b = arena[table_off + 2u * code + 1u];
        }
        uint32_t mask = signs >> (8u * j);
        for (uint32_t k = 0; k < 4u; k++) {
            int32_t va = (int32_t)((a >> (8u * k)) & 255u);
            int32_t vb = (int32_t)((b >> (8u * k)) & 255u);
            if ((mask >> k) & 1u) va = -va;
            if ((mask >> (k + 4u)) & 1u) vb = -vb;
            if (va < -128 || va > 127 || vb < -128 || vb > 127)
                die("reconstructed IQ2/IQ3 weight out of signed int8 range");
            out_codes[8u * j + k] = (int8_t)va;
            out_codes[8u * j + 4u + k] = (int8_t)vb;
        }
    }
}

static void cpu_reference_segment(const uint32_t *arena, const PushParams *p,
                                  uint32_t first_fmt, uint32_t second_fmt,
                                  uint32_t seg, uint32_t num_segs,
                                  float *ref_fp32_out, uint32_t *ref_q8_out) {
    uint32_t desc = arena[p->order + seg];
    uint32_t n = desc >> 24;
    if (n == 0) return;
    uint32_t offset = p->order + num_segs + (desc & 0xffffffu);
    uint32_t expert = arena[p->ids + arena[offset]];
    uint32_t blocks = p->cols / 32u;
    uint32_t fmt0 = (first_fmt & 255u) - 32u;
    uint32_t fmt1 = second_fmt ? ((second_fmt & 255u) - 32u) : 0u;
    int split0 = is_split_k16(fmt0);
    int split1 = second_fmt ? is_split_k16(fmt1) : 0;

    float *hvals = second_fmt ? xcalloc((size_t)p->rows * n, sizeof(float)) : NULL;

    for (uint32_t row = 0; row < p->rows; row++) {
        for (uint32_t pos = 0; pos < n; pos++) {
            uint32_t job = arena[offset + pos];
            uint32_t token = p->slot_input ? job : (job / p->used);
            float g_acc = 0.0f;
            float u_acc = 0.0f;

            for (uint32_t kb = 0; kb < blocks; kb++) {
                int8_t wg[32], wu[32], act[32];
                float wsg[2] = {0.0f, 0.0f}, wsu[2] = {0.0f, 0.0f};
                uint32_t tile_idx = row * blocks + kb;
                cpu_decode_iq_block(arena, p->tables, p->a + expert * p->first_stride,
                                    fmt0, tile_idx, wg, wsg);
                if (second_fmt) {
                    cpu_decode_iq_block(arena, p->tables, p->b + expert * p->second_stride,
                                        fmt1, tile_idx, wu, wsu);
                }
                uint32_t q = p->qx + (token * blocks + kb) * 10u;
                float asc = u32_to_f32(arena[q]);
                for (uint32_t j = 0; j < 8u; j++) {
                    uint32_t word = arena[q + 1u + j];
                    for (uint32_t i = 0; i < 4u; i++) {
                        act[4u * j + i] = (int8_t)((word >> (8u * i)) & 0xffu);
                    }
                }
                int32_t dg0 = 0, dg1 = 0, du0 = 0, du1 = 0;
                for (uint32_t k = 0; k < 16u; k++) {
                    dg0 += (int32_t)wg[k] * (int32_t)act[k];
                    if (second_fmt) du0 += (int32_t)wu[k] * (int32_t)act[k];
                }
                for (uint32_t k = 16u; k < 32u; k++) {
                    dg1 += (int32_t)wg[k] * (int32_t)act[k];
                    if (second_fmt) du1 += (int32_t)wu[k] * (int32_t)act[k];
                }
                if (split0) g_acc += (float)dg0 * wsg[0] * asc + (float)dg1 * wsg[1] * asc;
                else g_acc += (float)(dg0 + dg1) * wsg[0] * asc;
                if (second_fmt) {
                    if (split1) u_acc += (float)du0 * wsu[0] * asc + (float)du1 * wsu[1] * asc;
                    else u_acc += (float)(du0 + du1) * wsu[0] * asc;
                }
            }

            if (!second_fmt) {
                ref_fp32_out[job * p->rows + row] = g_acc;
            } else {
                float h = (g_acc / (1.0f + expf(-g_acc))) * u_acc;
                hvals[(size_t)row * n + pos] = h;
            }
        }
    }

    if (second_fmt) {
        for (uint32_t pos = 0; pos < n; pos++) {
            uint32_t job = arena[offset + pos];
            for (uint32_t row_base = 0; row_base < p->rows; row_base += 32u) {
                float m = 0.0f;
                for (uint32_t r = 0; r < 32u; r++) {
                    float v = fabsf(hvals[(size_t)(row_base + r) * n + pos]);
                    if (v > m) m = v;
                }
                float scale = m / 127.0f;
                uint32_t q = ((job * p->rows + row_base) / 32u) * 10u;
                int32_t sum = 0;
                for (uint32_t j = 0; j < 8u; j++) {
                    uint32_t packed = 0;
                    for (uint32_t i = 0; i < 4u; i++) {
                        float val = hvals[(size_t)(row_base + 4u * j + i) * n + pos];
                        int32_t code = (scale == 0.0f) ? 0 : round_even_i32(val / scale);
                        sum += code;
                        packed |= ((uint32_t)code & 255u) << (8u * i);
                    }
                    ref_q8_out[q + 1u + j] = packed;
                }
                ref_q8_out[q] = f32_to_u32(scale);
                ref_q8_out[q + 9u] = (uint32_t)sum;
            }
        }
        free(hvals);
    }
}

static int compare_fp32_tol(const float *got, const float *ref, size_t n,
                            float abs_tol, float rel_tol, float *max_err_out) {
    float max_err = 0.0f;
    for (size_t i = 0; i < n; i++) {
        if (isnan(got[i]) || isnan(ref[i])) {
            if (max_err_out) *max_err_out = NAN;
            return 0;
        }
        float err = fabsf(got[i] - ref[i]);
        if (err > max_err) max_err = err;
        float lim = abs_tol + rel_tol * fabsf(ref[i]);
        if (err > lim) {
            if (max_err_out) *max_err_out = max_err;
            return 0;
        }
    }
    if (max_err_out) *max_err_out = max_err;
    return 1;
}

static int compare_q8_blocks(const uint32_t *got, const uint32_t *ref, size_t num_blocks,
                             uint32_t *max_code_diff_out) {
    uint32_t max_diff = 0;
    for (size_t b = 0; b < num_blocks; b++) {
        size_t q = b * 10u;
        float sg = u32_to_f32(got[q]);
        float sr = u32_to_f32(ref[q]);
        if (isnan(sg) || isnan(sr) || fabsf(sg - sr) > 1e-4f + 1e-3f * fabsf(sr)) return 0;
        int32_t sum_check = 0;
        for (size_t j = 0; j < 8u; j++) {
            uint32_t wg = got[q + 1u + j];
            uint32_t wr = ref[q + 1u + j];
            for (size_t i = 0; i < 4u; i++) {
                int8_t cg = (int8_t)((wg >> (8u * i)) & 0xffu);
                int8_t cr = (int8_t)((wr >> (8u * i)) & 0xffu);
                sum_check += (int32_t)cg;
                uint32_t d = (uint32_t)abs((int)cg - (int)cr);
                if (d > max_diff) max_diff = d;
                if (d > 1u) return 0;
            }
        }
        if ((int32_t)got[q + 9u] != sum_check) return 0;
    }
    if (max_code_diff_out) *max_code_diff_out = max_diff;
    return 1;
}

static int self_test_cpu(void) {
    const uint32_t formats[5] = {FMT_IQ2XXS, FMT_IQ2XS, FMT_IQ2S, FMT_IQ3XXS, FMT_IQ3S};
    for (int f = 0; f < 5; f++) {
        uint32_t fmt = formats[f];
        uint32_t fmt_g = fmt - 32u;
        uint32_t rows = 128u, blocks = 4u, cols = blocks * 32u;
        uint32_t mat_words = weight_matrix_words(fmt_g, rows, blocks);
        uint32_t total_words = TABLES_WORDS + 2u * mat_words + 64u * blocks * 10u + 256u;
        uint32_t *arena = xcalloc(total_words, sizeof(uint32_t));
        PushParams p = {0};
        p.tables = 0;
        p.a = TABLES_WORDS;
        p.b = p.a + mat_words;
        p.qx = p.b + mat_words;
        p.ids = p.qx + 64u * blocks * 10u;
        p.order = p.ids + 64u;
        p.rows = rows;
        p.cols = cols;
        p.first_stride = mat_words;
        p.second_stride = mat_words;
        p.slot_input = 1u;
        p.used = 1u;

        fill_iq_tables(arena, p.tables);
        fill_packed_iq_matrix(arena, p.a, fmt_g, rows, blocks);
        fill_packed_iq_matrix(arena, p.b, fmt_g, rows, blocks);
        fill_q8_activations(arena, p.qx, 64u, blocks);

        const uint32_t job_counts[7] = {1u, 15u, 16u, 17u, 32u, 33u, 64u};
        for (int jc = 0; jc < 7; jc++) {
            uint32_t n = job_counts[jc];
            arena[p.order] = (n << 24) | 0u;
            for (uint32_t i = 0; i < n; i++) {
                arena[p.ids + i] = 0u;
                arena[p.order + 1u + i] = i;
            }
            float *fp32 = xcalloc((size_t)n * rows, sizeof(float));
            cpu_reference_segment(arena, &p, fmt, 0u, 0u, 1u, fp32, NULL);
            float max_err = 0.0f;
            if (!compare_fp32_tol(fp32, fp32, (size_t)n * rows, 1e-4f, 1e-4f, &max_err))
                die("self-test fp32 identity failed");
            float *bad = xmalloc((size_t)n * rows * sizeof(float));
            memcpy(bad, fp32, (size_t)n * rows * sizeof(float));
            bad[0] += 1.0f;
            if (compare_fp32_tol(bad, fp32, (size_t)n * rows, 1e-4f, 1e-4f, &max_err))
                die("self-test fp32 negative check did not catch mismatch");
            free(bad);
            free(fp32);

            size_t qblocks = ((size_t)n * rows) / 32u;
            uint32_t *q8 = xcalloc(qblocks * 10u, sizeof(uint32_t));
            cpu_reference_segment(arena, &p, fmt, fmt, 0u, 1u, NULL, q8);
            uint32_t max_diff = 0;
            if (!compare_q8_blocks(q8, q8, qblocks, &max_diff))
                die("self-test q8 identity failed");
            uint32_t *bad_q8 = xmalloc(qblocks * 10u * sizeof(uint32_t));
            memcpy(bad_q8, q8, qblocks * 10u * sizeof(uint32_t));
            bad_q8[9] ^= 1u;
            if (compare_q8_blocks(bad_q8, q8, qblocks, &max_diff))
                die("self-test q8 negative check did not catch corrupted sum");
            free(bad_q8);
            free(q8);
        }
        free(arena);
    }
    printf("PASS: CPU quantization reference self-test (IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S, single + paired, negative checks)\n");
    return 0;
}

static VkPhysicalDevice g_pdev;

static uint32_t find_mem_type(uint32_t want, uint32_t allowed) {
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(g_pdev, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
        if (((allowed >> i) & 1u) && ((mp.memoryTypes[i].propertyFlags & want) == want)) return i;
    }
    die("no suitable host-visible Vulkan memory type");
    return 0;
}

static uint8_t *read_spv(const char *path, size_t *len_out) {
    FILE *f = fopen(path, "rb");
    if (!f) die("failed to open SPIR-V file");
    if (fseek(f, 0, SEEK_END) != 0) die("fseek failed");
    long n = ftell(f);
    if (n <= 0 || (n % 4) != 0) die("invalid SPIR-V size");
    if (fseek(f, 0, SEEK_SET) != 0) die("rewind failed");
    uint8_t *buf = xmalloc((size_t)n);
    if (fread(buf, 1, (size_t)n, f) != (size_t)n) die("fread failed");
    fclose(f);
    *len_out = (size_t)n;
    return buf;
}

static int run_gpu_case(VkDevice dev, VkQueue queue, uint32_t qfam, VkShaderModule sm,
                        VkDescriptorSetLayout dsl, VkPipelineLayout pl,
                        uint32_t first_fmt, uint32_t second_fmt,
                        uint32_t rows, uint32_t blocks, uint32_t n_jobs, const char *label) {
    uint32_t fmt_g = (first_fmt & 255u) - 32u;
    uint32_t spec_vals[5] = {first_fmt, second_fmt, 0u, 0u, 1u}; /* rdna4_fragments=1 for RX 9070 (gfx1201) */
    VkSpecializationMapEntry entries[5];
    for (uint32_t i = 0; i < 5u; i++) {
        entries[i].constantID = i;
        entries[i].offset = i * sizeof(uint32_t);
        entries[i].size = sizeof(uint32_t);
    }
    VkSpecializationInfo si_spec = {
        .mapEntryCount = 5u, .pMapEntries = entries,
        .dataSize = sizeof(spec_vals), .pData = spec_vals
    };
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo wave32 = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
        .requiredSubgroupSize = 32u
    };
    VkComputePipelineCreateInfo pci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .pNext = &wave32,
            .flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = sm,
            .pName = "main",
            .pSpecializationInfo = &si_spec
        },
        .layout = pl
    };
    VkPipeline pipe = VK_NULL_HANDLE;
    vk_check(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &pci, NULL, &pipe), "create coop pipeline");

    uint32_t num_experts = 2u;
    uint32_t mat_words = weight_matrix_words(fmt_g, rows, blocks);
    uint32_t qx_words = 64u * blocks * 10u;
    uint32_t out_words = (n_jobs + 4u) * rows;
    uint32_t q8_words = ((n_jobs + 4u) * rows / 32u) * 10u;
    uint32_t total_words = TABLES_WORDS + num_experts * 2u * mat_words + qx_words + out_words + q8_words + 256u;
    size_t arena_bytes = (size_t)total_words * sizeof(uint32_t);

    PushParams p = {0};
    p.tables = 0u;
    p.a = TABLES_WORDS;
    p.b = p.a + num_experts * mat_words;
    p.qx = p.b + num_experts * mat_words;
    p.outvec = p.qx + qx_words;
    p.residual = p.outvec + out_words;
    p.ids = p.residual + q8_words;
    p.order = p.ids + 64u;
    p.rows = rows;
    p.cols = blocks * 32u;
    p.first_stride = mat_words;
    p.second_stride = mat_words;
    p.slot_input = 1u;
    p.used = 1u;

    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = arena_bytes,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE
    };
    VkBuffer buf = VK_NULL_HANDLE;
    vk_check(vkCreateBuffer(dev, &bci, NULL, &buf), "create arena buffer");
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(dev, buf, &mr);
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = mr.size,
        .memoryTypeIndex = find_mem_type(
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            mr.memoryTypeBits)
    };
    VkDeviceMemory mem = VK_NULL_HANDLE;
    vk_check(vkAllocateMemory(dev, &mai, NULL, &mem), "alloc arena memory");
    vk_check(vkBindBufferMemory(dev, buf, mem, 0), "bind arena buffer");
    void *mapped = NULL;
    vk_check(vkMapMemory(dev, mem, 0, arena_bytes, 0, &mapped), "map arena");

    uint32_t *arena = (uint32_t *)mapped;
    memset(arena, 0, arena_bytes);
    fill_iq_tables(arena, p.tables);
    for (uint32_t e = 0; e < num_experts; e++) {
        fill_packed_iq_matrix(arena, p.a + e * mat_words, fmt_g, rows, blocks);
        fill_packed_iq_matrix(arena, p.b + e * mat_words, fmt_g, rows, blocks);
    }
    fill_q8_activations(arena, p.qx, 64u, blocks);

    const uint32_t sentinel = 0xDEADBEEFu;
    for (uint32_t i = 0; i < out_words; i++) arena[p.outvec + i] = sentinel;
    for (uint32_t i = 0; i < q8_words; i++) arena[p.residual + i] = sentinel;

    arena[p.order] = (n_jobs << 24) | 0u;
    for (uint32_t i = 0; i < n_jobs; i++) {
        arena[p.ids + i] = 1u;
        arena[p.order + 1u + i] = i;
    }

    VkDescriptorPoolSize dps = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u};
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1u, .poolSizeCount = 1u, .pPoolSizes = &dps
    };
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    vk_check(vkCreateDescriptorPool(dev, &dpci, NULL, &dpool), "create desc pool");
    VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = dpool, .descriptorSetCount = 1u, .pSetLayouts = &dsl
    };
    VkDescriptorSet dset = VK_NULL_HANDLE;
    vk_check(vkAllocateDescriptorSets(dev, &dsai, &dset), "alloc desc set");
    VkDescriptorBufferInfo dbi = {buf, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet wds = {
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = dset, .dstBinding = 0u, .descriptorCount = 1u,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .pBufferInfo = &dbi
    };
    vkUpdateDescriptorSets(dev, 1u, &wds, 0u, NULL);

    VkCommandPoolCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .queueFamilyIndex = qfam
    };
    VkCommandPool cpool = VK_NULL_HANDLE;
    vk_check(vkCreateCommandPool(dev, &cpci, NULL, &cpool), "create cmd pool");
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = cpool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1u
    };
    VkCommandBuffer cb = VK_NULL_HANDLE;
    vk_check(vkAllocateCommandBuffers(dev, &cbai, &cb), "alloc cmd buf");
    VkCommandBufferBeginInfo cbbi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    vk_check(vkBeginCommandBuffer(cb, &cbbi), "begin cmd");
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0u, 1u, &dset, 0u, NULL);
    vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(PushParams), &p);
    vkCmdDispatch(cb, rows / 64u, 1u, 1u);
    vk_check(vkEndCommandBuffer(cb), "end cmd");

    VkSubmitInfo sub = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1u, .pCommandBuffers = &cb
    };
    vk_check(vkQueueSubmit(queue, 1u, &sub, VK_NULL_HANDLE), "submit");
    vk_check(vkQueueWaitIdle(queue), "wait idle");

    int ok = 1;
    if (second_fmt == 0u) {
        size_t active_elems = (size_t)n_jobs * rows;
        float *ref = xcalloc(active_elems, sizeof(float));
        float *got = xmalloc(active_elems * sizeof(float));
        cpu_reference_segment(arena, &p, first_fmt, 0u, 0u, 1u, ref, NULL);
        for (size_t i = 0; i < active_elems; i++) got[i] = u32_to_f32(arena[p.outvec + i]);
        float max_err = 0.0f;
        ok = compare_fp32_tol(got, ref, active_elems, 1e-4f, 1e-4f, &max_err);
        for (size_t i = active_elems; i < out_words; i++) {
            if (arena[p.outvec + i] != sentinel) ok = 0;
        }
        printf("%-36s rows=%-3u blocks=%u n=%-2u  %s  (max_err=%.3e)\n",
               label, rows, blocks, n_jobs, ok ? "PASS" : "FAIL", (double)max_err);
        free(ref);
        free(got);
    } else {
        size_t active_qblocks = ((size_t)n_jobs * rows) / 32u;
        uint32_t *ref = xcalloc(active_qblocks * 10u, sizeof(uint32_t));
        cpu_reference_segment(arena, &p, first_fmt, second_fmt, 0u, 1u, NULL, ref);
        uint32_t max_diff = 0;
        ok = compare_q8_blocks(arena + p.residual, ref, active_qblocks, &max_diff);
        for (size_t i = active_qblocks * 10u; i < q8_words; i++) {
            if (arena[p.residual + i] != sentinel) ok = 0;
        }
        printf("%-36s rows=%-3u blocks=%u n=%-2u  %s  (max_q8_diff=%u)\n",
               label, rows, blocks, n_jobs, ok ? "PASS" : "FAIL", max_diff);
        free(ref);
    }

    vkDestroyCommandPool(dev, cpool, NULL);
    vkDestroyDescriptorPool(dev, dpool, NULL);
    vkUnmapMemory(dev, mem);
    vkDestroyBuffer(dev, buf, NULL);
    vkFreeMemory(dev, mem, NULL);
    vkDestroyPipeline(dev, pipe, NULL);
    return ok;
}

int main(int argc, char **argv) {
    if (argc == 2 && strcmp(argv[1], "--self-test-cpu") == 0) return self_test_cpu();
    if (argc != 2) {
        fprintf(stderr, "usage: %s <build/qwen4_routed_int8_coop.spv>\n       %s --self-test-cpu\n",
                argv[0], argv[0]);
        return 2;
    }

    size_t spv_len = 0;
    uint8_t *spv = read_spv(argv[1], &spv_len);

    VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3};
    VkInstanceCreateInfo ici = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app};
    VkInstance inst = VK_NULL_HANDLE;
    vk_check(vkCreateInstance(&ici, NULL, &inst), "create instance");

    uint32_t nd = 0;
    vk_check(vkEnumeratePhysicalDevices(inst, &nd, NULL), "count devices");
    if (nd == 0) die("no Vulkan physical devices found");
    VkPhysicalDevice *devs = xcalloc(nd, sizeof(*devs));
    vk_check(vkEnumeratePhysicalDevices(inst, &nd, devs), "enum devices");
    VkPhysicalDevice gpu = VK_NULL_HANDLE;
    for (uint32_t i = 0; i < nd; i++) {
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(devs[i], &props);
        if (props.vendorID == 0x1002 && props.deviceID == 0x7550 &&
            props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
            gpu = devs[i];
            printf("device=%s\n", props.deviceName);
            break;
        }
    }
    free(devs);
    if (!gpu) die("RX 9070 (0x7550) not found");
    g_pdev = gpu;

    uint32_t qn = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &qn, NULL);
    if (qn == 0) die("no queue families");
    VkQueueFamilyProperties *qfs = xcalloc(qn, sizeof(*qfs));
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &qn, qfs);
    uint32_t qfam = 0;
    for (uint32_t i = 0; i < qn; i++) {
        if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && !(qfs[qfam].queueFlags & VK_QUEUE_COMPUTE_BIT))
            qfam = i;
    }
    int has_compute = (qfs[qfam].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0;
    free(qfs);
    if (!has_compute) die("no compute queue family");

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = qfam, .queueCount = 1u, .pQueuePriorities = &prio
    };
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR mat = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,
        .cooperativeMatrix = VK_TRUE
    };
    VkPhysicalDeviceVulkan13Features v13 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
        .pNext = &mat,
        .shaderIntegerDotProduct = VK_TRUE,
        .subgroupSizeControl = VK_TRUE
    };
    VkPhysicalDeviceVulkan12Features v12 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .pNext = &v13,
        .shaderInt8 = VK_TRUE,
        .storageBuffer8BitAccess = VK_TRUE
    };
    VkPhysicalDeviceFeatures2 f2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext = &v12
    };
    const char *exts[] = {VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME};
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = &f2,
        .queueCreateInfoCount = 1u, .pQueueCreateInfos = &qci,
        .enabledExtensionCount = 1u, .ppEnabledExtensionNames = exts
    };
    VkDevice dev = VK_NULL_HANDLE;
    vk_check(vkCreateDevice(gpu, &dci, NULL, &dev), "create device");
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, qfam, 0u, &queue);

    VkShaderModuleCreateInfo smci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = spv_len, .pCode = (const uint32_t *)spv
    };
    VkShaderModule sm = VK_NULL_HANDLE;
    vk_check(vkCreateShaderModule(dev, &smci, NULL, &sm), "create shader module");

    VkDescriptorSetLayoutBinding bind = {
        .binding = 0u, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .descriptorCount = 1u, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT
    };
    VkDescriptorSetLayoutCreateInfo dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 1u, .pBindings = &bind
    };
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    vk_check(vkCreateDescriptorSetLayout(dev, &dslci, NULL, &dsl), "create dsl");

    VkPushConstantRange pcr = {
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0u, .size = sizeof(PushParams)
    };
    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1u, .pSetLayouts = &dsl,
        .pushConstantRangeCount = 1u, .pPushConstantRanges = &pcr
    };
    VkPipelineLayout pl = VK_NULL_HANDLE;
    vk_check(vkCreatePipelineLayout(dev, &plci, NULL, &pl), "create pl");

    struct {
        uint32_t fmt0, fmt1, rows, blocks, n;
        const char *label;
    } cases[] = {
        {FMT_IQ2XXS, 0u,          64u, 2u,  1u, "IQ2_XXS single n=1"},
        {FMT_IQ2XXS, 0u,         128u, 4u, 64u, "IQ2_XXS single n=64 2-row-tiles"},
        {FMT_IQ2XXS, FMT_IQ2XXS,  64u, 4u, 17u, "IQ2_XXS paired SwiGLU+Q8 n=17"},
        {FMT_IQ2XXS, FMT_IQ2XXS, 128u, 4u, 64u, "IQ2_XXS paired SwiGLU+Q8 n=64"},
        {FMT_IQ2XS,  0u,          64u, 4u, 15u, "IQ2_XS  single n=15 (split K16)"},
        {FMT_IQ2XS,  FMT_IQ2XS,  128u, 4u, 64u, "IQ2_XS  paired SwiGLU+Q8 n=64"},
        {FMT_IQ2S,   0u,          64u, 4u, 33u, "IQ2_S   single n=33 (split K16)"},
        {FMT_IQ2S,   FMT_IQ2S,   128u, 4u, 64u, "IQ2_S   paired SwiGLU+Q8 n=64"},
        {FMT_IQ3XXS, 0u,          64u, 2u,  1u, "IQ3_XXS single n=1"},
        {FMT_IQ3XXS, 0u,          64u, 4u, 15u, "IQ3_XXS single n=15"},
        {FMT_IQ3XXS, 0u,         128u, 4u, 16u, "IQ3_XXS single n=16 2-row-tiles"},
        {FMT_IQ3XXS, 0u,          64u, 2u, 17u, "IQ3_XXS single n=17"},
        {FMT_IQ3XXS, 0u,          64u, 4u, 32u, "IQ3_XXS single n=32"},
        {FMT_IQ3XXS, 0u,         128u, 4u, 64u, "IQ3_XXS single n=64 2-row-tiles"},
        {FMT_IQ3XXS, FMT_IQ3XXS,  64u, 2u,  1u, "IQ3_XXS paired SwiGLU+Q8 n=1"},
        {FMT_IQ3XXS, FMT_IQ3XXS,  64u, 4u, 17u, "IQ3_XXS paired SwiGLU+Q8 n=17"},
        {FMT_IQ3XXS, FMT_IQ3XXS, 128u, 4u, 63u, "IQ3_XXS paired SwiGLU+Q8 n=63"},
        {FMT_IQ3XXS, FMT_IQ3XXS, 128u, 4u, 64u, "IQ3_XXS paired SwiGLU+Q8 n=64"},
        {FMT_IQ3S,   0u,          64u, 2u,  1u, "IQ3_S   single n=1"},
        {FMT_IQ3S,   0u,          64u, 4u, 31u, "IQ3_S   single n=31"},
        {FMT_IQ3S,   0u,         128u, 4u, 33u, "IQ3_S   single n=33 2-row-tiles"},
        {FMT_IQ3S,   0u,         128u, 4u, 64u, "IQ3_S   single n=64 2-row-tiles"},
        {FMT_IQ3S,   FMT_IQ3S,    64u, 4u, 16u, "IQ3_S   paired SwiGLU+Q8 n=16"},
        {FMT_IQ3S,   FMT_IQ3S,   128u, 4u, 64u, "IQ3_S   paired SwiGLU+Q8 n=64"},
    };

    uint32_t total = (uint32_t)(sizeof(cases) / sizeof(cases[0]));
    int passed = 0;
    for (uint32_t i = 0; i < total; i++) {
        if (run_gpu_case(dev, queue, qfam, sm, dsl, pl,
                         cases[i].fmt0, cases[i].fmt1,
                         cases[i].rows, cases[i].blocks, cases[i].n,
                         cases[i].label)) {
            passed++;
        }
    }
    printf("\nRESULT: %d/%u routed INT8 coop equivalence cases passed\n", passed, total);

    vkDestroyPipelineLayout(dev, pl, NULL);
    vkDestroyDescriptorSetLayout(dev, dsl, NULL);
    vkDestroyShaderModule(dev, sm, NULL);
    vkDestroyDevice(dev, NULL);
    vkDestroyInstance(inst, NULL);
    free(spv);
    return passed == (int)total ? 0 : 1;
}
