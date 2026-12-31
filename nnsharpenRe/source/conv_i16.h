/*
**   nnsharpenRe v1.0 for AviSynth+ / AviSynth 2.6
**
**   Copyright (C) 2026 real.finder
**   Done by real.finder using claude
**   
**   An unofficial re-imagining of nnsharpen, which Kevin Stone (tritical) described
**   but never released. None of his code or weights are used.
**
**   This program is free software; you can redistribute it and/or modify
**   it under the terms of the GNU General Public License as published by
**   the Free Software Foundation; either version 2 of the License, or
**   (at your option) any later version.
**
**   This program is distributed in the hope that it will be useful,
**   but WITHOUT ANY WARRANTY; without even the implied warranty of
**   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
**   GNU General Public License for more details.
**
**   You should have received a copy of the GNU General Public License along
**   with this program; if not, see <https://www.gnu.org/licenses/>.
*/
/* The network in 16-bit integers, for CPUs with AVX-VNNI and no AVX-512 (vpdpwssd does twice the
   multiply-adds of a float FMA; about 1.3x faster on the whole filter. With AVX-512 the float code is as fast,
   and without VNNI there is no gain, so neither uses this).
   Activations are Q9 (+-64) for the enlarging models and Q8 (+-128) for "di", weights Q(shift) with shift chosen per layer so that a 32-bit sum cannot
   overflow. Channels are stored in pairs: [c0,c1, c0,c1, ...] per pixel. */
#include <immintrin.h>
#define ACT_UP 512.f     /* value of 1.0 in an activation: enlarging models */
#define ACT_DI 256.f     /* "di": hard interlaced detail drives its activations much higher */
typedef struct {
    int pairs_in, pairs_out, shift, d;
    int32_t *w;      /* [out channel][input pair][9 taps]: two int16 weights */
    int32_t *bias;   /* per out channel, includes the rounding term */
} ILayer;

static int ilayer_init(ILayer *L, const float *wt, const float *bias, int cin, int cout, int d, float one)
{
    float mx = 1e-9f, sum = 1e-9f;
    for (int o = 0; o < cout; o++) {
        float s = 0;
        for (int i = 0; i < cin * 9; i++) { float a = fabsf(wt[o * cin * 9 + i]); s += a; mx = a > mx ? a : mx; }
        sum = s > sum ? s : sum;
    }
    int sh = 14;
    while (sh > 1 && (mx * (1 << sh) > 32700.f || sum * (1 << sh) > 65000.f)) sh--;
    L->shift = sh; L->d = d; L->pairs_in = (cin + 1) / 2; L->pairs_out = (cout + 1) / 2;
    int no = L->pairs_out * 2;
    L->w = _mm_malloc((size_t)no * L->pairs_in * 9 * 4, 64);
    L->bias = _mm_malloc((size_t)no * 4, 64);
    if (!L->w || !L->bias) return 0;
    for (int o = 0; o < no; o++) {
        L->bias[o] = (o < cout ? (int32_t)lrintf(bias[o] * one * (1 << sh)) : 0) + (1 << (sh - 1));
        for (int p = 0; p < L->pairs_in; p++)
            for (int t = 0; t < 9; t++) {
                int a = o < cout ? (int)lrintf(wt[(o * cin + 2 * p) * 9 + t] * (1 << sh)) : 0;
                int b = o < cout && 2 * p + 1 < cin ? (int)lrintf(wt[(o * cin + 2 * p + 1) * 9 + t] * (1 << sh)) : 0;
                L->w[((size_t)o * L->pairs_in + p) * 9 + t] = (int32_t)((uint32_t)(a & 0xffff) | ((uint32_t)b << 16));
            }
    }
    return 1;
}

/* planes are stride*h pixels of int16 pairs; offsets below are in pixels (4 bytes each) */
#define ITAPS                                                                                   \
    int ys_[3] = { y - L->d < 0 ? 0 : y - L->d, y, y + L->d >= h ? h - 1 : y + L->d };          \
    ptrdiff_t off[9]; for (int t = 0; t < 9; t++) off[t] = (ptrdiff_t)ys_[t / 3] * stride + (t % 3 - 1) * L->d;

/* N output pairs (2N channels) x 2 vectors of pixels */
#define IBODY(N, VEC, V, LOAD, STORE, SET1, DP, SRAI, UNLO, UNHI, PACK, MULHRS, MAX, STEP) {   \
    VEC a0[2 * N], a1[2 * N];                                                                  \
    for (int k = 0; k < 2 * N; k++) a0[k] = a1[k] = SET1(L->bias[2 * p0 + k]);                 \
    for (int i = 0; i < L->pairs_in; i++) {                                                    \
        const int32_t *s = in + (size_t)i * stride * h + x;                                    \
        const int32_t *ww = L->w + ((size_t)2 * p0 * L->pairs_in + i) * 9;                     \
        for (int t = 0; t < 9; t++) {                                                          \
            VEC v0 = LOAD((const void *)(s + off[t])), v1 = LOAD((const void *)(s + off[t] + STEP)); \
            for (int k = 0; k < 2 * N; k++) {                                                  \
                VEC c = SET1(ww[(size_t)k * L->pairs_in * 9 + t]);                             \
                a0[k] = DP(a0[k], v0, c); a1[k] = DP(a1[k], v1, c);                            \
            }                                                                                  \
        }                                                                                      \
    }                                                                                          \
    for (int k = 0; k < N; k++) {                                                              \
        int32_t *o = out + (size_t)(p0 + k) * stride * h + (size_t)y * stride + x;             \
        VEC r0 = PACK(SRAI(UNLO(a0[2 * k], a0[2 * k + 1]), L->shift), SRAI(UNHI(a0[2 * k], a0[2 * k + 1]), L->shift)); \
        VEC r1 = PACK(SRAI(UNLO(a1[2 * k], a1[2 * k + 1]), L->shift), SRAI(UNHI(a1[2 * k], a1[2 * k + 1]), L->shift)); \
        if (leaky) { r0 = MAX(r0, MULHRS(r0, V)); r1 = MAX(r1, MULHRS(r1, V)); }                \
        STORE((void *)o, r0); STORE((void *)(o + STEP), r1);                                   \
    } }

#define BODY_Y(N) IBODY(N, __m256i, tenth, _mm256_loadu_si256, _mm256_storeu_si256, _mm256_set1_epi32,  \
    _mm256_dpwssd_avx_epi32, _mm256_srai_epi32, _mm256_unpacklo_epi32, _mm256_unpackhi_epi32,           \
    _mm256_packs_epi32, _mm256_mulhrs_epi16, _mm256_max_epi16, 8)
__attribute__((target("avx2,avxvnni"), force_align_arg_pointer))
static void iconv_avxvnni(const int32_t *in, int32_t *out, const ILayer *L, int x0, int x1, int y0, int y1,
                          int h, int stride, int leaky)
{
    const __m256i tenth = _mm256_set1_epi16(3277);
    for (int y = y0; y < y1; y++) {
        ITAPS
        for (int x = x0; x < x1; x += 16) {
            int p0 = 0;
            for (; p0 + 3 <= L->pairs_out; p0 += 3) BODY_Y(3)
            for (; p0 < L->pairs_out; p0++) BODY_Y(1)
        }
    }
}

