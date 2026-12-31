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
/* dilated 3x3 convolution micro-kernels. in/out: planes of stride*h floats; w is a multiple of 32 */
#include <immintrin.h>
#define TAPS(y) \
    int ys_[3] = { y - d < 0 ? 0 : y - d, y, y + d >= h ? h - 1 : y + d }; \
    ptrdiff_t off[9]; for (int t = 0; t < 9; t++) off[t] = (ptrdiff_t)ys_[t / 3] * stride + (t % 3 - 1) * d;

/* one AVX-512 block: N outputs x 32 pixels (2N accumulators) */
#define BODY512(N) { \
    __m512 a0[N], a1[N]; \
    for (int k = 0; k < N; k++) a0[k] = a1[k] = _mm512_set1_ps(bias[o0 + k]); \
    for (int i = 0; i < cin; i++) { \
        const float *p = in + (size_t)i * stride * h + x; \
        const float *ww = wt + ((size_t)o0 * cin + i) * 9; \
        for (int t = 0; t < 9; t++) { \
            __m512 v0 = _mm512_loadu_ps(p + off[t]), v1 = _mm512_loadu_ps(p + off[t] + 16); \
            for (int k = 0; k < N; k++) { \
                __m512 c = _mm512_set1_ps(ww[(size_t)k * cin * 9 + t]); \
                a0[k] = _mm512_fmadd_ps(v0, c, a0[k]); a1[k] = _mm512_fmadd_ps(v1, c, a1[k]); \
            } \
        } \
    } \
    for (int k = 0; k < N; k++) { \
        if (leaky) { a0[k] = _mm512_max_ps(a0[k], _mm512_mul_ps(a0[k], _mm512_set1_ps(.1f))); \
                     a1[k] = _mm512_max_ps(a1[k], _mm512_mul_ps(a1[k], _mm512_set1_ps(.1f))); } \
        float *o = out + (size_t)(o0 + k) * stride * h + (size_t)y * stride + x; \
        _mm512_storeu_ps(o, a0[k]); _mm512_storeu_ps(o + 16, a1[k]); \
    } }

__attribute__((target("avx512f"), force_align_arg_pointer))
static void conv_avx512(const float *in, float *out, int cin, int cout, int x0, int x1, int y0, int y1, int h,
                        int stride, int d, const float *wt, const float *bias, int leaky)
{
    for (int y = y0; y < y1; y++) {
        TAPS(y)
        for (int x = x0; x < x1; x += 32) {
            int o0 = 0;
            for (; o0 + 12 <= cout; o0 += 12) BODY512(12)
            for (; o0 < cout; o0++) BODY512(1)
        }
    }
}

/* AVX2: N outputs x 16 pixels */
#define BODY256(N) { \
    __m256 a0[N], a1[N]; \
    for (int k = 0; k < N; k++) a0[k] = a1[k] = _mm256_set1_ps(bias[o0 + k]); \
    for (int i = 0; i < cin; i++) { \
        const float *p = in + (size_t)i * stride * h + x; \
        const float *ww = wt + ((size_t)o0 * cin + i) * 9; \
        for (int t = 0; t < 9; t++) { \
            __m256 v0 = _mm256_loadu_ps(p + off[t]), v1 = _mm256_loadu_ps(p + off[t] + 8); \
            for (int k = 0; k < N; k++) { \
                __m256 c = _mm256_broadcast_ss(ww + (size_t)k * cin * 9 + t); \
                a0[k] = _mm256_fmadd_ps(v0, c, a0[k]); a1[k] = _mm256_fmadd_ps(v1, c, a1[k]); \
            } \
        } \
    } \
    for (int k = 0; k < N; k++) { \
        if (leaky) { a0[k] = _mm256_max_ps(a0[k], _mm256_mul_ps(a0[k], _mm256_set1_ps(.1f))); \
                     a1[k] = _mm256_max_ps(a1[k], _mm256_mul_ps(a1[k], _mm256_set1_ps(.1f))); } \
        float *o = out + (size_t)(o0 + k) * stride * h + (size_t)y * stride + x; \
        _mm256_storeu_ps(o, a0[k]); _mm256_storeu_ps(o + 8, a1[k]); \
    } }

__attribute__((target("avx2,fma"), force_align_arg_pointer))
static void conv_avx2m(const float *in, float *out, int cin, int cout, int x0, int x1, int y0, int y1, int h,
                        int stride, int d, const float *wt, const float *bias, int leaky)
{
    for (int y = y0; y < y1; y++) {
        TAPS(y)
        for (int x = x0; x < x1; x += 16) {
            int o0 = 0;
            for (; o0 + 6 <= cout; o0 += 6) BODY256(6)
            for (; o0 < cout; o0++) BODY256(1)
        }
    }
}
