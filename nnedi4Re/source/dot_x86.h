/*
**   nnedi4Re v1.0 for AviSynth+ / AviSynth 2.6
**
**   Copyright (C) 2010-2011 Kevin Stone (tritical) - nnedi3
**   Copyright (C) 2026 real.finder - modifications
**   Done by real.finder using claude
**   
**   An unofficial re-imagining of nnedi4: nnedi3 with a new prescreener and partly
**   retrained predictor weights. Not released or endorsed by tritical.
**   SIMD kernels of nnedi3 by tritical, ports by dubhater.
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
/* Faster forms of the int16 dot product. All give bit-identical results to dot_i16_avx2: only the instructions
   differ. (nnedi3's SSE2 code, used without AVX2, rounds differently: 1-2 levels on about 1 pixel in 100000.) n = number of neurons (a multiple of 16), len = inputs (a multiple of 8). */
typedef void (*dot_fn)(const float *, const float *, float *, const intptr_t, const intptr_t, const float *);
#define INL static inline __attribute__((always_inline))
#define ENTRY(NAME, TGT)                                                                                   \
    TGT __attribute__((force_align_arg_pointer))                                                           \
    static void NAME(const float *d, const float *w, float *v, const intptr_t n, const intptr_t len,       \
                     const float *istd)                                                                    \
    {   /* the two window sizes used for enlarging get fully unrolled loops */                             \
        if (len == 48) NAME##_k(d, w, v, n, 48, istd);                                                     \
        else if (len == 32) NAME##_k(d, w, v, n, 32, istd);                                                \
        else NAME##_k(d, w, v, n, len, istd);                                                              \
    }

/* AVX-VNNI: 8 neurons per pass, vpdpwssd in place of vpmaddwd + vpaddd */
#define T_AVXVNNI __attribute__((target("avx2,fma,avxvnni")))
T_AVXVNNI INL void dot_avxvnni_k(const float *dataf, const float *weightsf, float *vals, const intptr_t n,
                                 const intptr_t len, const float *istd)
{
    const int16_t *data = (const int16_t *)dataf, *w = (const int16_t *)weightsf;
    const float *sc = (const float *)(w + n * len);
    const __m128 inv = _mm_set1_ps(istd[0]);
    for (intptr_t i = 0; i < n; i += 8, w += 8 * len, sc += 16) {
        __m256i a = _mm256_setzero_si256(), b = a, c = a, d = a;
        const int16_t *w1 = w + 4 * len;
        #pragma GCC unroll 6
        for (intptr_t j = 0; j < len; j += 8) {
            __m256i x = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)(data + j)));
            a = _mm256_dpwssd_avx_epi32(a, x, _mm256_loadu_si256((const __m256i *)(w + 4 * j)));
            b = _mm256_dpwssd_avx_epi32(b, x, _mm256_loadu_si256((const __m256i *)(w + 4 * j + 16)));
            c = _mm256_dpwssd_avx_epi32(c, x, _mm256_loadu_si256((const __m256i *)(w1 + 4 * j)));
            d = _mm256_dpwssd_avx_epi32(d, x, _mm256_loadu_si256((const __m256i *)(w1 + 4 * j + 16)));
        }
        __m256i h = _mm256_hadd_epi32(a, b), g = _mm256_hadd_epi32(c, d);
        __m128i s = _mm_hadd_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
        __m128i t = _mm_hadd_epi32(_mm256_castsi256_si128(g), _mm256_extracti128_si256(g, 1));
        __m128 p = _mm_cvtepi32_ps(_mm_shuffle_epi32(s, _MM_SHUFFLE(3, 1, 2, 0)));
        __m128 q = _mm_cvtepi32_ps(_mm_shuffle_epi32(t, _MM_SHUFFLE(3, 1, 2, 0)));
        _mm_storeu_ps(vals + i, _mm_add_ps(_mm_mul_ps(_mm_mul_ps(p, _mm_loadu_ps(sc)), inv), _mm_loadu_ps(sc + 4)));
        _mm_storeu_ps(vals + i + 4, _mm_add_ps(_mm_mul_ps(_mm_mul_ps(q, _mm_loadu_ps(sc + 8)), inv), _mm_loadu_ps(sc + 12)));
    }
}
ENTRY(dot_avxvnni, T_AVXVNNI)

/* AVX-512: 16 neurons per pass, one zmm accumulator per block of 4 neurons */
#define ZMM_KERNEL(NAME, TGT, ACC)                                                                         \
    TGT INL void NAME##_k(const float *dataf, const float *weightsf, float *vals, const intptr_t n,        \
                          const intptr_t len, const float *istd)                                           \
    {                                                                                                      \
        const int16_t *data = (const int16_t *)dataf, *w = (const int16_t *)weightsf;                      \
        const float *sc = (const float *)(w + n * len);                                                    \
        const __m512 inv = _mm512_set1_ps(istd[0]);                                                        \
        const __m512i order = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);     \
        for (intptr_t i = 0; i < n; i += 16, w += 16 * len, sc += 32) {                                    \
            __m512i a = _mm512_setzero_si512(), b = a, c = a, d = a;                                       \
            _Pragma("GCC unroll 6")                                                                        \
            for (intptr_t j = 0; j < len; j += 8) {                                                        \
                __m512i x = _mm512_broadcast_i32x4(_mm_load_si128((const __m128i *)(data + j)));           \
                ACC(a, x, _mm512_loadu_si512((const void *)(w + 4 * j)));                                  \
                ACC(b, x, _mm512_loadu_si512((const void *)(w + 4 * len + 4 * j)));                        \
                ACC(c, x, _mm512_loadu_si512((const void *)(w + 8 * len + 4 * j)));                        \
                ACC(d, x, _mm512_loadu_si512((const void *)(w + 12 * len + 4 * j)));                       \
            }                                                                                              \
            /* each 128-bit lane holds the 4 partial sums of one neuron: transpose and add */              \
            __m512i u = _mm512_add_epi32(_mm512_unpacklo_epi32(a, b), _mm512_unpackhi_epi32(a, b));        \
            __m512i v = _mm512_add_epi32(_mm512_unpacklo_epi32(c, d), _mm512_unpackhi_epi32(c, d));        \
            __m512i s = _mm512_add_epi32(_mm512_unpacklo_epi64(u, v), _mm512_unpackhi_epi64(u, v));        \
            s = _mm512_permutexvar_epi32(order, s);              /* back to neuron order */                \
            __m512 sa = _mm512_castps128_ps512(_mm_loadu_ps(sc));                                          \
            __m512 bi = _mm512_castps128_ps512(_mm_loadu_ps(sc + 4));                                      \
            sa = _mm512_insertf32x4(sa, _mm_loadu_ps(sc + 8), 1);                                          \
            sa = _mm512_insertf32x4(sa, _mm_loadu_ps(sc + 16), 2);                                         \
            sa = _mm512_insertf32x4(sa, _mm_loadu_ps(sc + 24), 3);                                         \
            bi = _mm512_insertf32x4(bi, _mm_loadu_ps(sc + 12), 1);                                         \
            bi = _mm512_insertf32x4(bi, _mm_loadu_ps(sc + 20), 2);                                         \
            bi = _mm512_insertf32x4(bi, _mm_loadu_ps(sc + 28), 3);                                         \
            __m512 r = _mm512_mul_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(s), sa), inv);                       \
            _mm512_storeu_ps(vals + i, _mm512_add_ps(r, bi));                                              \
        }                                                                                                  \
    }                                                                                                      \
    ENTRY(NAME, TGT)
#define ACC_BW(a, x, y) a = _mm512_add_epi32(a, _mm512_madd_epi16(x, y))
#define ACC_VNNI(a, x, y) a = _mm512_dpwssd_epi32(a, x, y)
#define T_BW __attribute__((target("avx512f,avx512bw")))
#define T_VNNI512 __attribute__((target("avx512f,avx512bw,avx512vnni")))
ZMM_KERNEL(dot_avx512bw, T_BW, ACC_BW)
ZMM_KERNEL(dot_avx512vnni, T_VNNI512, ACC_VNNI)

/* best kernel for this CPU; opt: 0 auto, 2 SSE2, 3 AVX2, 4 AVX-VNNI, 5 AVX-512, 6 AVX-512 VNNI
   (the caller has checked that the CPU supports it) */
static dot_fn pick_dot(int avx2, int opt)
{
    if (!avx2 || opt == 2) return nnedi3_dotProd_i16_SSE2;
    if (opt == 3) return dot_i16_avx2;
    int zmm = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw");
    if (opt == 4) return dot_avxvnni;
    if (zmm && __builtin_cpu_supports("avx512vnni") && opt != 5) return dot_avx512vnni;
    if (zmm) return dot_avx512bw;
    if (__builtin_cpu_supports("avxvnni")) return dot_avxvnni;
    return dot_i16_avx2;
}
