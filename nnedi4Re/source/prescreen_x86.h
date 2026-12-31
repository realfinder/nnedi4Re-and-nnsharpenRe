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
/* nnedi3's integer prescreeners for several positions at once: one 128-bit lane per position. Same results as the SSE2 kernels.
   The float part is compiled without fused multiply-add, which would round differently. */
#define T_AVX2 __attribute__((target("avx2"), force_align_arg_pointer))
#define LANES(p) _mm256_broadcast_ps((const __m128 *)(p))
T_AVX2 INL __m256 layer_avx2(__m256 v, const float *w)     /* 4 inputs -> 4 outputs, before the bias */
{
    __m256 p = _mm256_add_ps(_mm256_mul_ps(_mm256_permute_ps(v, 0x00), LANES(w)), _mm256_mul_ps(_mm256_permute_ps(v, 0x55), LANES(w + 4)));
    __m256 q = _mm256_add_ps(_mm256_mul_ps(_mm256_permute_ps(v, 0xaa), LANES(w + 8)), _mm256_mul_ps(_mm256_permute_ps(v, 0xff), LANES(w + 12)));
    return _mm256_add_ps(p, q);
}
T_AVX2 INL __m256 elliott_avx2(__m256 v, __m256 abs)
{
    return _mm256_mul_ps(_mm256_rcp_ps(_mm256_add_ps(_mm256_and_ps(v, abs), _mm256_set1_ps(1.f))), v);
}
/* s: the 4 integer sums of 2 positions; writes 8 mask bytes */
T_AVX2 INL void finish_new_avx2(__m256i s, const float *wf, uint8_t *mask)
{
    __m256 v = _mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(s), LANES(wf)), LANES(wf + 4));
    v = elliott_avx2(v, _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff)));
    v = _mm256_add_ps(layer_avx2(v, wf + 8), LANES(wf + 24));
    __m256i m = _mm256_castps_si256(_mm256_cmp_ps(v, _mm256_setzero_ps(), _CMP_LT_OQ));
    __m128i b = _mm_packs_epi32(_mm256_castsi256_si128(m), _mm256_extracti128_si256(m, 1));
    _mm_storel_epi64((__m128i *)mask, _mm_andnot_si128(_mm_packs_epi16(b, b), _mm_set1_epi8(1)));
}
/* 4 accumulators of 4 partial sums per lane -> 4 sums per lane */
T_AVX2 INL __m256i sum4x2_avx2(const __m256i *a)
{
    return _mm256_hadd_epi32(_mm256_hadd_epi32(a[0], a[1]), _mm256_hadd_epi32(a[2], a[3]));
}
T_AVX2 static void prescreen_new_avx2(const uint8_t *r0, int fs, int w, const int16_t *ws, uint8_t *mask)
{
    const __m128i *wi = (const __m128i *)ws;
    const __m256i pick = _mm256_setr_epi8(0, -1, 1, -1, 2, -1, 3, -1, 4, -1, 5, -1, 6, -1, 7, -1,
                                          4, -1, 5, -1, 6, -1, 7, -1, 8, -1, 9, -1, 10, -1, 11, -1);
    for (int x = 0; x < w; x += 8) {
        __m256i a[4];
        for (int j = 0; j < 4; j++) a[j] = _mm256_setzero_si256();
        for (int i = 0; i < 8; i++) {
            const uint8_t *s = r0 + x - 6 + (ptrdiff_t)(i >> 1) * fs + (i & 1) * 8;
            __m256i d = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)s)), pick);
            for (int j = 0; j < 4; j++) a[j] = _mm256_add_epi32(a[j], _mm256_madd_epi16(d, _mm256_broadcastsi128_si256(wi[i * 4 + j])));
        }
        finish_new_avx2(sum4x2_avx2(a), (const float *)(ws + 4 * 64), mask + x);
    }
}
T_AVX2 static void prescreen_old_avx2(const uint8_t *r0, int fs, int w, const int16_t *ws, uint8_t *mask)
{
    const __m128i *wi = (const __m128i *)ws;
    const float *wf = (const float *)(ws + 4 * 48);
    const __m256 abs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256 abs0 = _mm256_castsi256_ps(_mm256_setr_epi32(0, -1, -1, -1, 0, -1, -1, -1));   /* the first neuron is linear */
    for (int x = 0; x < w; x += 2) {
        __m256i r[4], d[6], a[4];
        for (int y = 0; y < 4; y++) {
            const uint8_t *s = r0 + x - 5 + (ptrdiff_t)y * fs;
            r[y] = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)s)), _mm_loadu_si128((const __m128i *)(s + 1)), 1);
        }
        for (int y = 0; y < 2; y++) {      /* two rows of 12 make three blocks of 8 */
            d[3 * y] = r[2 * y];
            d[3 * y + 1] = _mm256_unpacklo_epi32(_mm256_srli_si256(r[2 * y], 8), r[2 * y + 1]);
            d[3 * y + 2] = _mm256_srli_si256(r[2 * y + 1], 4);
        }
        for (int j = 0; j < 4; j++) a[j] = _mm256_setzero_si256();
        for (int i = 0; i < 6; i++) {
            __m256i v = _mm256_unpacklo_epi8(d[i], _mm256_setzero_si256());
            for (int j = 0; j < 4; j++) a[j] = _mm256_add_epi32(a[j], _mm256_madd_epi16(v, _mm256_broadcastsi128_si256(wi[i * 4 + j])));
        }
        __m256 v = _mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(sum4x2_avx2(a)), LANES(wf)), LANES(wf + 4));
        v = elliott_avx2(v, _mm256_and_ps(abs, abs0));
        __m256 u = elliott_avx2(_mm256_add_ps(layer_avx2(v, wf + 8), LANES(wf + 24)), abs);
        u = _mm256_add_ps(_mm256_add_ps(layer_avx2(v, wf + 28), layer_avx2(u, wf + 44)), LANES(wf + 60));
        u = _mm256_max_ps(u, _mm256_permute_ps(u, 0x4e));
        int le = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_permute_ps(u, 0x55), u, _CMP_LE_OQ));
        mask[x] = le & 1; mask[x + 1] = le >> 4 & 1;
    }
}
/* 4 positions; the integer sums in 512 bits, the rest in two halves */
__attribute__((target("avx2"), noinline)) static void finish_new_512(const __m256i *s, const float *wf, uint8_t *mask)
{
    finish_new_avx2(s[0], wf, mask);
    finish_new_avx2(s[1], wf, mask + 8);
}
#define PRESCREEN_512(NAME, TGT, ACC)                                                                      \
    TGT __attribute__((force_align_arg_pointer))                                                           \
    static void NAME(const uint8_t *r0, int fs, int w, const int16_t *ws, uint8_t *mask)                   \
    {                                                                                                      \
        const __m128i *wi = (const __m128i *)ws;                                                           \
        const __m512i base = _mm512_set_epi64(0x0013001200110010, 0x000f000e000d000c, 0x000f000e000d000c, 0x000b000a00090008, \
                                              0x000b000a00090008, 0x0007000600050004, 0x0007000600050004, 0x0003000200010000); \
        const __m512i pick[2] = { base, _mm512_add_epi16(base, _mm512_set1_epi16(8)) };                    \
        for (int x = 0; x < w; x += 16) {                                                                  \
            __m512i a[4];                                                                                  \
            for (int j = 0; j < 4; j++) a[j] = _mm512_setzero_si512();                                     \
            for (int y = 0; y < 4; y++) {                                                                  \
                __m512i s = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i *)(r0 + x - 6 + (ptrdiff_t)y * fs))); \
                for (int i = 0; i < 2; i++) {                                                              \
                    __m512i d = _mm512_permutexvar_epi16(pick[i], s);                                      \
                    for (int j = 0; j < 4; j++) ACC(a[j], d, _mm512_broadcast_i32x4(wi[(y * 2 + i) * 4 + j])); \
                }                                                                                          \
            }                                                                                              \
            __m512i u = _mm512_add_epi32(_mm512_unpacklo_epi32(a[0], a[1]), _mm512_unpackhi_epi32(a[0], a[1])); \
            __m512i v = _mm512_add_epi32(_mm512_unpacklo_epi32(a[2], a[3]), _mm512_unpackhi_epi32(a[2], a[3])); \
            __m256i s[2];                                                                                  \
            _mm512_storeu_si512((void *)s, _mm512_add_epi32(_mm512_unpacklo_epi64(u, v), _mm512_unpackhi_epi64(u, v))); \
            finish_new_512(s, (const float *)(ws + 4 * 64), mask + x);                                     \
        }                                                                                                  \
    }
PRESCREEN_512(prescreen_new_avx512bw, T_BW, ACC_BW)
PRESCREEN_512(prescreen_new_avx512vnni, T_VNNI512, ACC_VNNI)
#undef LANES
