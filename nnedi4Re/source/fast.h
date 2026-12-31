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
/* 8-bit path: the SIMD kernels of nnedi3 (tritical; ports by dubhater, GPL) plus an AVX2 dot product.
   pscrn: 0 off, 1 nnedi3 original prescreener, 2..4 nnedi3 new prescreeners, 5 nnedi4 prescreener. */
#include <float.h>
#ifdef NN_X86
#include <emmintrin.h>
#include <immintrin.h>
void nnedi3_byte2word48_SSE2(const uint8_t *, const intptr_t, float *);
void nnedi3_byte2word64_SSE2(const uint8_t *, const intptr_t, float *);
void nnedi3_computeNetwork0_i16_SSE2(const float *, const float *, uint8_t *);
void nnedi3_computeNetwork0new_SSE2(const float *, const float *, uint8_t *);
void nnedi3_extract_m8_i16_SSE2(const uint8_t *, const intptr_t, const intptr_t, const intptr_t, float *, float *);
void nnedi3_dotProd_i16_SSE2(const float *, const float *, float *, const intptr_t, const intptr_t, const float *);
void nnedi3_e0_m16_SSE2(float *, const intptr_t);
void nnedi3_weightedAvgElliottMul5_m16_SSE2(const float *, const intptr_t, float *);

/* nnedi3's kernels behind the signatures of the Kernels struct */
static void prescreen_old_sse2(const uint8_t *r0, int fs, int w, const int16_t *ws, uint8_t *mask)
{
    float input[24] __attribute__((aligned(16)));
    for (int x = 0; x < w; x++) {
        nnedi3_byte2word48_SSE2(r0 + x - 5, fs / 2, input);
        nnedi3_computeNetwork0_i16_SSE2(input, (const float *)ws, mask + x);
    }
}
static void prescreen_new_sse2(const uint8_t *r0, int fs, int w, const int16_t *ws, uint8_t *mask)
{
    float input[32] __attribute__((aligned(16)));
    for (int x = 0; x < w; x += 4) {
        nnedi3_byte2word64_SSE2(r0 + x - 6, fs / 2, input);
        nnedi3_computeNetwork0new_SSE2(input, (const float *)ws, mask + x);
    }
}
static void extract_sse2(const uint8_t *src, int row, int xd, int yd, float *mstd, float *input)
{
    nnedi3_extract_m8_i16_SSE2(src, row / 2, xd, yd, mstd, input);
}
static void combine_sse2(float *t, int n, float *mstd)
{
    nnedi3_e0_m16_SSE2(t, n);
    nnedi3_weightedAvgElliottMul5_m16_SSE2(t, n, mstd);
}

/* same data layout as the SSE2 version: blocks of 4 neurons x 8 int16 weights.
   Two blocks (8 neurons) per pass so that each data load serves four multiply-adds; n is a multiple of 8 */
#define AVX2_FN __attribute__((target("avx2,fma"), force_align_arg_pointer))
AVX2_FN static inline __m128 sum4_avx2(__m256i a, __m256i b)
{
    __m256i h = _mm256_hadd_epi32(a, b);
    __m128i s = _mm_hadd_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
    return _mm_cvtepi32_ps(_mm_shuffle_epi32(s, _MM_SHUFFLE(3, 1, 2, 0)));
}
AVX2_FN static void dot_i16_avx2(const float *dataf, const float *weightsf, float *vals, const intptr_t n, const intptr_t len, const float *istd)
{
    const int16_t *data = (const int16_t *)dataf, *w = (const int16_t *)weightsf;
    const float *sc = (const float *)(w + n * len);
    const __m128 inv = _mm_set1_ps(istd[0]);
    for (intptr_t i = 0; i < n; i += 8, w += 8 * len, sc += 16) {
        __m256i a = _mm256_setzero_si256(), b = a, c = a, d = a;
        const int16_t *w1 = w + 4 * len;
        for (intptr_t j = 0; j < len; j += 8) {
            __m256i x = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)(data + j)));
            a = _mm256_add_epi32(a, _mm256_madd_epi16(x, _mm256_loadu_si256((const __m256i *)(w + 4 * j))));
            b = _mm256_add_epi32(b, _mm256_madd_epi16(x, _mm256_loadu_si256((const __m256i *)(w + 4 * j + 16))));
            c = _mm256_add_epi32(c, _mm256_madd_epi16(x, _mm256_loadu_si256((const __m256i *)(w1 + 4 * j))));
            d = _mm256_add_epi32(d, _mm256_madd_epi16(x, _mm256_loadu_si256((const __m256i *)(w1 + 4 * j + 16))));
        }
        _mm_storeu_ps(vals + i, _mm_add_ps(_mm_mul_ps(_mm_mul_ps(sum4_avx2(a, b), _mm_loadu_ps(sc)), inv), _mm_loadu_ps(sc + 4)));
        _mm_storeu_ps(vals + i + 4, _mm_add_ps(_mm_mul_ps(_mm_mul_ps(sum4_avx2(c, d), _mm_loadu_ps(sc + 8)), inv), _mm_loadu_ps(sc + 12)));
    }
}

/* AVX2 forms of nnedi3's extract_m8_i16, e0_m16 and weightedAvgElliottMul5 */
AVX2_FN static void extract_avx2(const uint8_t *src, int row, int xd, int yd, float *mstd, float *inputf)
{
    int16_t *in = (int16_t *)inputf;
    __m128i sum = _mm_setzero_si128();
    __m256i sq = _mm256_setzero_si256();
    for (int y = 0; y < yd; y++, src += row, in += xd) {
        if (xd == 8) {
            __m128i b = _mm_loadl_epi64((const __m128i *)src), v = _mm_cvtepu8_epi16(b);
            _mm_store_si128((__m128i *)in, v);
            sum = _mm_add_epi32(sum, _mm_sad_epu8(b, _mm_setzero_si128()));
            sq = _mm256_add_epi32(sq, _mm256_zextsi128_si256(_mm_madd_epi16(v, v)));
        } else {
            for (int x = 0; x < xd; x += 16) {
                __m128i b = _mm_loadu_si128((const __m128i *)(src + x));
                __m256i v = _mm256_cvtepu8_epi16(b);
                _mm256_storeu_si256((__m256i *)(in + x), v);
                sum = _mm_add_epi32(sum, _mm_sad_epu8(b, _mm_setzero_si128()));
                sq = _mm256_add_epi32(sq, _mm256_madd_epi16(v, v));
            }
        }
    }
    sum = _mm_add_epi32(sum, _mm_srli_si128(sum, 8));
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(sq), _mm256_extracti128_si256(sq, 1));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
    float inv = 1.f / (float)(xd * yd);
    float mean = (float)_mm_cvtsi128_si32(sum) * inv, var = (float)_mm_cvtsi128_si32(s) * inv - mean * mean;
    mstd[0] = mean; mstd[3] = 0;
    if (var <= FLT_EPSILON) mstd[1] = mstd[2] = 0;
    else { mstd[1] = sqrtf(var); mstd[2] = 1.f / mstd[1]; }
}
/* e0 approximation of exp() and the Elliott-weighted average, n a multiple of 16 */
AVX2_FN static void combine_avx2(float *t, int n, float *mstd)
{
    const __m256 hi = _mm256_set1_ps(80.f), lo = _mm256_set1_ps(-80.f), one = _mm256_set1_ps(1.f),
                 mult = _mm256_set1_ps(12102203.161561486f), bias = _mm256_set1_ps(1064866805.0f),
                 abs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    __m256 ws = _mm256_setzero_ps(), vs = ws;
    for (int i = 0; i < n; i += 8) {
        __m256 e = _mm256_max_ps(_mm256_min_ps(_mm256_loadu_ps(t + i), hi), lo);
        e = _mm256_castsi256_ps(_mm256_cvtps_epi32(_mm256_add_ps(_mm256_mul_ps(e, mult), bias)));
        __m256 v = _mm256_loadu_ps(t + n + i);
        v = _mm256_mul_ps(v, _mm256_rcp_ps(_mm256_add_ps(_mm256_and_ps(v, abs), one)));
        ws = _mm256_add_ps(ws, e);
        vs = _mm256_fmadd_ps(v, e, vs);
    }
    __m128 w4 = _mm_add_ps(_mm256_castps256_ps128(ws), _mm256_extractf128_ps(ws, 1));
    __m128 v4 = _mm_add_ps(_mm256_castps256_ps128(vs), _mm256_extractf128_ps(vs, 1));
    w4 = _mm_add_ps(w4, _mm_movehl_ps(w4, w4)); v4 = _mm_add_ps(v4, _mm_movehl_ps(v4, v4));
    float wsum = _mm_cvtss_f32(_mm_add_ss(w4, _mm_shuffle_ps(w4, w4, 1)));
    float vsum = _mm_cvtss_f32(_mm_add_ss(v4, _mm_shuffle_ps(v4, v4, 1)));
    mstd[3] += wsum > 1e-10f ? vsum * 5.f / wsum * mstd[1] + mstd[0] : mstd[0];
}

#endif /* NN_X86 */

static int roundds(double v)
{
    double r = floor(v + .5);
    return r > 32767 ? 32767 : r < -32768 ? -32768 : (int)r;
}

/* int16 form of the prescreener weights, as nnedi3 builds it */
static void prep_prescreener(int16_t *ws, int pscrn)
{
    if (pscrn >= 2 && pscrn <= 4) {
        const float *bdw = nn4_blob + NEWPS + (4 * 65 + 4 * 5) * (pscrn - 2);
        float *wf = (float *)&ws[4 * 64];
        for (int j = 0; j < 4; j++) {
            double mean = 0, mval = 0;
#define OFF(k) ((((k) >> 3) << 5) + ((j & 3) << 3) + ((k) & 7))
            for (int k = 0; k < 64; k++) mean += bdw[OFF(k)];
            mean /= 64.0;
            for (int k = 0; k < 64; k++) { double v = fabs((bdw[OFF(k)] - mean) / 127.5); mval = v > mval ? v : mval; }
            for (int k = 0; k < 64; k++) ws[OFF(k)] = roundds((bdw[OFF(k)] - mean) / 127.5 * (32767.0 / mval));
#undef OFF
            wf[j] = (float)(mval / 32767.0);
        }
        memcpy(wf + 4, bdw + 4 * 64, (4 * 6) * sizeof(float));
    } else if (pscrn == 1) {
        const float *b = nn4_blob + PS_OLD;
        float *wf = (float *)&ws[4 * 48];
        int16_t rs[4 * 48];
        for (int j = 0; j < 4; j++) {
            double mean = 0, mval = 0;
            for (int k = 0; k < 48; k++) mean += b[j * 48 + k];
            mean /= 48.0;
            for (int k = 0; k < 48; k++) { double v = fabs((b[j * 48 + k] - mean) / 127.5); mval = v > mval ? v : mval; }
            for (int k = 0; k < 48; k++) rs[j * 48 + k] = roundds((b[j * 48 + k] - mean) / 127.5 * (32767.0 / mval));
            wf[j] = (float)(mval / 32767.0);
        }
        for (int j = 0; j < 4; j++)
            for (int k = 0; k < 48; k++) ws[(k >> 3) * 32 + j * 8 + (k & 7)] = rs[j * 48 + k];
        memcpy(wf + 4, b + 4 * 48, 60 * sizeof(float)); /* biases */
        /* shuffle layers 2 and 3 */
        const float *rf = b + 4 * 49;
        float *o = wf + 8;
        for (int j = 0; j < 4; j++)
            for (int k = 0; k < 4; k++) o[k * 4 + j] = rf[j * 4 + k];
        rf += 20; o += 20;
        static const int jt[4] = { 0, 2, 1, 3 };
        for (int j = 0; j < 4; j++) {
            for (int k = 0; k < 8; k++) o[k * 4 + j] = rf[jt[j] * 8 + k];
            o[32 + j] = rf[32 + jt[j]];
        }
    }
}

/* int16 predictor weights for one network (s: mean-removed float rows, then biases) */
static void prep_predictor(int16_t *ws, const float *s, int nns, int asize)
{
    const float *bias = s + (size_t)2 * nns * asize;
    double soft[288] = { 0 }, bmean = 0;
    for (int j = 0; j < nns; j++) {
        for (int k = 0; k < asize; k++) soft[k] += s[j * asize + k];
        bmean += bias[j];
    }
    for (int k = 0; k < asize; k++) soft[k] /= nns;
    bmean /= nns;
    float *wf = (float *)&ws[2 * nns * asize];
    for (int j = 0; j < 2 * nns; j++) {
        double mval = 1e-9;
        for (int k = 0; k < asize; k++) {
            double v = fabs(s[j * asize + k] - (j < nns ? soft[k] : 0));
            mval = v > mval ? v : mval;
        }
        for (int k = 0; k < asize; k++)
            ws[(j >> 2) * asize * 4 + (k >> 3) * 32 + (j & 3) * 8 + (k & 7)] =
                roundds((s[j * asize + k] - (j < nns ? soft[k] : 0)) * (32767.0 / mval));
        wf[(j >> 2) * 8 + (j & 3)] = (float)(mval / 32767.0);
        wf[(j >> 2) * 8 + (j & 3) + 4] = (float)(bias[j] - (j < nns ? bmean : 0));
    }
}
