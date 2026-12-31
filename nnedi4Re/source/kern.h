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
/* The float kernels, included once per instruction set. VW is the vector width in floats (4 or 8). Sums over a
   window are always kept in 8 lanes (LH vectors) and added in the same order, so the width does not change a result. */
#define PASTE2(a, b) a##b
#define PASTE(a, b) PASTE2(a, b)
#define VF PASTE(v, VW)
#define VFU PASTE(VF, u)
#define VI PASTE(vi, VW)
#define LH (8 / VW)
#define FN static TARGET
/* a += b * c. Written out where it is fused: whether GCC fuses a plain sum depends on its tuning */
#ifdef FUSED
#define MAC(a, b, c) a = (VF)_mm256_fmadd_ps((__m256)(b), (__m256)(c), (__m256)(a))
#else
#define MAC(a, b, c) a += (b) * (c)
#endif
#define FNI static inline __attribute__((always_inline)) TARGET

FNI VF SUFFIX(ell)(VF x)
{
    VI sign = (VI)x & (int)0x80000000; VF a = (VF)((VI)x ^ sign);
    return x / (a + 1.f);
}
FNI float SUFFIX(sum8)(const VF *a)
{
#if VW == 8
    return hsum(a[0]);
#else
    VF s = a[0] + a[1];
    return (s[0] + s[1]) + (s[2] + s[3]);
#endif
}
/* r[k] = sum8 of accumulator k, for 4 accumulators */
FNI void SUFFIX(sum8x4)(VF (*a)[LH], float *r)
{
#ifdef NN_X86
    __m128 t[4];
    for (int k = 0; k < 4; k++)
#if VW == 8
        t[k] = _mm_add_ps(_mm256_castps256_ps128((__m256)a[k][0]), _mm256_extractf128_ps((__m256)a[k][0], 1));
#else
        t[k] = (__m128)(a[k][0] + a[k][1]);
#endif
    _MM_TRANSPOSE4_PS(t[0], t[1], t[2], t[3]);
    _mm_storeu_ps(r, _mm_add_ps(_mm_add_ps(t[0], t[1]), _mm_add_ps(t[2], t[3])));
#else
    for (int k = 0; k < 4; k++) r[k] = SUFFIX(sum8)(a[k]);
#endif
}
/* r[o] = dot(x, w[o]) for o<n; len and n are multiples of 8 */
FN void SUFFIX(dots)(const float *x, const float *w, int n, int len, float *r)
{
    for (int o = 0; o < n; o += DOTS, w += DOTS * len) {
        VF a[DOTS][LH];
        for (int k = 0; k < DOTS; k++) for (int h = 0; h < LH; h++) a[k][h] = (VF){0};
        for (int i = 0; i < len; i += 8)
            for (int h = 0; h < LH; h++) {
                VF v = *(const VFU *)(x + i + h * VW);
                for (int k = 0; k < DOTS; k++) MAC(a[k][h], v, *(const VFU *)(w + k * len + i + h * VW));
            }
        for (int k = 0; k < DOTS; k += 4) SUFFIX(sum8x4)(a + k, r + o + k);
    }
}
/* nnedi4 prescreener, one output row: four field rows -> C maps (conv1 4x5) */
FN void SUFFIX(ps1)(const float *const rows[4], int w, const float *wt, const float *bias, float *out, int stride)
{
    for (int c = 0; c < PSC; c += 4)
        for (int x = 0; x < w; x += VW) {
            VF acc[4];
            for (int k = 0; k < 4; k++) acc[k] = (VF){0} + bias[c + k];
            for (int y = 0; y < 4; y++)
                for (int t = 0; t < 5; t++) {
                    VF v = *(const VFU *)(rows[y] + x + t - 2) * (1.f / 255.f);
                    for (int k = 0; k < 4; k++) MAC(acc[k], v, (VF){0} + wt[(c + k) * 20 + y * 5 + t]);
                }
            for (int k = 0; k < 4; k++) *(VFU *)(out + (c + k) * stride + x) = SUFFIX(ell)(acc[k] * 4.f);
        }
}
/* conv2 1x5 (C->C) followed by conv3 1x1 (C->1) */
FN void SUFFIX(ps2)(const float *in, int stride, int w, const float *w2, const float *b2,
                    const float *w3, float b3, float *out)
{
    for (int x = 0; x < w; x += VW) {
        VF res = (VF){0} + b3;
        for (int c = 0; c < PSC; c += 4) {
            VF acc[4];
            for (int k = 0; k < 4; k++) acc[k] = (VF){0} + b2[c + k];
            for (int i = 0; i < PSC; i++)
                for (int t = 0; t < 5; t++) {
                    VF v = *(const VFU *)(in + i * stride + x + t - 2);
                    for (int k = 0; k < 4; k++) MAC(acc[k], v, (VF){0} + w2[((c + k) * PSC + i) * 5 + t]);
                }
            for (int k = 0; k < 4; k++) MAC(res, SUFFIX(ell)(acc[k]), (VF){0} + w3[c + k]);
        }
        *(VFU *)(out + x) = res;
    }
}
FNI VF SUFFIX(expv)(VF x)   /* x <= 0 */
{
    VI lo = x < -80.f; x = (VF)(((VI)x & ~lo) | ((VI)((VF){0} - 80.f) & lo));
    VF y = x * 1.44269504f;
    VI i = __builtin_convertvector(y, VI);            /* truncates toward zero */
    i += (VI)(__builtin_convertvector(i, VF) > y);     /* -> floor */
    VF f = y - __builtin_convertvector(i, VF);
    VF p = f * 0.0018775767f + 0.0089893397f;
    p = p * f + 0.055826318f; p = p * f + 0.24015361f; p = p * f + 0.69315308f; p = p * f + 0.99999994f;
    return (VF)((VI)p + (i << 23));
}
/* one hard pixel: top points at the upper-left sample of the window in the float field */
FN float SUFFIX(predict)(const float *top, int stride, int xd, int yd, int plen, const float *wt, int n, int avx512)
{
    float in[296] __attribute__((aligned(32)));
    float r[512] __attribute__((aligned(32)));
    int len = xd * yd;
    VF sum[LH] = {{0}}, sq[LH] = {{0}};
    for (int y = 0; y < yd; y++)
        for (int x = 0; x < xd; x += 8)
            for (int h = 0; h < LH; h++) {
                VF v = *(const VFU *)(top + y * stride + x + h * VW);
                *(VF *)(in + y * xd + x + h * VW) = v; sum[h] += v; MAC(sq[h], v, v);
            }
    float mean = SUFFIX(sum8)(sum) / len, var = SUFFIX(sum8)(sq) / len - mean * mean, sd = 0, inv = 0;
    if (var > 1e-3f) { sd = sqrtf(var); inv = 1.f / sd; }
    for (int i = len; i < plen; i++) in[i] = 0;
#ifdef HAVE_AVX512
    if (avx512 && !(plen & 15)) dots_avx512(in, wt, 2 * n, plen, r); else
#endif
    SUFFIX(dots)(in, wt, 2 * n, plen, r);
    (void)avx512;
    const float *bias = wt + (size_t)2 * n * plen;
    VF mx = (VF){0} - 1e30f;
    for (int i = 0; i < n; i += VW) {
        VF a = *(VF *)(r + i) * inv + *(const VFU *)(bias + i);
        *(VF *)(r + i) = a;
        VI gt = a > mx; mx = (VF)(((VI)a & gt) | ((VI)mx & ~gt));
    }
    float top1 = mx[0]; for (int i = 1; i < VW; i++) top1 = mx[i] > top1 ? mx[i] : top1;
    VF ws[LH] = {{0}}, vs[LH] = {{0}};
    for (int i = 0; i < n; i += 8)
        for (int h = 0; h < LH; h++) {
            const float *p = r + i + h * VW;
            VF e = SUFFIX(expv)(*(const VF *)p - top1);
            VF v = *(const VF *)(p + n) * inv + *(const VFU *)(bias + n + i + h * VW);
            ws[h] += e; MAC(vs[h], e, SUFFIX(ell)(v));
        }
    return mean + 5.f * SUFFIX(sum8)(vs) / SUFFIX(sum8)(ws) * sd;
}
#undef VF
#undef VFU
#undef VI
#undef LH
#undef VW
#undef DOTS
#undef FN
#undef FNI
#undef MAC
