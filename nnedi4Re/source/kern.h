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
/* included once per instruction set */
/* r[o] = dot(x, w[o]) for o<n; len is a multiple of 8 */
static TARGET void SUFFIX(dots)(const float *x, const float *w, int n, int len, float *r)
{
    for (int o = 0; o < n; o += 4, w += 4 * len) {
        v8 a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0};
        for (int i = 0; i < len; i += 8) {
            v8 v = *(const v8u *)(x + i);
            a0 += v * *(const v8u *)(w + i);
            a1 += v * *(const v8u *)(w + len + i);
            a2 += v * *(const v8u *)(w + 2 * len + i);
            a3 += v * *(const v8u *)(w + 3 * len + i);
        }
        r[o] = hsum(a0); r[o + 1] = hsum(a1); r[o + 2] = hsum(a2); r[o + 3] = hsum(a3);
    }
}
/* nnedi4 prescreener, one output row: four field rows -> C maps (conv1 4x5) */
static TARGET void SUFFIX(ps1)(const float *const rows[4], int w, const float *wt, const float *bias, float *out, int stride)
{
    for (int c = 0; c < PSC; c += 4)
        for (int x = 0; x < w; x += 8) {
            v8 acc[4];
            for (int k = 0; k < 4; k++) acc[k] = (v8){0} + bias[c + k];
            for (int y = 0; y < 4; y++)
                for (int t = 0; t < 5; t++) {
                    v8 v = *(const v8u *)(rows[y] + x + t - 2) * (1.f / 255.f);
                    for (int k = 0; k < 4; k++) acc[k] += v * wt[(c + k) * 20 + y * 5 + t];
                }
            for (int k = 0; k < 4; k++) *(v8u *)(out + (c + k) * stride + x) = ell8(acc[k] * 4.f);
        }
}
/* conv2 1x5 (C->C) followed by conv3 1x1 (C->1) */
static TARGET void SUFFIX(ps2)(const float *in, int stride, int w, const float *w2, const float *b2,
                               const float *w3, float b3, float *out)
{
    for (int x = 0; x < w; x += 8) {
        v8 res = (v8){0} + b3;
        for (int c = 0; c < PSC; c += 4) {
            v8 acc[4];
            for (int k = 0; k < 4; k++) acc[k] = (v8){0} + b2[c + k];
            for (int i = 0; i < PSC; i++)
                for (int t = 0; t < 5; t++) {
                    v8 v = *(const v8u *)(in + i * stride + x + t - 2);
                    for (int k = 0; k < 4; k++) acc[k] += v * w2[((c + k) * PSC + i) * 5 + t];
                }
            for (int k = 0; k < 4; k++) res += ell8(acc[k]) * w3[c + k];
        }
        *(v8u *)(out + x) = res;
    }
}
static inline __attribute__((always_inline)) TARGET v8 SUFFIX(exp8)(v8 x)   /* x <= 0 */
{
    vi8 lo = x < -80.f; x = (v8)(((vi8)x & ~lo) | ((vi8)((v8){0} - 80.f) & lo));
    v8 y = x * 1.44269504f;
    vi8 i = __builtin_convertvector(y, vi8);           /* truncates toward zero */
    i += (vi8)(__builtin_convertvector(i, v8) > y);     /* -> floor */
    v8 f = y - __builtin_convertvector(i, v8);
    v8 p = f * 0.0018775767f + 0.0089893397f;
    p = p * f + 0.055826318f; p = p * f + 0.24015361f; p = p * f + 0.69315308f; p = p * f + 0.99999994f;
    return (v8)((vi8)p + (i << 23));
}
/* one hard pixel: top points at the upper-left sample of the window in the float field */
static TARGET float SUFFIX(predict)(const float *top, int stride, int xd, int yd, int plen,
                                    const float *wt, int n, int avx512)
{
    float in[296] __attribute__((aligned(32)));
    float r[512] __attribute__((aligned(32)));
    int len = xd * yd;
    v8 sum = {0}, sq = {0};
    for (int y = 0; y < yd; y++)
        for (int x = 0; x < xd; x += 8) {
            v8 v = *(const v8u *)(top + y * stride + x);
            *(v8 *)(in + y * xd + x) = v; sum += v; sq += v * v;
        }
    float mean = hsum(sum) / len, var = hsum(sq) / len - mean * mean, sd = 0, inv = 0;
    if (var > 1e-3f) { sd = sqrtf(var); inv = 1.f / sd; }
    for (int i = len; i < plen; i++) in[i] = 0;
#ifdef HAVE_AVX512
    if (avx512 && !(plen & 15)) dots_avx512(in, wt, 2 * n, plen, r); else
#endif
    SUFFIX(dots)(in, wt, 2 * n, plen, r);
    (void)avx512;
    const float *bias = wt + (size_t)2 * n * plen;
    v8 mx = (v8){0} - 1e30f;
    for (int i = 0; i < n; i += 8) {
        v8 a = *(v8 *)(r + i) * inv + *(const v8u *)(bias + i);
        *(v8 *)(r + i) = a;
        vi8 gt = a > mx; mx = (v8)(((vi8)a & gt) | ((vi8)mx & ~gt));
    }
    float top1 = mx[0]; for (int i = 1; i < 8; i++) top1 = mx[i] > top1 ? mx[i] : top1;
    v8 ws = {0}, vs = {0};
    for (int i = 0; i < n; i += 8) {
        v8 e = SUFFIX(exp8)(*(v8 *)(r + i) - top1);
        v8 v = *(v8 *)(r + n + i) * inv + *(const v8u *)(bias + n + i);
        ws += e; vs += e * ell8(v);
    }
    return mean + 5.f * hsum(vs) / hsum(ws) * sd;
}
