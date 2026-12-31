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
/* opt=1: the whole filter in plain scalar C (no intrinsics, no vector types). It is the reference the SIMD
   paths can be checked against, and the only path on CPUs other than x86.
   It reads the same weight layouts as the SIMD code. It follows the AVX2 path's order of operations, with
   exact division and square root where the SIMD kernels use the CPU's approximate ones (rcpps). */
#include <float.h>
#include <math.h>

static float c_elliott(float x) { return x / (fabsf(x) + 1.f); }

/* sum of 8 lanes in the order the vector code adds them */
static float c_sum8(const float *a) { return ((a[0] + a[4]) + (a[1] + a[5])) + ((a[2] + a[6]) + (a[3] + a[7])); }

/* int16 weights are stored as blocks of 4 neurons x 8 values */
static int32_t c_idot(const int16_t *x, const int16_t *w, int neuron, int len)
{
    int32_t s = 0;
    for (int k = 0; k < len; k++) s += x[k] * w[(k >> 3) * 32 + neuron * 8 + (k & 7)];
    return s;
}

/* nnedi3 original prescreener: window of 4 field rows x 12, returns 1 if cubic is enough */
static int c_prescreen_old(const uint8_t *top, int stride, const int16_t *ws)
{
    int16_t in[48];
    for (int y = 0; y < 4; y++)
        for (int x = 0; x < 12; x++) in[y * 12 + x] = top[(ptrdiff_t)y * stride + x];
    const float *wf = (const float *)(ws + 4 * 48);
    float a[4], b[4], o[4];
    for (int j = 0; j < 4; j++) {
        float v = (float)c_idot(in, ws, j, 48) * wf[j] + wf[4 + j];
        a[j] = j ? c_elliott(v) : v;                     /* the first neuron is linear */
    }
    for (int j = 0; j < 4; j++)
        b[j] = c_elliott(((a[0] * wf[8 + j] + a[1] * wf[12 + j]) + (a[2] * wf[16 + j] + a[3] * wf[20 + j])) + wf[24 + j]);
    for (int j = 0; j < 4; j++) {
        float p = (a[0] * wf[28 + j] + a[1] * wf[32 + j]) + (a[2] * wf[36 + j] + a[3] * wf[40 + j]);
        float q = (b[0] * wf[44 + j] + b[1] * wf[48 + j]) + (b[2] * wf[52 + j] + b[3] * wf[56 + j]);
        o[j] = (p + q) + wf[60 + j];
    }
    float m0 = o[0] > o[2] ? o[0] : o[2], m1 = o[1] > o[3] ? o[1] : o[3];
    return m1 <= m0;
}

/* nnedi3 new prescreeners: window of 4 field rows x 16, decides 4 pixels */
static void c_prescreen_new(const uint8_t *top, int stride, const int16_t *ws, uint8_t *mask)
{
    int16_t in[64];
    for (int y = 0; y < 4; y++)
        for (int x = 0; x < 16; x++) in[y * 16 + x] = top[(ptrdiff_t)y * stride + x];
    const float *wf = (const float *)(ws + 4 * 64);
    float a[4];
    for (int j = 0; j < 4; j++) a[j] = c_elliott((float)c_idot(in, ws, j, 64) * wf[j] + wf[4 + j]);
    for (int j = 0; j < 4; j++) {
        float o = ((a[0] * wf[8 + j] + a[1] * wf[12 + j]) + (a[2] * wf[16 + j] + a[3] * wf[20 + j])) + wf[24 + j];
        mask[j] = !(o < 0);
    }
}

static void prescreen_old_c(const uint8_t *r0, int fs, int w, const int16_t *ws, uint8_t *mask)
{
    for (int x = 0; x < w; x++) mask[x] = c_prescreen_old(r0 + x - 5, fs, ws);
}
static void prescreen_new_c(const uint8_t *r0, int fs, int w, const int16_t *ws, uint8_t *mask)
{
    for (int x = 0; x < w; x += 4) c_prescreen_new(r0 + x - 6, fs, ws, mask + x);
}

/* window -> int16, with mstd = { mean, deviation, 1 / deviation, 0 } */
static void c_extract(const uint8_t *src, int stride, int xd, int yd, float *mstd, float *inputf)
{
    int16_t *in = (int16_t *)inputf;
    int32_t sum = 0, sq = 0;
    for (int y = 0; y < yd; y++)
        for (int x = 0; x < xd; x++) {
            int v = src[(ptrdiff_t)y * stride + x];
            in[y * xd + x] = v; sum += v; sq += v * v;
        }
    float inv = 1.f / (float)(xd * yd), mean = (float)sum * inv, var = (float)sq * inv - mean * mean;
    mstd[0] = mean; mstd[3] = 0;
    if (var <= FLT_EPSILON) mstd[1] = mstd[2] = 0;
    else { mstd[1] = sqrtf(var); mstd[2] = 1.f / mstd[1]; }
}

/* same signature as the SIMD dot products */
static void c_dot(const float *dataf, const float *weightsf, float *vals, const intptr_t n, const intptr_t len, const float *istd)
{
    const int16_t *x = (const int16_t *)dataf, *w = (const int16_t *)weightsf;
    const float *sc = (const float *)(w + n * len);      /* per 4 neurons: 4 scales, 4 biases */
    for (intptr_t i = 0; i < n; i++)
        vals[i] = (float)c_idot(x, w + (i >> 2) * 4 * len, i & 3, (int)len) * sc[(i >> 2) * 8 + (i & 3)] * istd[0]
                  + sc[(i >> 2) * 8 + 4 + (i & 3)];
}

/* softmax of the first n outputs (nnedi3's e0 approximation of exp) times Elliott of the other n */
static void c_combine(float *t, int n, float *mstd)
{
    float ws[8] = { 0 }, vs[8] = { 0 };
    for (int i = 0; i < n; i++) {
        float e = t[i] > 80.f ? 80.f : t[i] < -80.f ? -80.f : t[i];
        union { int32_t i; float f; } u;
        u.i = (int32_t)lrintf(e * 12102203.161561486f + 1064866805.0f);
        ws[i & 7] += u.f;
        vs[i & 7] += c_elliott(t[n + i]) * u.f;
    }
    float wsum = (ws[0] + ws[4] + (ws[2] + ws[6])) + (ws[1] + ws[5] + (ws[3] + ws[7]));
    float vsum = (vs[0] + vs[4] + (vs[2] + vs[6])) + (vs[1] + vs[5] + (vs[3] + vs[7]));
    mstd[3] += wsum > 1e-10f ? vsum * 5.f / wsum * mstd[1] + mstd[0] : mstd[0];
}

/* ---- the float code: nnedi4 prescreener (pscrn=5) and the predictor for more than 8 bits ---- */
static void ps1_c(const float *const rows[4], int w, const float *wt, const float *bias, float *out, int stride)
{
    for (int c = 0; c < PSC; c++)
        for (int x = 0; x < ((w + 7) & ~7); x++) {
            float acc = bias[c];
            for (int y = 0; y < 4; y++)
                for (int t = 0; t < 5; t++) acc += rows[y][x + t - 2] * (1.f / 255.f) * wt[c * 20 + y * 5 + t];
            out[c * stride + x] = c_elliott(acc * 4.f);
        }
}
static void ps2_c(const float *in, int stride, int w, const float *w2, const float *b2,
                  const float *w3, float b3, float *out)
{
    for (int x = 0; x < ((w + 7) & ~7); x++) {
        float res = b3;
        for (int c = 0; c < PSC; c++) {
            float acc = b2[c];
            for (int i = 0; i < PSC; i++)
                for (int t = 0; t < 5; t++) acc += in[i * stride + x + t - 2] * w2[(c * PSC + i) * 5 + t];
            res += c_elliott(acc) * w3[c];
        }
        out[x] = res;
    }
}
static float c_exp(float x)   /* x <= 0; the polynomial of the vector code */
{
    if (x < -80.f) x = -80.f;
    float y = x * 1.44269504f;
    int32_t i = (int32_t)floorf(y);
    float f = y - (float)i;
    float p = f * 0.0018775767f + 0.0089893397f;
    p = p * f + 0.055826318f; p = p * f + 0.24015361f; p = p * f + 0.69315308f; p = p * f + 0.99999994f;
    union { float f; int32_t i; } u;
    u.f = p; u.i += i * (1 << 23);
    return u.f;
}
static float predict_c(const float *top, int stride, int xd, int yd, int plen, const float *wt, int n, int unused)
{
    float in[296], r[512], sum[8] = { 0 }, sq[8] = { 0 };
    int len = xd * yd;
    (void)unused;
    for (int y = 0; y < yd; y++)
        for (int x = 0; x < xd; x++) {
            float v = top[(ptrdiff_t)y * stride + x];
            in[y * xd + x] = v; sum[x & 7] += v; sq[x & 7] += v * v;
        }
    float mean = c_sum8(sum) / len, var = c_sum8(sq) / len - mean * mean, sd = 0, inv = 0;
    if (var > 1e-3f) { sd = sqrtf(var); inv = 1.f / sd; }
    for (int i = len; i < plen; i++) in[i] = 0;
    for (int o = 0; o < 2 * n; o++) {
        float a[8] = { 0 };
        for (int i = 0; i < plen; i++) a[i & 7] += in[i] * wt[o * plen + i];
        r[o] = c_sum8(a);
    }
    const float *bias = wt + (size_t)2 * n * plen;
    float mx = -1e30f;
    for (int i = 0; i < n; i++) { r[i] = r[i] * inv + bias[i]; mx = r[i] > mx ? r[i] : mx; }
    float ws[8] = { 0 }, vs[8] = { 0 };
    for (int i = 0; i < n; i++) {
        float e = c_exp(r[i] - mx), v = r[n + i] * inv + bias[n + i];
        ws[i & 7] += e; vs[i & 7] += e * c_elliott(v);
    }
    return mean + 5.f * c_sum8(vs) / c_sum8(ws) * sd;
}
