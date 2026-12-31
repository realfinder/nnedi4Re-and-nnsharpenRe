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
/* 8-bit kernels for NEON (AArch64). Same order of operations as the C path and exact divisions: identical results. */
#include <arm_neon.h>
static inline float32x4_t elliott_neon(float32x4_t v) { return vdivq_f32(v, vaddq_f32(vabsq_f32(v), vdupq_n_f32(1.f))); }
static inline float32x4_t layer_neon(float32x4_t v, const float *w)     /* 4 inputs -> 4 outputs, before the bias */
{
    float32x4_t p = vaddq_f32(vmulq_laneq_f32(vld1q_f32(w), v, 0), vmulq_laneq_f32(vld1q_f32(w + 4), v, 1));
    float32x4_t q = vaddq_f32(vmulq_laneq_f32(vld1q_f32(w + 8), v, 2), vmulq_laneq_f32(vld1q_f32(w + 12), v, 3));
    return vaddq_f32(p, q);
}
/* a[j] += d * weights of neuron j */
static inline void mac4_neon(int32x4_t *a, int16x8_t d, const int16_t *w)
{
    for (int j = 0; j < 4; j++) {
        int16x8_t c = vld1q_s16(w + 8 * j);
        a[j] = vmlal_high_s16(vmlal_s16(a[j], vget_low_s16(d), vget_low_s16(c)), d, c);
    }
}
static inline int32x4_t sum4_neon(const int32x4_t *a) { return vpaddq_s32(vpaddq_s32(a[0], a[1]), vpaddq_s32(a[2], a[3])); }

static void prescreen_new_neon(const uint8_t *r0, int fs, int w, const int16_t *ws, uint8_t *mask)
{
    const float *wf = (const float *)(ws + 4 * 64);
    for (int x = 0; x < w; x += 4) {
        int32x4_t a[4] = { vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0) };
        for (int y = 0; y < 4; y++) {
            uint8x16_t b = vld1q_u8(r0 + x - 6 + (ptrdiff_t)y * fs);
            mac4_neon(a, vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(b))), ws + y * 64);
            mac4_neon(a, vreinterpretq_s16_u16(vmovl_high_u8(b)), ws + y * 64 + 32);
        }
        float32x4_t v = elliott_neon(vaddq_f32(vmulq_f32(vcvtq_f32_s32(sum4_neon(a)), vld1q_f32(wf)), vld1q_f32(wf + 4)));
        v = vaddq_f32(layer_neon(v, wf + 8), vld1q_f32(wf + 24));
        uint16x4_t m = vbic_u16(vdup_n_u16(1), vmovn_u32(vcltzq_f32(v)));
        uint32_t bits = vget_lane_u32(vreinterpret_u32_u8(vmovn_u16(vcombine_u16(m, m))), 0);
        memcpy(mask + x, &bits, 4);
    }
}
static void prescreen_old_neon(const uint8_t *r0, int fs, int w, const int16_t *ws, uint8_t *mask)
{
    const float *wf = (const float *)(ws + 4 * 48);
    for (int x = 0; x < w; x++) {
        int32x4_t a[4] = { vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0) };
        for (int y = 0; y < 2; y++) {      /* two rows of 12 make three blocks of 8 */
            const uint8_t *s = r0 + x - 5 + (ptrdiff_t)(2 * y) * fs;
            uint8x16_t p = vld1q_u8(s), q = vld1q_u8(s + fs);
            uint8x16_t mid = vreinterpretq_u8_u32(vzip1q_u32(vreinterpretq_u32_u8(vextq_u8(p, p, 8)), vreinterpretq_u32_u8(q)));
            mac4_neon(a, vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(p))), ws + y * 96);
            mac4_neon(a, vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(mid))), ws + y * 96 + 32);
            mac4_neon(a, vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(vextq_u8(q, q, 4)))), ws + y * 96 + 64);
        }
        float32x4_t v = vaddq_f32(vmulq_f32(vcvtq_f32_s32(sum4_neon(a)), vld1q_f32(wf)), vld1q_f32(wf + 4));
        v = vsetq_lane_f32(vgetq_lane_f32(v, 0), elliott_neon(v), 0);     /* the first neuron is linear */
        float32x4_t u = elliott_neon(vaddq_f32(layer_neon(v, wf + 8), vld1q_f32(wf + 24)));
        u = vaddq_f32(vaddq_f32(layer_neon(v, wf + 28), layer_neon(u, wf + 44)), vld1q_f32(wf + 60));
        float32x2_t m = vmax_f32(vget_low_f32(u), vget_high_f32(u));
        mask[x] = vget_lane_f32(m, 1) <= vget_lane_f32(m, 0);
    }
}
static void extract_neon(const uint8_t *src, int row, int xd, int yd, float *mstd, float *inputf)
{
    int16_t *in = (int16_t *)inputf;
    uint32x4_t sum = vdupq_n_u32(0), sq = sum;
    for (int y = 0; y < yd; y++, src += row, in += xd)
        for (int x = 0; x < xd; x += 8) {
            uint16x8_t v = vmovl_u8(vld1_u8(src + x));
            vst1q_s16(in + x, vreinterpretq_s16_u16(v));
            sum = vpadalq_u16(sum, v);
            sq = vmlal_high_u16(vmlal_u16(sq, vget_low_u16(v), vget_low_u16(v)), v, v);
        }
    float inv = 1.f / (float)(xd * yd), mean = (float)(int)vaddvq_u32(sum) * inv, var = (float)(int)vaddvq_u32(sq) * inv - mean * mean;
    mstd[0] = mean; mstd[3] = 0;
    if (var <= FLT_EPSILON) mstd[1] = mstd[2] = 0;
    else { mstd[1] = sqrtf(var); mstd[2] = 1.f / mstd[1]; }
}
static void dot_neon(const float *dataf, const float *weightsf, float *vals, const intptr_t n, const intptr_t len, const float *istd)
{
    const int16_t *data = (const int16_t *)dataf, *w = (const int16_t *)weightsf;
    const float *sc = (const float *)(w + n * len);
    const float32x4_t inv = vdupq_n_f32(istd[0]);
    for (intptr_t i = 0; i < n; i += 8, w += 8 * len, sc += 16) {
        int32x4_t a[8];
        for (int k = 0; k < 8; k++) a[k] = vdupq_n_s32(0);
        for (intptr_t j = 0; j < len; j += 8) {
            int16x8_t x = vld1q_s16(data + j);
            mac4_neon(a, x, w + 4 * j); mac4_neon(a + 4, x, w + 4 * len + 4 * j);
        }
        for (int k = 0; k < 2; k++) {
            float32x4_t s = vmulq_f32(vmulq_f32(vcvtq_f32_s32(sum4_neon(a + 4 * k)), vld1q_f32(sc + 8 * k)), inv);
            vst1q_f32(vals + i + 4 * k, vaddq_f32(s, vld1q_f32(sc + 8 * k + 4)));
        }
    }
}
static void combine_neon(float *t, int n, float *mstd)
{
    const float32x4_t hi = vdupq_n_f32(80.f), lo = vdupq_n_f32(-80.f), mult = vdupq_n_f32(12102203.161561486f), bias = vdupq_n_f32(1064866805.0f);
    float32x4_t ws[2] = { vdupq_n_f32(0), vdupq_n_f32(0) }, vs[2] = { vdupq_n_f32(0), vdupq_n_f32(0) };
    for (int i = 0; i < n; i += 8)
        for (int h = 0; h < 2; h++) {
            float32x4_t e = vmaxq_f32(vminq_f32(vld1q_f32(t + i + 4 * h), hi), lo);
            e = vreinterpretq_f32_s32(vcvtnq_s32_f32(vaddq_f32(vmulq_f32(e, mult), bias)));
            ws[h] = vaddq_f32(ws[h], e);
            vs[h] = vaddq_f32(vs[h], vmulq_f32(elliott_neon(vld1q_f32(t + n + i + 4 * h)), e));
        }
    float32x4_t w4 = vaddq_f32(ws[0], ws[1]), v4 = vaddq_f32(vs[0], vs[1]);
    float32x2_t w2 = vadd_f32(vget_low_f32(w4), vget_high_f32(w4)), v2 = vadd_f32(vget_low_f32(v4), vget_high_f32(v4));
    float wsum = vget_lane_f32(w2, 0) + vget_lane_f32(w2, 1), vsum = vget_lane_f32(v2, 0) + vget_lane_f32(v2, 1);
    mstd[3] += wsum > 1e-10f ? vsum * 5.f / wsum * mstd[1] + mstd[0] : mstd[0];
}
