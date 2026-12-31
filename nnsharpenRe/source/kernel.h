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
/* One dilated 3x3 convolution without fused multiply-add, included once per instruction set: OUTS outputs x 2 vectors of
   VW pixels per pass. The additions come in the same order as in conv_c, so the results are the same. */
#define PASTE2(a, b) a##b
#define PASTE(a, b) PASTE2(a, b)
#define VF PASTE(v, VW)
#define VFU PASTE(VF, u)
#define VI PASTE(vi, VW)
#define BODYV(N) { \
    VF a0[N], a1[N]; \
    for (int k = 0; k < N; k++) a0[k] = a1[k] = (VF){0} + bias[o0 + k]; \
    for (int i = 0; i < cin; i++) { \
        const float *p = in + (size_t)i * stride * h + x; \
        const float *ww = wt + ((size_t)o0 * cin + i) * 9; \
        for (int t = 0; t < 9; t++) { \
            VF v0 = *(const VFU *)(p + off[t]), v1 = *(const VFU *)(p + off[t] + VW); \
            for (int k = 0; k < N; k++) { \
                VF c = (VF){0} + ww[(size_t)k * cin * 9 + t]; \
                a0[k] += v0 * c; a1[k] += v1 * c; \
            } \
        } \
    } \
    for (int k = 0; k < N; k++) { \
        if (leaky) { \
            VI m0 = a0[k] > 0.f, m1 = a1[k] > 0.f; \
            a0[k] = (VF)(((VI)a0[k] & m0) | ((VI)(a0[k] * .1f) & ~m0)); \
            a1[k] = (VF)(((VI)a1[k] & m1) | ((VI)(a1[k] * .1f) & ~m1)); \
        } \
        VFU *o = (VFU *)(out + (size_t)(o0 + k) * stride * h + (size_t)y * stride + x); \
        o[0] = a0[k]; o[1] = a1[k]; \
    } }

static TARGET void SUFFIX(conv)(const float *in, float *out, int cin, int cout,
    int x0, int x1, int y0, int y1, int h, int stride, int d, const float *wt, const float *bias, int leaky)
{
    for (int y = y0; y < y1; y++) {
        TAPS(y)
        for (int x = x0; x < x1; x += 2 * VW) {
            int o0 = 0;
            for (; o0 + OUTS <= cout; o0 += OUTS) BODYV(OUTS)
            for (; o0 < cout; o0++) BODYV(1)
        }
    }
}
#undef BODYV
#undef VF
#undef VFU
#undef VI
#undef VW
#undef OUTS
