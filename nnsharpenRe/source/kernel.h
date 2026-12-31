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
/* one dilated 3x3 convolution, included once per instruction set */
static TARGET void SUFFIX(conv)(const float *in, float *out, int cin, int cout,
    int x0, int x1, int y0, int y1, int h, int stride, int d, const float *wt, const float *bias, int leaky)
{
    for (int o0 = 0; o0 < cout; o0 += 4) {
        int no = cout - o0 < 4 ? cout - o0 : 4;
        for (int y = y0; y < y1; y++) {
            int ys[3] = { y - d < 0 ? 0 : y - d, y, y + d >= h ? h - 1 : y + d };
            for (int x = x0; x < x1; x += 8) {
                v8 acc[4];
                for (int k = 0; k < 4; k++) acc[k] = (v8){0} + (k < no ? bias[o0 + k] : 0.f);
                for (int i = 0; i < cin; i++) {
                    const float *plane = in + (size_t)i * stride * h;
                    for (int t = 0; t < 9; t++) {
                        v8u v = *(const v8u *)(plane + (size_t)ys[t / 3] * stride + x + (t % 3 - 1) * d);
                        for (int k = 0; k < no; k++)
                            acc[k] += v * wt[((o0 + k) * cin + i) * 9 + t];
                    }
                }
                for (int k = 0; k < no; k++) {
                    v8 a = acc[k];
                    if (leaky) { vi8 m = a > 0.f; a = (v8)(((vi8)a & m) | ((vi8)(a * 0.1f) & ~m)); }
                    *(v8u *)(out + (size_t)(o0 + k) * stride * h + (size_t)y * stride + x) = a;
                }
            }
        }
    }
}
