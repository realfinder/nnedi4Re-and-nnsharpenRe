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
/* opt=1: the convolution in plain scalar C. Reference for the SIMD kernels (same order of additions as the
   SSE2 one), and what CPUs other than x86 run. */
static void conv_c(const float *in, float *out, int cin, int cout,
    int x0, int x1, int y0, int y1, int h, int stride, int d, const float *wt, const float *bias, int leaky)
{
    for (int o = 0; o < cout; o++)
        for (int y = y0; y < y1; y++) {
            int ys[3] = { y - d < 0 ? 0 : y - d, y, y + d >= h ? h - 1 : y + d };
            for (int x = x0; x < x1; x++) {
                float acc = bias[o];
                for (int i = 0; i < cin; i++) {
                    const float *plane = in + (size_t)i * stride * h;
                    for (int t = 0; t < 9; t++)
                        acc += plane[(ptrdiff_t)ys[t / 3] * stride + x + (t % 3 - 1) * d] * wt[(o * cin + i) * 9 + t];
                }
                if (leaky && !(acc > 0.f)) acc *= 0.1f;
                out[(size_t)o * stride * h + (size_t)y * stride + x] = acc;
            }
        }
}
