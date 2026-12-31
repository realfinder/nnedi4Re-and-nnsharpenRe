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
/* Work on whole rows around the networks, included once per instruction set. Plain loops that the compiler
   vectorises; without fused multiply-add, so that every instruction set gives the same result. */
static TARGET void SUFFIX(load_row)(const uint8_t *restrict src, int n, int bits, float *restrict o)
{
    if (bits == 32) {
        const float *s = (const float *)src;
        for (int x = 0; x < n; x++) o[x] = s[x] * 255.f;
    } else {
        const uint16_t *s = (const uint16_t *)src;
        const float k = 1.f / (1 << (bits - 8));
        for (int x = 0; x < n; x++) o[x] = s[x] * k;
    }
}
/* v is clamped to 0..255 except for float output */
static TARGET void SUFFIX(store_row)(const float *restrict v, int n, int bits, uint8_t *restrict dst)
{
    if (bits == 32) {
        float *o = (float *)dst;
        for (int x = 0; x < n; x++) o[x] = v[x] * (1.f / 255.f);
    } else {
        uint16_t *restrict o = (uint16_t *)dst;
        const float k = 1 << (bits - 8);
        for (int x = 0; x < n; x++) {
            float s = v[x];
            s = s < 0.f ? 0.f : s; s = s > 255.f ? 255.f : s;
            o[x] = (uint16_t)(int)(s * k + .5f);
        }
    }
}
/* rounded 8-bit copy for the integer prescreeners */
static TARGET void SUFFIX(byte_row)(const float *restrict s, int n, uint8_t *restrict o)
{
    for (int x = 0; x < n; x++) {
        float v = s[x] + .5f;
        v = v > 0.f ? v : 0.f; v = v < 255.f ? v : 255.f;
        o[x] = (uint8_t)(int)v;
    }
}
static TARGET void SUFFIX(cubic_row)(const float *const rows[4], int n, float *restrict o)
{
    const float *a = rows[0], *b = rows[1], *c = rows[2], *d = rows[3];
    for (int x = 0; x < n; x++) o[x] = (19.f * (b[x] + c[x]) - 3.f * (a[x] + d[x])) * (1.f / 32.f);
}
static TARGET void SUFFIX(cubic_row8)(const uint8_t *r0, int fs, int n, uint8_t *restrict o)
{
    const uint8_t *b = r0 + fs, *c = b + fs, *d = c + fs;
    for (int x = 0; x < n; x++) {
        int16_t v = (int16_t)(19 * (b[x] + c[x]) - 3 * (r0[x] + d[x]) + 16) >> 5;
        v = v < 0 ? 0 : v; v = v > 254 ? 254 : v;
        o[x] = (uint8_t)v;
    }
}
/* dilate=r: a pixel also goes to the net (mask 0) if the prescreener picked one up to r places left or right of it.
   Stops low-contrast slanted lines from breaking into beads where cubic and net pixels alternate.
   mask holds 0 and 1; t: work space of w + 2r bytes */
static TARGET void SUFFIX(dilate_mask)(uint8_t *mask, int w, int r, uint8_t *t)
{
    int size = 2 * r + 1, len = 1, n = w + 2 * r;
    memset(t, 1, r); memcpy(t + r, mask, w); memset(t + r + w, 1, r);
    for (; len * 2 <= size; len *= 2)      /* t[i] covers len pixels from i on */
        for (int i = 0; i < n - 2 * len + 1; i++) t[i] &= t[i + len];
    const uint8_t *u = t + size - len;
    for (int x = 0; x < w; x++) mask[x] = t[x] & u[x];
}
