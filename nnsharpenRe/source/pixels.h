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
/* Conversion of the pixels before and after the network, included once per instruction set. Plain loops that the compiler
   vectorises; without fused multiply-add, so that every instruction set gives the same result. */
/* n pixels -> 0..1 */
static TARGET void SUFFIX(load_row)(const uint8_t *restrict src, int n, int bits, float *restrict o)
{
    if (bits == 8) {
        for (int x = 0; x < n; x++) o[x] = src[x] * (1.f / 255.f);
    } else if (bits == 32) {
        memcpy(o, src, (size_t)n * sizeof(float));
    } else {
        const uint16_t *s = (const uint16_t *)src;
        const float k = 1.f / (255.f * (1 << (bits - 8)));
        for (int x = 0; x < n; x++) o[x] = s[x] * k;
    }
}
static TARGET void SUFFIX(store_row)(const float *restrict v, int n, int bits, uint8_t *restrict dst)
{
    if (bits == 32) { memcpy(dst, v, (size_t)n * sizeof(float)); return; }
    const float k = 1 << (bits - 8), mx = (float)((1 << bits) - 1);
    uint16_t *restrict o = (uint16_t *)dst;
#define VALUE float s = v[x] * 255.f * k; s = s < 0.f ? 0.f : s; s = s > mx ? mx : s
    if (bits == 8) for (int x = 0; x < n; x++) { VALUE; dst[x] = (uint8_t)(int)(s + .5f); }
    else for (int x = 0; x < n; x++) { VALUE; o[x] = (uint16_t)(int)(s + .5f); }
#undef VALUE
}
/* o[x] = (o[x] + a) * b */
static TARGET void SUFFIX(scale_row)(float *restrict o, int n, float a, float b)
{
    for (int x = 0; x < n; x++) o[x] = (o[x] + a) * b;
}
/* row[]: source rows above, at and below the output row, valid from x = -1 to n. o = source + off + gain * net, clamped to the
   3x3 source range widened by overshoot if that is not negative, minus off. gain: one value per pixel, or NULL for g */
static TARGET void SUFFIX(blend_row)(const float *const row[3], const float *restrict net, const float *restrict gain,
                                     float g, float strength, float k, float overshoot, float off, int n, float *restrict o)
{
    const float *a = row[0], *b = row[1], *c = row[2];
    if (gain) for (int x = 0; x < n; x++) o[x] = b[x] + off + gain[x] * strength * k * net[x];
    else {
        const float m = g * strength * k;
        for (int x = 0; x < n; x++) o[x] = b[x] + off + m * net[x];
    }
    if (overshoot >= 0)
        for (int x = 0; x < n; x++) {
            float lo = a[x - 1], hi = lo, v = o[x], p;
#define NEXT(e) p = e; lo = p < lo ? p : lo; hi = p > hi ? p : hi
            NEXT(a[x]); NEXT(a[x + 1]);
            NEXT(b[x - 1]); NEXT(b[x]); NEXT(b[x + 1]);
            NEXT(c[x - 1]); NEXT(c[x]); NEXT(c[x + 1]);
#undef NEXT
            lo = lo + off - overshoot; hi = hi + off + overshoot;
            v = v > hi ? hi : v; o[x] = v < lo ? lo : v;
        }
    for (int x = 0; x < n; x++) o[x] = o[x] - off;
}
/* squared central differences of row r (ra, rb: the rows above and below) for x = 0..n-1; reads x = -1 and n */
static TARGET void SUFFIX(gradient_row)(const float *restrict ra, const float *restrict r, const float *restrict rb, int n, float *restrict ox, float *restrict oy)
{
    for (int x = 0; x < n; x++) {
        float gx = r[x + 1] - r[x - 1], gy = rb[x] - ra[x];
        ox[x] = gx * gx; oy[x] = gy * gy;
    }
}
/* share of the correction kept at each pixel: sx for detail that varies along x (vertical edges), sy for detail that varies along y
   (horizontal edges), blended by the local gradient direction. gx, gy: squared differences of 3 rows, valid from x = -1 to n */
static TARGET void SUFFIX(gain_row)(const float *const gx[3], const float *const gy[3], float sx, float sy, int n, float *restrict o)
{
    const float *a = gx[0], *b = gx[1], *c = gx[2], *d = gy[0], *e = gy[1], *f = gy[2];
    const float mid = .5f * (sx + sy);
    for (int x = 0; x < n; x++) {
        float u = a[x - 1] + a[x] + a[x + 1] + b[x - 1] + b[x] + b[x + 1] + c[x - 1] + c[x] + c[x + 1];
        float v = d[x - 1] + d[x] + d[x + 1] + e[x - 1] + e[x] + e[x + 1] + f[x - 1] + f[x] + f[x + 1];
        float t = u + v, q = (sx * u + sy * v) / t;
        o[x] = t > 1e-8f ? q : mid;
    }
}
