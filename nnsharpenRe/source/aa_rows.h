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
/* The passes of the edge-directed smoothing over rows y0..y1-1, included once per instruction set. Without fused multiply-add, so that
   every instruction set gives the same result. AA_SCALAR: no vector types (the plain C path). */
static TARGET void SUFFIX(aa_blur_h)(void *p, int y0, int y1)
{
    AaCtx *c = p; int w = c->w, r = c->r;
    float *line = malloc((size_t)(w + 2 * r) * sizeof(float));
    for (int y = y0; y < y1; y++) {
        const float *s = c->plane + (size_t)y * w; float *o = c->tmp + (size_t)y * w;
        if (!line) { memcpy(o, s, (size_t)w * sizeof(float)); continue; }
        for (int x = -r; x < w + r; x++) line[x + r] = s[x < 0 ? 0 : x >= w ? w - 1 : x];
        for (int x = 0; x < w; x++) o[x] = 0;
        for (int i = 0; i <= 2 * r; i++) { float k = c->k[i]; const float *q = line + i; for (int x = 0; x < w; x++) o[x] += k * q[x]; }
    }
    free(line);
}
static TARGET void SUFFIX(aa_blur_v)(void *p, int y0, int y1)
{
    AaCtx *c = p; int w = c->w, h = c->h, r = c->r;
    for (int y = y0; y < y1; y++) {
        float *o = c->plane + (size_t)y * w;
        for (int x = 0; x < w; x++) o[x] = 0;
        for (int i = -r; i <= r; i++) {
            int yy = y + i; yy = yy < 0 ? 0 : yy >= h ? h - 1 : yy;
            const float *s = c->tmp + (size_t)yy * w; float k = c->k[i + r];
            for (int x = 0; x < w; x++) o[x] += k * s[x];
        }
    }
}
static TARGET void SUFFIX(aa_tensor)(void *p, int y0, int y1)
{
    AaCtx *c = p; int w = c->w, h = c->h;
    for (int y = y0; y < y1; y++) {
        const float *a = c->g + (size_t)(y ? y - 1 : 0) * w, *b = c->g + (size_t)y * w, *d = c->g + (size_t)(y < h - 1 ? y + 1 : y) * w;
        float *restrict xx = c->xx + (size_t)y * w, *restrict xy = c->xy + (size_t)y * w, *restrict yy = c->yy + (size_t)y * w;
#define TENSOR(l, r) { \
            float gx = (a[r] + 2 * b[r] + d[r] - a[l] - 2 * b[l] - d[l]) * .125f; \
            float gy = (d[l] + 2 * d[x] + d[r] - a[l] - 2 * a[x] - a[r]) * .125f; \
            xx[x] = gx * gx; xy[x] = gx * gy; yy[x] = gy * gy; }
        for (int x = 1; x < w - 1; x++) TENSOR(x - 1, x + 1)
        for (int x = 0; x < w; x += w > 1 ? w - 1 : 1) TENSOR(x ? x - 1 : 0, x < w - 1 ? x + 1 : x)
#undef TENSOR
    }
}
static inline TARGET float SUFFIX(aa_sample)(const float *a, int w, int h, int x, int y, const AaTap *t, int inside)
{
    int ix = x + t->dx - 1, iy = y + t->dy - 1;
    if (inside) {
        const float *q = a + (size_t)iy * w + ix;
#ifndef AA_SCALAR
        v4 v = ((*(const v4u *)q * t->wy[0] + *(const v4u *)(q + w) * t->wy[1]) + *(const v4u *)(q + 2 * (size_t)w) * t->wy[2])
               + *(const v4u *)(q + 3 * (size_t)w) * t->wy[3];
        v *= *(const v4u *)t->wx;
        return (v[0] + v[2]) + (v[1] + v[3]);
#else
        float c[4];
        for (int i = 0; i < 4; i++)
            c[i] = (((q[i] * t->wy[0] + q[w + i] * t->wy[1]) + q[2 * (size_t)w + i] * t->wy[2])
                    + q[3 * (size_t)w + i] * t->wy[3]) * t->wx[i];
        return (c[0] + c[2]) + (c[1] + c[3]);
#endif
    }
    float v = 0;
    for (int j = 0; j < 4; j++)
        for (int i = 0; i < 4; i++) v += t->wy[j] * t->wx[i] * aa_px(a, w, h, ix + i, iy + j);
    return v;
}
static TARGET void SUFFIX(aa_smooth)(void *p, int y0, int y1)
{
    AaCtx *c = p; int w = c->w, h = c->h; const float *a = c->a;
    for (int y = y0; y < y1; y++) {
        const float *restrict xx = c->xx + (size_t)y * w, *restrict xy = c->xy + (size_t)y * w, *restrict yy = c->yy + (size_t)y * w;
        float *restrict mix = c->tmp + (size_t)y * w, *restrict one_way = c->g + (size_t)y * w;     /* both planes are free by now */
        for (int x = 0; x < w; x++) {
            float d = sqrtf((xx[x] - yy[x]) * (xx[x] - yy[x]) + 4 * xy[x] * xy[x]);
            float tr = xx[x] + yy[x], coh = d / (tr + 1e-6f);
            float edge = (sqrtf(tr) - .4f) / 1.5f;
            edge = edge < 0 ? 0 : edge; edge = edge > 1 ? 1 : edge;
            float m = coh * coh * c->amount;
            mix[x] = (m > 1 ? 1 : m) * edge; one_way[x] = coh;
        }
        for (int x = 0; x < w; x++) {
            size_t i = (size_t)y * w + x;
            float m = mix[x], coh = one_way[x];
            if (m <= .004f) continue;                       /* flat or textured: leave as is */
            float th = .5f * atan2f(2 * xy[x], xx[x] - yy[x]);       /* -pi/2 .. pi/2 */
            int bin = (int)((th * .318309886f + .5f) * AA_BINS + .5f) % AA_BINS;
            const AaTap *t = c->tap + (size_t)bin * 2 * AA_R;
            float acc = a[i], ws = 1;
            float lng = (coh - .9f) * 20.f;
            lng = lng < 0 ? 0 : lng > 1 ? 1 : lng;
            int reach = lng > 0 ? AA_R : AA_SHORT;
            int inside = x > AA_R + 2 && x < w - AA_R - 3 && y > AA_R + 2 && y < h - AA_R - 3;
            for (int k = 1; k <= reach; k++, t += 2) {
                float wk = c->wk[k] * (k <= AA_SHORT ? 1.f : lng);
                for (int sg = 0; sg < 2; sg++) {
                    float sv = SUFFIX(aa_sample)(a, w, h, x, y, t + sg, inside), df = fabsf(sv - a[i]) * (AA_EXP / 256.f);
                    float wt = wk * c->range[df < AA_EXP - 1 ? (int)(df + .5f) : AA_EXP - 1];
                    acc += wt * sv; ws += wt;
                }
            }
            float v = a[i] + m * (acc / ws - a[i]);
            c->img[i] = v < 0 ? 0 : v > 255 ? 255 : v;
        }
    }
}
