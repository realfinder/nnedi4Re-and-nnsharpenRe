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
/* Edge-directed smoothing: removes the staircase ripple left on slanted lines.
   Averages ALONG the local edge direction only, weighted by how one-directional the neighbourhood is.
   The direction is quantised to AA_BINS steps so the sampling weights can be tabulated. */
#include "compat.h"
#include "par.h"
#define AA_R 7        /* taps beyond AA_SHORT apply only on clearly straight lines */
#define AA_SHORT 4
#define AA_BINS 1024
#define AA_EXP 2048   /* range-weight table over |difference| 0..256 */

typedef struct { int dx, dy; float wx[4], wy[4]; } AaTap;
/* the passes over rows, one set per instruction set (aa_rows.h) */
typedef struct { RowFn blur_h, blur_v, tensor, smooth; } AaRows;
typedef struct {
    const float *a; float *img, *g, *xx, *xy, *yy, *tmp, *plane;
    int w, h, r; float amount; float k[64], wk[AA_R + 1];
    const AaTap *tap; const float *range;
    const AaRows *fn;
} AaCtx;

static inline float aa_px(const float *a, int w, int h, int x, int y)
{
    x = x < 0 ? 0 : x >= w ? w - 1 : x; y = y < 0 ? 0 : y >= h ? h - 1 : y;
    return a[(size_t)y * w + x];
}
static void aa_cubic(float f, float *o)   /* Catmull-Rom */
{
    o[0] = ((-.5f * f + 1.f) * f - .5f) * f; o[1] = (1.5f * f - 2.5f) * f * f + 1.f;
    o[2] = ((-1.5f * f + 2.f) * f + .5f) * f; o[3] = (.5f * f - .5f) * f * f;
}
static void aa_blur(AaCtx *c, float *plane, float sigma, int threads)
{
    int r = (int)(3.f * sigma + .5f); float sum = 0;
    for (int i = -r; i <= r; i++) { c->k[i + r] = expf(-.5f * i * i / (sigma * sigma)); sum += c->k[i + r]; }
    for (int i = 0; i <= 2 * r; i++) c->k[i] /= sum;
    c->r = r; c->plane = plane;
    par_rows(threads, c->fn->blur_h, c, c->h);
    par_rows(threads, c->fn->blur_v, c, c->h);
}
/* plane of w*h floats in 0..255, smoothed in place; returns 0 if out of memory */
static int aa_filter(float *img, int w, int h, float amount, int threads, const AaRows *fn)
{
    size_t n = (size_t)w * h;
    float *mem = malloc(6 * n * sizeof(float));
    AaTap *tap = malloc(sizeof(AaTap) * AA_BINS * 2 * AA_R);
    float *range = malloc(AA_EXP * sizeof(float));
    if (!mem || !tap || !range) { free(mem); free(tap); free(range); return 0; }
    for (int b = 0; b < AA_BINS; b++) {
        float th = ((float)b / AA_BINS - .5f) * 3.14159265f, tx = -sinf(th), ty = cosf(th);
        for (int k = 1; k <= AA_R; k++)
            for (int sg = 0; sg < 2; sg++) {
                AaTap *t = &tap[(size_t)b * 2 * AA_R + (k - 1) * 2 + sg];
                float s = sg ? (float)k : (float)-k, px = s * tx, py = s * ty;
                t->dx = (int)floorf(px); t->dy = (int)floorf(py);
                aa_cubic(px - t->dx, t->wx); aa_cubic(py - t->dy, t->wy);
            }
    }
    for (int i = 0; i < AA_EXP; i++) { float df = i * (256.f / AA_EXP) / 25.f; range[i] = expf(-df * df); }
    AaCtx c = { 0 };
    c.fn = fn;
    float *a = mem, *g = a + n;
    c.a = a; c.img = img; c.g = g; c.xx = g + n; c.xy = c.xx + n; c.yy = c.xy + n; c.tmp = c.yy + n;
    c.w = w; c.h = h; c.amount = amount; c.tap = tap; c.range = range;
    for (int k = 1; k <= AA_R; k++) c.wk[k] = expf(-.5f * (k / (AA_R * .6f)) * (k / (AA_R * .6f)));
    memcpy(a, img, n * sizeof(float));
    memcpy(g, img, n * sizeof(float));
    aa_blur(&c, g, 1.f, threads);
    par_rows(threads, fn->tensor, &c, h);
    aa_blur(&c, c.xx, 4.f, threads); aa_blur(&c, c.xy, 4.f, threads); aa_blur(&c, c.yy, 4.f, threads);
    par_rows(threads, fn->smooth, &c, h);
    free(mem); free(tap); free(range);
    return 1;
}
