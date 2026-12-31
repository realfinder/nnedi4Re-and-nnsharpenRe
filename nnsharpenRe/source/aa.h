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
typedef struct {
    const float *a; float *img, *g, *xx, *xy, *yy, *tmp, *plane;
    int w, h, r; float amount; float k[64], wk[AA_R + 1];
    const AaTap *tap; const float *range;
    int plain_c;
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
static void aa_blur_h(void *p, int y0, int y1)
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
static void aa_blur_v(void *p, int y0, int y1)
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
static void aa_blur(AaCtx *c, float *plane, float sigma, int threads)
{
    int r = (int)(3.f * sigma + .5f); float sum = 0;
    for (int i = -r; i <= r; i++) { c->k[i + r] = expf(-.5f * i * i / (sigma * sigma)); sum += c->k[i + r]; }
    for (int i = 0; i <= 2 * r; i++) c->k[i] /= sum;
    c->r = r; c->plane = plane;
    par_rows(threads, aa_blur_h, c, c->h);
    par_rows(threads, aa_blur_v, c, c->h);
}
static void aa_tensor(void *p, int y0, int y1)
{
    AaCtx *c = p; int w = c->w, h = c->h;
    for (int y = y0; y < y1; y++)
        for (int x = 0; x < w; x++) {
#define G(dx, dy) aa_px(c->g, w, h, x + (dx), y + (dy))
            float gx = (G(1,-1) + 2 * G(1,0) + G(1,1) - G(-1,-1) - 2 * G(-1,0) - G(-1,1)) * .125f;
            float gy = (G(-1,1) + 2 * G(0,1) + G(1,1) - G(-1,-1) - 2 * G(0,-1) - G(1,-1)) * .125f;
#undef G
            size_t i = (size_t)y * w + x; c->xx[i] = gx * gx; c->xy[i] = gx * gy; c->yy[i] = gy * gy;
        }
}
static float aa_sample(const float *a, int w, int h, int x, int y, const AaTap *t, int inside, int plain_c)
{
    (void)plain_c;
    int ix = x + t->dx - 1, iy = y + t->dy - 1;
#ifdef NN_X86
    if (inside && !plain_c) {
        const float *q = a + (size_t)iy * w + ix;
        __m128 v = _mm_mul_ps(_mm_loadu_ps(q), _mm_set1_ps(t->wy[0]));
        v = _mm_add_ps(v, _mm_mul_ps(_mm_loadu_ps(q + w), _mm_set1_ps(t->wy[1])));
        v = _mm_add_ps(v, _mm_mul_ps(_mm_loadu_ps(q + 2 * (size_t)w), _mm_set1_ps(t->wy[2])));
        v = _mm_add_ps(v, _mm_mul_ps(_mm_loadu_ps(q + 3 * (size_t)w), _mm_set1_ps(t->wy[3])));
        v = _mm_mul_ps(v, _mm_loadu_ps(t->wx));
        v = _mm_add_ps(v, _mm_movehl_ps(v, v));
        return _mm_cvtss_f32(_mm_add_ss(v, _mm_shuffle_ps(v, v, 1)));
    }
#endif
    if (inside) {      /* plain C, adding in the SSE order */
        const float *q = a + (size_t)iy * w + ix;
        float c[4];
        for (int i = 0; i < 4; i++)
            c[i] = (((q[i] * t->wy[0] + q[w + i] * t->wy[1]) + q[2 * (size_t)w + i] * t->wy[2])
                    + q[3 * (size_t)w + i] * t->wy[3]) * t->wx[i];
        return (c[0] + c[2]) + (c[1] + c[3]);
    }
    float v = 0;
    for (int j = 0; j < 4; j++)
        for (int i = 0; i < 4; i++) v += t->wy[j] * t->wx[i] * aa_px(a, w, h, ix + i, iy + j);
    return v;
}
static void aa_smooth(void *p, int y0, int y1)
{
    AaCtx *c = p; int w = c->w, h = c->h; const float *a = c->a;
    for (int y = y0; y < y1; y++)
        for (int x = 0; x < w; x++) {
            size_t i = (size_t)y * w + x;
            float xx = c->xx[i], xy = c->xy[i], yy = c->yy[i];
            float d = sqrtf((xx - yy) * (xx - yy) + 4 * xy * xy);
            float tr = xx + yy, coh = d / (tr + 1e-6f);
            float edge = (sqrtf(tr) - .4f) / 1.5f;
            edge = edge < 0 ? 0 : edge > 1 ? 1 : edge;
            float m = coh * coh * c->amount;
            m = (m > 1 ? 1 : m) * edge;
            if (m <= .004f) continue;                       /* flat or textured: leave as is */
            float th = .5f * atan2f(2 * xy, xx - yy);       /* -pi/2 .. pi/2 */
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
                    float sv = aa_sample(a, w, h, x, y, t + sg, inside, c->plain_c), df = fabsf(sv - a[i]) * (AA_EXP / 256.f);
                    float wt = wk * c->range[df < AA_EXP - 1 ? (int)(df + .5f) : AA_EXP - 1];
                    acc += wt * sv; ws += wt;
                }
            }
            float v = a[i] + m * (acc / ws - a[i]);
            c->img[i] = v < 0 ? 0 : v > 255 ? 255 : v;
        }
}
/* plane of w*h floats in 0..255, smoothed in place; returns 0 if out of memory */
static int aa_filter(float *img, int w, int h, float amount, int threads, int plain_c)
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
    c.plain_c = plain_c;
    float *a = mem, *g = a + n;
    c.a = a; c.img = img; c.g = g; c.xx = g + n; c.xy = c.xx + n; c.yy = c.xy + n; c.tmp = c.yy + n;
    c.w = w; c.h = h; c.amount = amount; c.tap = tap; c.range = range;
    for (int k = 1; k <= AA_R; k++) c.wk[k] = expf(-.5f * (k / (AA_R * .6f)) * (k / (AA_R * .6f)));
    memcpy(a, img, n * sizeof(float));
    memcpy(g, img, n * sizeof(float));
    aa_blur(&c, g, 1.f, threads);
    par_rows(threads, aa_tensor, &c, h);
    aa_blur(&c, c.xx, 4.f, threads); aa_blur(&c, c.xy, 4.f, threads); aa_blur(&c, c.yy, 4.f, threads);
    par_rows(threads, aa_smooth, &c, h);
    free(mem); free(tap); free(range);
    return 1;
}
