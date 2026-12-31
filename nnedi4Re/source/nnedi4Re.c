/*
**   nnedi4Re v1.0 for AviSynth+ / AviSynth 2.6 / VapourSynth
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
#ifndef _WIN32
#define _GNU_SOURCE      /* dladdr */
#endif
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <stdint.h>
#include <math.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <pthread.h>
#include <unistd.h>
#include <dlfcn.h>
#endif
#define AVSC_NO_DECLSPEC
#include "avisynth_c.h"
#define NN4_BLOB_BYTES 6791668u
#define NEWPS 1697077      /* offset (floats) of nnedi3's new prescreeners in the weights */

#include "compat.h"
#include "weights.h"

#define PSC 8
typedef float v4 __attribute__((vector_size(16)));
typedef float v4u __attribute__((vector_size(16), aligned(4), may_alias));
typedef int vi4 __attribute__((vector_size(16)));
typedef float v8 __attribute__((vector_size(32)));
typedef float v8u __attribute__((vector_size(32), aligned(4), may_alias));
typedef int vi8 __attribute__((vector_size(32)));
#pragma GCC diagnostic ignored "-Wpsabi"
static inline __attribute__((always_inline)) float hsum(v8 a)
{
    return ((a[0] + a[4]) + (a[1] + a[5])) + ((a[2] + a[6]) + (a[3] + a[7]));
}
#define TARGET
#define SUFFIX(n) n##_base
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define HAVE_AVX512 1
__attribute__((target("avx512f"), force_align_arg_pointer))
static void dots_avx512(const float *x, const float *w, int n, int len, float *r)
{
    for (int o = 0; o < n; o += 8, w += 8 * len) {
        __m512 a[8];
        for (int k = 0; k < 8; k++) a[k] = _mm512_setzero_ps();
        for (int i = 0; i < len; i += 16) {
            __m512 v = _mm512_loadu_ps(x + i);
            for (int k = 0; k < 8; k++) a[k] = _mm512_fmadd_ps(v, _mm512_loadu_ps(w + k * len + i), a[k]);
        }
        __m256 h[8];
        for (int k = 0; k < 8; k++)
            h[k] = _mm256_add_ps(_mm512_castps512_ps256(a[k]),
                                 _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(a[k]), 1)));
        for (int k = 0; k < 8; k += 4) {
            __m256 t = _mm256_hadd_ps(_mm256_hadd_ps(h[k], h[k + 1]), _mm256_hadd_ps(h[k + 2], h[k + 3]));
            _mm_storeu_ps(r + o + k, _mm_add_ps(_mm256_castps256_ps128(t), _mm256_extractf128_ps(t, 1)));
        }
    }
}
#endif
/* DOTS: neurons per pass, as many as the registers hold */
#define VW 4
#ifdef NN_X86
#define DOTS 4
#else
#define DOTS 8
#endif
#include "kern.h"
#include "rows.h"
#ifdef NN_X86
#undef TARGET
#undef SUFFIX
#define TARGET __attribute__((target("sse4.1"), force_align_arg_pointer))
#define SUFFIX(n) n##_sse41
#include "rows.h"
#undef TARGET
#undef SUFFIX
#define TARGET __attribute__((target("avx"), force_align_arg_pointer))
#define SUFFIX(n) n##_avx
#define VW 8
#define DOTS 8
#include "kern.h"
#include "rows.h"
#undef TARGET
#undef SUFFIX
#define TARGET __attribute__((target("avx2"), force_align_arg_pointer))
#define SUFFIX(n) n##_avx2
#include "rows.h"
#undef TARGET
#define TARGET __attribute__((target("avx2,fma"), force_align_arg_pointer))
#define FUSED
#define VW 8
#define DOTS 8
#include "kern.h"
#endif

static const int XD[7] = { 8, 16, 32, 48, 8, 16, 32 }, YD[7] = { 6, 6, 6, 6, 4, 4, 4 };
static const int NNS[5] = { 16, 32, 64, 128, 256 };

/* blob layout: old prescreener[252], new conv1[160] b1[8] conv2[320] b2[8] conv3[8] b3[1],
   then for nns, for nsize, for q: weights[2n*len] bias[2n]; len = xdia*ydia */
#define PS_OLD 0
#define PS_NEW 252
#define PRED (252 + 160 + 8 + 320 + 8 + 8 + 1)

#define API(X) X(avs_add_function) X(avs_new_c_filter) X(avs_set_to_clip) X(avs_release_clip) \
    X(avs_get_frame) X(avs_release_video_frame) X(avs_new_video_frame_a) X(avs_get_pitch_p) \
    X(avs_get_read_ptr_p) X(avs_get_write_ptr_p) X(avs_get_row_size_p) X(avs_get_height_p) \
    X(avs_get_parity) \
    X(avs_invoke) X(avs_release_value) X(avs_copy_value) X(avs_take_clip) X(avs_get_video_info) X(avs_save_string) \
    X(avs_get_plane_width_subsampling) X(avs_get_plane_height_subsampling)
#define DECL(n) static n##_func p_##n;
API(DECL)
static avs_bits_per_component_func p_bits;
static avs_is_planar_rgb_func p_prgb;
static avs_new_video_frame_p_func p_newp;
/* AviSynth+ only, used by nnedi4Re_rpow2 when present */
static avs_is_y_func p_is_y;
static avs_is_y8_func p_is_y8;
static avs_is_444_func p_is444;
static avs_is_yuva_func p_is_yuva;
static avs_is_planar_rgba_func p_is_rgba;

/* the kernels of one instruction set */
typedef struct {
    float (*predict)(const float *top, int stride, int xd, int yd, int plen, const float *wt, int n, int avx512);
    void (*ps1)(const float *const rows[4], int w, const float *wt, const float *bias, float *out, int stride);
    void (*ps2)(const float *in, int stride, int w, const float *w2, const float *b2, const float *w3, float b3, float *out);
    void (*load_row)(const uint8_t *restrict src, int n, int bits, float *restrict o);
    void (*store_row)(const float *restrict v, int n, int bits, uint8_t *restrict dst);
    void (*byte_row)(const float *restrict s, int n, uint8_t *restrict o);
    void (*cubic_row)(const float *const rows[4], int n, float *restrict o);
    void (*cubic_row8)(const uint8_t *r0, int fs, int n, uint8_t *restrict o);
    void (*dilate_mask)(uint8_t *mask, int w, int r, uint8_t *t);
    /* nnedi3's integer prescreeners, a whole row: mask[x] = 1 where cubic is enough */
    void (*prescreen_old)(const uint8_t *r0, int fs, int w, const int16_t *ws, uint8_t *mask);
    void (*prescreen_new)(const uint8_t *r0, int fs, int w, const int16_t *ws, uint8_t *mask);
    void (*extract)(const uint8_t *src, int stride, int xd, int yd, float *mstd, float *input);
    void (*combine)(float *t, int n, float *mstd);
    void (*dot)(const float *, const float *, float *, const intptr_t, const intptr_t, const float *);
} Kernels;

typedef struct {
    int field, dh, proc[4] /* [3]: alpha, always 0 */, alpha, nsize, nns, qual, pscrn, dilate, threads, mt, bits, avx512f, rgb, border;
    float thresh;
    const float *w[2];          /* predictor weights (padded to a multiple of 8 per neuron) */
    float *wbuf[2];
    int len, plen;
    int16_t *ips, *iw[2];     /* 8-bit path */
    Kernels k;
} Filter;

typedef struct {
    const Filter *f;
    const float *fieldbuf; int fstride;   /* padded field, 0..255 scale */
    uint8_t *dst; int dp, w, h, off;      /* off: parity of the lines being created */
    int first, step, failed;
} Job;

#include "c_ref.h"
#include "fast.h"
#if defined(__x86_64__) || defined(__i386__)
#include "dot_x86.h"
#include "prescreen_x86.h"
#endif
#ifdef NN_NEON
#include "neon.h"
#endif
#include "kernels.h"
#define PADX 32
#define PADY 4

static int reflect(int i, int n)
{
    if (n == 1) return 0;
    int p = 2 * (n - 1);
    i %= p; if (i < 0) i += p;
    return i < n ? i : p - i;
}

static void prescreen8(const Filter *f, const uint8_t *r0, int fs, int w, uint8_t *mask)
{
    (f->pscrn == 1 ? f->k.prescreen_old : f->k.prescreen_new)(r0, fs, w, f->ips, mask);
}
/* first pixel from x on that goes to the net, w if there is none; mask holds 0 and 1 */
static inline int next_hard(const uint8_t *mask, int x, int w)
{
    for (uint64_t m; x + 8 <= w; x += 8) {
        memcpy(&m, mask + x, 8);
        if (m != 0x0101010101010101u) break;
    }
    while (x < w && mask[x]) x++;
    return x;
}

static void do_rows(Job *j)
{
    const Filter *f = j->f;
    int w = j->w, stride = (w + 7) / 8 * 8 + 16, w8 = stride + 32;
    int xd = XD[f->nsize], yd = YD[f->nsize], n = NNS[f->nns];
    float *mem = calloc((size_t)stride * (PSC + 2), sizeof(float));
    uint8_t *mem8 = malloc((size_t)w8 * 7 + 2 * f->dilate);
    if (!mem || !mem8) { free(mem); free(mem8); j->failed = 1; return; }
    float *maps = mem + 8, *score = mem + (size_t)stride * PSC + 8;
    uint8_t *mask = mem8 + (size_t)w8 * 4, *work = mask + (size_t)w8 * 2;
    float *line = score;       /* the finished row; the scores are used up by then */

    for (int y = j->first; y < j->h; y += 2 * j->step) {
        /* field rows above (k) and below (k+1) the line being built */
        int k = j->off ? (y - 1) / 2 : y / 2 - 1;
        const float *rows[4];
        for (int i = 0; i < 4; i++)
            rows[i] = j->fieldbuf + (ptrdiff_t)(k - 1 + i + PADY) * j->fstride + PADX;
        uint8_t *out = j->dst + (ptrdiff_t)y * j->dp;
        if (f->pscrn == 0) {
            memset(mask, 0, w);
        } else if (f->pscrn <= 4) {
            for (int i = 0; i < 4; i++) f->k.byte_row(rows[i] - 8, w + 24, mem8 + (size_t)i * w8);
            prescreen8(f, mem8 + 8, w8, w, mask);
        } else {
            const float *b = nn4_blob + PS_NEW;
            const float *r2[4] = { rows[0] - 8, rows[1] - 8, rows[2] - 8, rows[3] - 8 };
            f->k.ps1(r2, w + 16, b, b + 160, maps - 8, stride);
            f->k.ps2(maps, stride, w, b + 168, b + 488, b + 496, b[504], score);
            for (int x = 0; x < w; x++) mask[x] = !(score[x] > f->thresh);
        }
        if (f->dilate && f->pscrn) f->k.dilate_mask(mask, w, f->dilate, work);
        const float *top = j->fieldbuf + (ptrdiff_t)(k - (yd / 2 - 1) + PADY) * j->fstride + PADX - (xd / 2 - 1);
        f->k.cubic_row(rows, w, line);
        for (int x = next_hard(mask, 0, w); x < w; x = next_hard(mask, x + 1, w)) {
            float v = f->k.predict(top + x, j->fstride, xd, yd, f->plen, f->w[0], n, f->avx512f);
            if (f->qual == 2) v = .5f * (v + f->k.predict(top + x, j->fstride, xd, yd, f->plen, f->w[1], n, f->avx512f));
            line[x] = v;
        }
        f->k.store_row(line, w, f->bits, out);
    }

    free(mem); free(mem8);
}
/* 8-bit rows: nnedi3's integer pipeline */
static void do_rows8(Job *j)
{
    const Filter *f = j->f;
    int w = j->w, w16 = (w + 15) & ~15, fs = j->fstride;    /* fstride: bytes of one field row */
    const uint8_t *fb = (const uint8_t *)j->fieldbuf;
    int xd = XD[f->nsize], yd = YD[f->nsize], nns = NNS[f->nns];
    uint8_t *mem = malloc((size_t)(w16 + 64) * 3 + 2 * f->dilate + 16);
    if (!mem) { j->failed = 1; return; }
    uint8_t *mask = mem + ((-(uintptr_t)mem) & 15), *line = mask + w16 + 64, *work = line + w16 + 64;
    float input[2 * 296] __attribute__((aligned(16)));
    float temp[2 * 256] __attribute__((aligned(16)));
    float mstd[4] __attribute__((aligned(16)));
    int stride = (w + 7) / 8 * 8 + 16;
    float *frows = 0, *maps = 0, *score = 0;
    if (f->pscrn == 5) {   /* float rows and score buffers for the nnedi4 prescreener */
        frows = malloc((size_t)stride * (4 + PSC + 1) * sizeof(float));
        if (!frows) { free(mem); j->failed = 1; return; }
        maps = frows + 4 * stride + 8; score = frows + (size_t)(4 + PSC) * stride;
    }
    for (int y = j->first; y < j->h; y += 2 * j->step) {
        int k = j->off ? (y - 1) / 2 : y / 2 - 1;
        const uint8_t *r0 = fb + (ptrdiff_t)(k - 1 + PADY) * fs + PADX;   /* 2 field rows above the line .. */
        if (f->pscrn == 0) {
            memset(mask, 0, w16);
        } else if (f->pscrn <= 4) {
            prescreen8(f, r0, fs, w, mask);
        } else {
            const float *b = nn4_blob + PS_NEW;
            const float *r2[4];
            for (int i = 0; i < 4; i++) {
                const uint8_t *s = r0 + (ptrdiff_t)i * fs;
                for (int x = -8; x < stride - 8; x++) frows[i * stride + 8 + x] = s[x];
                r2[i] = frows + i * stride;
            }
            f->k.ps1(r2, w + 16, b, b + 160, maps - 8, stride);
            f->k.ps2(maps, stride, w, b + 168, b + 488, b + 496, b[504], score);
            for (int x = 0; x < w; x++) mask[x] = !(score[x] > f->thresh);
        }
        if (f->dilate && f->pscrn) f->k.dilate_mask(mask, w, f->dilate, work);
        f->k.cubic_row8(r0, fs, w, line);
        const uint8_t *top = r0 + (ptrdiff_t)(1 - (yd / 2 - 1)) * fs - (xd / 2 - 1);
        for (int x = next_hard(mask, 0, w); x < w; x = next_hard(mask, x + 1, w)) {
            f->k.extract(top + x, fs, xd, yd, mstd, input);
            for (int q = 0; q < f->qual; q++) {
                f->k.dot(input, (const float *)f->iw[q], temp, 2 * nns, xd * yd, mstd + 2);
                f->k.combine(temp, nns, mstd);
            }
            float v = mstd[3] / f->qual;
            int iv = (int)(v + .5f);
            line[x] = iv < 0 ? 0 : iv > 255 ? 255 : iv;
        }
        memcpy(j->dst + (ptrdiff_t)y * j->dp, line, w);
    }
    free(frows); free(mem);
}

typedef struct { Job job[3]; int n; } Task;    /* one thread's share of every plane */
static void run_task(Task *t)
{
    for (int i = 0; i < t->n; i++)
        if (t->job[i].f->bits == 8) do_rows8(&t->job[i]); else do_rows(&t->job[i]);
}
#ifdef _WIN32
static VOID CALLBACK work_main(PTP_CALLBACK_INSTANCE i, PVOID p, PTP_WORK w) { (void)i; (void)w; run_task(p); }
#else
static void *thread_main(void *p) { run_task(p); return 0; }
#endif

/* copy the kept lines of one plane and queue the missing ones; keep: parity (0 = top) of the lines taken from the source */
static int prepare_plane(const Filter *f, const uint8_t *src, int sp, uint8_t *dst, int dp,
                    int w, int h, int keep, Task *task, void **buf)
{
    int fh = h / 2, bpp = f->bits == 8 ? 1 : f->bits == 32 ? 4 : 2;
    int fstride = f->bits == 8 ? (w + 2 * PADX + 31) & ~31 : (w + 2 * PADX + 15) / 8 * 8;
    void *raw = malloc((size_t)fstride * (fh + 2 * PADY) * (f->bits == 8 ? 1 : sizeof(float)) + 64);
    if (!raw) return 0;
    uint8_t *aligned = (uint8_t *)raw + ((-(uintptr_t)raw) & 31);
    float *fb = (float *)aligned;
    for (int i = -PADY; i < fh + PADY; i++) {
        /* rows outside the field: repeat the outer row (border=1) or mirror like nnedi3 (border=0) */
        int fy = f->border ? (i < 0 ? 0 : i >= fh ? fh - 1 : i) : reflect(i, fh);
        const uint8_t *row = src + (ptrdiff_t)(f->dh ? fy : 2 * fy + keep) * sp;
        if (f->bits == 8) {
            uint8_t *o = aligned + (ptrdiff_t)(i + PADY) * fstride + PADX;
            memcpy(o, row, w);
            for (int x = 1; x <= PADX; x++) o[-x] = row[reflect(-x, w)];
            for (int x = w; x < fstride - PADX; x++) o[x] = row[reflect(x, w)];
        } else {
            float *o = fb + (ptrdiff_t)(i + PADY) * fstride + PADX;
            f->k.load_row(row, w, f->bits, o);
            for (int x = 1; x <= PADX; x++) o[-x] = o[reflect(-x, w)];
            for (int x = w; x < fstride - PADX; x++) o[x] = o[reflect(x, w)];
        }
        if (i >= 0 && i < fh)
            memcpy(dst + (ptrdiff_t)(2 * i + keep) * dp, row, (size_t)w * bpp);
    }
    int off = 1 - keep, n = f->threads;
    *buf = raw;
    for (int i = 0; i < n; i++)
        task[i].job[task[i].n++] = (Job){ f, fb, fstride, dst, dp, w, h, off, off + 2 * i, n, 0 };
    return 1;
}

static int run_tasks(const Filter *f, Task *task)
{
    int n = f->threads, failed = 0;
#ifdef _WIN32
    PTP_WORK work[64];   /* the process thread pool: no thread creation per frame */
    for (int i = 1; i < n; i++) {
        work[i] = CreateThreadpoolWork(work_main, &task[i], NULL);
        if (work[i]) SubmitThreadpoolWork(work[i]);
    }
    run_task(&task[0]);
    for (int i = 1; i < n; i++)
        if (work[i]) { WaitForThreadpoolWorkCallbacks(work[i], FALSE); CloseThreadpoolWork(work[i]); }
        else run_task(&task[i]);
#else
    pthread_t th[64]; int ok[64];
    for (int i = 1; i < n; i++) ok[i] = !pthread_create(&th[i], NULL, thread_main, &task[i]);
    run_task(&task[0]);
    for (int i = 1; i < n; i++) if (ok[i]) pthread_join(th[i], NULL); else run_task(&task[i]);
#endif
    for (int i = 0; i < n; i++)
        for (int p = 0; p < task[i].n; p++) failed |= task[i].job[p].failed;
    return !failed;
}

static int cpu_count(void)
{
#ifdef _WIN32
    SYSTEM_INFO s; GetSystemInfo(&s); return (int)s.dwNumberOfProcessors;
#else
    return (int)sysconf(_SC_NPROCESSORS_ONLN);
#endif
}
/* threads=0: share the cores with the frames the host works on at the same time */
static void auto_threads(Filter *f, int host_threads)
{
    if (f->threads > 0) return;
    int t = cpu_count() / (host_threads > 1 ? host_threads : 1);
    f->threads = t < 1 ? 1 : t > 64 ? 64 : t;
}

/* one plane of a frame as either host hands it over; rs: bytes per row, h: output height */
typedef struct { const uint8_t *src; int sp; uint8_t *dst; int dp, rs, h; } Plane;

/* one output frame; top: the top field is the one kept. Returns 0 if out of memory */
static int render(const Filter *f, const Plane *pl, int n, int top)
{
    int bpp = f->bits == 8 ? 1 : f->bits == 32 ? 4 : 2, ok = 1;
    Task task[64];
    void *buf[3] = { 0 };
    for (int i = 0; i < f->threads; i++) task[i].n = 0;
    for (int i = 0; i < n; i++) {
        const Plane *p = &pl[i];
        if (!p->rs || !p->h) continue;
        if (f->proc[i]) {
            ok &= prepare_plane(f, p->src, p->sp, p->dst, p->dp, p->rs / bpp, p->h, top ? 0 : 1, task, &buf[i]);
        } else {   /* unprocessed: a copy, or line doubling with dh, so it is never garbage */
            for (int y = 0; y < p->h; y++)
                memcpy(p->dst + (ptrdiff_t)y * p->dp, p->src + (ptrdiff_t)(f->dh ? y / 2 : y) * p->sp, p->rs);
        }
    }
    ok &= run_tasks(f, task);
    for (int i = 0; i < 3; i++) free(buf[i]);
    return ok;
}
static int double_rate(const Filter *f) { return f->field > 1 || f->field == -2; }
/* field: 0 keep bottom, 1 keep top, -1 by parity; 2,3,-2 the same at double rate. parity: 1 = the source frame is top first */
static int keep_top(const Filter *f, int n, int parity)
{
    int top = f->field < 0 ? parity : f->field & 1;
    return double_rate(f) ? top ^ (n & 1) : top;
}

/* AviSynth+ only; missing in classic 2.6 */
static size_t (AVSC_CC *p_env_prop)(AVS_ScriptEnvironment *, int);
static AVS_VideoFrame *AVSC_CC get_frame(AVS_FilterInfo *fi, int n)
{
    Filter local = *(const Filter *)fi->user_data;
    const Filter *f = &local;
    int mt = local.mt;          /* the Prefetch() threads from the cache hint, per filter chain */
    /* filters invoked inside nnedi4Re_rpow2, and AviSynth+ before 3.7.6, get no hint */
    if (local.threads <= 0 && mt < 1 && p_env_prop) mt = (int)p_env_prop(fi->env, 4 /* AVS_AEP_FILTERCHAIN_THREADS */);
    auto_threads(&local, mt);
    int sn = double_rate(f) ? n / 2 : n;
    AVS_VideoFrame *src = p_avs_get_frame(fi->child, sn);
    if (!src) return NULL;
    int top = keep_top(f, n, f->field < 0 ? p_avs_get_parity(fi->child, sn) : 0);
    AVS_VideoFrame *dst = p_newp ? p_newp(fi->env, &fi->vi, src)
                                 : p_avs_new_video_frame_a(fi->env, &fi->vi, AVS_FRAME_ALIGN);
    static const int yuv[4] = { AVS_PLANAR_Y, AVS_PLANAR_U, AVS_PLANAR_V, AVS_PLANAR_A };
    static const int rgb[4] = { AVS_PLANAR_R, AVS_PLANAR_G, AVS_PLANAR_B, AVS_PLANAR_A };
    Plane plane[4];
    for (int i = 0; i < (f->alpha ? 4 : 3); i++) {
        int pl = f->rgb ? rgb[i] : yuv[i];
        plane[i] = (Plane){ p_avs_get_read_ptr_p(src, pl), p_avs_get_pitch_p(src, pl), p_avs_get_write_ptr_p(dst, pl),
                            p_avs_get_pitch_p(dst, pl), p_avs_get_row_size_p(dst, pl), p_avs_get_height_p(dst, pl) };
    }
    if (!render(f, plane, f->alpha ? 4 : 3, top)) fi->error = "nnedi4Re: out of memory";
    p_avs_release_video_frame(src);
    return dst;
}
static int AVSC_CC get_parity(AVS_FilterInfo *fi, int n)
{
    const Filter *f = fi->user_data;
    (void)n;
    return double_rate(f) ? 0 : p_avs_get_parity(fi->child, n);
}
static void free_weights(Filter *f)
{
    free(f->wbuf[0]); free(f->wbuf[1]); _mm_free(f->iw[0]); _mm_free(f->iw[1]); _mm_free(f->ips); free(f);
}
static void AVSC_CC free_filter(AVS_FilterInfo *fi)
{
    Filter *f = fi->user_data;
    free_weights(f);
}
static int AVSC_CC cache_hints(AVS_FilterInfo *fi, int hint, int range)
{
    if (hint == 514 /* AVS_CACHE_INFORM_NUM_THREADS */ && fi->user_data)
        ((Filter *)fi->user_data)->mt = range;       /* the Prefetch() thread count */
    return hint == AVS_CACHE_GET_MTMODE ? 1 /* MT_NICE_FILTER */ : 0;
}
static int setup_weights(Filter *f)
{
    size_t off = PRED;
    for (int j = 0; j < 5; j++)
        for (int i = 0; i < 7; i++) {
            size_t one = (size_t)2 * NNS[j] * (XD[i] * YD[i] + 1);
            if (j == f->nns && i == f->nsize) goto found;
            off += 2 * one;
        }
    return 0;
found:
    f->len = XD[f->nsize] * YD[f->nsize];
    f->plen = (f->len + 7) / 8 * 8;
    int m = 2 * NNS[f->nns];
    for (int q = 0; q < 2; q++) {
        const float *s = nn4_blob + off + (size_t)q * m * (f->len + 1);
        float *d = calloc((size_t)m * f->plen + m, sizeof(float));
        if (!d) return 0;
        for (int o = 0; o < m; o++) memcpy(d + (size_t)o * f->plen, s + (size_t)o * f->len, f->len * sizeof(float));
        memcpy(d + (size_t)m * f->plen, s + (size_t)m * f->len, m * sizeof(float));
        f->w[q] = f->wbuf[q] = d;
        if (f->bits == 8) {
            f->iw[q] = _mm_malloc((size_t)m * f->len * 2 + (size_t)m * 8 + 64, 64);
            if (!f->iw[q]) return 0;
            prep_predictor(f->iw[q], s, NNS[f->nns], f->len);
        }
    }
    if (f->pscrn >= 1 && f->pscrn <= 4) {
        f->ips = _mm_malloc(2048, 64);
        if (!f->ips) return 0;
        prep_prescreener(f->ips, f->pscrn);
    }
    return 1;
}

/* range checks shared by both hosts; NULL if fine */
static const char *check_args(const Filter *f)
{
    if (f->dilate < 0 || f->dilate > 64) return "nnedi4Re: dilate must be 0..64";
    if (f->field < -2 || f->field > 3) return "nnedi4Re: field must be -2..3";
    if (f->nsize < 0 || f->nsize > 6) return "nnedi4Re: nsize must be 0..6";
    if (f->nns < 0 || f->nns > 4) return "nnedi4Re: nns must be 0..4";
    if (f->qual < 1 || f->qual > 2) return "nnedi4Re: qual must be 1 or 2";
    if (f->pscrn < 0 || f->pscrn > 5) return "nnedi4Re: pscrn must be 0 (off), 1-4 (as nnedi3) or 5 (nnedi4 prescreener)";
    if (f->bits != 8 && f->bits != 10 && f->bits != 12 && f->bits != 14 && f->bits != 16 && f->bits != 32)
        return "nnedi4Re: unsupported bit depth";
    if (double_rate(f) && f->dh) return "nnedi4Re: dh cannot be used with field -2, 2 or 3";
    return NULL;
}
/* opt: 0 auto, 1 plain C, 2 SSE2, 3 AVX2, 4 AVX-VNNI, 5 AVX-512, 6 AVX-512 VNNI, 7 SSE4.1, 8 AVX, 9 NEON */
static const char *set_opt(Filter *f, int opt)
{
    if (opt < 0 || opt > 9) return "nnedi4Re: opt must be 0..9";
    if (!pick_kernels(&f->k, opt, &f->avx512f)) return "nnedi4Re: this CPU does not support the requested opt";
    return NULL;
}
/* last step of the setup, after check_args; msg receives the text of a missing weights file */
static const char *finish_setup(Filter *f, int opt, char *msg, size_t msgsize)
{
    static char path[4096];
    if (f->threads < 0) f->threads = 0;      /* 0: decided at each frame */
    if (f->threads > 64) f->threads = 64;
    const char *e = set_opt(f, opt);
    if (e) return e;
    if ((e = load_weights(path, sizeof(path)))) {
        snprintf(msg, msgsize, "%s. Expected: %s", e, path);
        return msg;
    }
    return setup_weights(f) ? NULL : "nnedi4Re: out of memory";
}

static AVS_Value AVSC_CC create(AVS_ScriptEnvironment *env, AVS_Value args, void *ud)
{
    (void)ud;
    AVS_FilterInfo *fi;
    AVS_Value a;
    AVS_Clip *clip = p_avs_new_c_filter(env, &fi, avs_array_elt(args, 0), 1);
    const char *err = NULL;
    Filter *f = calloc(1, sizeof(*f));
    if (!f) { err = "nnedi4Re: out of memory"; goto fail; }
#define ARG_I(n, d) (a = avs_array_elt(args, n), avs_defined(a) ? avs_as_int(a) : (d))
#define ARG_B(n, d) (a = avs_array_elt(args, n), avs_defined(a) ? avs_as_bool(a) : (d))
    f->field = ARG_I(1, -1);
    f->dh = ARG_B(2, 0);
    f->proc[0] = ARG_B(3, 1); f->proc[1] = ARG_B(4, 1); f->proc[2] = ARG_B(5, 1);
    f->nsize = ARG_I(6, 6);
    f->nns = ARG_I(7, 1);
    f->qual = ARG_I(8, 1);
    f->pscrn = ARG_I(9, 2);
    a = avs_array_elt(args, 10); f->thresh = avs_defined(a) ? (float)avs_as_float(a) : .1f;
    f->threads = ARG_I(11, 0);
    f->border = ARG_B(12, 1) ? 1 : 0;
    f->dilate = ARG_I(13, 0);
    if (!avs_has_video(&fi->vi) || !avs_is_planar(&fi->vi)) { err = "nnedi4Re: input must be planar (Y, YUV or planar RGB)"; goto fail; }
    f->bits = p_bits ? p_bits(&fi->vi) : 8;
    if ((err = check_args(f))) goto fail;
    f->alpha = (p_is_yuva && p_is_yuva(&fi->vi)) || (p_is_rgba && p_is_rgba(&fi->vi));
    f->rgb = p_prgb ? (p_prgb(&fi->vi) || (avs_is_rgb(&fi->vi) && avs_is_planar(&fi->vi))) : 0;
    if (double_rate(f)) {
        if (fi->vi.num_frames > 0x3fffffff) { err = "nnedi4Re: clip too long"; goto fail; }
        fi->vi.num_frames *= 2;
        fi->vi.fps_numerator *= 2;
    }
    if (f->dh) fi->vi.height *= 2;
    {
        int sy = 0;
        int pt = fi->vi.pixel_type;
        if (!f->rgb && !(pt & AVS_CS_INTERLEAVED) && (pt & AVS_CS_SUB_HEIGHT_MASK) == AVS_CS_SUB_HEIGHT_2) sy = 1;
        if ((fi->vi.height >> sy) < 4 || ((fi->vi.height >> sy) & 1)) { err = "nnedi4Re: plane height must be even and at least 4"; goto fail; }
    }
    fi->vi.image_type &= ~(AVS_IT_BFF | AVS_IT_TFF | AVS_IT_FIELDBASED);
    char msg[4400];
    if ((err = finish_setup(f, ARG_I(14, 0), msg, sizeof(msg)))) {
        if (err == msg) err = p_avs_save_string(env, msg, -1);
        goto fail;
    }
    fi->user_data = f;
    fi->get_frame = get_frame;
    fi->get_parity = get_parity;
    fi->free_filter = free_filter;
    fi->set_cache_hints = cache_hints;
    AVS_Value v = avs_void;
    p_avs_set_to_clip(&v, clip);
    p_avs_release_clip(clip);
    return v;
fail:
    if (f) free_weights(f);
    p_avs_release_clip(clip);
    return avs_new_value_error(err);
}

#include "rpow2.h"
#include "vs_plugin.h"

static int load_api(void)
{
#ifdef _WIN32
    HMODULE m = GetModuleHandleA("avisynth.dll");
    if (!m) return 0;
#define SYM(n) ((void *)GetProcAddress(m, n))
#else
#ifdef __APPLE__
    void *m = dlopen("libavisynth.dylib", RTLD_LAZY);
#else
    void *m = dlopen("libavisynth.so", RTLD_LAZY);
#endif
    if (!m) return 0;
#define SYM(n) dlsym(m, n)
#endif
#define LOAD(n) p_##n = (n##_func)SYM(#n); if (!p_##n) return 0;
    API(LOAD)
    p_bits = (avs_bits_per_component_func)SYM("avs_bits_per_component");
    p_prgb = (avs_is_planar_rgb_func)SYM("avs_is_planar_rgb");
    p_newp = (avs_new_video_frame_p_func)SYM("avs_new_video_frame_p");
    p_env_prop = (size_t (AVSC_CC *)(AVS_ScriptEnvironment *, int))SYM("avs_get_env_property");
    p_is_y = (avs_is_y_func)SYM("avs_is_y");
    p_is_y8 = (avs_is_y8_func)SYM("avs_is_y8");
    p_is444 = (avs_is_444_func)SYM("avs_is_444");
    p_is_yuva = (avs_is_yuva_func)SYM("avs_is_yuva");
    p_is_rgba = (avs_is_planar_rgba_func)SYM("avs_is_planar_rgba");
    return 1;
}

AVSC_EXPORT const char *AVSC_CC avisynth_c_plugin_init(AVS_ScriptEnvironment *env)
{
    if (!load_api()) return "nnedi4Re: could not find the AviSynth C interface";
    p_avs_add_function(env, "nnedi4Re",
        "c[field]i[dh]b[Y]b[U]b[V]b[nsize]i[nns]i[qual]i[pscrn]i[thresh]f[threads]i[border]b[dilate]i[opt]i", create, 0);
    p_avs_add_function(env, "nnedi4Re_rpow2",
        "c[rfactor]i[nsize]i[nns]i[qual]i[pscrn]i[thresh]f[threads]i[border]b[cshift]s[fwidth]i[fheight]i[dilate]i[opt]i", create_rpow2, 0);
    return "nnedi4Re";
}
