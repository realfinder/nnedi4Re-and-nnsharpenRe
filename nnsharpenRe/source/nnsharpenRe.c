/*
**   nnsharpenRe v1.0 for AviSynth+ / AviSynth 2.6 / VapourSynth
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
#ifndef _WIN32
#define _GNU_SOURCE      /* dladdr */
#endif
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdio.h>
#include <math.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <pthread.h>
#include <unistd.h>
#include <dlfcn.h>
#endif
#include "aa.h"
#define AVSC_NO_DECLSPEC
#include "avisynth_c.h"
#include "compat.h"
#include "weights_file.h"

typedef float v4 __attribute__((vector_size(16)));
typedef float v4u __attribute__((vector_size(16), aligned(4), may_alias));
typedef int vi4 __attribute__((vector_size(16)));
typedef float v8 __attribute__((vector_size(32)));
typedef float v8u __attribute__((vector_size(32), aligned(4), may_alias));
typedef int vi8 __attribute__((vector_size(32)));
#pragma GCC diagnostic ignored "-Wpsabi"
/* offsets of the 9 taps from the pixel at x of plane row 0 */
#define TAPS(y) \
    int ys_[3] = { y - d < 0 ? 0 : y - d, y, y + d >= h ? h - 1 : y + d }; \
    ptrdiff_t off[9]; for (int t = 0; t < 9; t++) off[t] = (ptrdiff_t)ys_[t / 3] * stride + (t % 3 - 1) * d;
#include "c_ref.h"
#define TARGET
#define SUFFIX(n) n##_c
#define AA_SCALAR
#include "aa_rows.h"
#undef AA_SCALAR
#undef SUFFIX
#define SUFFIX(n) n##_base
/* OUTS: outputs per pass, as many as the registers hold */
#define VW 4
#if defined(__i386__)
#define OUTS 2
#elif defined(NN_X86)
#define OUTS 6
#else
#define OUTS 12
#endif
#include "kernel.h"
#include "pixels.h"
#include "aa_rows.h"
#ifdef NN_X86
#undef TARGET
#undef SUFFIX
#define TARGET __attribute__((target("sse4.1"), force_align_arg_pointer))
#define SUFFIX(n) n##_sse41
#include "pixels.h"
#include "aa_rows.h"
#undef TARGET
#undef SUFFIX
#define TARGET __attribute__((target("avx"), force_align_arg_pointer))
#define SUFFIX(n) n##_avx
#define VW 8
#ifdef __i386__
#define OUTS 2
#else
#define OUTS 6
#endif
#include "kernel.h"
#include "pixels.h"
#include "aa_rows.h"
#undef TARGET
#undef SUFFIX
#define TARGET __attribute__((target("avx2"), force_align_arg_pointer))
#define SUFFIX(n) n##_avx2
#include "pixels.h"
#include "aa_rows.h"
#define HAVE_AVX2 1
#include "conv.h"
#include "conv_i16.h"
#endif

/* the kernels of one instruction set */
typedef struct {
    void (*conv)(const float *in, float *out, int cin, int cout, int x0, int x1, int y0, int y1, int h, int stride, int d,
                 const float *wt, const float *bias, int leaky);
    void (*load_row)(const uint8_t *restrict src, int n, int bits, float *restrict o);
    void (*store_row)(const float *restrict v, int n, int bits, uint8_t *restrict dst);
    void (*scale_row)(float *restrict o, int n, float a, float b);
    void (*blend_row)(const float *const row[3], const float *restrict net, const float *restrict gain, float g, float strength, float k,
                      float overshoot, float off, int n, float *restrict o);
    void (*gradient_row)(const float *restrict ra, const float *restrict r, const float *restrict rb, int n, float *restrict ox, float *restrict oy);
    void (*gain_row)(const float *const gx[3], const float *const gy[3], float sx, float sy, int n, float *restrict o);
    AaRows aa;
} Kernels;
#define PIXELS(k, isa) k->load_row = load_row_##isa; k->store_row = store_row_##isa; k->scale_row = scale_row_##isa; \
    k->blend_row = blend_row_##isa; k->gradient_row = gradient_row_##isa; k->gain_row = gain_row_##isa
#define AA(k, isa) k->aa = (AaRows){ aa_blur_h_##isa, aa_blur_v_##isa, aa_tensor_##isa, aa_smooth_##isa }

/* opt: 0 auto, 1 plain C, 2 SSE2, 3 AVX2 (float), 4 AVX-VNNI (integer), 5 AVX-512 (float), 7 SSE4.1, 8 AVX, 9 NEON (numbered as in nnedi4Re).
   auto takes the integer path on CPUs with AVX-VNNI but no AVX-512. Returns 0 if the CPU cannot run it */
static int pick_kernels(Kernels *k, int opt, int *vnni)
{
    *vnni = 0;
    PIXELS(k, base);
    if (opt == 1) { k->conv = conv_c; AA(k, c); return 1; }
    k->conv = conv_base; AA(k, base);
#ifdef NN_X86
#define CPU(x) __builtin_cpu_supports(x)
    __builtin_cpu_init();
    int avx2 = CPU("avx2") && CPU("fma"), avx512 = avx2 && CPU("avx512f");
    if (!opt) opt = avx512 ? 5 : avx2 ? CPU("avxvnni") ? 4 : 3 : CPU("avx") ? 8 : CPU("sse4.1") ? 7 : 2;
    if (opt == 2) return 1;
    if (opt == 7) { PIXELS(k, sse41); AA(k, sse41); return CPU("sse4.1"); }
    if (opt == 8) { k->conv = conv_avx; PIXELS(k, avx); AA(k, avx); return CPU("avx"); }
    PIXELS(k, avx2); AA(k, avx2);
    k->conv = opt == 5 ? conv_avx512 : conv_avx2m;
    *vnni = opt == 4;
    return opt == 3 ? avx2 : opt == 4 ? avx2 && CPU("avxvnni") : opt == 5 ? avx512 : 0;
#elif defined(NN_NEON)
    return opt == 0 || opt == 9;
#else
    return opt == 0;      /* the compiler's own vectors */
#endif
}

#ifndef TILE_W
#define TILE_W 232
#define TILE_H 128
#endif
#define MARGIN 11   /* sum of dilations = receptive radius */
#define MAXW (TILE_W + 2 * MARGIN + 32)
#define MAXH (TILE_H + 2 * MARGIN)
#define GUARD 16

/* API entry points, resolved at load time so one binary serves both hosts */
#define API(X) X(avs_add_function) X(avs_new_c_filter) X(avs_set_to_clip) X(avs_release_clip) \
    X(avs_get_frame) X(avs_release_video_frame) X(avs_new_video_frame_a) X(avs_get_pitch_p) \
    X(avs_get_read_ptr_p) X(avs_get_write_ptr_p) X(avs_get_row_size_p) X(avs_get_height_p) X(avs_save_string)
#define DECL(n) static n##_func p_##n;
API(DECL)
static avs_bits_per_component_func p_bits;
static avs_is_planar_rgb_func p_prgb;
static avs_new_video_frame_p_func p_newp;

typedef struct {
    const Model *model; float strength, overshoot, aa, sx, sy; int di, field, chroma; int threads, mt, bits, rgb;
    Kernels k;
    int vnni;                       /* use the AVX-VNNI integer path */
#ifdef HAVE_AVX2
    ILayer il[LAYERS];
#endif
} Filter;

typedef struct {
    const Filter *f; const uint8_t *src; uint8_t *dst; int sp, dp, w, h;
    int first, step, failed;
    float off; int flip;   /* off: added to float chroma; flip: di with the bottom field kept */
} Job;

/* n pixels of source row y from x on, those outside the plane repeat its edge */
static void load_span(const Job *j, int y, int x, int n, float *o)
{
    int a = x < 0 ? 0 : x, b = x + n > j->w ? j->w : x + n, bpp = j->f->bits == 8 ? 1 : j->f->bits == 32 ? 4 : 2;
    j->f->k.load_row(j->src + (ptrdiff_t)y * j->sp + (ptrdiff_t)a * bpp, b - a, j->f->bits, o + (a - x));
    for (int i = x; i < a; i++) o[i - x] = o[a - x];
    for (int i = b; i < x + n; i++) o[i - x] = o[b - 1 - x];
}
static int inside_plane(const Job *j, int y) { return y < 0 ? 0 : y >= j->h ? j->h - 1 : y; }

#define ROWBUF (TILE_W + 8)
/* the gain of every pixel of one output row, if xstrength and ystrength differ */
static void axis_gain(const Job *j, int gy, int x0, int n, float *o)
{
    const Filter *f = j->f;
    float raw[5][ROWBUF], sq[6][ROWBUF];
    const float *gx[3], *gys[3];
    for (int i = -2; i <= 2; i++) if (gy + i >= 0 && gy + i < j->h) load_span(j, gy + i, x0 - 2, n + 4, raw[i + 2]);
    for (int i = 0; i < 3; i++) {
        int y = inside_plane(j, gy - 1 + i), ya = inside_plane(j, y - 1), yb = inside_plane(j, y + 1);
        float *u = sq[i], *v = sq[i + 3];
        f->k.gradient_row(raw[ya - gy + 2] + 1, raw[y - gy + 2] + 1, raw[yb - gy + 2] + 1, n + 2, u, v);
        if (!x0) { u[0] = u[1]; v[0] = v[1]; }                     /* outside the plane: as at its edge */
        if (x0 + n == j->w) { u[n + 1] = u[n]; v[n + 1] = v[n]; }
        gx[i] = u + 1; gys[i] = v + 1;
    }
    f->k.gain_row(gx, gys, f->sx, f->sy, n, o);
}
/* one output row of a tile: source + k * net */
static void finish_row(const Job *j, int gy, int x0, int n, const float *net, float k)
{
    const Filter *f = j->f;
    float raw[3][ROWBUF], gain[ROWBUF], o[ROWBUF];
    const float *row[3];
    int limited = f->overshoot >= 0, split = f->sx != f->sy;
    for (int i = limited ? 0 : 1; i < (limited ? 3 : 2); i++) load_span(j, inside_plane(j, gy - 1 + i), x0 - 1, n + 2, raw[i]);
    for (int i = 0; i < 3; i++) row[i] = raw[i] + 1;
    if (split) axis_gain(j, gy, x0, n, gain);
    f->k.blend_row(row, net, split ? gain : NULL, f->sx, f->strength, k, f->overshoot, j->off, n, o);
    int bpp = f->bits == 8 ? 1 : f->bits == 32 ? 4 : 2;
    f->k.store_row(o, n, f->bits, j->dst + (ptrdiff_t)gy * j->dp + (ptrdiff_t)x0 * bpp);
}

/* One convolution layer with the best available kernel. Only the part of the tile that the later layers
   can still see is computed: the output area plus "rem" (the sum of the dilations still to come) on each
   side. This gives exactly the same result as computing the whole tile. */
static void run_layer(const Filter *f, const float *in, float *out, int cin, int cout, int w, int h, int stride,
                      int cw, int ch, int rem, int d, const float *wt, const float *bias, int leaky)
{
    int n = (cw + 2 * rem + 31) & ~31, x0 = MARGIN - rem;
    if (x0 + n > w) x0 = w - n;
    int y0 = MARGIN - rem, y1 = MARGIN + ch + rem;
    f->k.conv(in, out, cin, cout, x0, x0 + n, y0, y1, h, stride, d, wt, bias, leaky);
}

/* Runs the whole network on one tile. a holds cin float planes; a and b are both work buffers of CHANNELS
   planes. Returns the float output plane (inside a or b). */
static float *run_net(const Filter *f, float *a, float *b, int cin, int n_layers, const int *dil,
                      const float *const *wt, const float *const *bias, int w, int h, int stride, int cw, int ch)
{
    int rem = 0;
    for (int l = 1; l < n_layers; l++) rem += dil[l];
#ifdef HAVE_AVX2
    if (f->vnni) {
        /* integer planes of int16 pairs share the memory: one int32 per pixel and pair */
        size_t plane = (size_t)stride * h;
        const float one = f->di ? ACT_DI : ACT_UP;
        int32_t *ia = (int32_t *)(b - GUARD), *ib = (int32_t *)(a - GUARD);
        for (int p = 0; p < (cin + 1) / 2; p++)
            for (size_t i = 0; i < plane; i++) {
                const float *src = a - GUARD + (size_t)(2 * p) * plane;
                float u = src[i] * one, v = 2 * p + 1 < cin ? src[plane + i] * one : 0;
                int16_t *o = (int16_t *)(ia + p * plane + i);
                o[0] = (int16_t)_mm_cvtss_si32(_mm_set_ss(u)); o[1] = (int16_t)_mm_cvtss_si32(_mm_set_ss(v));
            }
        for (int l = 0; l < n_layers; l++) {
            int n = (cw + 2 * rem + 31) & ~31, x0 = MARGIN - rem;
            if (x0 + n > w) x0 = w - n;
            iconv_avxvnni(ia + GUARD, ib + GUARD, &f->il[l], x0, x0 + n,
                    MARGIN - rem, MARGIN + ch + rem, h, stride, l < n_layers - 1);
            if (l < n_layers - 1) rem -= dil[l + 1];
            int32_t *t = ia; ia = ib; ib = t;
        }
        float *out = (float *)ib;                       /* the buffer not holding the result */
        for (size_t i = 0; i < plane; i++) out[i] = ((const int16_t *)(ia + i))[0] * (1.f / one);
        return out + GUARD;
    }
#endif
    float *cur = a, *nxt = b;
    for (int l = 0; l < n_layers; l++) {
        int cout = l == n_layers - 1 ? 1 : CHANNELS;
        run_layer(f, cur, nxt, cin, cout, w, h, stride, cw, ch, rem, dil[l], wt[l], bias[l], l < n_layers - 1);
        if (l < n_layers - 1) rem -= dil[l + 1];
        float *tmp = cur; cur = nxt; nxt = tmp; cin = cout;
    }
    return cur;
}

/* deinterlace correction: the network runs at field height on [kept lines, rebuilt lines]
   and only the rebuilt lines are changed */
static void do_tiles_di(Job *j)
{
    const Filter *f = j->f;
    size_t plane = (size_t)(MAXW + 2 * GUARD) * MAXH;
    float *mem = calloc(2 * plane * CHANNELS + 2 * GUARD, sizeof(float));
    if (!mem) { j->failed = 1; return; }
    int fh = j->h / 2;
    int tx = (j->w + TILE_W - 1) / TILE_W, ty = (fh + TILE_H - 1) / TILE_H;
#define ROW(i) (j->flip ? j->h - 1 - (i) : (i))
    for (int t = j->first; t < tx * ty; t += j->step) {
        int x0 = t % tx * TILE_W, y0 = t / tx * TILE_H;
        int cw = j->w - x0 < TILE_W ? j->w - x0 : TILE_W, ch = fh - y0 < TILE_H ? fh - y0 : TILE_H;
        int iw = cw + 2 * MARGIN, h = ch + 2 * MARGIN;
        int w = (iw + 31) & ~31, stride = w + 2 * GUARD;
        float *a = mem + GUARD, *b = mem + plane * CHANNELS + 2 * GUARD;
        for (int c = 0; c < 2; c++)
            for (int y = 0; y < h; y++) {
                int sy = y0 + y - MARGIN; sy = sy < 0 ? 0 : sy >= fh ? fh - 1 : sy;
                float *o = a + (size_t)c * stride * h + (size_t)y * stride - GUARD;
                load_span(j, ROW(2 * sy + c), x0 - MARGIN - GUARD, w + 2 * GUARD, o);
                if (j->off) f->k.scale_row(o, w + 2 * GUARD, j->off, 1.f);
                f->k.scale_row(o, w + 2 * GUARD, -.5f, 4.f);
            }
        float *cur = run_net(f, a, b, 2, DI_LAYERS, DI_DILATION, di_w[f->di - 1], di_b[f->di - 1], w, h, stride, cw, ch);
        for (int y = 0; y < ch; y++)
            finish_row(j, ROW(2 * (y0 + y) + 1), x0, cw, cur + (size_t)(y + MARGIN) * stride + MARGIN, .05f);
    }
#undef ROW
    free(mem);
}

static void do_tiles(Job *j)
{
    const Filter *f = j->f;
    size_t plane = (size_t)(MAXW + 2 * GUARD) * MAXH;
    float *mem = calloc(2 * plane * CHANNELS + 2 * GUARD, sizeof(float));
    if (!mem) { j->failed = 1; return; }
    int tx = (j->w + TILE_W - 1) / TILE_W, ty = (j->h + TILE_H - 1) / TILE_H;
    for (int t = j->first; t < tx * ty; t += j->step) {
        int x0 = t % tx * TILE_W, y0 = t / tx * TILE_H;
        int cw = j->w - x0 < TILE_W ? j->w - x0 : TILE_W, ch = j->h - y0 < TILE_H ? j->h - y0 : TILE_H;
        int iw = cw + 2 * MARGIN, h = ch + 2 * MARGIN;
        int w = (iw + 31) & ~31, stride = w + 2 * GUARD;
        float *a = mem + GUARD, *b = mem + plane * CHANNELS + 2 * GUARD;
        /* input tile with replicated borders (guards cover x-d and x+d) */
        for (int y = 0; y < h; y++) {
            int sy = y0 + y - MARGIN; sy = sy < 0 ? 0 : sy >= j->h ? j->h - 1 : sy;
            float *o = a + (ptrdiff_t)y * stride - GUARD;
            load_span(j, sy, x0 - MARGIN - GUARD, w + 2 * GUARD, o);
            if (j->off) f->k.scale_row(o, w + 2 * GUARD, j->off, 1.f);
            f->k.scale_row(o, w + 2 * GUARD, -.5f, 4.f);
        }
        float *cur = run_net(f, a, b, 1, LAYERS, DILATION, f->model->w, f->model->b, w, h, stride, cw, ch);
        for (int y = 0; y < ch; y++) finish_row(j, y0 + y, x0, cw, cur + (size_t)(y + MARGIN) * stride + MARGIN, .25f);
    }
    free(mem);
}
#ifdef _WIN32
static void do_job(Job *j) { if (j->f->di) do_tiles_di(j); else do_tiles(j); }
static DWORD WINAPI thread_main(LPVOID p) { do_job(p); return 0; }
#else
static void do_job(Job *j) { if (j->f->di) do_tiles_di(j); else do_tiles(j); }
static void *thread_main(void *p) { do_job(p); return 0; }
#endif

static int process_plane(const Filter *f, const uint8_t *src, int sp, uint8_t *dst, int dp, int w, int h,
                         float off, int flip)
{
    Job job[64]; int n = f->threads, failed = 0;
    for (int i = 0; i < n; i++)
        job[i] = (Job){ f, src, dst, sp, dp, w, h, i, n, 0, off, flip };
#ifdef _WIN32
    HANDLE th[64];
    for (int i = 1; i < n; i++) th[i] = CreateThread(NULL, 0, thread_main, &job[i], 0, NULL);
    do_job(&job[0]);
    for (int i = 1; i < n; i++)
        if (th[i]) { WaitForSingleObject(th[i], INFINITE); CloseHandle(th[i]); } else do_job(&job[i]);
#else
    pthread_t th[64]; int ok[64];
    for (int i = 1; i < n; i++) ok[i] = !pthread_create(&th[i], NULL, thread_main, &job[i]);
    do_job(&job[0]);
    for (int i = 1; i < n; i++) if (ok[i]) pthread_join(th[i], NULL); else do_job(&job[i]);
#endif
    for (int i = 0; i < n; i++) failed |= job[i].failed;
    return !failed;
}

/* second pass over a finished plane */
static int smooth_plane(const Filter *f, uint8_t *dst, int dp, int w, int h, float off)
{
    float *img = malloc((size_t)w * h * sizeof(float));
    if (!img) return 0;
    for (int y = 0; y < h; y++) {
        f->k.load_row(dst + (ptrdiff_t)y * dp, w, f->bits, img + (size_t)y * w);
        f->k.scale_row(img + (size_t)y * w, w, off, 255.f);
    }
    int ok = aa_filter(img, w, h, f->aa, f->threads, &f->k.aa);
    if (ok)
        for (int y = 0; y < h; y++) {
            f->k.scale_row(img + (size_t)y * w, w, 0.f, 1.f / 255.f);
            f->k.scale_row(img + (size_t)y * w, w, -off, 1.f);
            f->k.store_row(img + (size_t)y * w, w, f->bits, dst + (ptrdiff_t)y * dp);
        }
    free(img);
    return ok;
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
static void copy_rows(uint8_t *dst, int dp, const uint8_t *src, int sp, int rs, int first, int step, int h)
{
    for (int y = first; y < h; y += step) memcpy(dst + (ptrdiff_t)y * dp, src + (ptrdiff_t)y * sp, rs);
}

/* one plane of a frame as either host hands it over; rs: bytes per row, chroma: U or V, process: 0 = copy */
typedef struct { const uint8_t *src; int sp; uint8_t *dst; int dp, rs, h, chroma, process; } Plane;

/* one plane of frame n; NULL if fine, else the error text */
static const char *render_plane(const Filter *f, const Plane *p, int n)
{
    int w = p->rs / (f->bits == 8 ? 1 : f->bits == 32 ? 4 : 2);
    /* the di path writes only the rebuilt lines, so start from a copy */
    if (!p->process || f->di) copy_rows(p->dst, p->dp, p->src, p->sp, p->rs, 0, 1, p->h);
    if (!p->process) return NULL;
    float off = p->chroma && f->bits == 32 ? .5f : 0.f;   /* float chroma is centred on 0 */
    int top = (f->field & 1) ^ (f->field > 1 ? n & 1 : 0);
    if (f->di && (p->h & 1)) return "nnsharpenRe: di needs even plane heights";
    if (!process_plane(f, p->src, p->sp, p->dst, p->dp, w, p->h, off, !top)
        || (f->aa > 0 && !smooth_plane(f, p->dst, p->dp, w, p->h, off)))
        return "nnsharpenRe: out of memory";
    if (f->di && f->aa > 0)   /* the source lines stay exactly as they were */
        copy_rows(p->dst, p->dp, p->src, p->sp, p->rs, top ? 0 : 1, 2, p->h);
    return NULL;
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
    AVS_VideoFrame *src = p_avs_get_frame(fi->child, n);
    if (!src) return NULL;
    AVS_VideoFrame *dst = p_newp ? p_newp(fi->env, &fi->vi, src)
                                 : p_avs_new_video_frame_a(fi->env, &fi->vi, AVS_FRAME_ALIGN);
    static const int yuv[4] = { AVS_PLANAR_Y, AVS_PLANAR_U, AVS_PLANAR_V, AVS_PLANAR_A };
    static const int rgb[4] = { AVS_PLANAR_G, AVS_PLANAR_B, AVS_PLANAR_R, AVS_PLANAR_A };
    for (int i = 0; i < 4; i++) {
        int pl = f->rgb ? rgb[i] : yuv[i];
        int rs = p_avs_get_row_size_p(src, pl), h = p_avs_get_height_p(src, pl);
        if (i && (!rs || !h)) continue;
        /* luma or R,G,B; U,V only on request; never alpha */
        int chroma = !f->rgb && (i == 1 || i == 2);
        int process = i == 0 || (f->rgb && i < 3) || (chroma && f->chroma);
        Plane p = { p_avs_get_read_ptr_p(src, pl), p_avs_get_pitch_p(src, pl), p_avs_get_write_ptr_p(dst, pl),
                    p_avs_get_pitch_p(dst, pl), rs, h, chroma, process };
        const char *e = render_plane(f, &p, n);
        if (e) fi->error = e;
    }
    p_avs_release_video_frame(src);
    return dst;
}
static void free_data(Filter *f)
{
#ifdef HAVE_AVX2
    for (int l = 0; l < LAYERS; l++) { _mm_free(f->il[l].w); _mm_free(f->il[l].bias); }
#endif
    free(f);
}
static void AVSC_CC free_filter(AVS_FilterInfo *fi) { free_data(fi->user_data); }
static int AVSC_CC cache_hints(AVS_FilterInfo *fi, int hint, int range)
{
    if (hint == 514 /* AVS_CACHE_INFORM_NUM_THREADS */ && fi->user_data)
        ((Filter *)fi->user_data)->mt = range;       /* the Prefetch() thread count */
    return hint == AVS_CACHE_GET_MTMODE ? 1 /* MT_NICE_FILTER */ : 0;
}
/* type decides the network and the defaults of strength, overshoot and aa */
static void set_type(Filter *f, const char *type, int factor)
{
    int learned = !strncmp(type, "t_", 2);   /* fitted to tritical's sample images */
    f->di = !strcmp(type, "di") ? 1 : !strcmp(type, "di_photo") ? 2 : 0;
    f->strength = learned || f->di ? 1.f : .6f;
    f->overshoot = learned || f->di ? -1.f : 8.f;
    f->aa = learned ? 1.f : 0.f;
    for (int i = 0; i < MODELS; i++)
        if (factor == models[i].factor && !strcmp(type, models[i].type)) f->model = &models[i];
}
static const char *set_opt(Filter *f, int opt)
{
    if (opt < 0 || opt > 9 || opt == 6) return "nnsharpenRe: opt must be 0..5 or 7..9";
    if (!pick_kernels(&f->k, opt, &f->vnni)) return "nnsharpenRe: this CPU does not support the requested opt";
    return NULL;
}
/* checks and last step of the setup, shared by both hosts: NULL if fine, else the error text.
   msg receives the text of a missing weights file */
static const char *finish_setup(Filter *f, int opt, char *msg, size_t msgsize)
{
    static char path[4096];
    const char *e;
    f->overshoot = f->overshoot < 0 ? -1.f : f->overshoot / 255.f;
    if (f->field < 0 || f->field > 3) return "nnsharpenRe: field must be 0..3 (as the field used with nnedi)";
    if (f->threads < 0) f->threads = 0;      /* 0: decided at each frame */
    if (f->threads > 64) f->threads = 64;
    if (!f->model && !f->di) return "nnsharpenRe: type must be bx, lz3, bc6 (factor 2 or 4) or t_bx, t_lz3 (factor 4 only), or di, di_photo";
    if (f->bits != 8 && f->bits != 10 && f->bits != 12 && f->bits != 14 && f->bits != 16 && f->bits != 32)
        return "nnsharpenRe: unsupported bit depth";
    if ((e = set_opt(f, opt))) return e;
    if ((e = load_weights(path, sizeof(path)))) {
        snprintf(msg, msgsize, "%s. Expected: %s", e, path);
        return msg;
    }
#ifdef HAVE_AVX2
    if (f->vnni)
        for (int l = 0; l < (f->di ? DI_LAYERS : LAYERS); l++) {
            int cin = l ? CHANNELS : f->di ? 2 : 1, cout = l == (f->di ? DI_LAYERS : LAYERS) - 1 ? 1 : CHANNELS;
            if (!ilayer_init(&f->il[l], f->di ? di_w[f->di - 1][l] : f->model->w[l], f->di ? di_b[f->di - 1][l] : f->model->b[l], cin, cout,
                             f->di ? DI_DILATION[l] : DILATION[l], f->di ? ACT_DI : ACT_UP)) return "nnsharpenRe: out of memory";
        }
#endif
    return NULL;
}

static AVS_Value AVSC_CC create(AVS_ScriptEnvironment *env, AVS_Value args, void *ud)
{
    (void)ud;
    AVS_FilterInfo *fi;
    AVS_Value clipv = avs_array_elt(args, 0), a;
    AVS_Clip *clip = p_avs_new_c_filter(env, &fi, clipv, 1);
    const char *err = NULL;
    Filter *f = calloc(1, sizeof(*f));
    if (!f) { err = "nnsharpenRe: out of memory"; goto fail; }

#define ARG_F(n, v) if (avs_defined(a = avs_array_elt(args, n))) v = (float)avs_as_float(a)
#define ARG_I(n, d) (a = avs_array_elt(args, n), avs_defined(a) ? avs_as_int(a) : (d))
    int factor = ARG_I(2, 4);
    a = avs_array_elt(args, 1);
    set_type(f, avs_defined(a) ? avs_as_string(a) : "bx", factor);
    ARG_F(3, f->strength); ARG_F(4, f->overshoot);
    f->threads = ARG_I(5, 0);
    ARG_F(6, f->aa);
    f->sx = f->sy = 1.f;
    ARG_F(7, f->sx); ARG_F(8, f->sy);
    a = avs_array_elt(args, 9); f->chroma = avs_defined(a) ? avs_as_bool(a) : 0;
    f->field = ARG_I(10, 1);
    if (!avs_has_video(&fi->vi) || !avs_is_planar(&fi->vi)) {
        err = "nnsharpenRe: input must be planar (Y, YUV or planar RGB); convert YUY2/RGB32/RGB24 first"; goto fail;
    }
    f->bits = p_bits ? p_bits(&fi->vi) : 8;
    f->rgb = p_prgb ? (p_prgb(&fi->vi) || (avs_is_rgb(&fi->vi) && avs_is_planar(&fi->vi))) : 0;
    char msg[4400];
    if ((err = finish_setup(f, ARG_I(11, 0), msg, sizeof(msg)))) {
        if (err == msg) err = p_avs_save_string(env, msg, -1);
        goto fail;
    }
    fi->user_data = f;
    fi->get_frame = get_frame;
    fi->free_filter = free_filter;
    fi->set_cache_hints = cache_hints;
    AVS_Value v = avs_void;
    p_avs_set_to_clip(&v, clip);
    p_avs_release_clip(clip);
    return v;
fail:
    if (f) free_data(f);
    p_avs_release_clip(clip);
    return avs_new_value_error(err);
}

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
    return 1;
}

AVSC_EXPORT const char *AVSC_CC avisynth_c_plugin_init(AVS_ScriptEnvironment *env)
{
    if (!load_api()) return "nnsharpenRe: could not find the AviSynth C interface";
    p_avs_add_function(env, "nnsharpenRe", "c[type]s[factor]i[strength]f[overshoot]f[threads]i[aa]f[xstrength]f[ystrength]f[chroma]b[field]i[opt]i", create, 0);
    return "nnsharpenRe";
}
