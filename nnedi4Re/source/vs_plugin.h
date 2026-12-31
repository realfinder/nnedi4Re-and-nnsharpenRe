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
/* The VapourSynth (API 4) side of the plugin: core.nnedi4re.nnedi4Re and core.nnedi4re.nnedi4Re_rpow2.
   Everything that computes pixels is shared with the AviSynth side. */
#include "vapoursynth/VapourSynth4.h"
#define VS_ID "com.github.realfinder.nnedi4re"

typedef struct { Filter *f; VSNode *node; VSVideoInfo vi; } VsData;

static int vs_int(const VSAPI *vs, const VSMap *in, const char *key, int def)
{
    int e, v = vs->mapGetIntSaturated(in, key, 0, &e);
    return e ? def : v;
}

/* is the frame top field first? _Field (single fields) wins over _FieldBased; without either: no, as in AviSynth */
static int vs_parity(const VSAPI *vs, const VSFrame *src)
{
    const VSMap *p = vs->getFramePropertiesRO(src);
    int e, v = vs->mapGetIntSaturated(p, "_Field", 0, &e);
    if (!e) return v == 1;
    v = vs->mapGetIntSaturated(p, "_FieldBased", 0, &e);
    return !e && v == 2;
}

static const VSFrame *VS_CC vs_get_frame(int n, int reason, void *inst, void **fd, VSFrameContext *ctx, VSCore *core, const VSAPI *vs)
{
    const VsData *d = inst;
    int twice = double_rate(d->f), sn = twice ? n / 2 : n;
    (void)fd;
    if (reason == arInitial) { vs->requestFrameFilter(sn, d->node, ctx); return NULL; }
    if (reason != arAllFramesReady) return NULL;
    Filter local = *d->f;
    VSCoreInfo ci;
    vs->getCoreInfo(core, &ci);
    auto_threads(&local, ci.numThreads);
    const VSFrame *src = vs->getFrameFilter(sn, d->node, ctx);
    VSFrame *dst = vs->newVideoFrame(&d->vi.format, d->vi.width, d->vi.height, src, core);
    Plane plane[3];
    int np = d->vi.format.numPlanes;
    for (int i = 0; i < np; i++)
        plane[i] = (Plane){ vs->getReadPtr(src, i), (int)vs->getStride(src, i), vs->getWritePtr(dst, i), (int)vs->getStride(dst, i),
                            vs->getFrameWidth(dst, i) * d->vi.format.bytesPerSample, vs->getFrameHeight(dst, i) };
    int ok = render(&local, plane, np, keep_top(&local, n, vs_parity(vs, src)));
    vs->freeFrame(src);
    if (!ok) {
        vs->setFilterError("nnedi4Re: out of memory", ctx);
        vs->freeFrame(dst);
        return NULL;
    }
    VSMap *p = vs->getFramePropertiesRW(dst);
    vs->mapSetInt(p, "_FieldBased", 0, maReplace);
    vs->mapDeleteKey(p, "_Field");
    if (twice) {
        int e1, e2;
        int64_t num = vs->mapGetInt(p, "_DurationNum", 0, &e1), den = vs->mapGetInt(p, "_DurationDen", 0, &e2);
        if (!e1 && !e2 && num > 0 && den > 0) {
            if (num & 1) den *= 2; else num /= 2;
            vs->mapSetInt(p, "_DurationNum", num, maReplace);
            vs->mapSetInt(p, "_DurationDen", den, maReplace);
        }
    }
    return dst;
}

static void VS_CC vs_free(void *inst, VSCore *core, const VSAPI *vs)
{
    VsData *d = inst;
    (void)core;
    vs->freeNode(d->node);
    if (d->f) free_weights(d->f);
    free(d);
}

static void VS_CC vs_create(const VSMap *in, VSMap *out, void *ud, VSCore *core, const VSAPI *vs)
{
    (void)ud;
    const char *err = NULL;
    char msg[4400];
    int e;
    VsData *d = calloc(1, sizeof(*d));
    Filter *f = calloc(1, sizeof(*f));
    if (!d || !f) { free(d); free(f); vs->mapSetError(out, "nnedi4Re: out of memory"); return; }
    d->f = f;
    d->node = vs->mapGetNode(in, "clip", 0, NULL);
    d->vi = *vs->getVideoInfo(d->node);
    VSVideoInfo *vi = &d->vi;
    f->field = vs_int(vs, in, "field", -1);
    f->dh = !!vs_int(vs, in, "dh", 0);
    f->nsize = vs_int(vs, in, "nsize", 6);
    f->nns = vs_int(vs, in, "nns", 1);
    f->qual = vs_int(vs, in, "qual", 1);
    f->pscrn = vs_int(vs, in, "pscrn", 2);
    f->thresh = vs->mapGetFloatSaturated(in, "thresh", 0, &e);
    if (e) f->thresh = .1f;
    f->threads = vs_int(vs, in, "threads", 0);
    f->border = !!vs_int(vs, in, "border", 1);
    f->dilate = vs_int(vs, in, "dilate", 0);
    int np = vs->mapNumElements(in, "planes");
    for (int i = 0; i < 3; i++) f->proc[i] = np <= 0;
    for (int i = 0; i < np; i++) {
        int p = vs->mapGetIntSaturated(in, "planes", i, NULL);
        if (p < 0 || p >= vi->format.numPlanes) { err = "nnedi4Re: planes: no such plane"; goto fail; }
        if (f->proc[p]) { err = "nnedi4Re: planes: plane given twice"; goto fail; }
        f->proc[p] = 1;
    }
    if (vi->format.colorFamily == cfUndefined || vi->width < 1 || vi->height < 1) {
        err = "nnedi4Re: the clip must have a constant format and size"; goto fail;
    }
    f->bits = vi->format.bitsPerSample;
    if ((vi->format.sampleType == stFloat) != (f->bits == 32)) { err = "nnedi4Re: unsupported bit depth"; goto fail; }
    if ((err = check_args(f))) goto fail;
    f->rgb = vi->format.colorFamily == cfRGB;
    if (double_rate(f)) {
        if (vi->numFrames > 0x3fffffff) { err = "nnedi4Re: clip too long"; goto fail; }
        vi->numFrames *= 2;
        if (vi->fpsNum > 0 && vi->fpsDen > 0) { if (vi->fpsDen & 1) vi->fpsNum *= 2; else vi->fpsDen /= 2; }
    }
    if (f->dh) vi->height *= 2;
    int ph = vi->height >> vi->format.subSamplingH;
    if (ph < 4 || (ph & 1) || (vi->height & 1)) { err = "nnedi4Re: plane height must be even and at least 4"; goto fail; }
    if ((err = finish_setup(f, vs_int(vs, in, "opt", 0), msg, sizeof(msg)))) goto fail;
    VSFilterDependency dep[] = { { d->node, double_rate(f) ? rpGeneral : rpStrictSpatial } };
    vs->createVideoFilter(out, "nnedi4Re", vi, vs_get_frame, vs_free, fmParallel, dep, 1, d, core);
    return;
fail:
    vs->mapSetError(out, err);
    vs_free(d, core, vs);
}

/* ---- nnedi4Re_rpow2: the same chain as rpow2.h, built from the core's own std and resize functions ---- */
typedef struct { const VSAPI *vs; VSCore *core; const VSMap *in; char err[512]; } VsRp;

/* runs plugin.fn(args) and returns the clip, NULL on error; frees args */
static VSNode *vrp_call(VsRp *r, const char *id, const char *fn, VSMap *args)
{
    const VSAPI *vs = r->vs;
    VSNode *o = NULL;
    VSPlugin *pl = vs->getPluginByID(id, r->core);
    VSMap *ret = pl ? vs->invoke(pl, fn, args) : NULL;
    const char *e = ret ? vs->mapGetError(ret) : "plugin not found";
    if (e) snprintf(r->err, sizeof(r->err), "nnedi4Re_rpow2: %s: %s", fn, e);
    else o = vs->mapGetNode(ret, "clip", 0, NULL);
    vs->freeMap(ret);
    vs->freeMap(args);
    return o;
}
static VSMap *vrp_args(VsRp *r, VSNode *v)      /* takes over v */
{
    VSMap *m = r->vs->createMap();
    r->vs->mapConsumeNode(m, "clip", v, maReplace);
    return m;
}
/* every function below takes over v and passes a NULL on */
static VSNode *vrp_std(VsRp *r, const char *fn, VSNode *v)
{
    return v ? vrp_call(r, "com.vapoursynth.std", fn, vrp_args(r, v)) : NULL;
}
static VSNode *vrp_double(VsRp *r, VSNode *v)
{
    static const struct { const char *name; int def; } ints[] = {    /* enlargement defaults: nsize 0, nns 3, dilate 6 */
        { "nsize", 0 }, { "nns", 3 }, { "qual", 1 }, { "pscrn", 2 }, { "threads", 0 }, { "border", 1 }, { "dilate", 6 }, { "opt", 0 } };
    if (!v) return NULL;
    const VSAPI *vs = r->vs;
    VSMap *m = vrp_args(r, v);
    int e;
    double t = vs->mapGetFloat(r->in, "thresh", 0, &e);
    if (!e) vs->mapSetFloat(m, "thresh", t, maReplace);
    vs->mapSetInt(m, "dh", 1, maReplace);
    vs->mapSetInt(m, "field", 1, maReplace);
    for (size_t i = 0; i < sizeof(ints) / sizeof(*ints); i++)
        vs->mapSetInt(m, ints[i].name, vs_int(vs, r->in, ints[i].name, ints[i].def), maReplace);
    return vrp_call(r, VS_ID, "nnedi4Re", m);
}
/* enlarge a single-plane clip and move it back by (dx, dy) pixels of the enlarged plane, resizing to ow x oh */
static VSNode *vrp_plane(VsRp *r, VSNode *v, int rfactor, const char *cshift, double dx, double dy, int ow, int oh)
{
    const VSAPI *vs = r->vs;
    for (int f = 1; f < rfactor; f *= 2) {
        v = vrp_double(r, v);
        v = vrp_std(r, "Transpose", v);       /* Transpose + FlipHorizontal = TurnRight */
        v = vrp_std(r, "FlipHorizontal", v);
        v = vrp_double(r, v);
        v = vrp_std(r, "FlipHorizontal", v);  /* and back: TurnLeft */
        v = vrp_std(r, "Transpose", v);
    }
    if (!v) return NULL;
    const VSVideoInfo *vi = vs->getVideoInfo(v);
    int w = vi->width, h = vi->height;
    VSMap *m = vrp_args(r, v);
    vs->mapSetInt(m, "width", ow ? ow : w, maReplace);
    vs->mapSetInt(m, "height", oh ? oh : h, maReplace);
    vs->mapSetFloat(m, "src_left", -dx, maReplace);
    vs->mapSetFloat(m, "src_top", -dy, maReplace);
    vs->mapSetFloat(m, "src_width", w, maReplace);
    vs->mapSetFloat(m, "src_height", h, maReplace);
    return vrp_call(r, "com.vapoursynth.resize", cshift, m);
}
static VSNode *vrp_shuffle(VsRp *r, VSNode *const *clips, int n, int plane, int family)
{
    VSMap *m = r->vs->createMap();
    for (int i = 0; i < n; i++) {
        r->vs->mapSetNode(m, "clips", clips[i], maAppend);
        r->vs->mapSetInt(m, "planes", plane, maAppend);
    }
    r->vs->mapSetInt(m, "colorfamily", family, maReplace);
    return vrp_call(r, "com.vapoursynth.std", "ShufflePlanes", m);
}

static void VS_CC vs_create_rpow2(const VSMap *in, VSMap *out, void *ud, VSCore *core, const VSAPI *vs)
{
    (void)ud;
    VsRp r = { vs, core, in, "" };
    int e, rfactor = vs_int(vs, in, "rfactor", 2), fw = vs_int(vs, in, "fwidth", 0), fh = vs_int(vs, in, "fheight", 0);
    const char *cs = vs->mapGetData(in, "cshift", 0, &e);
    char cshift[64];
    if (e) cs = "Spline36";
    /* AviSynth's "Spline36Resize" is accepted for "Spline36" */
    size_t len = strlen(cs);
    if (len > 6 && !strcmp(cs + len - 6, "Resize")) len -= 6;
    snprintf(cshift, sizeof(cshift), "%.*s", len < sizeof(cshift) ? (int)len : (int)sizeof(cshift) - 1, cs);
    if (rfactor < 2 || rfactor > 1024 || (rfactor & (rfactor - 1))) {
        vs->mapSetError(out, "nnedi4Re_rpow2: rfactor must be 2, 4, 8, ..."); return;
    }
    if (fw < 0 || fh < 0) { vs->mapSetError(out, "nnedi4Re_rpow2: fwidth and fheight must not be negative"); return; }
    VSNode *src = vs->mapGetNode(in, "clip", 0, NULL), *pl[3] = { 0 }, *res = NULL;
    const VSVideoFormat fmt = vs->getVideoInfo(src)->format;
    if (fmt.colorFamily == cfUndefined) {
        vs->freeNode(src);
        vs->mapSetError(out, "nnedi4Re_rpow2: the clip must have a constant format"); return;
    }
    double d = (rfactor - 1) / 2.0;
    int ok = 1;
    for (int i = 0; i < fmt.numPlanes && ok; i++) {
        int sw = i ? fmt.subSamplingW : 0, sh = i ? fmt.subSamplingH : 0;
        VSNode *one = fmt.numPlanes == 1 ? vs->addNodeRef(src) : vrp_shuffle(&r, &src, 1, i, cfGray);
        pl[i] = vrp_plane(&r, one, rfactor, cshift, sw ? d / 2.0 : d, d, fw >> sw, fh >> sh);
        ok = pl[i] != NULL;
    }
    if (ok && fmt.numPlanes == 1) { res = pl[0]; pl[0] = NULL; }
    else if (ok && (res = vrp_shuffle(&r, pl, 3, 0, fmt.colorFamily)) && fmt.colorFamily == cfRGB) {
        /* the matrix was dropped with the split into single planes */
        VSMap *m = vrp_args(&r, res);
        vs->mapSetInt(m, "intval", 0, maReplace);
        vs->mapSetData(m, "prop", "_Matrix", -1, dtUtf8, maReplace);
        res = vrp_call(&r, "com.vapoursynth.std", "SetFrameProp", m);
    }
    for (int i = 0; i < 3; i++) vs->freeNode(pl[i]);
    vs->freeNode(src);
    if (res) vs->mapConsumeNode(out, "clip", res, maReplace);
    else vs->mapSetError(out, r.err);
}

VS_EXTERNAL_API(void) VapourSynthPluginInit2(VSPlugin *plugin, const VSPLUGINAPI *api)
{
    api->configPlugin(VS_ID, "nnedi4re", "nnedi4Re: neural deinterlacer and enlarger", VS_MAKE_VERSION(1, 0), VAPOURSYNTH_API_VERSION, 0, plugin);
    api->registerFunction("nnedi4Re",
        "clip:vnode;field:int:opt;dh:int:opt;planes:int[]:opt;nsize:int:opt;nns:int:opt;qual:int:opt;pscrn:int:opt;"
        "thresh:float:opt;threads:int:opt;border:int:opt;dilate:int:opt;opt:int:opt;", "clip:vnode;", vs_create, NULL, plugin);
    api->registerFunction("nnedi4Re_rpow2",
        "clip:vnode;rfactor:int:opt;nsize:int:opt;nns:int:opt;qual:int:opt;pscrn:int:opt;thresh:float:opt;threads:int:opt;"
        "border:int:opt;cshift:data:opt;fwidth:int:opt;fheight:int:opt;dilate:int:opt;opt:int:opt;", "clip:vnode;", vs_create_rpow2, NULL, plugin);
}
