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
/* The VapourSynth (API 4) side of the plugin: core.nnsharpenre.nnsharpenRe.
   Everything that computes pixels is shared with the AviSynth side. */
#include "vapoursynth/VapourSynth4.h"

typedef struct { Filter *f; VSNode *node; const VSVideoInfo *vi; } VsData;

static int vs_int(const VSAPI *vs, const VSMap *in, const char *key, int def)
{
    int e, v = vs->mapGetIntSaturated(in, key, 0, &e);
    return e ? def : v;
}
static float vs_float(const VSAPI *vs, const VSMap *in, const char *key, float def)
{
    int e; float v = vs->mapGetFloatSaturated(in, key, 0, &e);
    return e ? def : v;
}

static const VSFrame *VS_CC vs_get_frame(int n, int reason, void *inst, void **fd, VSFrameContext *ctx, VSCore *core, const VSAPI *vs)
{
    const VsData *d = inst;
    (void)fd;
    if (reason == arInitial) { vs->requestFrameFilter(n, d->node, ctx); return NULL; }
    if (reason != arAllFramesReady) return NULL;
    Filter local = *d->f;
    VSCoreInfo ci;
    vs->getCoreInfo(core, &ci);
    auto_threads(&local, ci.numThreads);
    const VSVideoFormat *fmt = &d->vi->format;
    const VSFrame *src = vs->getFrameFilter(n, d->node, ctx);
    VSFrame *dst = vs->newVideoFrame(fmt, d->vi->width, d->vi->height, src, core);
    const char *err = NULL;
    for (int i = 0; i < fmt->numPlanes && !err; i++) {
        int chroma = !local.rgb && i;
        Plane p = { vs->getReadPtr(src, i), (int)vs->getStride(src, i), vs->getWritePtr(dst, i), (int)vs->getStride(dst, i),
                    vs->getFrameWidth(src, i) * fmt->bytesPerSample, vs->getFrameHeight(src, i), chroma, !chroma || local.chroma };
        err = render_plane(&local, &p, n);
    }
    vs->freeFrame(src);
    if (err) {
        vs->setFilterError(err, ctx);
        vs->freeFrame(dst);
        return NULL;
    }
    return dst;
}

static void VS_CC vs_free(void *inst, VSCore *core, const VSAPI *vs)
{
    VsData *d = inst;
    (void)core;
    vs->freeNode(d->node);
    free_data(d->f);
    free(d);
}

static void VS_CC vs_create(const VSMap *in, VSMap *out, void *ud, VSCore *core, const VSAPI *vs)
{
    (void)ud;
    const char *err = NULL, *type;
    char msg[4400];
    int e;
    VsData *d = calloc(1, sizeof(*d));
    Filter *f = calloc(1, sizeof(*f));
    if (!d || !f) { free(d); free(f); vs->mapSetError(out, "nnsharpenRe: out of memory"); return; }
    d->f = f;
    d->node = vs->mapGetNode(in, "clip", 0, NULL);
    d->vi = vs->getVideoInfo(d->node);
    const VSVideoFormat *fmt = &d->vi->format;
    type = vs->mapGetData(in, "type", 0, &e);
    set_type(f, e ? "bx" : type, vs_int(vs, in, "factor", 4));
    f->strength = vs_float(vs, in, "strength", f->strength);
    f->overshoot = vs_float(vs, in, "overshoot", f->overshoot);
    f->threads = vs_int(vs, in, "threads", 0);
    f->aa = vs_float(vs, in, "aa", f->aa);
    f->sx = vs_float(vs, in, "xstrength", 1.f);
    f->sy = vs_float(vs, in, "ystrength", 1.f);
    f->chroma = !!vs_int(vs, in, "chroma", 0);
    f->field = vs_int(vs, in, "field", 1);
    f->bits = fmt->bitsPerSample;
    f->rgb = fmt->colorFamily == cfRGB;
    if (fmt->colorFamily == cfUndefined || d->vi->width < 1 || d->vi->height < 1)
        err = "nnsharpenRe: the clip must have a constant format and size";
    else if ((fmt->sampleType == stFloat) != (f->bits == 32))
        err = "nnsharpenRe: unsupported bit depth";
    else if (f->di && ((d->vi->height & 1) || (f->chroma && ((d->vi->height >> fmt->subSamplingH) & 1))))
        err = "nnsharpenRe: di needs even plane heights";
    else
        err = finish_setup(f, vs_int(vs, in, "opt", 0), msg, sizeof(msg));
    if (err) {
        vs->mapSetError(out, err);
        vs_free(d, core, vs);
        return;
    }
    VSFilterDependency dep[] = { { d->node, rpStrictSpatial } };
    vs->createVideoFilter(out, "nnsharpenRe", d->vi, vs_get_frame, vs_free, fmParallel, dep, 1, d, core);
}

VS_EXTERNAL_API(void) VapourSynthPluginInit2(VSPlugin *plugin, const VSPLUGINAPI *api)
{
    api->configPlugin("com.github.realfinder.nnsharpenre", "nnsharpenre", "nnsharpenRe: neural sharpener",
                      VS_MAKE_VERSION(1, 0), VAPOURSYNTH_API_VERSION, 0, plugin);
    api->registerFunction("nnsharpenRe",
        "clip:vnode;type:data:opt;factor:int:opt;strength:float:opt;overshoot:float:opt;threads:int:opt;aa:float:opt;"
        "xstrength:float:opt;ystrength:float:opt;chroma:int:opt;field:int:opt;opt:int:opt;", "clip:vnode;", vs_create, NULL, plugin);
}
