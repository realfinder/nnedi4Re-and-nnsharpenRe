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
/* nnedi4Re_rpow2: repeated nnedi4(dh=true) in both directions, then the centre shift is undone plane by plane.
   Built from the host's own TurnRight / TurnLeft / resizer, so it matches the former script function. */
typedef struct {
    AVS_ScriptEnvironment *env;
    int nargs;                       /* nnedi4 settings forwarded to every pass */
    AVS_Value args[9];
    const char *names[9];
    const char *cshift;
    char err[256];
} Rp;

static AVS_Value avs_new_value_clip_copy(AVS_Value v);
static AVS_Value rp_call(Rp *r, const char *fn, AVS_Value *args, int n, const char **names)
{
    AVS_Value v = p_avs_invoke(r->env, fn, avs_new_value_array(args, n), names);
    if (avs_is_error(v) && !r->err[0]) snprintf(r->err, sizeof(r->err), "nnedi4Re_rpow2: %s: %s", fn, avs_as_error(v));
    return v;
}

static AVS_Value avs_new_value_clip_copy(AVS_Value v)
{
    AVS_Value o;
    p_avs_copy_value(&o, v);
    return o;
}

/* every function below takes ownership of v */
static AVS_Value rp_unary(Rp *r, const char *fn, AVS_Value v)
{
    if (avs_is_error(v)) return v;
    AVS_Value o = rp_call(r, fn, &v, 1, NULL);
    p_avs_release_value(v);
    return o;
}

static AVS_Value rp_double(Rp *r, AVS_Value v)     /* one vertical pass */
{
    if (avs_is_error(v)) return v;
    AVS_Value a[12];
    const char *names[12];
    int n = 0;
    a[n] = v; names[n++] = NULL;
    a[n] = avs_new_value_bool(1); names[n++] = "dh";
    a[n] = avs_new_value_int(1); names[n++] = "field";
    for (int i = 0; i < r->nargs; i++) { a[n] = r->args[i]; names[n++] = r->names[i]; }
    AVS_Value o = rp_call(r, "nnedi4Re", a, n, names);
    p_avs_release_value(v);
    return o;
}

/* enlarge a single-plane clip and move it back by (dx, dy) source-scaled pixels, resizing to ow x oh */
static AVS_Value rp_plane(Rp *r, AVS_Value v, int rfactor, double dx, double dy, int ow, int oh)
{
    for (int f = 1; f < rfactor; f *= 2) {
        v = rp_double(r, v);
        v = rp_unary(r, "TurnRight", v);
        v = rp_double(r, v);
        v = rp_unary(r, "TurnLeft", v);
    }
    if (avs_is_error(v)) return v;
    AVS_Clip *c = p_avs_take_clip(v, r->env);
    const AVS_VideoInfo *vi = p_avs_get_video_info(c);
    int w = vi->width, h = vi->height;
    p_avs_release_clip(c);
    AVS_Value a[7] = { v, avs_new_value_int(ow ? ow : w), avs_new_value_int(oh ? oh : h),
                       avs_new_value_float((float)-dx), avs_new_value_float((float)-dy),
                       avs_new_value_float((float)w), avs_new_value_float((float)h) };
    const char *names[7] = { NULL, NULL, NULL, "src_left", "src_top", "src_width", "src_height" };
    AVS_Value o = rp_call(r, r->cshift, a, 7, names);
    p_avs_release_value(v);
    return o;
}

static AVS_Value AVSC_CC create_rpow2(AVS_ScriptEnvironment *env, AVS_Value args, void *ud)
{
    static const char *const fwd[] = { "nsize", "nns", "qual", "pscrn", "thresh", "threads", "border" };
    Rp r = { 0 };
    AVS_Value a, src = avs_array_elt(args, 0), result;
    r.env = env;
    int rfactor = avs_defined(a = avs_array_elt(args, 1)) ? avs_as_int(a) : 2;
    if (rfactor < 2 || rfactor > 1024 || (rfactor & (rfactor - 1)))
        return avs_new_value_error("nnedi4Re_rpow2: rfactor must be 2, 4, 8, ...");
    for (int i = 0; i < 7; i++) {
        a = avs_array_elt(args, 2 + i);
        if (!avs_defined(a)) {
            if (i == 0) a = avs_new_value_int(0);          /* enlargement defaults: nsize 0, nns 3 */
            else if (i == 1) a = avs_new_value_int(3);
            else continue;
        }
        r.args[r.nargs] = a; r.names[r.nargs++] = fwd[i];
    }
    a = avs_array_elt(args, 12);                           /* enlargement default: dilate 6 */
    r.args[r.nargs] = avs_defined(a) ? a : avs_new_value_int(6); r.names[r.nargs++] = "dilate";
    a = avs_array_elt(args, 13);
    if (avs_defined(a)) { r.args[r.nargs] = a; r.names[r.nargs++] = "opt"; }
    r.cshift = avs_defined(a = avs_array_elt(args, 9)) ? avs_as_string(a) : "Spline36Resize";
    int fw = avs_defined(a = avs_array_elt(args, 10)) ? avs_as_int(a) : 0;
    int fh = avs_defined(a = avs_array_elt(args, 11)) ? avs_as_int(a) : 0;

    AVS_Clip *c = p_avs_take_clip(src, env);
    const AVS_VideoInfo *vi = p_avs_get_video_info(c);
    int planar = avs_is_planar(vi), y_only = p_is_y && p_is_y(vi);
    int rgb = (p_prgb && p_prgb(vi)) || (p_is_rgba && p_is_rgba(vi)), is444 = (p_is444 && p_is444(vi)) || rgb;
    int comps = (p_is_yuva && p_is_yuva(vi)) || (p_is_rgba && p_is_rgba(vi)) ? 4 : 3;
    if (p_is_y8 && p_is_y8(vi)) y_only = 1;              /* classic AviSynth 2.6 */
    int sw = 0, sh = 0, width = vi->width, height = vi->height;
    if (planar && !y_only && !is444) {
        sw = p_avs_get_plane_width_subsampling(vi, AVS_PLANAR_U);
        sh = p_avs_get_plane_height_subsampling(vi, AVS_PLANAR_U);
    }
    p_avs_release_clip(c);
    if (!planar) return avs_new_value_error("nnedi4Re_rpow2: planar input only");

    double d = (rfactor - 1) / 2.0;
    AVS_Value copy;
    p_avs_copy_value(&copy, src);
    if (y_only) {
        result = rp_plane(&r, copy, rfactor, d, d, fw, fh);
    } else {
        static const char *const ex_yuv[4] = { "ExtractY", "ExtractU", "ExtractV", "ExtractA" };
        static const char *const ex_rgb[4] = { "ExtractG", "ExtractB", "ExtractR", "ExtractA" };
        AVS_Value pl[4], combine[8];
        const char *names[8] = { 0 };
        int n = 0, failed = 0;
        for (int i = 0; i < comps && !failed; i++) {
            int chroma = !rgb && (i == 1 || i == 2);
            AVS_Value one = rp_call(&r, rgb ? ex_rgb[i] : ex_yuv[i], &copy, 1, NULL);
            pl[i] = rp_plane(&r, one, rfactor, chroma && !is444 ? d / 2.0 : d, d,
                             chroma ? fw >> sw : fw, chroma ? fh >> sh : fh);
            failed = avs_is_error(pl[i]);
            n = i + 1;
        }
        p_avs_release_value(copy);
        if (failed) result = pl[n - 1];
        else {
            int m = 0;
            for (int i = 0; i < comps; i++) combine[m++] = pl[i];
            combine[m] = avs_new_value_string(rgb ? (comps == 4 ? "GBRA" : "GBR") : (comps == 4 ? "YUVA" : "YUV"));
            names[m++] = "planes";
            combine[m] = avs_new_value_string(comps == 4 ? "YYYY" : "YYY");
            names[m++] = "source_planes";
            /* a clip of the output's size and format, used only as the template for CombinePlanes */
            AVS_Value sz[3] = { avs_new_value_clip_copy(src), avs_new_value_int(fw ? fw : width * rfactor),
                                avs_new_value_int(fh ? fh : height * rfactor) };
            AVS_Value like = rp_call(&r, "PointResize", sz, 3, NULL);
            p_avs_release_value(sz[0]);
            combine[m] = like; names[m++] = "sample_clip";
            result = rp_call(&r, "CombinePlanes", combine, m, names);
            p_avs_release_value(like);
            for (int i = 0; i < comps; i++) p_avs_release_value(pl[i]);
        }
        /* an error part way leaves the finished planes to be freed with the environment */
    }
    (void)ud;
    if (avs_is_error(result)) return avs_new_value_error(p_avs_save_string(env, r.err, -1));
    return result;
}
