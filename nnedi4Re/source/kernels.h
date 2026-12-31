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
/* Picks the kernels for an instruction set. */
#ifdef NN_X86
#undef TARGET
#undef SUFFIX
#define TARGET __attribute__((target("sse4.1")))
#define SUFFIX(n) n##_sse41
#include "int128.h"
#undef TARGET
#undef SUFFIX
#define TARGET __attribute__((target("avx")))
#define SUFFIX(n) n##_avx
#include "int128.h"
#endif

#define ROWS(k, isa) k->load_row = load_row_##isa; k->store_row = store_row_##isa; k->byte_row = byte_row_##isa; \
    k->cubic_row = cubic_row_##isa; k->cubic_row8 = cubic_row8_##isa; k->dilate_mask = dilate_mask_##isa
#define FLOATS(k, isa) k->predict = predict_##isa; k->ps1 = ps1_##isa; k->ps2 = ps2_##isa

/* opt: 0 auto, 1 plain C, 2 SSE2, 3 AVX2, 4 AVX-VNNI, 5 AVX-512, 6 AVX-512 VNNI, 7 SSE4.1, 8 AVX, 9 NEON.
   Returns 0 if the CPU cannot run it. avx512f: use the AVX-512 dot product in the float predictor */
static int pick_kernels(Kernels *k, int opt, int *avx512f)
{
    *avx512f = 0;
    ROWS(k, base);
    if (opt == 1) {
        FLOATS(k, c);
        k->prescreen_old = prescreen_old_c; k->prescreen_new = prescreen_new_c;
        k->extract = c_extract; k->dot = c_dot; k->combine = c_combine;
        return 1;
    }
    FLOATS(k, base);
#ifdef NN_X86
#define CPU(x) __builtin_cpu_supports(x)
    __builtin_cpu_init();
    int avx2 = CPU("avx2") && CPU("fma"), avx512 = avx2 && CPU("avx512f") && CPU("avx512bw");
    if (!opt)
        opt = avx512 ? CPU("avx512vnni") ? 6 : 5 : avx2 ? CPU("avxvnni") ? 4 : 3 : CPU("avx") ? 8 : CPU("sse4.1") ? 7 : 2;
    k->prescreen_old = prescreen_old_sse2; k->prescreen_new = prescreen_new_sse2;
    k->extract = extract_sse2; k->dot = nnedi3_dotProd_i16_SSE2; k->combine = combine_sse2;
    if (opt == 2) return 1;
    if (opt == 7) {
        ROWS(k, sse41);
        k->prescreen_new = prescreen_new_sse41;      /* the other 8-bit kernels gain nothing over SSE2 */
        return CPU("sse4.1");
    }
    if (opt == 8) {
        ROWS(k, avx); FLOATS(k, avx);
        k->prescreen_new = prescreen_new_avx;
        return CPU("avx");
    }
    ROWS(k, avx2); FLOATS(k, avx2);
    k->prescreen_old = prescreen_old_avx2; k->prescreen_new = prescreen_new_avx2;
    k->extract = extract_avx2; k->combine = combine_avx2;
    if (opt == 3) { k->dot = dot_i16_avx2; return avx2; }
    if (opt == 4) { k->dot = dot_avxvnni; return avx2 && CPU("avxvnni"); }
    if (opt == 5 || opt == 6) {
        int vnni = opt == 6;
        *avx512f = 1;
        k->prescreen_new = vnni ? prescreen_new_avx512vnni : prescreen_new_avx512bw;
        k->dot = vnni ? dot_avx512vnni : dot_avx512bw;
        return avx512 && (!vnni || CPU("avx512vnni"));
    }
    return 0;
#elif defined(NN_NEON)
    k->prescreen_old = prescreen_old_neon; k->prescreen_new = prescreen_new_neon;
    k->extract = extract_neon; k->dot = dot_neon; k->combine = combine_neon;
    return opt == 0 || opt == 9;
#else
    k->prescreen_old = prescreen_old_c; k->prescreen_new = prescreen_new_c;    /* the compiler's vectors in the float kernels only */
    k->extract = c_extract; k->dot = c_dot; k->combine = c_combine;
    return opt == 0;
#endif
}
