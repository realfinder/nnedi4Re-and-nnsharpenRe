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
/* nnedi3's new integer prescreener on 128-bit vectors, included for SSE4.1 and for AVX. Same results as the SSE2 kernel. */
TARGET INL __m128i SUFFIX(sum4)(__m128i a, __m128i b, __m128i c, __m128i d)
{
    return _mm_hadd_epi32(_mm_hadd_epi32(a, b), _mm_hadd_epi32(c, d));
}
static TARGET void SUFFIX(prescreen_new)(const uint8_t *r0, int fs, int w, const int16_t *ws, uint8_t *mask)
{
    const __m128i *wi = (const __m128i *)ws;
    const float *wf = (const float *)(ws + 4 * 64);
    const __m128 abs = _mm_castsi128_ps(_mm_set1_epi32(0x7fffffff)), one = _mm_set1_ps(1.f);
    for (int x = 0; x < w; x += 4) {
        __m128i a[4];
        for (int j = 0; j < 4; j++) a[j] = _mm_setzero_si128();
        for (int i = 0; i < 8; i++) {
            __m128i d = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i *)(r0 + x - 6 + (ptrdiff_t)(i >> 1) * fs + (i & 1) * 8)));
            for (int j = 0; j < 4; j++) a[j] = _mm_add_epi32(a[j], _mm_madd_epi16(d, wi[i * 4 + j]));
        }
        __m128 v = _mm_cvtepi32_ps(SUFFIX(sum4)(a[0], a[1], a[2], a[3]));
        v = _mm_add_ps(_mm_mul_ps(v, _mm_loadu_ps(wf)), _mm_loadu_ps(wf + 4));
        v = _mm_mul_ps(_mm_rcp_ps(_mm_add_ps(_mm_and_ps(v, abs), one)), v);
        __m128 p = _mm_add_ps(_mm_mul_ps(_mm_shuffle_ps(v, v, 0x00), _mm_loadu_ps(wf + 8)), _mm_mul_ps(_mm_shuffle_ps(v, v, 0x55), _mm_loadu_ps(wf + 12)));
        __m128 q = _mm_add_ps(_mm_mul_ps(_mm_shuffle_ps(v, v, 0xaa), _mm_loadu_ps(wf + 16)), _mm_mul_ps(_mm_shuffle_ps(v, v, 0xff), _mm_loadu_ps(wf + 20)));
        p = _mm_add_ps(_mm_add_ps(p, q), _mm_loadu_ps(wf + 24));
        __m128i m = _mm_castps_si128(_mm_cmplt_ps(p, _mm_setzero_ps()));
        m = _mm_packs_epi32(m, m); m = _mm_packs_epi16(m, m);
        int bits = ~_mm_cvtsi128_si32(m) & 0x01010101;
        memcpy(mask + x, &bits, 4);
    }
}
