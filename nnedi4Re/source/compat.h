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
/* x86 has _mm_malloc / _mm_free in its intrinsic headers; other CPUs get them here */
#ifndef COMPAT_H
#define COMPAT_H
#include <stdlib.h>
#if defined(__x86_64__) || defined(__i386__)
#define NN_X86 1
#include <xmmintrin.h>
#else
#if defined(__aarch64__) && !defined(__AARCH64EB__)
#define NN_NEON 1
#endif
#ifdef _WIN32
#include <malloc.h>
static inline void *_mm_malloc(size_t n, size_t a) { return _aligned_malloc(n, a); }
static inline void _mm_free(void *p) { _aligned_free(p); }
#else
static inline void *_mm_malloc(size_t n, size_t a) { void *p; return posix_memalign(&p, a, n) ? NULL : p; }
static inline void _mm_free(void *p) { free(p); }
#endif
#endif
#endif
