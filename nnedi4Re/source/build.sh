#!/bin/sh
F="-O3 -fno-math-errno -fno-trapping-math -funroll-loops -std=gnu11 -D_WIN32_WINNT=0x0601 -Wno-psabi -shared -static-libgcc -Wa,-muse-unaligned-vector-move -I."
x86_64-w64-mingw32-windres nnedi4Re.rc -O coff -o res_x64.o
x86_64-w64-mingw32-gcc $F nnedi4Re.c res_x64.o simd_sse2.c -o nnedi4Re_x64.dll -s -lm
i686-w64-mingw32-windres nnedi4Re.rc -O coff -o res_x86.o
i686-w64-mingw32-gcc $F -msse2 -mfpmath=sse -mstackrealign -Wl,--add-stdcall-alias nnedi4Re.c res_x86.o simd_sse2.c -o nnedi4Re_x86.dll -s -lm
rm -f res_x64.o res_x86.o
