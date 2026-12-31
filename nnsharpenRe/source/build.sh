#!/bin/sh
# cross-build with MinGW-w64
F="-O3 -fno-math-errno -fno-trapping-math -funroll-loops -std=gnu11 -D_WIN32_WINNT=0x0601 -shared -static-libgcc -Wa,-muse-unaligned-vector-move -I."
x86_64-w64-mingw32-windres nnsharpenRe.rc -O coff -o res_x64.o
x86_64-w64-mingw32-gcc $F nnsharpenRe.c res_x64.o -o nnsharpenRe_x64.dll -s
i686-w64-mingw32-windres nnsharpenRe.rc -O coff -o res_x86.o
i686-w64-mingw32-gcc $F -msse2 -mfpmath=sse -mstackrealign -Wl,--add-stdcall-alias nnsharpenRe.c res_x86.o -o nnsharpenRe_x86.dll -s
rm -f res_x64.o res_x86.o
