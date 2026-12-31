#!/bin/sh
# Linux and macOS, with GCC or Clang. Cross build: CC=aarch64-linux-gnu-gcc sh build_linux.sh
CC=${CC:-cc}
EXT=so; [ "$(uname)" = Darwin ] && EXT=dylib
case $($CC -dumpmachine) in
    x86_64*|i?86*) F="-Wa,-muse-unaligned-vector-move" ;;
    *) F="-ffp-contract=off" ;;   # no fused multiply-add: same output as the C path on x86
esac
$CC -O3 -fno-math-errno -fno-trapping-math -std=gnu11 -Wno-psabi -shared -fPIC -I. $F nnedi4Re.c simd_sse2.c -o nnedi4Re.$EXT -lpthread -ldl -lm
