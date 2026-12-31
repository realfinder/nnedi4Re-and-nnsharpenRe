#!/bin/sh
# Linux (and a starting point for other systems with GCC). Cross build: CC=aarch64-linux-gnu-gcc sh build_linux.sh
CC=${CC:-cc}
case $($CC -dumpmachine) in
    x86_64*|i?86*) F="-Wa,-muse-unaligned-vector-move" ;;
    *) F="-ffp-contract=off" ;;   # no fused multiply-add: same output as the C path on x86
esac
$CC -O3 -std=gnu11 -Wno-psabi -shared -fPIC -I. $F nnedi4Re.c simd_sse2.c -o nnedi4Re.so -lpthread -ldl -lm
