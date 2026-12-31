# nnedi4Re

An **unofficial re-imagining** of *nnedi4*, the successor to nnedi3 that its author
(Kevin Stone, "tritical") described on doom9 but never released. Plugin for
AviSynth+ and AviSynth 2.6.

This is **not** tritical's nnedi4, and he has not reviewed or endorsed it. It is nnedi3
modified along the lines of his public posts, with its output compared against the few
sample images he published. Done by real.finder using claude.

## Install
Copy **both** files from `x64` (or `x86`) into your plugins folder:
`nnedi4Re.dll` and `nnedi4Re_weights.bin`.

Classic AviSynth 2.6 needs `LoadCPlugin("nnedi4Re.dll")`; `LoadPlugin` does not work there.

## Use
```
nnedi4Re(field=1)                  # deinterlace, same rate
nnedi4Re(field=-2)                 # bob, parity from the source
nnedi4Re_rpow2(rfactor=4)          # enlarge, built in (no .avsi needed)
```

## Parameters
| name | default | meaning |
|---|---|---|
| field, dh, Y, U, V | -1, false, true | as in nnedi3 |
| nsize, nns, qual | 6, 1, 1 (rpow2: 0, 3, 1) | as in nnedi3 |
| pscrn | 2 | 0 off, 1-4 as nnedi3, 5 new prescreener (slow, experimental) |
| thresh | 0.1 | only for pscrn=5 |
| dilate | 0 (rpow2: 6) | also send neighbours of picked pixels to the net; fixes beaded slanted lines, costs speed |
| threads | 0 | 0 = automatic: all cores, divided by the Prefetch() count (AviSynth+) |
| opt | 0 | 0 auto, 1 plain C, 2 SSE2, 3 AVX2, 4 AVX-VNNI, 5 AVX-512, 6 AVX-512 VNNI |
| border | true | repeat the outer field row (false: mirror, as nnedi3) |

`nnedi4Re_rpow2` also takes `rfactor`, `cshift` ("Spline36Resize"), `fwidth`, `fheight`.

Input: planar Y, YUV or planar RGB, 8-16 bit or float (YUV/RGB in rpow2 needs AviSynth+).
An alpha plane is not interpolated: it is copied, or its lines are doubled with `dh`.

## The C path (opt=1)
Scalar C with no intrinsics, for checking the other paths and for other CPUs. It is much slower
(about 30-50x for 8-bit in our test). It is not bit-identical to the SIMD code, because that uses
the CPU's approximate reciprocal: in our tests 8-bit results differed by up to 4 levels on under
0.1% of pixels. Where the integer prescreeners (pscrn 1-4) decide a pixel differently, high bit
depths can differ by a few 8-bit levels on a very few pixels. The 32-bit DLL still needs SSE2.

## Differences from nnedi3
- Only the `etype=0` (absolute error) predictor set; there is no `etype` or `fapprox`, and `opt` has its own numbers (above).
- 64 of the 70 predictor networks were fine-tuned; the other 6 are nnedi3's.
- The quality gain over nnedi3 is **small** (a few hundredths of a dB in our tests).
- Different handling of the top and bottom rows, and fewer breaks in slanted lines with `dilate`.
- AVX2, AVX-VNNI and AVX-512 code paths for 8-bit; the large speed gain needs AVX-512.

## Status
The source is tested on Linux. The Windows DLLs are cross-compiled with MinGW-w64.
Also reported working on classic AviSynth 2.6.

## Build
Windows: `sh build.sh` in `source` (MinGW-w64). Linux, including ARM64: `sh build_linux.sh`.
The ARM64 build was only tried under emulation.

## License and credits
GPL-2.0-or-later (see `COPYING`). nnedi3 algorithm, weights and SIMD kernels
(C) Kevin Stone (tritical); ports of the kernels by dubhater.
Modifications (C) 2026 real.finder. Done by real.finder using claude.
