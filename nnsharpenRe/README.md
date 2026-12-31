# nnsharpenRe

An **unofficial re-imagining** of *nnsharpen*, a neural sharpener that Kevin Stone
("tritical") showed sample images of on doom9 but never released. Plugin for
AviSynth+, AviSynth 2.6 and VapourSynth (one DLL for all).

None of his code or weights are used, and he has not reviewed or endorsed this. It is a
small convolutional network trained from scratch. Done by real.finder using claude.

## Install
Copy into your plugins folder:
- `nnsharpenRe.dll` and `nnsharpenRe_weights.bin` (from `x64` or `x86`)
- `nnsharpenRe_rpow2.avsi` (needs the nnedi4Re plugin, or nnedi3 with `nnedi3=true`)

Classic AviSynth 2.6 needs `LoadCPlugin("nnsharpenRe.dll")`; `LoadPlugin` does not work there.

VapourSynth (API 4, R55 or newer): put the DLL and the `.bin` file next to each other, in the plugins folder
or anywhere else with `core.std.LoadPlugin`. The `.avsi` is not used.

## Use
```
nnsharpenRe_rpow2(factor=4)                          # nnedi4Re + type "t_bx"
nnsharpenRe_rpow2(factor=2)                          # type "bx"
nnedi4Re(field=1).nnsharpenRe(type="di", field=1)    # clean up after deinterlacing
```
VapourSynth, the same three calls (parameters as below, with 0 and 1 for false and true):
```
core.nnedi4re.nnedi4Re_rpow2(clip, rfactor=4).nnsharpenre.nnsharpenRe(type="t_bx", factor=4)
core.nnedi4re.nnedi4Re_rpow2(clip, rfactor=2).nnsharpenre.nnsharpenRe(type="bx", factor=2)
core.nnedi4re.nnedi4Re(clip, field=1).nnsharpenre.nnsharpenRe(type="di", field=1)
```

## Types
| type | factor | made for |
|---|---|---|
| t_bx, t_lz3 | 4 | imitating tritical's sample images (fitted to them) |
| bx, lz3, bc6 | 2, 4 | undoing box / Lanczos3 / bicubic downscaling |
| di | - | correcting the lines rebuilt by nnedi3 or nnedi4Re, careful with thin lines (anime); `field` (0-3) must match |
| di_photo | - | the same, stronger, for photographic material |

## Parameters
`type`, `factor`, `strength`, `overshoot`, `threads`, `aa` (edge-directed smoothing, 0-1),
`xstrength`, `ystrength` (strength by direction), `chroma` (also process U/V), `field`,
`threads` (0 = automatic: all cores, divided by the Prefetch() count on AviSynth+ or by the
core's threads in VapourSynth),
`opt` (0 auto, 1 plain C, 2 SSE2, 3 AVX2, 4 AVX-VNNI integer, 5 AVX-512, 7 SSE4.1, 8 AVX,
9 NEON).

## What to expect
- The `t_` models were fitted to only five pictures. Behaviour on very different material
  is largely untested.
- Deinterlace correction, PSNR in dB with one field removed from 60 still pictures
  (higher is better):

  | | BSDS500 photos | synthetic line art |
  |---|---|---|
  | nnedi4Re alone | 30.61 | 35.10 |
  | + di | 30.82 | 38.03 |
  | + di_photo | 31.08 | 36.80 |

  Real video may gain less. `di` rarely breaks thin lines but can still fade them a little;
  `strength=0.5` fades them less. `di_photo` can cut thin connections.
- It is a heavy filter. AVX2 or better is strongly recommended.

## Speed
On CPUs with AVX-VNNI and no AVX-512 the integer code is about 1.3x faster than the AVX2
float code, and its output differs from it by at most 1 level on real pictures (more on
random noise). CPUs with AVX-512 use the float code, which is as fast there. AVX2 without
AVX-VNNI is unchanged. `opt=1`, `2`, `3`, `5`, `7`, `8` or `9` gives the float result. The plain C path
(`opt=1`) is a reference and runs on other CPUs; it is very slow.

## Status
The source is tested on Linux. The Windows DLLs are cross-compiled with MinGW-w64.
Also reported working on classic AviSynth 2.6.

## Build
Windows: `sh build.sh` in `source` (MinGW-w64). Linux and macOS, including ARM64: `sh build_linux.sh`.
The ARM64 build was only tried under emulation.

## License
Copyright (C) 2026 real.finder. GPL-2.0-or-later (see `COPYING`).
Done by real.finder using claude. Trained with the BSDS500 image set.
