# nnedi4Re and nnsharpenRe

Unofficial re-imaginings of two AviSynth filters that Kevin Stone ("tritical", author of
nnedi3) described on doom9 but never released. The "Re" suffix marks that these are
**not** his filters, although we worked to get close to his sample images.
Done by real.finder using claude.

| plugin | what it does | based on |
|---|---|---|
| **nnedi4Re** | neural deinterlacer and 2x/4x enlarger | nnedi3, with a changed prescreener and partly retrained predictor |
| **nnsharpenRe** | neural sharpener, plus a correction pass for deinterlacing | a new small network trained from scratch |

Both are for AviSynth+, AviSynth 2.6 (on classic 2.6 load them with `LoadCPlugin`) and VapourSynth (API 4), in x64 and
x86 (VapourSynth: x64 only), and keep their weights in a `.bin` file that must sit next to the DLL. Each archive has its own README
with installation, parameters and limitations.

Copyright (C) 2026 real.finder (nnedi3 parts (C) 2010-2011 Kevin Stone).
Licensed under GPL-2.0-or-later.

## Thanks
To tritical for nnedi3.
