# nnsharpenRe_rpow2 - Done by real.finder using claude (GPL-2.0-or-later)
# Enlargement followed by nnsharpen. Needs the nnedi4Re plugin (nnedi4Re_rpow2 is built in) (or nnedi3 with nnedi3=true).
# factor 4: type defaults to "t_bx" (closest to tritical's samples); "t_lz3" for the lz3 look.
# factor 2: type defaults to "bx".   Other types: "bx" | "lz3" | "bc6"
# strength / overshoot: leave unset to use the right defaults for the chosen type.
function nnsharpenRe_rpow2(clip c, int "factor", string "type", float "strength", float "overshoot", int "threads", bool "nnedi3", float "aa", float "xstrength", float "ystrength", bool "chroma", int "opt")
{
    factor = Default(factor, 4)
    type = Default(type, factor == 4 ? "t_bx" : "bx")
    learned = LeftStr(type, 2) == "t_"
    up = Default(nnedi3, false) ? Eval("c.nnedi3_rpow2(rfactor=factor, nsize=1, nns=2, cshift=" + Chr(34) + "spline36resize" + Chr(34) + ")")
    \                           : c.nnedi4Re_rpow2(rfactor=factor, opt=Default(opt, 0))
    return up.nnsharpenRe(type=type, factor=factor, strength=Default(strength, learned ? 1.0 : 0.6),
    \                   overshoot=Default(overshoot, learned ? -1.0 : 8.0), threads=Default(threads, 0), aa=Default(aa, learned ? 1.0 : 0.0),
    \                   xstrength=Default(xstrength, 1.0), ystrength=Default(ystrength, 1.0),
    \                   chroma=Default(chroma, false), opt=Default(opt, 0))
}
