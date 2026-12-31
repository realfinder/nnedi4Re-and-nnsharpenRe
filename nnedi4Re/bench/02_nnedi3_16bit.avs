Import("source.avsi")
TestSource().ConvertBits(16).nnedi3(field=1, nsize=6, nns=1, qual=1, pscrn=2, etype=0)
