Import("source.avsi")
TestSource().ConvertBits(16).nnedi4Re(field=1, nsize=6, nns=1, qual=1, pscrn=2)
