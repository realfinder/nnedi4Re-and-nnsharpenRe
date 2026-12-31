#include <stdio.h>
/* turns the headers written by export.py and di_export.py into nnsharpenRe_weights.bin:
   gcc -I. pack_weights.c -o pack && ./pack */
#include "weights.h"
#include "weights_di.h"
int main(void)
{
    FILE *o = fopen("nnsharpenRe_weights.bin", "wb");
    for (int m = 0; m < MODELS; m++)
        for (int l = 0; l < LAYERS; l++) {
            int cin = l ? CHANNELS : 1, cout = l == LAYERS - 1 ? 1 : CHANNELS;
            fwrite(models[m].w[l], 4, (size_t)cin * cout * 9, o); fwrite(models[m].b[l], 4, cout, o);
        }
    for (int l = 0; l < DI_LAYERS; l++) {
        int cin = l ? CHANNELS : 2, cout = l == DI_LAYERS - 1 ? 1 : CHANNELS;
        fwrite(di_w[l], 4, (size_t)cin * cout * 9, o); fwrite(di_b[l], 4, cout, o);
    }
    printf("%ld\n", ftell(o)); fclose(o);
    for (int m = 0; m < MODELS; m++) printf("    {\"%s\", %d},\n", models[m].type, models[m].factor);
    for (int l = 0; l < DI_LAYERS; l++) printf("%d,", DI_DILATION[l]); printf("\n");
    return 0;
}
