/*
**   nnsharpenRe v1.0 for AviSynth+ / AviSynth 2.6
**
**   Copyright (C) 2026 real.finder
**   Done by real.finder using claude
**   
**   An unofficial re-imagining of nnsharpen, which Kevin Stone (tritical) described
**   but never released. None of his code or weights are used.
**
**   This program is free software; you can redistribute it and/or modify
**   it under the terms of the GNU General Public License as published by
**   the Free Software Foundation; either version 2 of the License, or
**   (at your option) any later version.
**
**   This program is distributed in the hope that it will be useful,
**   but WITHOUT ANY WARRANTY; without even the implied warranty of
**   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
**   GNU General Public License for more details.
**
**   You should have received a copy of the GNU General Public License along
**   with this program; if not, see <https://www.gnu.org/licenses/>.
*/
/* The network weights live in nnsharpenRe_weights.bin next to the plugin, read once at the first use. */
#define CHANNELS 24
#define LAYERS 7
#define DI_LAYERS 6
#define MODELS 8
#define BLOB_BYTES 1019944u
static const int DILATION[LAYERS] = { 1, 1, 2, 3, 2, 1, 1 };
static const int DI_DILATION[DI_LAYERS] = { 1, 1, 2, 2, 1, 1 };
typedef struct { const char *type; int factor; const float *w[LAYERS], *b[LAYERS]; } Model;
/* file order: the 8 models below, then the "di" and "di_photo" models; per layer: weights[cout*cin*9], bias[cout] */
static Model models[MODELS] = {
    { "bx", 2 }, { "lz3", 2 }, { "bc6", 2 }, { "bx", 4 }, { "lz3", 4 }, { "bc6", 4 }, { "t_bx", 4 }, { "t_lz3", 4 } };
static const float *di_w[2][DI_LAYERS], *di_b[2][DI_LAYERS];   /* 0: "di", 1: "di_photo" */
#define WEIGHTS_NAME "nnsharpenRe_weights.bin"
static const float *blob;
static float *weights_mem;
static void bind_weights(void)
{
    const float *p = blob;
    for (int m = 0; m < MODELS; m++)
        for (int l = 0; l < LAYERS; l++) {
            int cin = l ? CHANNELS : 1, cout = l == LAYERS - 1 ? 1 : CHANNELS;
            models[m].w[l] = p; p += cin * cout * 9; models[m].b[l] = p; p += cout;
        }
    for (int m = 0; m < 2; m++)
        for (int l = 0; l < DI_LAYERS; l++) {
            int cin = l ? CHANNELS : 2, cout = l == DI_LAYERS - 1 ? 1 : CHANNELS;
            di_w[m][l] = p; p += cin * cout * 9; di_b[m][l] = p; p += cout;
        }
}


static int read_weights(FILE *fp)
{
    if (!fp) return 0;
    float *m = _mm_malloc(BLOB_BYTES, 64);
    int ok = m && fread(m, 1, BLOB_BYTES, fp) == BLOB_BYTES && fgetc(fp) == EOF;   /* exact size */
    fclose(fp);
    if (ok) { blob = weights_mem = m; bind_weights(); } else _mm_free(m);
    return ok;
}

/* returns NULL on success, else the error text (path holds the file that was tried) */
static const char *load_weights(char *path, size_t pathsize)
{
    int found = 0;
#ifdef _WIN32
    static SRWLOCK lock = SRWLOCK_INIT;
    AcquireSRWLockExclusive(&lock);
    if (!blob) {
        static WCHAR p[32768];       /* wide characters: the plugin folder may have a non-ASCII name */
        HMODULE me = NULL;
        DWORD len = 0;
        if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                               (LPCWSTR)(void *)&weights_mem, &me))
            len = GetModuleFileNameW(me, p, 32768);
        while (len && p[len - 1] != L'\\' && p[len - 1] != L'/') len--;
        if (len && len + sizeof(WEIGHTS_NAME) < 32768) {
            const char *s = WEIGHTS_NAME;
            WCHAR *o = p + len;
            while ((*o++ = (WCHAR)*s++)) ;
            found = read_weights(_wfopen(p, L"rb"));
            if (!found && !WideCharToMultiByte(CP_ACP, 0, p, -1, path, (int)pathsize, NULL, NULL)) path[0] = 0;
        }
    } else found = 1;
    ReleaseSRWLockExclusive(&lock);
#else
    static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_lock(&lock);
    if (!blob) {
        Dl_info info;
        if (dladdr((void *)&weights_mem, &info) && info.dli_fname) {
            const char *slash = strrchr(info.dli_fname, '/');
            snprintf(path, pathsize, "%.*s%s", slash ? (int)(slash + 1 - info.dli_fname) : 0, info.dli_fname, WEIGHTS_NAME);
            found = read_weights(fopen(path, "rb"));
        }
    } else found = 1;
    pthread_mutex_unlock(&lock);
#endif
    return found ? NULL : "nnsharpenRe: cannot read " WEIGHTS_NAME " (it must be in the same folder as the plugin)";
}
__attribute__((destructor)) static void free_weight_file(void) { _mm_free(weights_mem); }
