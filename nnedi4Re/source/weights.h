/*
**   nnedi4Re v1.0 for AviSynth+ / AviSynth 2.6
**
**   Copyright (C) 2010-2011 Kevin Stone (tritical) - nnedi3
**   Copyright (C) 2026 real.finder - modifications
**   Done by real.finder using claude
**   
**   An unofficial re-imagining of nnedi4: nnedi3 with a new prescreener and partly
**   retrained predictor weights. Not released or endorsed by tritical.
**   SIMD kernels of nnedi3 by tritical, ports by dubhater.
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
/* The network weights live in nnedi4Re_weights.bin next to the plugin, read once at the first use. */
#define WEIGHTS_NAME "nnedi4Re_weights.bin"
static const float *nn4_blob;
static float *weights_mem;

static int read_weights(FILE *fp)
{
    if (!fp) return 0;
    float *m = _mm_malloc(NN4_BLOB_BYTES, 64);
    int ok = m && fread(m, 1, NN4_BLOB_BYTES, fp) == NN4_BLOB_BYTES && fgetc(fp) == EOF;   /* exact size */
    fclose(fp);
    if (ok) nn4_blob = weights_mem = m; else _mm_free(m);
    return ok;
}

/* returns NULL on success, else the error text (path holds the file that was tried) */
static const char *load_weights(char *path, size_t pathsize)
{
    int found = 0;
#ifdef _WIN32
    static SRWLOCK lock = SRWLOCK_INIT;
    AcquireSRWLockExclusive(&lock);
    if (!nn4_blob) {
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
    if (!nn4_blob) {
        Dl_info info;
        if (dladdr((void *)&weights_mem, &info) && info.dli_fname) {
            const char *slash = strrchr(info.dli_fname, '/');
            snprintf(path, pathsize, "%.*s%s", slash ? (int)(slash + 1 - info.dli_fname) : 0, info.dli_fname, WEIGHTS_NAME);
            found = read_weights(fopen(path, "rb"));
        }
    } else found = 1;
    pthread_mutex_unlock(&lock);
#endif
    return found ? NULL : "nnedi4Re: cannot read " WEIGHTS_NAME " (it must be in the same folder as the plugin)";
}
__attribute__((destructor)) static void free_weight_file(void) { _mm_free(weights_mem); }
