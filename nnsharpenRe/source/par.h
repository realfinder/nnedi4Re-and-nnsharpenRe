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
/* run fn(arg, y0, y1) over [0,h) in n row bands */
typedef void (*RowFn)(void *arg, int y0, int y1);
typedef struct { RowFn fn; void *arg; int y0, y1; } Band;
#ifdef _WIN32
static DWORD WINAPI band_main(LPVOID p) { Band *b = p; b->fn(b->arg, b->y0, b->y1); return 0; }
#else
static void *band_main(void *p) { Band *b = p; b->fn(b->arg, b->y0, b->y1); return 0; }
#endif
static void par_rows(int n, RowFn fn, void *arg, int h)
{
    Band b[64];
    if (n > h) n = h < 1 ? 1 : h;
    for (int i = 0; i < n; i++) b[i] = (Band){ fn, arg, (int)((int64_t)h * i / n), (int)((int64_t)h * (i + 1) / n) };
#ifdef _WIN32
    HANDLE th[64];
    for (int i = 1; i < n; i++) th[i] = CreateThread(NULL, 0, band_main, &b[i], 0, NULL);
    band_main(&b[0]);
    for (int i = 1; i < n; i++)
        if (th[i]) { WaitForSingleObject(th[i], INFINITE); CloseHandle(th[i]); } else band_main(&b[i]);
#else
    pthread_t th[64]; int ok[64];
    for (int i = 1; i < n; i++) ok[i] = !pthread_create(&th[i], NULL, band_main, &b[i]);
    band_main(&b[0]);
    for (int i = 1; i < n; i++) if (ok[i]) pthread_join(th[i], NULL); else band_main(&b[i]);
#endif
}
