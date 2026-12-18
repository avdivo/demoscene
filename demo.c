#include <SDL.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <time.h>

#define W 1280
#define H 720
#define FPS 60
#define DUR 36.0f
#define NF ((int)(DUR * FPS))
#define PI 3.14159265358979323846f
#define TAU 6.283185307179586f
#define SR 44100
#define MN ((int)(DUR * SR))

static inline float clampf(float v, float a, float b) { return v < a ? a : (v > b ? b : v); }
static inline float smoothf(float a, float b, float t) {
    float x = clampf((t - a) / (b - a), 0.0f, 1.0f);
    return x * x * (3.0f - 2.0f * x);
}
static float bump(float a, float b, float c, float d, float t) {
    return smoothf(a, b, t) * (1.0f - smoothf(c, d, t));
}

static float sinT[4096], pal[256][3];
static float *radMap, *angMap, *depMap;
static float *fb;
static uint8_t *frameBuf;

static uint32_t frng = 0x9E3779B9u;
static inline float frnd(void) {
    frng ^= frng << 13; frng ^= frng >> 17; frng ^= frng << 5;
    return (float)(frng & 0xFFFFFF) / 8388608.0f - 1.0f;
}

static void init_tables(void) {
    for (int i = 0; i < 4096; i++) sinT[i] = sinf(i * TAU / 4096.0f);
    for (int i = 0; i < 256; i++) {
        float h = i / 256.0f;
        float r = 0.5f + 0.5f * sinf(h * TAU + 0.0f);
        float g = 0.5f + 0.5f * sinf(h * TAU + 2.094f);
        float b = 0.5f + 0.5f * sinf(h * TAU + 4.188f);
        pal[i][0] = r * r; pal[i][1] = g * g; pal[i][2] = b * b;
    }
    radMap = malloc(sizeof(float) * W * H);
    angMap = malloc(sizeof(float) * W * H);
    depMap = malloc(sizeof(float) * W * H);
    for (int y = 0; y < H; y++) {
        for (int x = 0; x < W; x++) {
            float dx = x - W * 0.5f, dy = y - H * 0.5f;
            float r = sqrtf(dx * dx + dy * dy);
            int i = y * W + x;
            radMap[i] = r;
            angMap[i] = atan2f(dy, dx) / TAU + 0.5f;
            depMap[i] = 60.0f / (r + 45.0f);
        }
    }
    fb = malloc(sizeof(float) * W * H * 3);
    frameBuf = malloc(W * H * 3);
}

static inline void blit_add(float cx, float cy, float R, float r, float g, float b, float inten) {
    if (inten <= 0.0005f) return;
    int x0 = (int)floorf(cx - R), x1 = (int)ceilf(cx + R);
    int y0 = (int)floorf(cy - R), y1 = (int)ceilf(cy + R);
    if (x1 < 0 || y1 < 0 || x0 >= W || y0 >= H) return;
    if (x0 < 0) x0 = 0; if (y0 < 0) y0 = 0;
    if (x1 >= W) x1 = W - 1; if (y1 >= H) y1 = H - 1;
    float inv = 1.0f / (R * R);
    for (int y = y0; y <= y1; y++) {
        float dy = (float)y - cy;
        float dy2 = dy * dy;
        float *p = fb + ((size_t)y * W + x0) * 3;
        for (int x = x0; x <= x1; x++, p += 3) {
            float dx = (float)x - cx;
            float d2 = (dx * dx + dy2) * inv;
            if (d2 < 1.0f) {
                float v = 1.0f - d2; v *= v;
                float a = v * inten;
                p[0] += r * a; p[1] += g * a; p[2] += b * a;
            }
        }
    }
}

/* ---------- effects ---------- */

static void scene_plasma(float t, float w) {
    if (w <= 0.001f) return;
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < H; y++) {
        int row = y * W;
        float fy = (float)y;
        for (int x = 0; x < W; x++) {
            float fx = (float)x;
            int a = (int)(fx * 3.1f + t * 100.0f) & 4095;
            float sq = sinT[(int)(fx * 1.3f + t * 37.0f) & 4095];
            int b = (int)(fy * 4.2f - t * 80.0f + sq * 160.0f) & 4095;
            int c = (int)((fx + fy) * 2.5f + t * 60.0f) & 4095;
            int d = (int)(radMap[row + x] * 7.0f - t * 110.0f) & 4095;
            float v = sinT[a] + sinT[b] + sinT[c] + sinT[d];
            int pi = (int)(v * 31.0f + 128.0f) & 255;
            float *p = fb + ((size_t)row + x) * 3;
            p[0] += pal[pi][0] * w; p[1] += pal[pi][1] * w; p[2] += pal[pi][2] * w;
        }
    }
}

static void scene_tunnel(float t, float w) {
    if (w <= 0.001f) return;
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < H; y++) {
        int row = y * W;
        for (int x = 0; x < W; x++) {
            int i = row + x;
            float ang = angMap[i];
            float tv = depMap[i];
            float u = ang * 7.0f + t * 0.18f;
            float v = tv * 1.0f + t * 1.25f;
            int cu = (int)(u * 8.0f), cv = (int)(v * 6.0f);
            float chk = ((cu + cv) & 1) ? 1.0f : 0.5f;
            float fog = clampf((1.38f - tv) * 0.85f, 0.04f, 1.0f);
            int pi = (int)(ang * 512.0f + tv * 60.0f - t * 45.0f) & 255;
            float k = w * chk * fog;
            float *p = fb + (size_t)i * 3;
            p[0] += pal[pi][0] * k; p[1] += pal[pi][1] * k; p[2] += pal[pi][2] * k;
        }
    }
}

#define NSTAR 700
static float stx[NSTAR], sty[NSTAR], stz[NSTAR];
static float prev_t = -1.0f;

static void init_stars(void) {
    for (int i = 0; i < NSTAR; i++) {
        stx[i] = frnd(); sty[i] = frnd();
        stz[i] = 0.05f + fabsf(frnd()) * 0.95f;
    }
}

static void scene_stars(float dt, float w, float warp) {
    if (w <= 0.001f) return;
    float sp = 0.22f + 1.25f * warp;
    for (int i = 0; i < NSTAR; i++) {
        stz[i] -= dt * sp;
        if (stz[i] < 0.03f) {
            stz[i] += 1.0f;
            stx[i] = frnd(); sty[i] = frnd();
        }
        float z = stz[i];
        if (z < 0.03f) continue;
        float k = 0.45f / z;
        float px = W * 0.5f + stx[i] * k * W * 0.45f;
        float py = H * 0.5f + sty[i] * k * H * 0.45f;
        float br = 1.03f - z; br *= br; if (br < 0) br = 0;
        float R = 1.0f + warp * 3.2f * br;
        float inten = br * w * (0.55f + 0.55f * warp);
        blit_add(px, py, R, 0.75f, 0.85f, 1.0f, inten);
        if (warp > 0.25f) {
            float z2 = z + dt * sp * 4.0f;
            float k2 = 0.45f / z2;
            float qx = W * 0.5f + stx[i] * k2 * W * 0.45f;
            float qy = H * 0.5f + sty[i] * k2 * H * 0.45f;
            float mx = (px + qx) * 0.5f, my = (py + qy) * 0.5f;
            blit_add(mx, my, R * 0.7f, 0.55f, 0.7f, 1.0f, inten * 0.5f);
        }
    }
}

typedef struct { float x, y, z; } Vec3;

#define NKNOT 1200
#define NRING 320
#define NRINGS 3
static Vec3 knot[NKNOT];
static Vec3 rings[NRINGS][NRING];

static void init_points(void) {
    for (int i = 0; i < NKNOT; i++) {
        float th = (float)i / NKNOT * TAU;
        float r = 2.0f + cosf(3.0f * th);
        knot[i].x = r * cosf(2.0f * th);
        knot[i].y = r * sinf(2.0f * th);
        knot[i].z = -sinf(3.0f * th);
    }
    for (int rn = 0; rn < NRINGS; rn++) {
        for (int i = 0; i < NRING; i++) {
            float a = (float)i / NRING * TAU;
            float R = 1.75f;
            Vec3 v;
            if (rn == 0) { v.x = R * cosf(a); v.y = R * sinf(a); v.z = 0; }
            else if (rn == 1) { v.x = R * cosf(a); v.y = 0; v.z = R * sinf(a); }
            else { v.x = 0; v.y = R * cosf(a); v.z = R * sinf(a); }
            rings[rn][i] = v;
        }
    }
}

static void scene_vectors(float t, float w) {
    if (w <= 0.001f) return;
    float a = t * 0.6f, ca = cosf(a), sa = sinf(a);
    float b = t * 0.43f, cb = cosf(b), sb = sinf(b);
    for (int i = 0; i < NKNOT; i++) {
        float x = knot[i].x, y = knot[i].y, z = knot[i].z;
        float x1 = x * ca - z * sa;
        float z1 = x * sa + z * ca;
        float y1 = y * cb - z1 * sb;
        float z2 = y * sb + z1 * cb;
        float pz = 4.4f + z2;
        if (pz < 0.3f) continue;
        float k = 1000.0f / pz;
        float sx = W * 0.5f + x1 * k;
        float sy = H * 0.5f + y1 * k;
        float R = 7.0f * k / 227.0f;
        int pi = (int)((float)i * 256.0f / NKNOT + t * 40.0f) & 255;
        float depth = clampf(1.25f - (pz - 4.4f) * 0.28f, 0.25f, 1.2f);
        blit_add(sx, sy, R, pal[pi][0], pal[pi][1], pal[pi][2], 0.85f * w * depth);
    }
    float c = t * 0.4f, cc = cosf(c), sc = sinf(c);
    float d = t * 0.27f, cd = cosf(d), sd = sinf(d);
    static const float rcol[NRINGS][3] = {
        {0.2f, 0.9f, 1.0f}, {1.0f, 0.3f, 0.8f}, {1.0f, 0.8f, 0.25f}
    };
    for (int rn = 0; rn < NRINGS; rn++) {
        for (int i = 0; i < NRING; i++) {
            float x = rings[rn][i].x, y = rings[rn][i].y, z = rings[rn][i].z;
            float y1 = y * cc - z * sc;
            float z1 = y * sc + z * cc;
            float x1 = x * cd - z1 * sd;
            float z2 = x * sd + z1 * cd;
            float pz = 4.4f + z2;
            if (pz < 0.3f) continue;
            float k = 1000.0f / pz;
            float sx = W * 0.5f + x1 * k;
            float sy = H * 0.5f + y1 * k;
            float R = 5.5f * k / 227.0f;
            float depth = clampf(1.25f - (pz - 4.4f) * 0.28f, 0.25f, 1.2f);
            blit_add(sx, sy, R, rcol[rn][0], rcol[rn][1], rcol[rn][2], 0.7f * w * depth);
        }
    }
}

/* galaxy */
#define NGAL 2000
static float gr[NGAL], ga0[NGAL], gh[NGAL], gcol[NGAL][3];
static void init_galaxy(void) {
    for (int i = 0; i < NGAL; i++) {
        float u = (float)(i + 1) / NGAL;
        float r = powf(u, 0.55f) * 1.3f;
        gr[i] = r;
        int arm = i % 4;
        ga0[i] = arm * (TAU / 4.0f) + r * 5.2f + frnd() * 0.45f;
        gh[i] = frnd() * 0.09f * (1.0f - r * 0.6f);
        float c = clampf(r / 1.3f, 0.0f, 1.0f);
        if (c < 0.35f) {
            float q = c / 0.35f;
            gcol[i][0] = 1.0f; gcol[i][1] = 0.95f - 0.15f * q; gcol[i][2] = 0.85f;
        } else if (c < 0.75f) {
            float q = (c - 0.35f) / 0.4f;
            gcol[i][0] = 1.0f - 0.65f * q; gcol[i][1] = 0.8f - 0.15f * q; gcol[i][2] = 0.85f + 0.15f * q;
        } else {
            float q = (c - 0.75f) / 0.25f;
            gcol[i][0] = 0.35f + 0.35f * q; gcol[i][1] = 0.65f - 0.45f * q; gcol[i][2] = 1.0f;
        }
    }
}

static void scene_galaxy(float t, float w) {
    if (w <= 0.001f) return;
    float tilt = 1.05f + 0.12f * sinf(t * 0.4f);
    float ct = cosf(tilt), st = sinf(tilt);
    for (int i = 0; i < NGAL; i++) {
        float r = gr[i];
        float ang = ga0[i] + t * (0.30f + 0.55f * (1.0f - r / 1.3f));
        float gx = r * cosf(ang);
        float gy = r * sinf(ang);
        float gz = gh[i];
        float y1 = gy * ct - gz * st;
        float z1 = gy * st + gz * ct;
        float pz = 4.6f + z1;
        if (pz < 0.3f) continue;
        float k = 1500.0f / pz;
        float sx = W * 0.5f + gx * k;
        float sy = H * 0.5f + y1 * k;
        float R = (4.2f - 1.6f * clampf(r / 1.3f, 0, 1)) * (k / 326.0f);
        float br = 0.34f * (0.45f + 0.55f * expf(-r * 1.4f));
        blit_add(sx, sy, R, gcol[i][0], gcol[i][1], gcol[i][2], br * w);
    }
}

/* fireworks */
#define NBURST 15
#define NPART 150
typedef struct { float t0, ox, oy, r, g, b; } Burst;
typedef struct { float vx, vy, life, cr, cg, cb; } Part;
static Burst bursts[NBURST];
static Part parts[NBURST][NPART];

static void init_fire(void) {
    for (int b = 0; b < NBURST; b++) {
        bursts[b].t0 = 20.65f + b * 0.52f + fabsf(frnd()) * 0.18f;
        bursts[b].ox = W * (0.2f + 0.6f * (frnd() * 0.5f + 0.5f));
        bursts[b].oy = H * (0.2f + 0.35f * (frnd() * 0.5f + 0.5f));
        float h = fabsf(frnd());
        int hp = ((int)(h * 255.0f)) & 255;
        bursts[b].r = pal[hp][0] * 1.5f + 0.2f;
        bursts[b].g = pal[hp][1] * 1.5f + 0.2f;
        bursts[b].b = pal[hp][2] * 1.5f + 0.2f;
        for (int i = 0; i < NPART; i++) {
            float ang = fabsf(frnd()) * TAU;
            float spd = 120.0f + fabsf(frnd()) * 280.0f;
            parts[b][i].vx = cosf(ang) * spd;
            parts[b][i].vy = sinf(ang) * spd;
            parts[b][i].life = 1.4f + fabsf(frnd()) * 1.0f;
            float j = 0.75f + fabsf(frnd()) * 0.45f;
            parts[b][i].cr = bursts[b].r * j;
            parts[b][i].cg = bursts[b].g * j;
            parts[b][i].cb = bursts[b].b * j;
        }
    }
}

static void scene_fire(float t, float w) {
    if (w <= 0.001f) return;
    for (int b = 0; b < NBURST; b++) {
        float age = t - bursts[b].t0;
        if (age < 0.0f || age > 2.6f) continue;
        if (age < 0.16f) {
            float fl = 1.0f - age / 0.16f;
            blit_add(bursts[b].ox, bursts[b].oy, 60.0f, bursts[b].r, bursts[b].g, bursts[b].b, 0.7f * w * fl);
        }
        for (int i = 0; i < NPART; i++) {
            Part *p = &parts[b][i];
            if (age > p->life) continue;
            float u = age / p->life;
            float x = bursts[b].ox + p->vx * age;
            float y = bursts[b].oy + p->vy * age + 0.5f * 190.0f * age * age;
            float br = (1.0f - u); br = br * sqrtf(br);
            float flick = 1.0f + 0.3f * sinf(age * 35.0f + i);
            blit_add(x, y, 4.2f, p->cr, p->cg, p->cb, 1.6f * w * br * flick);
            float age2 = age - 0.04f;
            if (age2 > 0.0f) {
                float x2 = bursts[b].ox + p->vx * age2;
                float y2 = bursts[b].oy + p->vy * age2 + 0.5f * 190.0f * age2 * age2;
                blit_add(x2, y2, 2.8f, p->cr, p->cg, p->cb, 0.8f * w * br);
            }
        }
    }
}

/* ---------- font & text ---------- */

typedef struct {
    int count, cell;
    int *cp, *adv;
    unsigned char *bm;
    int map[0x500];
} Font;
static Font font;

static int load_font(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "no font %s\n", path); return -1; }
    fread(&font.count, 4, 1, f);
    fread(&font.cell, 4, 1, f);
    font.cp = malloc(sizeof(int) * font.count);
    font.adv = malloc(sizeof(int) * font.count);
    font.bm = malloc((size_t)font.cell * font.cell * font.count);
    for (int i = 0; i < 0x500; i++) font.map[i] = -1;
    for (int i = 0; i < font.count; i++) {
        fread(&font.cp[i], 4, 1, f);
        fread(&font.adv[i], 4, 1, f);
        fread(font.bm + (size_t)i * font.cell * font.cell, 1, font.cell * font.cell, f);
        if (font.cp[i] >= 0 && font.cp[i] < 0x500) font.map[font.cp[i]] = i;
    }
    fclose(f);
    return 0;
}

static int utf8_next(const unsigned char **p) {
    const unsigned char *s = *p;
    unsigned c = *s++;
    if (c < 0x80) { *p = s; return (int)c; }
    if ((c & 0xE0) == 0xC0) {
        unsigned c2 = *s++; if (!c2) { *p = s - 1; return 0; }
        *p = s; return ((c & 0x1F) << 6) | (c2 & 0x3F);
    }
    if ((c & 0xF0) == 0xE0) {
        unsigned c2 = s[0], c3 = s[1];
        *p = s + 2; return ((c & 0x0F) << 12) | ((c2 & 0x3F) << 6) | (c3 & 0x3F);
    }
    *p = s; return '?';
}

static float text_width(const char *s, float scale) {
    float w = 0;
    const unsigned char *p = (const unsigned char *)s;
    while (*p) {
        int cp = utf8_next(&p);
        int idx = (cp >= 0 && cp < 0x500) ? font.map[cp] : -1;
        if (idx < 0) idx = font.map[' '];
        w += font.adv[idx] * scale;
    }
    return w;
}

static void draw_text(const char *s, float x, float y, float scale, float r, float g, float b, float inten) {
    if (inten <= 0.003f) return;
    int cell = font.cell;
    float inv = 1.0f / scale;
    const unsigned char *p = (const unsigned char *)s;
    float cx = x;
    while (*p) {
        int cp = utf8_next(&p);
        int idx = (cp >= 0 && cp < 0x500) ? font.map[cp] : -1;
        if (idx < 0) idx = font.map[' '];
        const unsigned char *bm = font.bm + (size_t)idx * cell * cell;
        int D = (int)(cell * scale);
        int x0 = (int)floorf(cx + 0.5f), y0 = (int)floorf(y + 0.5f);
        for (int dy = 0; dy < D; dy++) {
            int py = y0 + dy;
            if ((unsigned)py >= (unsigned)H) continue;
            float syf = ((dy + 0.5f) * inv) - 0.5f;
            if (syf < 0) syf = 0; if (syf > cell - 1.001f) syf = cell - 1.001f;
            int sy = (int)syf; float fy = syf - sy;
            const unsigned char *row0 = bm + sy * cell;
            const unsigned char *row1 = row0 + cell;
            float *dst = fb + ((size_t)py * W + x0) * 3;
            int x = 0;
            for (int dx = 0; dx < D; dx++, x++) {
                if ((unsigned)(x0 + dx) >= (unsigned)W) continue;
                float sxf = ((dx + 0.5f) * inv) - 0.5f;
                if (sxf < 0) sxf = 0; if (sxf > cell - 1.001f) sxf = cell - 1.001f;
                int sx = (int)sxf; float fx = sxf - sx;
                float a00 = row0[sx], a10 = row0[sx + 1];
                float a01 = row1[sx], a11 = row1[sx + 1];
                float a = (a00 * (1 - fx) + a10 * fx) * (1 - fy) + (a01 * (1 - fx) + a11 * fx) * fy;
                if (a > 0.5f) {
                    float k = a * (1.0f / 255.0f) * inten;
                    float *q = dst + dx * 3;
                    q[0] += r * k; q[1] += g * k; q[2] += b * k;
                }
            }
        }
        cx += font.adv[idx] * scale;
    }
}

/* ---------- music ---------- */

static float *mL, *mR, *wL, *wR, *curL, *curR;
static int16_t *aS16;
static uint32_t nrng = 0x1234567u;
static inline float nrand(void) {
    nrng ^= nrng << 13; nrng ^= nrng >> 17; nrng ^= nrng << 5;
    return (float)(nrng & 0xFFFFFF) / 8388608.0f - 1.0f;
}

static void synth_note(float t0, float dur, float f, int wave, float amp,
                       float att, float dec, float pan, float vibc, float vd, float slide) {
    int i0 = (int)(t0 * SR), n = (int)(dur * SR);
    if (i0 >= MN) return;
    float pl = cosf((pan + 1.0f) * PI * 0.25f);
    float pr = sinf((pan + 1.0f) * PI * 0.25f);
    float ph = 0.0f;
    for (int i = 0; i < n; i++) {
        int idx = i0 + i;
        if (idx >= MN) break;
        float tt = (float)i / SR;
        float freq = f;
        if (slide != 0.0f) freq = f * (1.0f + slide * (tt / dur));
        if (vd != 0.0f) freq *= 1.0f + vd * sinf(TAU * vibc * tt);
        ph += freq / SR;
        if (ph >= 1.0f) ph -= (float)(int)ph;
        float s;
        switch (wave) {
            case 0: s = sinf(TAU * ph); break;
            case 1: s = ph < 0.5f ? 1.0f : -1.0f; break;
            case 2: s = 2.0f * ph - 1.0f; break;
            case 3: s = 1.0f - 4.0f * fabsf(ph - 0.5f); break;
            default: s = nrand();
        }
        float env = tt < att ? tt / att : expf(-(tt - att) / dec);
        float tail = dur - tt;
        if (tail < 0.012f) env *= tail / 0.012f;
        float v = s * env * amp;
        curL[idx] += v * pl; curR[idx] += v * pr;
    }
}

static void drum_kick(float t0, float amp) {
    int i0 = (int)(t0 * SR), n = (int)(0.34f * SR);
    float ph = 0;
    for (int i = 0; i < n; i++) {
        int idx = i0 + i; if (idx >= MN) break;
        float tt = (float)i / SR;
        float f = 46.0f + 125.0f * expf(-tt * 30.0f);
        ph += f / SR;
        float click = tt < 0.0025f ? (1.0f - tt / 0.0025f) * 0.45f : 0.0f;
        float env = expf(-tt * 10.5f);
        float s = (sinf(TAU * ph) + click) * env * amp;
        mL[idx] += s; mR[idx] += s;
    }
}

static void drum_snare(float t0, float amp) {
    int i0 = (int)(t0 * SR), n = (int)(0.24f * SR);
    float prev = 0;
    for (int i = 0; i < n; i++) {
        int idx = i0 + i; if (idx >= MN) break;
        float tt = (float)i / SR;
        float nz = nrand();
        float hp = nz - prev; prev = nz;
        float env = expf(-tt * 21.0f);
        float s = (hp * 0.62f + sinf(TAU * 185.0f * tt) * 0.45f) * env * amp;
        mL[idx] += s * 0.95f; mR[idx] += s;
    }
}

static void drum_hat(float t0, float amp, float dec) {
    int n = (int)(dec * 6.0f * SR); if (n < 64) n = 64;
    int i0 = (int)(t0 * SR);
    float prev = 0;
    for (int i = 0; i < n; i++) {
        int idx = i0 + i; if (idx >= MN) break;
        float tt = (float)i / SR;
        float nz = nrand();
        float hp = nz - prev; prev = nz;
        float env = expf(-tt / dec);
        float s = hp * env * amp;
        mL[idx] += s * 0.9f; mR[idx] += s * 1.0f;
    }
}

static const float CH_ROOT[4] = {110.0f, 87.31f, 130.81f, 98.0f};
static const float CH_TONE[4][3] = {
    {220.0f, 261.63f, 329.63f},
    {174.61f, 220.0f, 261.63f},
    {261.63f, 329.63f, 392.0f},
    {196.0f, 246.94f, 293.66f}
};

static void generate_music(void) {
    mL = calloc(MN, sizeof(float)); mR = calloc(MN, sizeof(float));
    wL = calloc(MN, sizeof(float)); wR = calloc(MN, sizeof(float));
    float step = 60.0f / 128.0f / 4.0f;
    int nsteps = (int)(DUR / step);

    curL = mL; curR = mR;
    for (int s = 0; s < nsteps; s++) {
        float t0 = s * step;
        if (t0 > DUR - 0.08f) break;
        int bar = s / 16, si = s % 16;
        int ch = bar % 4;
        float root = CH_ROOT[ch];

        if (si % 2 == 0 && t0 >= 0.6f) {
            static const int boct[8] = {0, 0, 0, 12, 0, 0, 12, 0};
            float f = root * powf(2.0f, boct[si / 2] / 12.0f);
            synth_note(t0, step * 1.7f, f, 2, 0.20f, 0.004f, 0.16f, 0.0f, 0, 0, 0);
            synth_note(t0, step * 1.5f, f * 0.5f, 1, 0.07f, 0.004f, 0.14f, 0.0f, 0, 0, 0);
        }
        if (bar >= 1) {
            static const int arp_pat[8] = {0, 1, 2, 1, 0, 2, 1, 2};
            int idx = arp_pat[si % 8];
            float f = CH_TONE[ch][idx] * 2.0f;
            float pan = (si % 2) ? 0.35f : -0.35f;
            curL = wL; curR = wR;
            synth_note(t0, step * 1.1f, f, 1, 0.055f, 0.002f, 0.075f, pan, 0, 0, 0);
            curL = mL; curR = mR;
        }
        if (si == 0 && bar >= 2) {
            float dur = 16 * step * 0.97f;
            for (int k = 0; k < 3; k++) {
                float f = CH_TONE[ch][k] * 0.5f;
                synth_note(t0, dur, f * 0.998f, 2, 0.033f, 0.12f, 1.8f, -0.6f, 0, 0, 0);
                synth_note(t0, dur, f * 1.002f, 2, 0.033f, 0.12f, 1.8f, 0.6f, 0, 0, 0);
            }
        }
        if (bar >= 1 ? (si == 0 || si == 4 || si == 8 || si == 12) : (si == 0 || si == 8))
            drum_kick(t0, 0.42f);
        if (bar >= 2 && (si == 4 || si == 12)) drum_snare(t0, 0.22f);
        if (si % 2 == 0) drum_hat(t0, 0.07f, 0.035f);
        if (si == 14 && bar >= 1) drum_hat(t0, 0.09f, 0.12f);

        if (si % 2 == 0 && bar >= 5 && bar < 17) {
            static const int mel[32] = {
                12, 7, 10, 12, 15, 12, 10, 7,
                5, 7, 10, 12, 10, 7, 5, 3,
                7, 10, 12, 15, 17, 15, 12, 10,
                10, 7, 5, 3, 5, 7, 10, 12
            };
            int e = (s - 5 * 16) / 2;
            int idx = e % 32;
            float f = 440.0f * powf(2.0f, mel[idx] / 12.0f);
            curL = wL; curR = wR;
            synth_note(t0, step * 1.9f, f, 3, 0.15f, 0.008f, 0.32f, 0.15f, 5.2f, 0.006f, 0);
            synth_note(t0, step * 1.9f, f * 2.0f, 0, 0.045f, 0.008f, 0.18f, -0.25f, 5.2f, 0.006f, 0);
            curL = mL; curR = mR;
        }
    }

    int D = (int)(step * 3 * SR);
    for (int k = 1; k <= 5; k++) {
        float g = powf(0.42f, (float)k);
        int off = D * k;
        if (k & 1) {
            for (int i = off; i < MN; i++) { mL[i] += wR[i - off] * g; mR[i] += wL[i - off] * g; }
        } else {
            for (int i = off; i < MN; i++) { mL[i] += wL[i - off] * g; mR[i] += wR[i - off] * g; }
        }
    }

    float peak = 0.0f;
    for (int i = 0; i < MN; i++) {
        float t = (float)i / SR;
        float g = smoothf(0.0f, 0.4f, t) * (1.0f - smoothf(34.4f, 35.95f, t));
        float l = tanhf(mL[i] * g * 1.25f), r = tanhf(mR[i] * g * 1.25f);
        mL[i] = l; mR[i] = r;
        float al = fabsf(l), ar = fabsf(r);
        if (al > peak) peak = al;
        if (ar > peak) peak = ar;
    }
    float norm = peak > 0.001f ? 0.92f / peak : 1.0f;
    aS16 = malloc(sizeof(int16_t) * 2 * MN);
    for (int i = 0; i < MN; i++) {
        aS16[i * 2] = (int16_t)(mL[i] * norm * 32767.0f);
        aS16[i * 2 + 1] = (int16_t)(mR[i] * norm * 32767.0f);
    }
    free(wL); free(wR); free(mL); free(mR); wL = wR = mL = mR = NULL;
}

static int write_wav(const char *path) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    uint32_t data = (uint32_t)MN * 4;
    uint32_t riff = 36 + data, fmtlen = 16, sr = SR, byterate = SR * 4;
    uint16_t fmt = 1, ch = 2, bits = 16, one = 1, block = 4;
    fwrite("RIFF", 1, 4, f); fwrite(&riff, 4, 1, f); fwrite("WAVE", 1, 4, f);
    fwrite("fmt ", 1, 4, f); fwrite(&fmtlen, 4, 1, f);
    fwrite(&fmt, 2, 1, f); fwrite(&ch, 2, 1, f); fwrite(&sr, 4, 1, f);
    fwrite(&byterate, 4, 1, f); fwrite(&block, 2, 1, f); fwrite(&bits, 2, 1, f);
    fwrite("data", 1, 4, f); fwrite(&data, 4, 1, f);
    fwrite(aS16, 1, data, f);
    fclose(f);
    (void)one;
    return 0;
}

/* ---------- post-processing ---------- */

#define BW 160
#define BH 90
static float *bS, *bT, tonLUT[4097];

static void init_post(void) {
    bS = malloc(sizeof(float) * BW * BH * 3);
    bT = malloc(sizeof(float) * BW * BH * 3);
    for (int i = 0; i <= 4096; i++) {
        float x = i / 512.0f;
        float v = 1.0f - expf(-x * 1.35f);
        tonLUT[i] = 255.0f * powf(v, 1.0f / 2.2f);
    }
}

static void post_bloom(void) {
    memset(bS, 0, sizeof(float) * BW * BH * 3);
    #pragma omp parallel for schedule(static)
    for (int by = 0; by < BH; by++) {
        for (int bx = 0; bx < BW; bx++) {
            float s0 = 0, s1 = 0, s2 = 0;
            for (int dy = 0; dy < 8; dy++) {
                float *p = fb + ((size_t)(by * 8 + dy) * W + bx * 8) * 3;
                for (int dx = 0; dx < 8; dx++, p += 3) { s0 += p[0]; s1 += p[1]; s2 += p[2]; }
            }
            float *q = bS + ((size_t)by * BW + bx) * 3;
            q[0] = s0 * (1.0f / 64.0f); q[1] = s1 * (1.0f / 64.0f); q[2] = s2 * (1.0f / 64.0f);
        }
    }
    for (int pass = 0; pass < 2; pass++) {
        #pragma omp parallel for schedule(static)
        for (int y = 0; y < BH; y++) {
            for (int x = 0; x < BW; x++) {
                float a0 = 0, a1 = 0, a2 = 0;
                static const float kw[5] = {0.0625f, 0.25f, 0.375f, 0.25f, 0.0625f};
                for (int k = -2; k <= 2; k++) {
                    int xx = x + k; if (xx < 0) xx = 0; if (xx >= BW) xx = BW - 1;
                    float *p = bS + ((size_t)y * BW + xx) * 3;
                    float wk = kw[k + 2];
                    a0 += p[0] * wk; a1 += p[1] * wk; a2 += p[2] * wk;
                }
                float *q = bT + ((size_t)y * BW + x) * 3;
                q[0] = a0; q[1] = a1; q[2] = a2;
            }
        }
        #pragma omp parallel for schedule(static)
        for (int y = 0; y < BH; y++) {
            for (int x = 0; x < BW; x++) {
                float a0 = 0, a1 = 0, a2 = 0;
                static const float kw[5] = {0.0625f, 0.25f, 0.375f, 0.25f, 0.0625f};
                for (int k = -2; k <= 2; k++) {
                    int yy = y + k; if (yy < 0) yy = 0; if (yy >= BH) yy = BH - 1;
                    float *p = bT + ((size_t)yy * BW + x) * 3;
                    float wk = kw[k + 2];
                    a0 += p[0] * wk; a1 += p[1] * wk; a2 += p[2] * wk;
                }
                float *q = bS + ((size_t)y * BW + x) * 3;
                q[0] = a0; q[1] = a1; q[2] = a2;
            }
        }
    }
    const float bl = 0.85f;
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < H; y++) {
        float sy = ((float)y + 0.5f) / 8.0f - 0.5f;
        if (sy < 0) sy = 0; if (sy > BH - 1.001f) sy = BH - 1.001f;
        int y0 = (int)sy; float fy = sy - y0;
        for (int x = 0; x < W; x++) {
            float sx = ((float)x + 0.5f) / 8.0f - 0.5f;
            if (sx < 0) sx = 0; if (sx > BW - 1.001f) sx = BW - 1.001f;
            int x0 = (int)sx; float fx = sx - x0;
            float *p00 = bS + ((size_t)y0 * BW + x0) * 3;
            float *p10 = p00 + 3;
            float *p01 = p00 + BW * 3;
            float *p11 = p01 + 3;
            float *p = fb + ((size_t)y * W + x) * 3;
            float w00 = (1 - fx) * (1 - fy), w10 = fx * (1 - fy), w01 = (1 - fx) * fy, w11 = fx * fy;
            p[0] += (p00[0] * w00 + p10[0] * w10 + p01[0] * w01 + p11[0] * w11) * bl;
            p[1] += (p00[1] * w00 + p10[1] * w10 + p01[1] * w01 + p11[1] * w11) * bl;
            p[2] += (p00[2] * w00 + p10[2] * w10 + p01[2] * w01 + p11[2] * w11) * bl;
        }
    }
}

static void tonemap(uint8_t *out) {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < W * H; i++) {
        float *p = fb + (size_t)i * 3;
        uint8_t *q = out + (size_t)i * 3;
        for (int c = 0; c < 3; c++) {
            float v = p[c];
            if (v < 0) v = 0;
            int idx = (int)(v * 512.0f);
            if (idx > 4096) idx = 4096;
            q[c] = (uint8_t)tonLUT[idx];
        }
    }
}

/* ---------- timeline ---------- */

static const char *SCROLLER =
    "ПРИВЕТ АЛЕКСЕЙ! ЭТО МАЛЕНЬКОЕ ДЕМО НАПИСАНО НА ЧИСТОМ C С НУЛЯ: "
    "НИ ОДНОЙ ГРАФИЧЕСКОЙ БИБЛИОТЕКИ, НИ ОДНОГО ГОТОВОГО ЗВУКА, НИ ОДНОГО ФАЙЛА-РЕСУРСА. "
    "ВСЕ ПИКСЕЛИ И ВСЕ НОТЫ РОЖДАЮТСЯ В КОДЕ ПРЯМО СЕЙЧАС. "
    "ПРИВЕТ ВСЕМ ДЕМОСЦЕНЕРАМ МИРА! 2026     ";

static void render_frame(float t, float dt) {
    memset(fb, 0, sizeof(float) * W * H * 3);
    float fade = smoothf(0.0f, 0.9f, t) * (1.0f - smoothf(34.5f, 36.0f, t));

    float wplasma = 0.42f * bump(0.2f, 1.2f, 5.2f, 7.2f, t)
                  + 0.11f * bump(18.5f, 20.5f, 28.6f, 30.5f, t)
                  + 0.16f * bump(28.0f, 30.0f, 35.0f, 36.2f, t);
    float wtunnel = 0.78f * bump(5.0f, 7.0f, 19.2f, 21.0f, t);
    float wstars = bump(0.0f, 0.6f, 5.6f, 7.6f, t)
                 + bump(28.0f, 29.5f, 36.0f, 37.0f, t)
                 + 0.22f * bump(7.0f, 8.5f, 27.5f, 29.5f, t);
    float warp = bump(0.0f, 0.5f, 5.2f, 7.2f, t)
               + bump(28.0f, 29.2f, 36.0f, 37.0f, t)
               + 0.06f * bump(7.0f, 9.0f, 27.5f, 29.5f, t);
    float wknot = bump(5.3f, 6.4f, 12.4f, 13.6f, t);
    float wgal = 0.85f * bump(20.2f, 21.6f, 27.8f, 29.2f, t);
    float wfire = bump(20.2f, 20.8f, 28.2f, 29.2f, t);

    wplasma *= fade; wtunnel *= fade; wstars *= fade; warp *= fade;
    wknot *= fade; wgal *= fade; wfire *= fade;

    if (t < prev_t) init_stars();
    prev_t = t;

    scene_plasma(t, wplasma);
    scene_tunnel(t, wtunnel);
    scene_stars(dt, wstars, clampf(warp, 0.0f, 1.3f));
    scene_vectors(t, wknot);
    scene_galaxy(t, wgal);
    scene_fire(t, wfire);

    /* intro title */
    float ti = bump(0.8f, 1.6f, 4.6f, 5.6f, t) * fade;
    if (ti > 0.004f) {
        const char *t1 = "AVDIVO";
        float sc = 3.0f + 0.15f * sinf(t * 1.7f);
        float tw = text_width(t1, sc);
        draw_text(t1, (W - tw) * 0.5f, 170.0f, sc, 0.55f, 0.8f, 1.0f, ti * 1.25f);
        const char *t2 = "ПРЕДСТАВЛЯЕТ МАЛЕНЬКОЕ ДЕМО";
        float sc2 = 0.62f;
        draw_text(t2, (W - text_width(t2, sc2)) * 0.5f, 500.0f, sc2, 1.0f, 0.95f, 0.8f, ti);
    }

    /* scene captions */
    float c1 = bump(5.9f, 6.4f, 12.4f, 13.0f, t) * fade;
    if (c1 > 0.004f) draw_text("01 / ТОЧКИ: ТОРИЧЕСКИЙ УЗЕЛ И КОЛЬЦА", 44.0f, 40.0f, 0.42f, 0.7f, 0.9f, 1.0f, c1);
    float c2 = bump(13.2f, 13.7f, 19.6f, 20.2f, t) * fade;
    if (c2 > 0.004f) draw_text("02 / ТУННЕЛЬ И ПЛАЗМА", 44.0f, 40.0f, 0.42f, 1.0f, 0.85f, 0.6f, c2);
    float c3 = bump(20.9f, 21.4f, 27.9f, 28.5f, t) * fade;
    if (c3 > 0.004f) draw_text("03 / САЛЮТ И СПИРАЛЬНАЯ ГАЛАКТИКА", 44.0f, 40.0f, 0.42f, 0.95f, 0.75f, 1.0f, c3);

    /* finale title */
    float tf = bump(28.8f, 29.6f, 34.4f, 35.4f, t) * fade;
    if (tf > 0.004f) {
        const char *t1 = "ДЕМОСЦЕНА";
        float sc = 2.0f;
        draw_text(t1, (W - text_width(t1, sc)) * 0.5f, 130.0f, sc, 0.55f, 0.85f, 1.0f, tf * 1.2f);
        const char *t2 = "1990-Е — 2026";
        float sc2 = 0.7f;
        draw_text(t2, (W - text_width(t2, sc2)) * 0.5f, 410.0f, sc2, 1.0f, 0.9f, 0.7f, tf);
    }

    /* scroller */
    float sa = smoothf(0.8f, 1.6f, t) * (1.0f - smoothf(34.3f, 35.2f, t));
    if (sa > 0.004f) {
        float sc = 0.52f;
        float tw = text_width(SCROLLER, sc);
        float x = W - 40.0f - (t - 0.8f) * 235.0f;
        if (x < -tw) x = W;
        int pi = (int)(t * 60.0f) & 255;
        draw_text(SCROLLER, x, H - 76.0f, sc, pal[pi][0] * 0.7f + 0.3f, pal[pi][1] * 0.7f + 0.3f, pal[pi][2] * 0.7f + 0.3f, sa * 1.15f);
    }

    post_bloom();
    tonemap(frameBuf);
}

/* ---------- modes ---------- */

typedef struct { int pos; volatile int running; } AudState;
static AudState aud = {0, 1};

static void audio_cb(void *ud, Uint8 *stream, int len) {
    (void)ud;
    int16_t *out = (int16_t *)stream;
    int n = len / 4;
    for (int i = 0; i < n; i++) {
        if (aud.pos >= MN) aud.pos = 0;
        out[i * 2] = aS16[aud.pos * 2];
        out[i * 2 + 1] = aS16[aud.pos * 2 + 1];
        aud.pos++;
    }
}

static int run_live(void) {
    if (SDL_Init(SDL_INIT_VIDEO | SDL_INIT_AUDIO) != 0) {
        fprintf(stderr, "SDL_Init: %s\n", SDL_GetError());
        return 1;
    }
    SDL_Window *win = SDL_CreateWindow("AVDIVO — маленькое демо на чистом C",
        SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED, W, H, 0);
    SDL_Renderer *ren = SDL_CreateRenderer(win, -1, SDL_RENDERER_ACCELERATED | SDL_RENDERER_PRESENTVSYNC);
    if (!ren) ren = SDL_CreateRenderer(win, -1, 0);
    SDL_Texture *tex = SDL_CreateTexture(ren, SDL_PIXELFORMAT_RGB24, SDL_TEXTUREACCESS_STREAMING, W, H);

    SDL_AudioSpec want, have;
    memset(&want, 0, sizeof(want));
    want.freq = SR; want.format = AUDIO_S16SYS; want.channels = 2;
    want.samples = 1024; want.callback = audio_cb;
    SDL_AudioDeviceID dev = SDL_OpenAudioDevice(NULL, 0, &want, &have, 0);
    int audio_ok = dev != 0;
    if (audio_ok) SDL_PauseAudioDevice(dev, 0);
    else fprintf(stderr, "audio not opened: %s\n", SDL_GetError());

    uint32_t t0 = SDL_GetTicks();
    float prev = 0.0f, dt = 1.0f / FPS;
    int quit = 0;
    while (!quit) {
        SDL_Event e;
        while (SDL_PollEvent(&e)) {
            if (e.type == SDL_QUIT) quit = 1;
            if (e.type == SDL_KEYDOWN) {
                if (e.key.keysym.sym == SDLK_ESCAPE) quit = 1;
                if (e.key.keysym.sym == SDLK_r) aud.pos = 0;
            }
        }
        uint32_t now = SDL_GetTicks();
        float t;
        if (audio_ok) {
            t = (float)((double)aud.pos / SR);
        } else {
            t = (now - t0) / 1000.0f;
        }
        t = fmodf(t, DUR);
        if (t < prev) dt = 1.0f / FPS;
        render_frame(t, dt);
        prev = t;
        SDL_UpdateTexture(tex, NULL, frameBuf, W * 3);
        SDL_RenderClear(ren);
        SDL_RenderCopy(ren, tex, NULL, NULL);
        SDL_RenderPresent(ren);
        if (!audio_ok) {
            float el = (now - t0) / 1000.0f;
            float want_ms = (float)((int)(el * FPS) + 1) * 1000.0f / FPS;
            if (want_ms > el * 1000.0f) SDL_Delay((Uint32)(want_ms - el * 1000.0f));
        }
    }
    if (audio_ok) SDL_CloseAudioDevice(dev);
    SDL_DestroyTexture(tex);
    SDL_DestroyRenderer(ren);
    SDL_DestroyWindow(win);
    SDL_Quit();
    return 0;
}

static int run_record(const char *out) {
    const char *wav = "/tmp/avdivo-demo-music.wav";
    if (write_wav(wav) != 0) { fprintf(stderr, "cannot write wav\n"); return 1; }
    char cmd[4096];
    snprintf(cmd, sizeof(cmd),
        "ffmpeg -y -loglevel error -f rawvideo -pix_fmt rgb24 -s %dx%d -r %d -i - "
        "-i %s -c:v libx264 -preset medium -crf 17 -pix_fmt yuv420p "
        "-c:a aac -b:a 192k -shortest -movflags +faststart %s",
        W, H, FPS, wav, out);
    FILE *p = popen(cmd, "w");
    if (!p) { fprintf(stderr, "popen failed\n"); return 1; }
    prev_t = -1.0f;
    for (int f = 0; f < NF; f++) {
        float t = (float)f / FPS;
        render_frame(t, 1.0f / FPS);
        fwrite(frameBuf, 1, (size_t)W * H * 3, p);
        if (f % 120 == 0) fprintf(stderr, "\rrendered %d / %d frames", f, NF);
    }
    fprintf(stderr, "\rrendered %d / %d frames\n", NF, NF);
    int rc = pclose(p);
    return rc == 0 ? 0 : 1;
}

int main(int argc, char **argv) {
    init_tables();
    init_points();
    init_galaxy();
    init_fire();
    init_stars();
    init_post();
    if (load_font("font.bin") != 0) return 1;
    generate_music();
    if (argc >= 2 && strcmp(argv[1], "record") == 0) {
        const char *out = argc >= 3 ? argv[2] : "demo.mp4";
        return run_record(out);
    }
    if (argc >= 4 && strcmp(argv[1], "still") == 0) {
        float t = (float)atof(argv[2]);
        for (int f = (int)(t * FPS) - 30; f <= (int)(t * FPS); f++) {
            if (f < 0) continue;
            render_frame((float)f / FPS, 1.0f / FPS);
        }
        FILE *o = fopen(argv[3], "wb");
        fprintf(o, "P6 %d %d 255\n", W, H);
        fwrite(frameBuf, 1, (size_t)W * H * 3, o);
        fclose(o);
        return 0;
    }
    return run_live();
}
