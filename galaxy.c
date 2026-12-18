#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

#define PI 3.14159265358979323846f
#define TAU 6.283185307179586f

static inline float clampf(float v, float a, float b) { return v < a ? a : (v > b ? b : v); }
static inline float smoothf(float a, float b, float x) {
    float t = clampf((x - a) / (b - a), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}
static inline float mixf(float a, float b, float t) { return a + (b - a) * t; }

/* ---------- noise ---------- */
static uint8_t perm[512];
static float gnx[256], gny[256];

static uint32_t rng_s = 1u;
static inline uint32_t xrnd(void) {
    rng_s ^= rng_s << 13; rng_s ^= rng_s >> 17; rng_s ^= rng_s << 5;
    return rng_s;
}
static inline float frand(void) { return (float)(xrnd() & 0xFFFFFF) / 16777216.0f; }

static void init_noise(uint32_t seed) {
    rng_s = seed ? seed : 1u;
    uint8_t p[256];
    for (int i = 0; i < 256; i++) p[i] = (uint8_t)i;
    for (int i = 255; i > 0; i--) {
        int j = (int)(xrnd() % (uint32_t)(i + 1));
        uint8_t t = p[i]; p[i] = p[j]; p[j] = t;
    }
    for (int i = 0; i < 512; i++) perm[i] = p[i & 255];
    for (int i = 0; i < 256; i++) {
        float a = frand() * TAU;
        gnx[i] = cosf(a); gny[i] = sinf(a);
    }
}

static inline float fadeq(float t) { return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f); }

static float gradn(float x, float y) {
    int xi = (int)floorf(x), yi = (int)floorf(y);
    float fx = x - xi, fy = y - yi;
    int X = xi & 255, Y = yi & 255;
    int h00 = perm[X + perm[Y]];
    int h10 = perm[((X + 1) & 255) + perm[Y]];
    int h01 = perm[X + perm[(Y + 1) & 255]];
    int h11 = perm[((X + 1) & 255) + perm[(Y + 1) & 255]];
    float g00 = gnx[h00] * fx + gny[h00] * fy;
    float g10 = gnx[h10] * (fx - 1.0f) + gny[h10] * fy;
    float g01 = gnx[h01] * fx + gny[h01] * (fy - 1.0f);
    float g11 = gnx[h11] * (fx - 1.0f) + gny[h11] * (fy - 1.0f);
    float u = fadeq(fx), v = fadeq(fy);
    return mixf(mixf(g00, g10, u), mixf(g01, g11, u), v);
}

static float fbm(float x, float y, int oct) {
    float s = 0.0f, a = 0.5f;
    for (int i = 0; i < oct; i++) {
        s += a * gradn(x, y);
        float nx = 0.8f * x - 0.6f * y + 17.3f;
        float ny = 0.6f * x + 0.8f * y - 9.1f;
        x = nx * 2.02f; y = ny * 2.02f;
        a *= 0.5f;
    }
    return s;
}

static float ridged(float x, float y, int oct) {
    float s = 0.0f, a = 0.5f, prev = 1.0f;
    for (int i = 0; i < oct; i++) {
        float n = 1.0f - fabsf(gradn(x, y));
        n *= n;
        s += a * n * prev;
        prev = n;
        float nx = 0.8f * x - 0.6f * y + 31.7f;
        float ny = 0.6f * x + 0.8f * y + 12.4f;
        x = nx * 2.07f; y = ny * 2.07f;
        a *= 0.55f;
    }
    return s;
}

/* ---------- render buffers ---------- */
static int W = 1920, H = 1080;
static float *hdr, *dustT;
static const float INC = 0.52f;
static const float ROLL = -0.32f;

static inline void blit_hdr(float cx, float cy, float R, float r, float g, float b, float inten) {
    if (inten <= 0.0005f) return;
    int x0 = (int)floorf(cx - R), x1 = (int)ceilf(cx + R);
    int y0 = (int)floorf(cy - R), y1 = (int)ceilf(cy + R);
    if (x1 < 0 || y1 < 0 || x0 >= W || y0 >= H) return;
    if (x0 < 0) x0 = 0; if (y0 < 0) y0 = 0;
    if (x1 >= W) x1 = W - 1; if (y1 >= H) y1 = H - 1;
    float inv = 1.0f / (R * R);
    for (int y = y0; y <= y1; y++) {
        float dy = (float)y - cy, dy2 = dy * dy;
        float *p = hdr + ((size_t)y * W + x0) * 3;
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

/* galaxy geometry helpers (plane coords) */
static float g_k = 2.35f;

static void arm_density(float X, float Y, float *out_arm, float *out_r, float *out_th) {
    float nw = fbm(X * 2.1f + 5.3f, Y * 2.1f - 2.7f, 4);
    float r = sqrtf(X * X + Y * Y);
    float th = atan2f(Y, X);
    float rw = r + 0.055f * nw;
    float lnr = logf(rw + 0.03f);
    float phase = 2.0f * (th - g_k * lnr - 0.4f);
    float arm = cosf(phase);
    float nf = fbm(X * 6.0f + 1.7f, Y * 6.0f + 4.1f, 5);
    float m = smoothf(-0.15f, 0.8f, arm + 0.42f * nf);
    *out_arm = m; *out_r = r; *out_th = th;
}

static void scene_galaxy(void) {
    float cx = W * 0.5f, cy = H * 0.5f;
    float Rpx = H * 0.80f;
    float cr = cosf(ROLL), sr = sinf(ROLL);

    #pragma omp parallel for schedule(dynamic, 4)
    for (int py = 0; py < H; py++) {
        for (int px = 0; px < W; px++) {
            float dx = (float)px - cx, dy = (float)py - cy;
            float rx = dx * cr - dy * sr;
            float ry = dx * sr + dy * cr;
            float X = rx / Rpx;
            float Y = ry / (Rpx * INC);
            float r = sqrtf(X * X + Y * Y);
            float th = atan2f(Y, X);
            float bgn = fbm(X * 0.9f + 21.0f, Y * 0.9f - 4.0f, 3);
            float R = 0.011f + 0.006f * bgn, G = 0.013f + 0.005f * bgn, B = 0.026f + 0.010f * bgn;

            float dr = 1.0f, dg = 1.0f, db = 1.0f;

            if (r < 1.8f) {
                float wob = fbm(X * 1.7f + 31.0f, Y * 1.7f - 17.0f, 3);
                float rw = r + 0.06f * fbm(X * 2.2f + 5.3f, Y * 2.2f - 2.7f, 4);
                float lnr = logf(rw + 0.035f);
                float phase = 2.0f * (th - g_k * lnr - 0.4f) + 1.25f * wob;
                float arm = cosf(phase);
                float nf = fbm(X * 6.5f + 1.7f, Y * 6.5f + 4.1f, 5);
                float nf2 = fbm(X * 16.0f + 8.0f, Y * 16.0f - 5.0f, 4);
                float armMask = smoothf(0.18f, 0.88f, arm + 0.22f * nf);
                float asym = 0.52f + 0.48f * cosf(th + 0.5f);

                float cw = fbm(X * 4.5f + 13.0f, Y * 4.5f - 6.0f, 3);
                float cloud = 0.62f * ridged(X * 11.0f + 2.2f * cw + 3.0f, Y * 11.0f + 2.2f * cw - 7.0f, 4)
                            + 0.55f * fbm(X * 19.0f - 1.5f * cw + 8.0f, Y * 19.0f + 1.5f * cw + 2.0f, 4);
                float cloudMask = smoothf(0.18f, 0.78f, cloud);
                float fine = fbm(X * 34.0f, Y * 34.0f + 4.0f, 4);
                float micro = fbm(X * 72.0f + 5.0f, Y * 72.0f - 3.0f, 2);

                float inner = smoothf(0.02f, 0.10f, r);
                float outer = 1.0f - smoothf(1.00f, 1.75f, r);
                float armRad = smoothf(0.10f, 0.26f, r) * (1.0f - smoothf(0.92f, 1.42f, r));

                float disk = expf(-r / 0.34f) * inner * outer;
                float old = 0.42f * disk * (0.50f + 0.45f * fine + 0.35f * (1.0f - armMask));
                old = clampf(old, 0.0f, 1.4f);
                R += old * 1.00f; G += old * 0.66f; B += old * 0.36f;

                float haze = armMask * asym * armRad * 0.38f;
                R += haze * 0.36f; G += haze * 0.56f; B += haze * 1.00f;
                float glow = expf(-r / 0.46f) * inner * outer * 0.055f;
                R += glow * 0.60f; G += glow * 0.72f; B += glow * 1.00f;

                float stars = armMask * asym * armRad * cloudMask
                            * (0.58f + 0.65f * fine + 0.25f * nf2 + 0.25f * micro);
                stars = clampf(stars, 0.0f, 3.2f);
                R += stars * 0.32f; G += stars * 0.56f; B += stars * 1.25f;

                float hii = smoothf(0.50f, 0.82f, fbm(X * 24.0f + 40.0f, Y * 24.0f - 13.0f, 4))
                          * smoothf(0.45f, 0.95f, armMask) * cloudMask * armRad;
                R += hii * 2.6f; G += hii * 0.24f; B += hii * 0.40f;

                float bulge = expf(-powf(r / 0.125f, 1.35f));
                float core = expf(-(r * r) / (0.020f * 0.020f));
                float bn = 0.72f + 0.55f * fbm(X * 14.0f, Y * 14.0f, 4)
                         + 0.25f * fbm(X * 38.0f + 6.0f, Y * 38.0f - 2.0f, 3);
                R += bulge * 0.60f * bn + core * 0.30f;
                G += bulge * 0.42f * bn + core * 0.21f;
                B += bulge * 0.23f * bn + core * 0.11f;

                float halo = expf(-r / 0.24f) * 0.08f + expf(-r / 0.55f) * 0.035f;
                R += halo * 1.0f; G += halo * 0.80f; B += halo * 0.58f;

                /* dust lanes along inner edge of arms + ragged filaments */
                float dustArm = smoothf(0.05f, 0.75f, cosf(phase + 1.30f) + 0.18f * nf);
                float wn = fbm(X * 3.2f + 7.0f, Y * 3.2f - 3.0f, 3);
                float fil1 = ridged(X * 11.0f + 1.8f * wn + 3.0f, Y * 11.0f + 1.8f * wn - 8.0f, 5);
                fil1 = powf(clampf(fil1 * 1.35f, 0, 1.5f), 1.6f);
                float fil2 = ridged(X * 27.0f - wn + 5.0f, Y * 27.0f + wn + 2.0f, 4);
                float holes = smoothf(0.25f, 0.60f, fbm(X * 4.5f + 3.0f, Y * 4.5f + 9.0f, 3));
                float dust = dustArm * (0.95f * fil1 + 0.55f * fil2 - 0.28f * holes);
                float ffil = ridged(X * 16.0f + wn + 21.0f, Y * 16.0f - wn - 4.0f, 5);
                dust += clampf(ffil * 1.6f - 0.62f, 0.0f, 1.3f) * 0.55f * (1.0f - 0.5f * holes);
                float nuc = smoothf(0.05f, 0.75f, cosf(2.0f * th - 7.0f * logf(r + 0.02f) + 1.2f) + 0.2f * nf)
                          * smoothf(0.02f, 0.05f, r) * (1.0f - smoothf(0.10f, 0.19f, r));
                dust += 0.55f * nuc * (0.5f + 0.5f * fil2);
                dust = clampf(dust * 3.4f, 0.0f, 4.2f)
                     * smoothf(0.016f, 0.06f, r) * (1.0f - smoothf(0.86f, 1.28f, r));
                dr = expf(-dust * 2.3f);
                dg = expf(-dust * 3.3f);
                db = expf(-dust * 4.9f);
            }

            float *p = hdr + ((size_t)py * W + px) * 3;
            p[0] = R; p[1] = G; p[2] = B;
            float *t = dustT + ((size_t)py * W + px) * 3;
            t[0] = dr; t[1] = dg; t[2] = db;
        }
    }
}

/* stars & HII blobs in plane coordinates, projected to screen */
static void add_disk_points(void) {
    float cx = W * 0.5f, cy = H * 0.5f;
    float Rpx = H * 0.80f;
    float cr = cosf(ROLL), sr = sinf(ROLL);

    /* field stars + star clusters in disk */
    int NSTAR = 36000;
    for (int i = 0; i < NSTAR; i++) {
        float X = 0, Y = 0, arm = 0, r = 0, th = 0;
        int ok = 0;
        for (int t = 0; t < 24; t++) {
            X = frand() * 3.0f - 1.5f;
            Y = frand() * 3.0f - 1.5f;
            r = sqrtf(X * X + Y * Y);
            if (r > 1.32f) continue;
            arm_density(X, Y, &arm, &r, &th);
            float radial = expf(-r / 0.42f) * smoothf(0.03f, 0.14f, r) * (1.0f - smoothf(0.9f, 1.3f, r));
            float P = (0.07f + arm * arm * 1.05f) * radial;
            if (frand() < P * 1.45f) { ok = 1; break; }
        }
        if (!ok) continue;

        float rx = X * Rpx, ry = Y * Rpx * INC;
        float sx = cx + rx * cr + ry * sr;
        float sy = cy - rx * sr + ry * cr;

        float mag = powf(frand(), 2.7f);
        float inten = 0.035f + mag * 2.6f;
        float R = 0.55f + 2.5f * mag;
        float warm = frand();
        float crc, cgc, cbc;
        if (r < 0.17f) {
            crc = 1.0f; cgc = 0.82f; cbc = 0.55f;
        } else if (warm < 0.24f) {
            crc = 1.0f; cgc = 0.84f; cbc = 0.62f;
        } else if (warm < 0.55f) {
            crc = 0.95f; cgc = 0.95f; cbc = 1.0f;
        } else {
            crc = 0.58f; cgc = 0.76f; cbc = 1.0f;
        }
        inten *= 0.55f + 0.85f * (0.5f + 0.5f * arm);
        blit_hdr(sx, sy, R, crc, cgc, cbc, inten);
        if (mag > 0.55f) {
            blit_hdr(sx, sy, R * 3.2f, crc, cgc, cbc, inten * 0.10f);
        }

        if (frand() < 0.20f) {
            int n = 8 + (int)(frand() * 30.0f);
            float spread = 3.0f + frand() * 16.0f;
            for (int k = 0; k < n; k++) {
                float ox = (frand() + frand() - 1.0f) * spread;
                float oy = (frand() + frand() - 1.0f) * spread;
                float si = 0.12f + frand() * 0.75f;
                float sr2 = 0.65f + frand() * 1.1f;
                float t2 = frand();
                float rr = 0.60f + 0.25f * t2, gg = 0.78f + 0.15f * t2, bb = 1.0f;
                blit_hdr(sx + ox, sy + oy, sr2, rr, gg, bb, si);
            }
        }
    }

    /* pink HII regions along arms */
    for (int i = 0; i < 760; i++) {
        float X = 0, Y = 0, arm = 0, r = 0, th = 0;
        int ok = 0;
        for (int t = 0; t < 40; t++) {
            X = frand() * 2.6f - 1.3f;
            Y = frand() * 2.6f - 1.3f;
            r = sqrtf(X * X + Y * Y);
            if (r > 1.18f || r < 0.17f) continue;
            arm_density(X, Y, &arm, &r, &th);
            if (frand() < arm * arm * arm * (1.0f - smoothf(0.85f, 1.18f, r))) { ok = 1; break; }
        }
        if (!ok) continue;
        float rx = X * Rpx, ry = Y * Rpx * INC;
        float sx = cx + rx * cr + ry * sr;
        float sy = cy - rx * sr + ry * cr;
        float R = 1.8f + frand() * 5.2f;
        float inten = 1.0f + frand() * 1.9f;
        blit_hdr(sx, sy, R * 2.5f, 1.0f, 0.15f, 0.30f, inten * 0.32f);
        blit_hdr(sx, sy, R, 1.0f, 0.20f, 0.34f, inten);
        blit_hdr(sx + (frand() - 0.5f) * R, sy + (frand() - 0.5f) * R, R * 0.42f, 1.0f, 0.72f, 0.82f, inten * 0.8f);
    }

    /* apply dust extinction over stars/blobs */
    #pragma omp parallel for schedule(static)
    for (int py = 0; py < H; py++) {
        for (int px = 0; px < W; px++) {
            size_t i = ((size_t)py * W + px) * 3;
            float *t = dustT + i;
            if (t[0] < 0.999f || t[1] < 0.999f || t[2] < 0.999f) {
                float *p = hdr + i;
                p[0] *= t[0]; p[1] *= t[1]; p[2] *= t[2];
            }
        }
    }
}

static void add_sky(void) {
    /* faint field stars */
    for (int i = 0; i < 5200; i++) {
        float sx = frand() * W, sy = frand() * H;
        float mag = powf(frand(), 3.6f);
        float inten = 0.02f + 0.42f * mag;
        float R = 0.55f + 1.0f * mag;
        float w = frand();
        float r, g, b;
        if (w < 0.30f) { r = 1.0f; g = 0.82f; b = 0.62f; }
        else if (w < 0.65f) { r = 0.92f; g = 0.94f; b = 1.0f; }
        else { r = 0.66f; g = 0.80f; b = 1.0f; }
        blit_hdr(sx, sy, R, r, g, b, inten);
    }
    /* a few bright foreground stars with soft halos */
    for (int i = 0; i < 9; i++) {
        float sx = frand() * W, sy = frand() * H;
        if (fabsf(sx - W * 0.5f) < W * 0.28f && fabsf(sy - H * 0.5f) < H * 0.22f) {
            sx = (sx < W * 0.5f) ? sx * 0.35f : W - (W - sx) * 0.35f;
        }
        float inten = 0.5f + frand() * 0.7f;
        blit_hdr(sx, sy, 2.2f, 0.95f, 0.95f, 1.0f, inten * 1.4f);
        blit_hdr(sx, sy, 9.0f, 0.6f, 0.7f, 1.0f, inten * 0.12f);
        /* diffraction spikes */
        for (int k = -40; k <= 40; k++) {
            float fall = expf(-fabsf((float)k) * 0.22f);
            blit_hdr(sx + k, sy, 0.9f, 0.7f, 0.8f, 1.0f, inten * 0.16f * fall);
            blit_hdr(sx, sy + k, 0.9f, 0.7f, 0.8f, 1.0f, inten * 0.16f * fall);
        }
    }
    /* tiny distant galaxies in the corners */
    for (int i = 0; i < 20; i++) {
        float sx = frand() * W, sy = frand() * H;
        if (fabsf(sx - W * 0.5f) < W * 0.42f && fabsf(sy - H * 0.5f) < H * 0.40f) {
            sx = frand() < 0.5f ? W * 0.06f + frand() * W * 0.20f : W * (0.74f + frand() * 0.20f);
            sy = frand() < 0.5f ? H * 0.06f + frand() * H * 0.25f : H * (0.68f + frand() * 0.26f);
        }
        float ang = frand() * TAU;
        float a = 4.0f + frand() * 15.0f, bq = a * (0.22f + 0.45f * frand());
        float ca = cosf(ang), sa = sinf(ang);
        float inten = 0.18f + frand() * 0.38f;
        int R = (int)(a * 1.4f) + 2;
        for (int yy = -R; yy <= R; yy++) {
            for (int xx = -R; xx <= R; xx++) {
                float u = (xx * ca + yy * sa) / a;
                float v = (-xx * sa + yy * ca) / bq;
                float d = u * u + v * v;
                if (d < 1.0f) {
                    float fall = (1.0f - d);
                    float *p = hdr + ((size_t)((int)sy + yy) * W + (int)sx + xx) * 3;
                    if ((unsigned)((int)sx + xx) < (unsigned)W && (unsigned)((int)sy + yy) < (unsigned)H) {
                        p[0] += 1.0f * fall * inten;
                        p[1] += 0.85f * fall * inten;
                        p[2] += 0.7f * fall * inten;
                    }
                }
            }
        }
    }
}

/* ---------- bloom ---------- */
static void bloom_level(int dw, int dh, float weight, float threshold) {
    float *small = calloc((size_t)dw * dh * 3, sizeof(float));
    float *tmp = calloc((size_t)dw * dh * 3, sizeof(float));
    #pragma omp parallel for schedule(static)
    for (int by = 0; by < dh; by++) {
        int y0 = by * H / dh, y1 = (by + 1) * H / dh;
        for (int bx = 0; bx < dw; bx++) {
            int x0 = bx * W / dw, x1 = (bx + 1) * W / dw;
            float s0 = 0, s1 = 0, s2 = 0;
            int cnt = 0;
            for (int y = y0; y < y1; y += 2) {
                for (int x = x0; x < x1; x += 2) {
                    float *p = hdr + ((size_t)y * W + x) * 3;
                    s0 += p[0]; s1 += p[1]; s2 += p[2]; cnt++;
                }
            }
            float inv = 1.0f / (float)(cnt ? cnt : 1);
            s0 *= inv; s1 *= inv; s2 *= inv;
            float lum = 0.3f * s0 + 0.59f * s1 + 0.11f * s2;
            float k = lum > threshold ? 1.0f : (lum / (threshold + 1e-6f));
            k = k * k;
            float *q = small + ((size_t)by * dw + bx) * 3;
            q[0] = s0 * k; q[1] = s1 * k; q[2] = s2 * k;
        }
    }
    /* horizontal blur */
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < dh; y++) {
        for (int x = 0; x < dw; x++) {
            float a0 = 0, a1 = 0, a2 = 0, ws = 0;
            for (int k = -3; k <= 3; k++) {
                int xx = x + k; if (xx < 0) xx = 0; if (xx >= dw) xx = dw - 1;
                float wk = expf(-(float)(k * k) * 0.35f);
                float *p = small + ((size_t)y * dw + xx) * 3;
                a0 += p[0] * wk; a1 += p[1] * wk; a2 += p[2] * wk; ws += wk;
            }
            float *q = tmp + ((size_t)y * dw + x) * 3;
            q[0] = a0 / ws; q[1] = a1 / ws; q[2] = a2 / ws;
        }
    }
    /* vertical blur + add */
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < dh; y++) {
        for (int x = 0; x < dw; x++) {
            float a0 = 0, a1 = 0, a2 = 0, ws = 0;
            for (int k = -3; k <= 3; k++) {
                int yy = y + k; if (yy < 0) yy = 0; if (yy >= dh) yy = dh - 1;
                float wk = expf(-(float)(k * k) * 0.35f);
                float *p = tmp + ((size_t)yy * dw + x) * 3;
                a0 += p[0] * wk; a1 += p[1] * wk; a2 += p[2] * wk; ws += wk;
            }
            float *q = small + ((size_t)y * dw + x) * 3;
            q[0] = a0 / ws; q[1] = a1 / ws; q[2] = a2 / ws;
        }
    }
    /* bilinear upsample & add */
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < H; y++) {
        float sy = ((float)y + 0.5f) * dh / H - 0.5f;
        if (sy < 0) sy = 0; if (sy > dh - 1.001f) sy = dh - 1.001f;
        int y0 = (int)sy; float fy = sy - y0;
        for (int x = 0; x < W; x++) {
            float sx = ((float)x + 0.5f) * dw / W - 0.5f;
            if (sx < 0) sx = 0; if (sx > dw - 1.001f) sx = dw - 1.001f;
            int x0 = (int)sx; float fx = sx - x0;
            float *p00 = small + ((size_t)y0 * dw + x0) * 3;
            float *p10 = p00 + 3;
            float *p01 = p00 + dw * 3;
            float *p11 = p01 + 3;
            float w00 = (1 - fx) * (1 - fy), w10 = fx * (1 - fy), w01 = (1 - fx) * fy, w11 = fx * fy;
            float *p = hdr + ((size_t)y * W + x) * 3;
            p[0] += (p00[0] * w00 + p10[0] * w10 + p01[0] * w01 + p11[0] * w11) * weight;
            p[1] += (p00[1] * w00 + p10[1] * w10 + p01[1] * w01 + p11[1] * w11) * weight;
            p[2] += (p00[2] * w00 + p10[2] * w10 + p01[2] * w01 + p11[2] * w11) * weight;
        }
    }
    free(small); free(tmp);
}

static inline float aces(float x) {
    x = x < 0 ? 0 : x;
    return (x * (2.51f * x + 0.03f)) / (x * (2.43f * x + 0.59f) + 0.14f);
}

int main(int argc, char **argv) {
    const char *out = argc >= 4 ? argv[3] : "galaxy.ppm";
    if (argc >= 3) { W = atoi(argv[1]); H = atoi(argv[2]); }
    init_noise(20261217u);
    hdr = calloc((size_t)W * H * 3, sizeof(float));
    dustT = calloc((size_t)W * H * 3, sizeof(float));

    scene_galaxy();
    add_disk_points();
    add_sky();

    bloom_level(W / 4, H / 4, 0.34f, 0.75f);
    bloom_level(W / 12, H / 12, 0.30f, 0.65f);
    bloom_level(W / 36, H / 36, 0.26f, 0.55f);

    uint8_t *outbuf = malloc((size_t)W * H * 3);
    float exposure = 0.80f;
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < H; y++) {
        float vy = ((float)y / H - 0.5f) * 2.0f;
        for (int x = 0; x < W; x++) {
            float vx = ((float)x / W - 0.5f) * 2.0f * (float)W / H;
            float vig = 1.0f - 0.14f * (vx * vx + vy * vy);
            float *p = hdr + ((size_t)y * W + x) * 3;
            float r = p[0] * exposure * vig;
            float g = p[1] * exposure * vig;
            float b = p[2] * exposure * vig;
            r = aces(r); g = aces(g); b = aces(b);
            /* gentle saturation boost */
            float lum = 0.2126f * r + 0.7152f * g + 0.0722f * b;
            r = lum + (r - lum) * 1.08f; g = lum + (g - lum) * 1.08f; b = lum + (b - lum) * 1.08f;
            r = powf(clampf(r, 0, 1), 1.0f / 2.2f);
            g = powf(clampf(g, 0, 1), 1.0f / 2.2f);
            b = powf(clampf(b, 0, 1), 1.0f / 2.2f);
            float dith = ((float)((x * 7 + y * 13) & 31) / 32.0f - 0.5f) / 255.0f;
            uint8_t *q = outbuf + ((size_t)y * W + x) * 3;
            q[0] = (uint8_t)clampf((r + dith) * 255.0f + 0.5f, 0, 255);
            q[1] = (uint8_t)clampf((g + dith) * 255.0f + 0.5f, 0, 255);
            q[2] = (uint8_t)clampf((b + dith) * 255.0f + 0.5f, 0, 255);
        }
    }
    FILE *f = fopen(out, "wb");
    fprintf(f, "P6 %d %d 255\n", W, H);
    fwrite(outbuf, 1, (size_t)W * H * 3, f);
    fclose(f);
    return 0;
}
