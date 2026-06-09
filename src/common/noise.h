#ifndef NOISE_H
#define NOISE_H

#include "noise_tables.h"
#include <stdint.h>
#include <string.h>

/*
 * Structures for Minecraft's noise generation pipeline.
 * Translated from the decompiled Java source:
 *   - ImprovedNoise.java  → ImprovedNoiseData
 *   - PerlinNoise.java    → PerlinNoiseData
 *   - BlendedNoise.java   → BlendedNoiseData
 */

/* ===== Random Number Generator (Minecraft's LegacyRandomSource) ===== */

typedef struct {
    uint64_t seed;
} MCRandom;

HOST_DEVICE static inline void mcrandom_init(MCRandom *r, uint64_t seed) {
    r->seed = (seed ^ 0x5DEECE66DULL) & 0xFFFFFFFFFFFFULL;
}

HOST_DEVICE static inline int32_t mcrandom_next(MCRandom *r, int bits) {
    r->seed = (r->seed * 0x5DEECE66DULL + 0xBULL) & 0xFFFFFFFFFFFFULL;
    return (int32_t)(r->seed >> (48 - bits));
}

HOST_DEVICE static inline int32_t mcrandom_next_int(MCRandom *r, int bound) {
    if ((bound & (bound - 1)) == 0) {
        return (int32_t)(((int64_t)bound * (int64_t)mcrandom_next(r, 31)) >> 31);
    }
    int32_t bits, val;
    do {
        bits = mcrandom_next(r, 31);
        val = bits % bound;
    } while (bits - val + (bound - 1) < 0);
    return val;
}

HOST_DEVICE static inline double mcrandom_next_double(MCRandom *r) {
    int64_t hi = (int64_t)mcrandom_next(r, 26);
    int64_t lo = (int64_t)mcrandom_next(r, 27);
    return (double)((hi << 27) + lo) / (double)(1LL << 53);
}

/* Consume 'count' random values (for skipping, like RandomSource.consumeCount) */
HOST_DEVICE static inline void mcrandom_skip(MCRandom *r, int count) {
    for (int i = 0; i < count; i++) {
        mcrandom_next(r, 1);
    }
}

/* ===== ImprovedNoise (from ImprovedNoise.java) ===== */

#define PERM_SIZE 256

typedef struct {
    uint8_t p[PERM_SIZE]; /* Permutation table */
    double xo, yo, zo;    /* Random offsets */
} ImprovedNoiseData;

/* Initialize permutation table and offsets from random source */
HOST_DEVICE static inline void improved_noise_init(ImprovedNoiseData *n, MCRandom *r) {
    n->xo = mcrandom_next_double(r) * 256.0;
    n->yo = mcrandom_next_double(r) * 256.0;
    n->zo = mcrandom_next_double(r) * 256.0;

    for (int i = 0; i < PERM_SIZE; i++) {
        n->p[i] = (uint8_t)i;
    }
    /* Fisher-Yates shuffle */
    for (int i = 0; i < PERM_SIZE; i++) {
        int j = mcrandom_next_int(r, PERM_SIZE - i);
        uint8_t tmp = n->p[i];
        n->p[i] = n->p[i + j];
        n->p[i + j] = tmp;
    }
}

/* Permutation lookup (wraps around 256) */
HOST_DEVICE static inline int perm(const ImprovedNoiseData *n, int idx) {
    return n->p[idx & 0xFF] & 0xFF;
}

/*
 * Core Perlin noise sample with trilinear interpolation.
 * Translated from ImprovedNoise.sampleAndLerp()
 */
HOST_DEVICE static inline double improved_noise_sample(const ImprovedNoiseData *n,
                                                       double x, double y, double z,
                                                       double yScale, double yMax) {
    double px = x + n->xo;
    double py = y + n->yo;
    double pz = z + n->zo;

    int ix = mth_floor(px);
    int iy = mth_floor(py);
    int iz = mth_floor(pz);

    double dx = px - (double)ix;
    double dy = py - (double)iy;
    double dz = pz - (double)iz;

    /* Handle y quantization (for legacy compatibility) */
    double dyLerp;
    if (yScale != 0.0) {
        double yTarget = (yMax >= 0.0 && yMax < dy) ? yMax : dy;
        dyLerp = (double)mth_floor(yTarget / yScale + (double)1.0e-7f) * yScale;
    } else {
        dyLerp = 0.0;
    }

    /* Permutation hash lookups */
    int h0 = perm(n, ix);
    int h1 = perm(n, ix + 1);
    int h00 = perm(n, h0 + iy);
    int h01 = perm(n, h0 + iy + 1);
    int h10 = perm(n, h1 + iy);
    int h11 = perm(n, h1 + iy + 1);

    /* 8 gradient dot products at cube corners */
    double g000 = grad_dot(GRADIENT[perm(n, h00 + iz) & 15],     dx,       dy - dyLerp, dz);
    double g100 = grad_dot(GRADIENT[perm(n, h10 + iz) & 15],     dx - 1.0, dy - dyLerp, dz);
    double g010 = grad_dot(GRADIENT[perm(n, h01 + iz) & 15],     dx,       dy - 1.0 - dyLerp, dz);     /* Note: original uses dy-1.0 for the lerp but dyLerp for the computation position */
    double g110 = grad_dot(GRADIENT[perm(n, h11 + iz) & 15],     dx - 1.0, dy - 1.0 - dyLerp, dz);     /* We follow the exact Java code behavior */
    double g001 = grad_dot(GRADIENT[perm(n, h00 + iz + 1) & 15], dx,       dy - dyLerp, dz - 1.0);
    double g101 = grad_dot(GRADIENT[perm(n, h10 + iz + 1) & 15], dx - 1.0, dy - dyLerp, dz - 1.0);
    double g011 = grad_dot(GRADIENT[perm(n, h01 + iz + 1) & 15], dx,       dy - 1.0 - dyLerp, dz - 1.0);
    double g111 = grad_dot(GRADIENT[perm(n, h11 + iz + 1) & 15], dx - 1.0, dy - 1.0 - dyLerp, dz - 1.0);

    /* Correct behavior from ImprovedNoise.java:
     * sampleAndLerp uses smoothstep(dx) for X, smoothstep(dy_original) for Y, smoothstep(dz) for Z
     * Note: Y smoothstep uses the ORIGINAL dy, not the dyLerp-adjusted one */
    double sx = smoothstep(dx);
    double sy = smoothstep(dy);  /* Original dy for interpolation weight */
    double sz = smoothstep(dz);

    return lerp3(sx, sy, sz, g000, g100, g010, g110, g001, g101, g011, g111);
}

/* Simple 3-arg noise (no y quantization) */
HOST_DEVICE static inline double improved_noise_simple(const ImprovedNoiseData *n,
                                                       double x, double y, double z) {
    return improved_noise_sample(n, x, y, z, 0.0, 0.0);
}

/* ===== PerlinNoise (multi-octave, from PerlinNoise.java) ===== */

#define MAX_OCTAVES 16

typedef struct {
    ImprovedNoiseData octaves[MAX_OCTAVES];
    int valid[MAX_OCTAVES]; /* 1 if this octave exists, 0 if null */
    double amplitudes[MAX_OCTAVES];
    int num_octaves;
    int first_octave;
    double lowest_freq_input_factor;
    double lowest_freq_value_factor;
    double max_value;
} PerlinNoiseData;

/* PerlinNoise.wrap() - prevents precision loss at large coordinates */
HOST_DEVICE static inline double perlin_wrap(double v) {
    return v - (double)mth_lfloor(v / 3.3554432e7 + 0.5) * 3.3554432e7;
}

/*
 * Initialize a multi-octave Perlin noise generator (legacy mode for BlendedNoise).
 * first_octave: negative = lower frequency octaves included
 * num_octaves: total number of octaves
 */
static inline void perlin_noise_init_legacy(PerlinNoiseData *pn, MCRandom *r,
                                            int first_octave, int num_octaves) {
    pn->first_octave = first_octave;
    pn->num_octaves = num_octaves;

    int neg_first = -first_octave; /* Index of octave 0 in array */

    for (int i = 0; i < num_octaves; i++) {
        pn->amplitudes[i] = 1.0;
        pn->valid[i] = 0;
    }

    /* Mark which octaves are active */
    for (int oct = first_octave; oct <= first_octave + num_octaves - 1; oct++) {
        int idx = oct - first_octave;
        pn->amplitudes[idx] = 1.0;
    }

    /* Legacy initialization: first octave uses the base random source */
    ImprovedNoiseData base;
    improved_noise_init(&base, r);

    if (neg_first >= 0 && neg_first < num_octaves) {
        if (pn->amplitudes[neg_first] != 0.0) {
            pn->octaves[neg_first] = base;
            pn->valid[neg_first] = 1;
        }
    }

    /* Initialize remaining octaves (below octave 0) */
    for (int i = neg_first - 1; i >= 0; i--) {
        if (i < num_octaves) {
            if (pn->amplitudes[i] != 0.0) {
                improved_noise_init(&pn->octaves[i], r);
                pn->valid[i] = 1;
            } else {
                mcrandom_skip(r, 262);
            }
        } else {
            mcrandom_skip(r, 262);
        }
    }

    pn->lowest_freq_input_factor = pow(2.0, (double)(-neg_first));
    pn->lowest_freq_value_factor = pow(2.0, (double)(num_octaves - 1))
                                   / (pow(2.0, (double)num_octaves) - 1.0);

    /* Compute max value */
    double edge = 0.0;
    double vf = pn->lowest_freq_value_factor;
    for (int i = 0; i < num_octaves; i++) {
        if (pn->valid[i]) {
            edge += pn->amplitudes[i] * 2.0 * vf; /* edgeValue(2.0) */
        }
        vf /= 2.0;
    }
    pn->max_value = edge;
}

/*
 * Evaluate multi-octave Perlin noise value.
 * Translated from PerlinNoise.getValue() (deprecated/legacy variant)
 */
HOST_DEVICE static inline double perlin_noise_value(const PerlinNoiseData *pn,
                                                    double x, double y, double z,
                                                    double yScale, double yMax) {
    double result = 0.0;
    double freq = pn->lowest_freq_input_factor;
    double amp = pn->lowest_freq_value_factor;

    for (int i = 0; i < pn->num_octaves; i++) {
        if (pn->valid[i]) {
            double wx = perlin_wrap(x * freq);
            double wy = perlin_wrap(y * freq);
            double wz = perlin_wrap(z * freq);
            double noise_val = pn->octaves[i].p[0] != 0 || 1 ? /* always true, ensures we use this octave */
                improved_noise_sample(&pn->octaves[i], wx, wy, wz, yScale * freq, yMax * freq) : 0.0;
            result += pn->amplitudes[i] * noise_val * amp;
        }
        freq *= 2.0;
        amp /= 2.0;
    }

    return result;
}

/* maxBrokenValue: used to compute the max range */
HOST_DEVICE static inline double perlin_noise_max_broken(const PerlinNoiseData *pn,
                                                         double yMultiplier) {
    double edge = 0.0;
    double vf = pn->lowest_freq_value_factor;
    for (int i = 0; i < pn->num_octaves; i++) {
        if (pn->valid[i]) {
            edge += pn->amplitudes[i] * (yMultiplier + 2.0) * vf;
        }
        vf /= 2.0;
    }
    return edge;
}

/* ===== BlendedNoise (from BlendedNoise.java) ===== */

typedef struct {
    PerlinNoiseData minLimitNoise; /* 16 octaves (-15 to 0) */
    PerlinNoiseData maxLimitNoise; /* 16 octaves (-15 to 0) */
    PerlinNoiseData mainNoise;     /* 8 octaves (-7 to 0)  */

    double xzScale;
    double yScale;
    double xzFactor;
    double yFactor;
    double smearScaleMultiplier;

    /* Derived */
    double xzMultiplier; /* 684.412 * xzScale */
    double yMultiplier;  /* 684.412 * yScale  */
    double maxValue;
} BlendedNoiseData;

/*
 * Initialize BlendedNoise with Minecraft overworld defaults.
 * Parameters from NoiseRouterData: xzScale=1, yScale=1, xzFactor=80, yFactor=160, smear=8
 */
static inline void blended_noise_init(BlendedNoiseData *bn, uint64_t seed,
                                      double xzScale, double yScale,
                                      double xzFactor, double yFactor,
                                      double smearScaleMultiplier) {
    MCRandom r;
    mcrandom_init(&r, seed);

    bn->xzScale = xzScale;
    bn->yScale = yScale;
    bn->xzFactor = xzFactor;
    bn->yFactor = yFactor;
    bn->smearScaleMultiplier = smearScaleMultiplier;

    bn->xzMultiplier = 684.412 * xzScale;
    bn->yMultiplier = 684.412 * yScale;

    /* min limit noise: 16 octaves from -15 to 0 */
    perlin_noise_init_legacy(&bn->minLimitNoise, &r, -15, 16);
    /* max limit noise: 16 octaves from -15 to 0 */
    perlin_noise_init_legacy(&bn->maxLimitNoise, &r, -15, 16);
    /* main noise: 8 octaves from -7 to 0 */
    perlin_noise_init_legacy(&bn->mainNoise, &r, -7, 8);

    bn->maxValue = perlin_noise_max_broken(&bn->minLimitNoise, bn->yMultiplier);
}

/*
 * Compute blended noise at a 3D point.
 * Translated from BlendedNoise.compute()
 *
 * This is the CORE computation that dominates worldgen time.
 * For each point:
 *   1. mainNoise (8 octaves) → mixing factor t
 *   2. minLimitNoise (16 octaves) → low value (skipped if t >= 1)
 *   3. maxLimitNoise (16 octaves) → high value (skipped if t <= 0)
 *   4. clampedLerp(t, min/512, max/512) / 128
 */
HOST_DEVICE static inline double blended_noise_compute(const BlendedNoiseData *bn,
                                                       int blockX, int blockY, int blockZ) {
    double bx = (double)blockX * bn->xzMultiplier;
    double by = (double)blockY * bn->yMultiplier;
    double bz = (double)blockZ * bn->xzMultiplier;

    double mx = bx / bn->xzFactor;
    double my = by / bn->yFactor;
    double mz = bz / bn->xzFactor;

    double ySmear = bn->yMultiplier * bn->smearScaleMultiplier;
    double ySmearFactor = ySmear / bn->yFactor;

    /* Phase 1: mainNoise (8 octaves) to get mixing factor */
    double mainVal = 0.0;
    double mainFreq = 1.0;
    for (int oct = 0; oct < 8; oct++) {
        int idx = bn->mainNoise.num_octaves - 1 - oct; /* getOctaveNoise reverses */
        if (bn->mainNoise.valid[idx]) {
            double wx = perlin_wrap(mx * mainFreq);
            double wy = perlin_wrap(my * mainFreq);
            double wz = perlin_wrap(mz * mainFreq);
            mainVal += improved_noise_sample(&bn->mainNoise.octaves[idx],
                                             wx, wy, wz,
                                             ySmearFactor * mainFreq,
                                             my * mainFreq) / mainFreq;
        }
        mainFreq /= 2.0;
    }

    double t = (mainVal / 10.0 + 1.0) / 2.0;
    int skipMin = (t >= 1.0);
    int skipMax = (t <= 0.0);

    /* Phase 2: minLimitNoise and maxLimitNoise (16 octaves each) */
    double minVal = 0.0;
    double maxVal = 0.0;
    double limitFreq = 1.0;
    for (int oct = 0; oct < 16; oct++) {
        int idx = bn->minLimitNoise.num_octaves - 1 - oct;

        double wx = perlin_wrap(bx * limitFreq);
        double wy = perlin_wrap(by * limitFreq);
        double wz = perlin_wrap(bz * limitFreq);
        double yS = ySmear * limitFreq;

        if (!skipMin && bn->minLimitNoise.valid[idx]) {
            minVal += improved_noise_sample(&bn->minLimitNoise.octaves[idx],
                                            wx, wy, wz, yS, by * limitFreq) / limitFreq;
        }
        if (!skipMax && bn->maxLimitNoise.valid[idx]) {
            maxVal += improved_noise_sample(&bn->maxLimitNoise.octaves[idx],
                                            wx, wy, wz, yS, by * limitFreq) / limitFreq;
        }
        limitFreq /= 2.0;
    }

    return clampedLerp(t, minVal / 512.0, maxVal / 512.0) / 128.0;
}

#endif /* NOISE_H */
