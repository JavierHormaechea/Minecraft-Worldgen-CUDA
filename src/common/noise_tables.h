#ifndef NOISE_TABLES_H
#define NOISE_TABLES_H

#ifdef __CUDACC__
#define HOST_DEVICE __host__ __device__
#else
#define HOST_DEVICE
#endif

#include <math.h>

/*
 * Gradient table from Minecraft's SimplexNoise.java
 * 16 gradient vectors used in Perlin/Improved noise.
 * Each vector is 3D (x, y, z).
 */
static const int GRADIENT[16][3] = {
    { 1,  1,  0}, {-1,  1,  0}, { 1, -1,  0}, {-1, -1,  0},
    { 1,  0,  1}, {-1,  0,  1}, { 1,  0, -1}, {-1,  0, -1},
    { 0,  1,  1}, { 0, -1,  1}, { 0,  1, -1}, { 0, -1, -1},
    { 1,  1,  0}, { 0, -1,  1}, {-1,  1,  0}, { 0, -1, -1}
};

/* --- Math helpers (from Minecraft's Mth.java) --- */

/* Smoothstep: 6t^5 - 15t^4 + 10t^3 (Perlin's improved interpolation) */
HOST_DEVICE static inline double smoothstep(double t) {
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

/* Linear interpolation */
HOST_DEVICE static inline double lerp(double t, double a, double b) {
    return a + t * (b - a);
}

/* Bilinear interpolation */
HOST_DEVICE static inline double lerp2(double tx, double ty,
                                       double v00, double v10,
                                       double v01, double v11) {
    return lerp(ty, lerp(tx, v00, v10), lerp(tx, v01, v11));
}

/* Trilinear interpolation (Mth.lerp3) */
HOST_DEVICE static inline double lerp3(double tx, double ty, double tz,
                                       double v000, double v100,
                                       double v010, double v110,
                                       double v001, double v101,
                                       double v011, double v111) {
    return lerp(tz,
        lerp2(tx, ty, v000, v100, v010, v110),
        lerp2(tx, ty, v001, v101, v011, v111));
}

/* Clamped lerp (Mth.clampedLerp): t clamped to [0,1] before lerp */
HOST_DEVICE static inline double clampedLerp(double t, double a, double b) {
    if (t <= 0.0) return a;
    if (t >= 1.0) return b;
    return lerp(t, a, b);
}

/* Dot product of gradient vector and distance vector */
HOST_DEVICE static inline double grad_dot(const int grad[3],
                                          double x, double y, double z) {
    return (double)grad[0] * x + (double)grad[1] * y + (double)grad[2] * z;
}

/* Floor division matching Java's Math.floorDiv */
HOST_DEVICE static inline int floor_div(int a, int b) {
    int q = a / b;
    /* If signs differ and there's a remainder, subtract 1 */
    if ((a ^ b) < 0 && (q * b != a)) {
        q--;
    }
    return q;
}

/* Floor modulo matching Java's Math.floorMod */
HOST_DEVICE static inline int floor_mod(int a, int b) {
    return a - floor_div(a, b) * b;
}

/* Mth.floor for doubles (like Java's Mth.floor) */
HOST_DEVICE static inline int mth_floor(double x) {
    int xi = (int)x;
    return x < (double)xi ? xi - 1 : xi;
}

/* Mth.lfloor for doubles (64-bit floor) */
HOST_DEVICE static inline long long mth_lfloor(double x) {
    long long xi = (long long)x;
    return x < (double)xi ? xi - 1 : xi;
}

#endif /* NOISE_TABLES_H */
