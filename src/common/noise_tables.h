#ifndef NOISE_TABLES_H
#define NOISE_TABLES_H

#ifdef __CUDACC__
#define HOST_DEVICE __host__ __device__
#else
#define HOST_DEVICE
#endif

#include <math.h>

/*
 * Tabla de gradientes de SimplexNoise.java de Minecraft
 * 16 vectores de gradiente usados en ruido Perlin/Improved.
 * Cada vector es 3D (x, y, z).
 */
#ifdef __CUDA_ARCH__
// Definido en la memoria constante de la GPU al compilar para el dispositivo
__constant__ const int GRADIENT[16][3] = {
    { 1,  1,  0}, {-1,  1,  0}, { 1, -1,  0}, {-1, -1,  0},
    { 1,  0,  1}, {-1,  0,  1}, { 1,  0, -1}, {-1,  0, -1},
    { 0,  1,  1}, { 0, -1,  1}, { 0,  1, -1}, { 0, -1, -1},
    { 1,  1,  0}, { 0, -1,  1}, {-1,  1,  0}, { 0, -1, -1}
};
#else
// Diseño de respaldo para compilación del lado del host (accesible por CPU)
const int GRADIENT[16][3] = {
    { 1,  1,  0}, {-1,  1,  0}, { 1, -1,  0}, {-1, -1,  0},
    { 1,  0,  1}, {-1,  0,  1}, { 1,  0, -1}, {-1,  0, -1},
    { 0,  1,  1}, { 0, -1,  1}, { 0,  1, -1}, { 0, -1, -1},
    { 1,  1,  0}, { 0, -1,  1}, {-1,  1,  0}, { 0, -1, -1}
};
#endif 

/* --- Ayudantes matemáticos (de Mth.java de Minecraft) --- */

/**
 * @brief Smoothstep polinomial para interpolación sin discontinuidades de gradiente.
 * 
 * Basado en 6t^5 - 15t^4 + 10t^3.
 * @param t Factor de interpolación (0.0 a 1.0).
 * @return Factor ponderado.
 */
HOST_DEVICE static inline double smoothstep(double t) {
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

/**
 * @brief Interpolación lineal estándar (Lerp).
 * @param t Factor (0.0 a 1.0).
 * @param a Límite inferior.
 * @param b Límite superior.
 * @return Valor mezclado a + t*(b-a).
 */
HOST_DEVICE static inline double lerp(double t, double a, double b) {
    return a + t * (b - a);
}

/* Bilinear interpolation */
HOST_DEVICE static inline double lerp2(double tx, double ty,
                                       double v00, double v10,
                                       double v01, double v11) {
    return lerp(ty, lerp(tx, v00, v10), lerp(tx, v01, v11));
}

/**
 * @brief Interpolación trilineal sobre los bordes de un cubo.
 * 
 * Flujo: Interpola primero 4 veces en el eje X, luego 2 veces en el eje Y, y finalmente 1 en el eje Z.
 * @return Valor evaluado dentro del cubo.
 */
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

/**
 * @brief Producto punto tridimensional entre un gradiente predefinido y distancias locales.
 * @param grad Arreglo de 3 enteros con el gradiente de SimplexNoise.
 * @param x,y,z Delta de distancias.
 * @return Suma producto.
 */
HOST_DEVICE static inline double grad_dot(const int grad[3],
                                          double x, double y, double z) {
    return (double)grad[0] * x + (double)grad[1] * y + (double)grad[2] * z;
}

/* División piso que coincide con Math.floorDiv de Java */
HOST_DEVICE static inline int floor_div(int a, int b) {
    int q = a / b;
    /* Si los signos difieren y hay un residuo, resta 1 */
    if ((a ^ b) < 0 && (q * b != a)) {
        q--;
    }
    return q;
}

/* Módulo piso que coincide con Math.floorMod de Java */
HOST_DEVICE static inline int floor_mod(int a, int b) {
    return a - floor_div(a, b) * b;
}

/* Mth.floor para doubles (como Mth.floor de Java) */
HOST_DEVICE static inline int mth_floor(double x) {
    int xi = (int)x;
    return x < (double)xi ? xi - 1 : xi;
}

/* Mth.lfloor para doubles (piso de 64 bits) */
HOST_DEVICE static inline long long mth_lfloor(double x) {
    long long xi = (long long)x;
    return x < (double)xi ? xi - 1 : xi;
}

#endif /* NOISE_TABLES_H */
