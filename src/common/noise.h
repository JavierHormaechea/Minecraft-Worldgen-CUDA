#ifndef NOISE_H
#define NOISE_H

#include "noise_tables.h"
#include <stdint.h>
#include <string.h>

/*
 * Estructuras para el pipeline de generación de ruido de Minecraft.
 * Traducido del código fuente decompilado de Java:
 *   - ImprovedNoise.java  → ImprovedNoiseData
 *   - PerlinNoise.java    → PerlinNoiseData
 *   - BlendedNoise.java   → BlendedNoiseData
 */

/* ===== Generador de Números Aleatorios (LegacyRandomSource de Minecraft) ===== */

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

/* Consume 'count' valores aleatorios (para saltarlos, similar a RandomSource.consumeCount) */
HOST_DEVICE static inline void mcrandom_skip(MCRandom *r, int count) {
    for (int i = 0; i < count; i++) {
        mcrandom_next(r, 1);
    }
}

/* ===== ImprovedNoise (de ImprovedNoise.java) ===== */

#define PERM_SIZE 256

typedef struct {
    uint8_t p[PERM_SIZE]; /* Tabla de permutación */
    double xo, yo, zo;    /* Offsets aleatorios */
} ImprovedNoiseData;

/* Inicializa la tabla de permutación y los offsets desde el generador aleatorio */
HOST_DEVICE static inline void improved_noise_init(ImprovedNoiseData *n, MCRandom *r) {
    n->xo = mcrandom_next_double(r) * 256.0;
    n->yo = mcrandom_next_double(r) * 256.0;
    n->zo = mcrandom_next_double(r) * 256.0;

    for (int i = 0; i < PERM_SIZE; i++) {
        n->p[i] = (uint8_t)i;
    }
    /* Mezcla de Fisher-Yates */
    for (int i = 0; i < PERM_SIZE; i++) {
        int j = mcrandom_next_int(r, PERM_SIZE - i);
        uint8_t tmp = n->p[i];
        n->p[i] = n->p[i + j];
        n->p[i + j] = tmp;
    }
}

/* Búsqueda en la permutación (hace wrap en 256) */
HOST_DEVICE static inline int perm(const ImprovedNoiseData *n, int idx) {
    return n->p[idx & 0xFF] & 0xFF;
}

/**
 * @brief Evalúa la función de ruido Perlin principal con interpolación trilineal.
 * 
 * Flujo:
 * 1. Suma el offset de la octava.
 * 2. Divide la coordenada en parte entera (i) y fraccional (d).
 * 3. Busca hashes en la tabla de permutación.
 * 4. Calcula 8 productos punto (grad_dot) con los vectores de gradiente de las esquinas de un cubo.
 * 5. Interpola estos resultados trilinealmente usando el peso suavizado (`smoothstep`).
 * 
 * @param n Octava de ruido inicializada.
 * @param x,y,z Coordenadas tridimensionales.
 * @param yScale Factor de escala vertical, usado en legados.
 * @param yMax Altura tope para clipping de la interpolación Y.
 * @return Valor flotante de ruido pseudo-aleatorio continuo.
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

    /* Maneja la cuantización de y (para compatibilidad legada) */
    double dyLerp;
    if (yScale != 0.0) {
        double yTarget = (yMax >= 0.0 && yMax < dy) ? yMax : dy;
        dyLerp = (double)mth_floor(yTarget / yScale + (double)1.0e-7f) * yScale;
    } else {
        dyLerp = 0.0;
    }

    /* Búsquedas de hash en la permutación */
    int h0 = perm(n, ix);
    int h1 = perm(n, ix + 1);
    int h00 = perm(n, h0 + iy);
    int h01 = perm(n, h0 + iy + 1);
    int h10 = perm(n, h1 + iy);
    int h11 = perm(n, h1 + iy + 1);

    /* 8 productos punto con el gradiente en las esquinas del cubo */
    double g000 = grad_dot(GRADIENT[perm(n, h00 + iz) & 15],     dx,       dy - dyLerp, dz);
    double g100 = grad_dot(GRADIENT[perm(n, h10 + iz) & 15],     dx - 1.0, dy - dyLerp, dz);
    double g010 = grad_dot(GRADIENT[perm(n, h01 + iz) & 15],     dx,       dy - 1.0 - dyLerp, dz);     /* Nota: el original usa dy-1.0 para el lerp pero dyLerp para la posición de cálculo */
    double g110 = grad_dot(GRADIENT[perm(n, h11 + iz) & 15],     dx - 1.0, dy - 1.0 - dyLerp, dz);     /* Seguimos el comportamiento exacto del código Java */
    double g001 = grad_dot(GRADIENT[perm(n, h00 + iz + 1) & 15], dx,       dy - dyLerp, dz - 1.0);
    double g101 = grad_dot(GRADIENT[perm(n, h10 + iz + 1) & 15], dx - 1.0, dy - dyLerp, dz - 1.0);
    double g011 = grad_dot(GRADIENT[perm(n, h01 + iz + 1) & 15], dx,       dy - 1.0 - dyLerp, dz - 1.0);
    double g111 = grad_dot(GRADIENT[perm(n, h11 + iz + 1) & 15], dx - 1.0, dy - 1.0 - dyLerp, dz - 1.0);

    /* Comportamiento correcto de ImprovedNoise.java:
     * sampleAndLerp usa smoothstep(dx) para X, smoothstep(dy_original) para Y, smoothstep(dz) para Z
     * Nota: El smoothstep de Y usa el dy ORIGINAL, no el ajustado por dyLerp */
    double sx = smoothstep(dx);
    double sy = smoothstep(dy);  /* dy original para el peso de la interpolación */
    double sz = smoothstep(dz);

    return lerp3(sx, sy, sz, g000, g100, g010, g110, g001, g101, g011, g111);
}

/* Ruido simple con 3 argumentos (sin cuantización de y) */
HOST_DEVICE static inline double improved_noise_simple(const ImprovedNoiseData *n,
                                                       double x, double y, double z) {
    return improved_noise_sample(n, x, y, z, 0.0, 0.0);
}

/* ===== PerlinNoise (múltiples octavas, de PerlinNoise.java) ===== */

#define MAX_OCTAVES 16

typedef struct {
    ImprovedNoiseData octaves[MAX_OCTAVES];
    int valid[MAX_OCTAVES]; /* 1 si la octava existe, 0 si es nula */
    double amplitudes[MAX_OCTAVES];
    int num_octaves;
    int first_octave;
    double lowest_freq_input_factor;
    double lowest_freq_value_factor;
    double max_value;
} PerlinNoiseData;

/* PerlinNoise.wrap() - previene pérdida de precisión en coordenadas grandes */
HOST_DEVICE static inline double perlin_wrap(double v) {
    return v - (double)mth_lfloor(v / 3.3554432e7 + 0.5) * 3.3554432e7;
}

/*
 * Inicializa un generador de ruido Perlin multi-octava (modo legado para BlendedNoise).
 * first_octave: negativo = incluye octavas de menor frecuencia
 * num_octaves: cantidad total de octavas
 */
static inline void perlin_noise_init_legacy(PerlinNoiseData *pn, MCRandom *r,
                                            int first_octave, int num_octaves) {
    pn->first_octave = first_octave;
    pn->num_octaves = num_octaves;

    int neg_first = -first_octave; /* Índice de la octava 0 en el arreglo */

    for (int i = 0; i < num_octaves; i++) {
        pn->amplitudes[i] = 1.0;
        pn->valid[i] = 0;
    }

    /* Marca cuáles octavas están activas */
    for (int oct = first_octave; oct <= first_octave + num_octaves - 1; oct++) {
        int idx = oct - first_octave;
        pn->amplitudes[idx] = 1.0;
    }

    /* Inicialización legada: la primera octava usa el generador de números aleatorios base */
    ImprovedNoiseData base;
    improved_noise_init(&base, r);

    if (neg_first >= 0 && neg_first < num_octaves) {
        if (pn->amplitudes[neg_first] != 0.0) {
            pn->octaves[neg_first] = base;
            pn->valid[neg_first] = 1;
        }
    }

    /* Inicializa las octavas restantes (por debajo de la octava 0) */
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

    /* Calcula el valor máximo */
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

/**
 * @brief Evalúa un ruido Perlin de múltiples octavas sumando frecuencias crecientes.
 * 
 * Flujo:
 * 1. Inicializa un factor de frecuencia y amplitud.
 * 2. Itera sobre las N octavas disponibles.
 * 3. Suma a un acumulador el resultado ponderado por la amplitud local.
 * 4. Multiplica la frecuencia (x2) y divide la amplitud (/2) para la siguiente octava.
 * 
 * @param pn Generador multi-octava inicializado.
 * @param x,y,z Posición a evaluar.
 * @param yScale,yMax Ajustes opcionales de altura.
 * @return La suma fractal del ruido.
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
            double noise_val = pn->octaves[i].p[0] != 0 || 1 ? /* siempre cierto, asegura que usamos esta octava */
                improved_noise_sample(&pn->octaves[i], wx, wy, wz, yScale * freq, yMax * freq) : 0.0;
            result += pn->amplitudes[i] * noise_val * amp;
        }
        freq *= 2.0;
        amp /= 2.0;
    }

    return result;
}

/* maxBrokenValue: usado para calcular el rango máximo */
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

/* ===== BlendedNoise (de BlendedNoise.java) ===== */

typedef struct {
    PerlinNoiseData minLimitNoise; /* 16 octavas (-15 a 0) */
    PerlinNoiseData maxLimitNoise; /* 16 octavas (-15 a 0) */
    PerlinNoiseData mainNoise;     /* 8 octavas (-7 a 0)  */

    double xzScale;
    double yScale;
    double xzFactor;
    double yFactor;
    double smearScaleMultiplier;

    /* Derivados */
    double xzMultiplier; /* 684.412 * xzScale */
    double yMultiplier;  /* 684.412 * yScale  */
    double maxValue;
} BlendedNoiseData;

/*
 * Inicializa BlendedNoise con los valores por defecto del overworld de Minecraft.
 * Parámetros de NoiseRouterData: xzScale=1, yScale=1, xzFactor=80, yFactor=160, smear=8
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

    /* límite mínimo: 16 octavas desde -15 hasta 0 */
    perlin_noise_init_legacy(&bn->minLimitNoise, &r, -15, 16);
    /* límite máximo: 16 octavas desde -15 hasta 0 */
    perlin_noise_init_legacy(&bn->maxLimitNoise, &r, -15, 16);
    /* ruido principal: 8 octavas desde -7 hasta 0 */
    perlin_noise_init_legacy(&bn->mainNoise, &r, -7, 8);

    bn->maxValue = perlin_noise_max_broken(&bn->minLimitNoise, bn->yMultiplier);
}

/**
 * @brief El cálculo núcleo de toda la generación del mundo: Blended Noise 3D.
 * 
 * Flujo de ejecución:
 * 1. Evalúa el ruido "Principal" (8 octavas) para calcular un factor de interpolación `t`.
 * 2. Si `t` es `>= 1.0` o `<= 0.0`, se ahorra la computación de uno de los límites.
 * 3. Evalúa el ruido "Límite Mínimo" (16 octavas) si aplica.
 * 4. Evalúa el ruido "Límite Máximo" (16 octavas) si aplica.
 * 5. Mezcla los ruidos límites en función del factor `t` mediante un LERP ajustado.
 * 
 * @param bn Datos estáticos del ruido pre-inicializados.
 * @param blockX,blockY,blockZ Coordenadas de bloque en el mundo a calcular.
 * @return Densidad de ruido pura.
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

    /* Fase 1: ruido principal (8 octavas) para obtener el factor de mezcla */
    double mainVal = 0.0;
    double mainFreq = 1.0;
    for (int oct = 0; oct < 8; oct++) {
        int idx = bn->mainNoise.num_octaves - 1 - oct; /* getOctaveNoise invierte */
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

    /* Fase 2: límite mínimo y límite máximo (16 octavas cada uno) */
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
