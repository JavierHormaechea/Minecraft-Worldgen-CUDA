/*
 * worldgen_v1.cu - CUDA Versión 1: Paralelización básica
 *
 * Estrategia: Un hilo por punto de densidad.
 * - Kernel 1: compute_density_v1 → 1 hilo por punto de densidad (x,y,z)
 * - Kernel 2: interpolate_fill_v1 → 1 hilo por bloque (x,y,z)
 *
 * Optimizaciones aplicadas:
 * - Paralelismo de datos masivo (1225 hilos para densidad, 98304 para interpolación)
 * - Escrituras de memoria coalescentes para los datos de los bloques
 *
 * Cuellos de botella:
 * - Tabla de permutación en memoria global (patrón de acceso aleatorio)
 * - Sin reutilización de datos entre hilos
 */

#include "../common/noise.h"
#include "../common/chunk.h"
#include <stdio.h>

/* Macro para comprobación de errores */
#define CUDA_CHECK(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", \
                __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(EXIT_FAILURE); \
    } \
} while(0)

/* ================================================================
 * Datos de BlendedNoise del lado del dispositivo (arreglos planos para GPU)
 * ================================================================ */

/* Estructura plana para GPU: todos los datos de octavas de ruido empaquetados contiguamente */
typedef struct {
    /* Tablas de permutación: 3 fuentes de ruido × 16 octavas × 256 bytes */
    uint8_t min_perm[MAX_OCTAVES][PERM_SIZE];
    uint8_t max_perm[MAX_OCTAVES][PERM_SIZE];
    uint8_t main_perm[MAX_OCTAVES][PERM_SIZE];

    /* Offsets para cada octava */
    double min_xo[MAX_OCTAVES], min_yo[MAX_OCTAVES], min_zo[MAX_OCTAVES];
    double max_xo[MAX_OCTAVES], max_yo[MAX_OCTAVES], max_zo[MAX_OCTAVES];
    double main_xo[MAX_OCTAVES], main_yo[MAX_OCTAVES], main_zo[MAX_OCTAVES];

    /* Banderas de validación */
    int min_valid[MAX_OCTAVES];
    int max_valid[MAX_OCTAVES];
    int main_valid[MAX_OCTAVES];

    /* Parámetros */
    double xzMultiplier, yMultiplier;
    double xzFactor, yFactor;
    double smearScaleMultiplier;

    int min_num_octaves, max_num_octaves, main_num_octaves;
} GPUNoiseData;

/**
 * @brief Copia los datos de ruido de la estructura del host a una estructura amigable para la GPU.
 * 
 * Despliega los arreglos de octavas de la estructura jerárquica `BlendedNoiseData` de C 
 * hacia una estructura plana `GPUNoiseData` contigua en memoria, la cual puede ser
 * copiada fácilmente vía `cudaMemcpy`.
 * 
 * @param bn Puntero a la estructura original de host.
 * @param gpu Puntero a la estructura plana de destino (en host) que luego irá al device.
 */
void pack_noise_for_gpu(const BlendedNoiseData *bn, GPUNoiseData *gpu) {
    memset(gpu, 0, sizeof(GPUNoiseData));

    gpu->xzMultiplier = bn->xzMultiplier;
    gpu->yMultiplier = bn->yMultiplier;
    gpu->xzFactor = bn->xzFactor;
    gpu->yFactor = bn->yFactor;
    gpu->smearScaleMultiplier = bn->smearScaleMultiplier;

    gpu->min_num_octaves = bn->minLimitNoise.num_octaves;
    gpu->max_num_octaves = bn->maxLimitNoise.num_octaves;
    gpu->main_num_octaves = bn->mainNoise.num_octaves;

    for (int i = 0; i < bn->minLimitNoise.num_octaves; i++) {
        gpu->min_valid[i] = bn->minLimitNoise.valid[i];
        if (bn->minLimitNoise.valid[i]) {
            memcpy(gpu->min_perm[i], bn->minLimitNoise.octaves[i].p, PERM_SIZE);
            gpu->min_xo[i] = bn->minLimitNoise.octaves[i].xo;
            gpu->min_yo[i] = bn->minLimitNoise.octaves[i].yo;
            gpu->min_zo[i] = bn->minLimitNoise.octaves[i].zo;
        }
    }
    for (int i = 0; i < bn->maxLimitNoise.num_octaves; i++) {
        gpu->max_valid[i] = bn->maxLimitNoise.valid[i];
        if (bn->maxLimitNoise.valid[i]) {
            memcpy(gpu->max_perm[i], bn->maxLimitNoise.octaves[i].p, PERM_SIZE);
            gpu->max_xo[i] = bn->maxLimitNoise.octaves[i].xo;
            gpu->max_yo[i] = bn->maxLimitNoise.octaves[i].yo;
            gpu->max_zo[i] = bn->maxLimitNoise.octaves[i].zo;
        }
    }
    for (int i = 0; i < bn->mainNoise.num_octaves; i++) {
        gpu->main_valid[i] = bn->mainNoise.valid[i];
        if (bn->mainNoise.valid[i]) {
            memcpy(gpu->main_perm[i], bn->mainNoise.octaves[i].p, PERM_SIZE);
            gpu->main_xo[i] = bn->mainNoise.octaves[i].xo;
            gpu->main_yo[i] = bn->mainNoise.octaves[i].yo;
            gpu->main_zo[i] = bn->mainNoise.octaves[i].zo;
        }
    }
}

/* ================================================================
 * Helper del dispositivo: Muestra de ImprovedNoise en GPU (usando arreglos planos)
 * ================================================================ */

/**
 * @brief Muestrea la tabla de permutación de ruido (Device Helper).
 * @param p Puntero a la tabla de 256 bytes de la octava correspondiente.
 * @param idx Índice a muestrear.
 * @return Entero con el valor extraído (0-255).
 */
__device__ static inline int d_perm(const uint8_t *p, int idx) {
    return p[idx & 0xFF] & 0xFF;
}

/**
 * @brief Evalúa una octava individual de ImprovedNoise (Perlin) en la GPU.
 * 
 * Flujo de ejecución:
 * 1. Calcula las coordenadas locales desplazando con (xo, yo, zo).
 * 2. Determina los índices de la celda entera (ix, iy, iz) y fraccional (dx, dy, dz).
 * 3. Busca los hashes en la tabla de permutación `p`.
 * 4. Aplica el producto punto gradiente con `grad_dot`.
 * 5. Interpola usando curvas smoothstep para dar el resultado final.
 * 
 * @param p Tabla de permutación de esta octava.
 * @param xo, yo, zo Offsets de la octava.
 * @param x, y, z Coordenadas a evaluar.
 * @param yScale Escala en Y.
 * @param yMax Altura máxima (Clamp).
 * @return Valor flotante de ruido pseudo-aleatorio continuo.
 */
__device__ static double d_improved_noise(const uint8_t *p, double xo, double yo, double zo,
                                          double x, double y, double z,
                                          double yScale, double yMax) {
    double px = x + xo;
    double py = y + yo;
    double pz = z + zo;

    int ix = mth_floor(px);
    int iy = mth_floor(py);
    int iz = mth_floor(pz);

    double dx = px - (double)ix;
    double dy = py - (double)iy;
    double dz = pz - (double)iz;

    double dyLerp;
    if (yScale != 0.0) {
        double yTarget = (yMax >= 0.0 && yMax < dy) ? yMax : dy;
        dyLerp = (double)mth_floor(yTarget / yScale + (double)1.0e-7f) * yScale;
    } else {
        dyLerp = 0.0;
    }

    int h0 = d_perm(p, ix);
    int h1 = d_perm(p, ix + 1);
    int h00 = d_perm(p, h0 + iy);
    int h01 = d_perm(p, h0 + iy + 1);
    int h10 = d_perm(p, h1 + iy);
    int h11 = d_perm(p, h1 + iy + 1);

    double g000 = grad_dot(GRADIENT[d_perm(p, h00 + iz) & 15],     dx,       dy - dyLerp, dz);
    double g100 = grad_dot(GRADIENT[d_perm(p, h10 + iz) & 15],     dx - 1.0, dy - dyLerp, dz);
    double g010 = grad_dot(GRADIENT[d_perm(p, h01 + iz) & 15],     dx,       dy - 1.0 - dyLerp, dz);
    double g110 = grad_dot(GRADIENT[d_perm(p, h11 + iz) & 15],     dx - 1.0, dy - 1.0 - dyLerp, dz);
    double g001 = grad_dot(GRADIENT[d_perm(p, h00 + iz + 1) & 15], dx,       dy - dyLerp, dz - 1.0);
    double g101 = grad_dot(GRADIENT[d_perm(p, h10 + iz + 1) & 15], dx - 1.0, dy - dyLerp, dz - 1.0);
    double g011 = grad_dot(GRADIENT[d_perm(p, h01 + iz + 1) & 15], dx,       dy - 1.0 - dyLerp, dz - 1.0);
    double g111 = grad_dot(GRADIENT[d_perm(p, h11 + iz + 1) & 15], dx - 1.0, dy - 1.0 - dyLerp, dz - 1.0);

    double sx = smoothstep(dx);
    double sy = smoothstep(dy);
    double sz = smoothstep(dz);

    return lerp3(sx, sy, sz, g000, g100, g010, g110, g001, g101, g011, g111);
}

/* ================================================================
 * Dispositivo: Computación completa de BlendedNoise
 * ================================================================ */

/**
 * @brief Computa el BlendedNoise combinando el ruido principal con ruidos límite mínimo y máximo.
 * 
 * Recrea la lógica completa de evaluación de un punto de densidad en Minecraft.
 * Flujo de ejecución:
 * 1. Evalúa el ruido "Principal" (8 octavas) para obtener el factor de interpolación `t`.
 * 2. Si `t` es cercano a los extremos, se puede evitar evaluar uno de los límites.
 * 3. Evalúa los ruidos Límite "Mínimo" y "Máximo" (16 octavas cada uno) si aplica.
 * 4. Interpola (`clampedLerp`) el mínimo y máximo usando el factor `t`.
 * 
 * @param nd Puntero a los datos de ruido desempaquetados.
 * @param blockX, blockY, blockZ Coordenadas de mundo.
 * @return Densidad de ruido crudo.
 */
__device__ static double d_blended_noise(const GPUNoiseData *nd,
                                         int blockX, int blockY, int blockZ) {
    double bx = (double)blockX * nd->xzMultiplier;
    double by = (double)blockY * nd->yMultiplier;
    double bz = (double)blockZ * nd->xzMultiplier;

    double mx = bx / nd->xzFactor;
    double my = by / nd->yFactor;
    double mz = bz / nd->xzFactor;

    double ySmear = nd->yMultiplier * nd->smearScaleMultiplier;
    double ySmearFactor = ySmear / nd->yFactor;

    /* Ruido principal: 8 octavas */
    double mainVal = 0.0;
    double freq = 1.0;
    for (int oct = 0; oct < 8; oct++) {
        int idx = nd->main_num_octaves - 1 - oct;
        if (nd->main_valid[idx]) {
            double wx = perlin_wrap(mx * freq);
            double wy = perlin_wrap(my * freq);
            double wz = perlin_wrap(mz * freq);
            mainVal += d_improved_noise(nd->main_perm[idx],
                                        nd->main_xo[idx], nd->main_yo[idx], nd->main_zo[idx],
                                        wx, wy, wz,
                                        ySmearFactor * freq, my * freq) / freq;
        }
        freq /= 2.0;
    }

    double t = (mainVal / 10.0 + 1.0) / 2.0;
    int skipMin = (t >= 1.0);
    int skipMax = (t <= 0.0);

    /* Ruido de límite Mínimo/Máximo: 16 octavas cada uno */
    double minVal = 0.0, maxVal = 0.0;
    freq = 1.0;
    for (int oct = 0; oct < 16; oct++) {
        int idx = nd->min_num_octaves - 1 - oct;

        double wx = perlin_wrap(bx * freq);
        double wy = perlin_wrap(by * freq);
        double wz = perlin_wrap(bz * freq);
        double yS = ySmear * freq;

        if (!skipMin && nd->min_valid[idx]) {
            minVal += d_improved_noise(nd->min_perm[idx],
                                       nd->min_xo[idx], nd->min_yo[idx], nd->min_zo[idx],
                                       wx, wy, wz, yS, by * freq) / freq;
        }
        if (!skipMax && nd->max_valid[idx]) {
            maxVal += d_improved_noise(nd->max_perm[idx],
                                       nd->max_xo[idx], nd->max_yo[idx], nd->max_zo[idx],
                                       wx, wy, wz, yS, by * freq) / freq;
        }
        freq /= 2.0;
    }

    return clampedLerp(t, minVal / 512.0, maxVal / 512.0) / 128.0;
}

/* ================================================================
 * Kernel 1: Calcular la cuadrícula de densidad (1 hilo por punto de densidad)
 * ================================================================ */

/**
 * @brief Kernel CUDA V1: Cálculo de la densidad asignando 1 hilo por punto.
 * 
 * Cada hilo calcula independientemente un punto en la cuadrícula de densidad tridimensional.
 * 
 * Flujo de ejecución:
 * 1. El hilo calcula su índice 1D absoluto (`tid`).
 * 2. Decodifica `tid` a una coordenada local (dx, dy, dz) dentro del chunk.
 * 3. Calcula su coordenada global real en el mundo (`world_x`, `world_y`, `world_z`).
 * 4. Ejecuta `d_blended_noise` y añade el gradiente de altura de la superficie.
 * 5. Escribe el resultado final de vuelta al array `density_out` en memoria global.
 * 
 * @param noise Constantes y tablas del ruido en memoria global.
 * @param density_out Buffer de salida plano de densidades (1225 doubles).
 * @param base_x, base_z Coordenada absoluta de inicio del chunk.
 * @param min_y, cell_width, cell_height Ajustes del layout del terreno.
 * @param density_x, density_y, density_z Tamaño de la cuadrícula de densidades.
 */
__global__ void compute_density_v1(const GPUNoiseData *noise,
                                   double *density_out,
                                   int base_x, int base_z,
                                   int min_y, int cell_width, int cell_height,
                                   int density_x, int density_y, int density_z) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total = density_x * density_y * density_z;
    if (tid >= total) return;

    /* Decodificar el índice 1D a posición de cuadrícula 3D */
    int dx = tid / (density_y * density_z);
    int rem = tid % (density_y * density_z);
    int dy = rem / density_z;
    int dz = rem % density_z;

    int world_x = base_x + dx * cell_width;
    int world_y = min_y + dy * cell_height;
    int world_z = base_z + dz * cell_width;

    double density = d_blended_noise(noise, world_x, world_y, world_z);
    /* Añadir gradiente de altura a la densidad para que sea sólido abajo y aire arriba */
    density += (64.0 - world_y) / 64.0;
    density_out[tid] = density;
}

/* ================================================================
 * Kernel 2: Interpolar densidad y llenar bloques
 * ================================================================ */

/**
 * @brief Kernel CUDA V1: Interpola densidades y decide los bloques, 1 hilo por bloque.
 * 
 * Usando la red de densidades calculadas por `compute_density_v1`, cada hilo genera 
 * el bloque final que ocupará esa celda 3D (piedra, agua, o aire).
 * 
 * Flujo de ejecución:
 * 1. El hilo decodifica su posición a coordenadas de bloque (bx, by, bz) de 16x384x16.
 * 2. Identifica en qué "celda de densidad" está ubicado y lee las 8 esquinas vecinas.
 * 3. Realiza una interpolación trilineal usando las densidades vecinas.
 * 4. Determina el `BlockType` dependiendo si el resultado es mayor a 0 o su relación 
 *    con el nivel del mar.
 * 5. Escribe un byte en el arreglo `blocks_out`.
 * 
 * @param density Buffer de entrada con la red de densidades ya computada.
 * @param blocks_out Buffer de salida de (16*384*16) bytes con los BlockTypes finales.
 * @param min_y, sea_level, cell_width, cell_height, height, cells_x, cells_y, cells_z
 *        Parámetros dimensionales del mundo.
 */
__global__ void interpolate_fill_v1(const double *density,
                                    uint8_t *blocks_out,
                                    int min_y, int sea_level,
                                    int cell_width, int cell_height, int height,
                                    int cells_x, int cells_y, int cells_z) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total = CHUNK_XZ * height * CHUNK_XZ;
    if (tid >= total) return;

    /* Decodificar a posición de bloque (x, y, z) */
    int bx = tid / (height * CHUNK_XZ);
    int rem = tid % (height * CHUNK_XZ);
    int by = rem / CHUNK_XZ;
    int bz = rem % CHUNK_XZ;

    /* Encontrar la celda de densidad contenedora */
    int cx = bx / cell_width;
    int cy = by / cell_height;
    int cz = bz / cell_width;
    if (cx >= cells_x) cx = cells_x - 1;
    if (cy >= cells_y) cy = cells_y - 1;
    if (cz >= cells_z) cz = cells_z - 1;

    double tx = (double)(bx % cell_width) / (double)cell_width;
    double ty = (double)(by % cell_height) / (double)cell_height;
    double tz = (double)(bz % cell_width) / (double)cell_width;

    /* Dimensiones de la cuadrícula de densidad */
    int dy_size = cells_y + 1;
    int dz_size = cells_z + 1;

    /* Leer 8 esquinas de densidad */
    #define DIDX(x, y, z) ((x) * dy_size * dz_size + (y) * dz_size + (z))
    double d000 = density[DIDX(cx,     cy,     cz)];
    double d100 = density[DIDX(cx + 1, cy,     cz)];
    double d010 = density[DIDX(cx,     cy + 1, cz)];
    double d110 = density[DIDX(cx + 1, cy + 1, cz)];
    double d001 = density[DIDX(cx,     cy,     cz + 1)];
    double d101 = density[DIDX(cx + 1, cy,     cz + 1)];
    double d011 = density[DIDX(cx,     cy + 1, cz + 1)];
    double d111 = density[DIDX(cx + 1, cy + 1, cz + 1)];
    #undef DIDX

    double dens = lerp3(tx, ty, tz, d000, d100, d010, d110, d001, d101, d011, d111);

    int world_y = min_y + by;
    uint8_t block;
    if (dens > 0.0) {
        block = BLOCK_STONE;
    } else if (world_y < sea_level) {
        block = BLOCK_WATER;
    } else {
        block = BLOCK_AIR;
    }

    blocks_out[bx * height * CHUNK_XZ + by * CHUNK_XZ + bz] = block;
}

/* ================================================================
 * API del Host
 * ================================================================ */

/* Estado GPU */
typedef struct {
    GPUNoiseData *d_noise;
    double *d_density;
    uint8_t *d_blocks;
    int initialized;
} CUDAV1State;

/**
 * @brief Inicializa el estado para CUDA V1.
 * 
 * Reserva los arreglos en la memoria del dispositivo y copia los datos
 * estructurados del host (las tablas de ruido) empaquetados hacia la GPU.
 * 
 * @param state Puntero al estado donde se guardarán los punteros del device.
 * @param noise Configuración original desde el host.
 */
extern "C" void cuda_v1_init(CUDAV1State *state, const BlendedNoiseData *noise) {
    GPUNoiseData h_noise;
    pack_noise_for_gpu(noise, &h_noise);

    CUDA_CHECK(cudaMalloc(&state->d_noise, sizeof(GPUNoiseData)));
    CUDA_CHECK(cudaMemcpy(state->d_noise, &h_noise, sizeof(GPUNoiseData), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMalloc(&state->d_density, TOTAL_DENSITY_POINTS * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&state->d_blocks, TOTAL_BLOCKS * sizeof(uint8_t)));

    state->initialized = 1;
}

/**
 * @brief Genera un chunk llamando secuencialmente a los Kernels V1 desde el Host.
 * 
 * Lanza primero `compute_density_v1` para llenar el buffer temporal, espera a que termine
 * (implícitamente en el mismo stream por defecto) y luego lanza `interpolate_fill_v1`.
 * Finalmente, trae los bloques generados de vuelta al Host a través de `cudaMemcpy`.
 * 
 * @param state Estructura con buffers de dispositivo pre-asignados.
 * @param chunk_pos Posición X,Z a generar.
 * @param cfg Configuración dimensional del terreno.
 * @param blocks_out Puntero en memoria Host donde se entregará el chunk final.
 */
extern "C" void cuda_v1_generate(CUDAV1State *state,
                                  ChunkPos chunk_pos,
                                  const TerrainConfig *cfg,
                                  ChunkBlocks *blocks_out) {
    int base_x = chunk_min_block_x(chunk_pos);
    int base_z = chunk_min_block_z(chunk_pos);

    int cells_x = CHUNK_XZ / cfg->cell_width;
    int cells_y = cfg->height / cfg->cell_height;
    int cells_z = CHUNK_XZ / cfg->cell_width;

    /* Kernel 1: Computación de la densidad */
    int total_density = TOTAL_DENSITY_POINTS;
    int block_size = 256;
    int grid_size = (total_density + block_size - 1) / block_size;

    compute_density_v1<<<grid_size, block_size>>>(
        state->d_noise, state->d_density,
        base_x, base_z,
        cfg->min_y, cfg->cell_width, cfg->cell_height,
        DENSITY_X, DENSITY_Y, DENSITY_Z);

    /* Kernel 2: Interpolación y llenado de bloques */
    int total_blocks = TOTAL_BLOCKS;
    grid_size = (total_blocks + block_size - 1) / block_size;

    interpolate_fill_v1<<<grid_size, block_size>>>(
        state->d_density, state->d_blocks,
        cfg->min_y, cfg->sea_level,
        cfg->cell_width, cfg->cell_height, cfg->height,
        cells_x, cells_y, cells_z);

    /* Copiar resultados de vuelta al host */
    CUDA_CHECK(cudaMemcpy(blocks_out->blocks, state->d_blocks,
                          TOTAL_BLOCKS * sizeof(uint8_t), cudaMemcpyDeviceToHost));
}

/**
 * @brief Libera los recursos asociados a V1 de la memoria del dispositivo.
 * @param state Estado V1 con los punteros a ser liberados.
 */
extern "C" void cuda_v1_free(CUDAV1State *state) {
    if (state->initialized) {
        cudaFree(state->d_noise);
        cudaFree(state->d_density);
        cudaFree(state->d_blocks);
        state->initialized = 0;
    }
}
