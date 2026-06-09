/*
 * worldgen_v2.cu - CUDA Versión 2: Memoria Compartida + Memoria Constante + Tiling
 *
 * Optimizaciones aplicadas (justificación teórica):
 *
 * 1. MEMORIA COMPARTIDA para tablas de permutación:
 *    - La tabla de permutación de 256 bytes tiene patrones de acceso aleatorios (búsquedas hash)
 *    - Latencia de la memoria global: ~400-600 ciclos
 *    - Latencia de la memoria compartida: ~5-10 ciclos (40-120x más rápida)
 *    - Cada evaluación de ImprovedNoise hace ~12 búsquedas en permutación → ~7200 ciclos ahorrados/punto
 *
 * 2. MEMORIA CONSTANTE para parámetros de ruido:
 *    - xzMultiplier, yMultiplier, xzFactor, etc. son de solo lectura y uniformes entre hilos
 *    - La memoria constante se almacena en caché y se transmite a todos los hilos en un warp
 *    - Elimina lecturas redundantes de memoria global
 *
 * 3. TILING BASADO EN COLUMNAS:
 *    - Procesa una columna XZ por bloque de hilos (todos los niveles Y)
 *    - Reutiliza las coordenadas transformadas X,Z en todas las evaluaciones Y
 *    - Mejor utilización de caché para la tabla de permutación
 *
 * 4. DESENROLLADO DE BUCLES con #pragma unroll:
 *    - Los bucles de octavas (8 y 16 iteraciones) tienen límites fijos
 *    - El desenrollado elimina la sobrecarga de saltos y permite paralelismo a nivel de instrucciones (ILP)
 */

#include "../common/noise.h"
#include "../common/chunk.h"
#include <stdio.h>

#define CUDA_CHECK(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", \
                __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(EXIT_FAILURE); \
    } \
} while(0)

/* ================================================================
 * Memoria constante: parámetros de configuración de ruido
 *
 * Estos valores son uniformes entre todos los hilos y se benefician de
 * la caché de memoria constante (8KB, transmisión a nivel de warp).
 * ================================================================ */

typedef struct {
    double xzMultiplier, yMultiplier;
    double xzFactor, yFactor;
    double smearScaleMultiplier;

    /* Offsets de octava (empaquetados) */
    double min_xo[MAX_OCTAVES], min_yo[MAX_OCTAVES], min_zo[MAX_OCTAVES];
    double max_xo[MAX_OCTAVES], max_yo[MAX_OCTAVES], max_zo[MAX_OCTAVES];
    double main_xo[MAX_OCTAVES], main_yo[MAX_OCTAVES], main_zo[MAX_OCTAVES];

    int min_valid[MAX_OCTAVES], max_valid[MAX_OCTAVES], main_valid[MAX_OCTAVES];
    int min_num_octaves, max_num_octaves, main_num_octaves;
} ConstNoiseParams;

__constant__ ConstNoiseParams d_params;

/* ================================================================
 * Memoria global: tablas de permutación (cargadas a compartida por bloque)
 * ================================================================ */

typedef struct {
    uint8_t min_perm[MAX_OCTAVES][PERM_SIZE];
    uint8_t max_perm[MAX_OCTAVES][PERM_SIZE];
    uint8_t main_perm[MAX_OCTAVES][PERM_SIZE];
} GPUPermTables;

/**
 * @brief Empaqueta los datos de ruido del Host a las estructuras V2 de GPU.
 * 
 * A diferencia de V1, aquí los parámetros escalares se separan en un `ConstNoiseParams` 
 * que residirá en la Memoria Constante (Constant Memory), y las tablas de permutaciones
 * van a `GPUPermTables` que residirán en la memoria global pero que serán copiadas a 
 * la memoria compartida (Shared Memory) por bloque.
 * 
 * @param bn Datos originales del host.
 * @param params Puntero al struct de parámetros constantes a rellenar.
 * @param perms Puntero al struct de tablas de permutación a rellenar.
 */
void pack_noise_v2(const BlendedNoiseData *bn, ConstNoiseParams *params, GPUPermTables *perms) {
    memset(params, 0, sizeof(ConstNoiseParams));
    memset(perms, 0, sizeof(GPUPermTables));

    params->xzMultiplier = bn->xzMultiplier;
    params->yMultiplier = bn->yMultiplier;
    params->xzFactor = bn->xzFactor;
    params->yFactor = bn->yFactor;
    params->smearScaleMultiplier = bn->smearScaleMultiplier;
    params->min_num_octaves = bn->minLimitNoise.num_octaves;
    params->max_num_octaves = bn->maxLimitNoise.num_octaves;
    params->main_num_octaves = bn->mainNoise.num_octaves;

    for (int i = 0; i < bn->minLimitNoise.num_octaves; i++) {
        params->min_valid[i] = bn->minLimitNoise.valid[i];
        if (bn->minLimitNoise.valid[i]) {
            memcpy(perms->min_perm[i], bn->minLimitNoise.octaves[i].p, PERM_SIZE);
            params->min_xo[i] = bn->minLimitNoise.octaves[i].xo;
            params->min_yo[i] = bn->minLimitNoise.octaves[i].yo;
            params->min_zo[i] = bn->minLimitNoise.octaves[i].zo;
        }
    }
    for (int i = 0; i < bn->maxLimitNoise.num_octaves; i++) {
        params->max_valid[i] = bn->maxLimitNoise.valid[i];
        if (bn->maxLimitNoise.valid[i]) {
            memcpy(perms->max_perm[i], bn->maxLimitNoise.octaves[i].p, PERM_SIZE);
            params->max_xo[i] = bn->maxLimitNoise.octaves[i].xo;
            params->max_yo[i] = bn->maxLimitNoise.octaves[i].yo;
            params->max_zo[i] = bn->maxLimitNoise.octaves[i].zo;
        }
    }
    for (int i = 0; i < bn->mainNoise.num_octaves; i++) {
        params->main_valid[i] = bn->mainNoise.valid[i];
        if (bn->mainNoise.valid[i]) {
            memcpy(perms->main_perm[i], bn->mainNoise.octaves[i].p, PERM_SIZE);
            params->main_xo[i] = bn->mainNoise.octaves[i].xo;
            params->main_yo[i] = bn->mainNoise.octaves[i].yo;
            params->main_zo[i] = bn->mainNoise.octaves[i].zo;
        }
    }
}

/* ================================================================
 * Device helpers (using shared memory for permutation lookups)
 * ================================================================ */

/**
 * @brief Muestreo de tabla de permutación optimizado desde Shared Memory.
 * @param shared_p Puntero a la tabla de permutación cargada en Shared Memory.
 * @param idx Índice a buscar.
 * @return El valor pseudoaleatorio extraído.
 */
__device__ static inline int s_perm(const uint8_t *shared_p, int idx) {
    return shared_p[idx & 0xFF] & 0xFF;
}

/**
 * @brief Evalúa Perlin Noise (ImprovedNoise) accediendo a Shared Memory.
 * 
 * Esta es la misma lógica algorítmica de Perlin Noise 3D que en V1 y CPU,
 * pero toma un puntero `sp` que apunta a un área de Memoria Compartida (Shared Memory)
 * L1 del Streaming Multiprocessor actual, reduciendo drásticamente la latencia.
 * 
 * @param sp Tabla de permutación en Shared Memory (256 bytes).
 * @param xo, yo, zo Offsets de coordenadas para la octava.
 * @param x, y, z Coordenadas del bloque.
 * @param yScale, yMax Ajustes de altura vertical.
 * @return Densidad de esta capa de ruido.
 */
__device__ static double d_improved_noise_sm(const uint8_t *sp,
                                              double xo, double yo, double zo,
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

    int h0 = s_perm(sp, ix);
    int h1 = s_perm(sp, ix + 1);
    int h00 = s_perm(sp, h0 + iy);
    int h01 = s_perm(sp, h0 + iy + 1);
    int h10 = s_perm(sp, h1 + iy);
    int h11 = s_perm(sp, h1 + iy + 1);

    double g000 = grad_dot(GRADIENT[s_perm(sp, h00 + iz) & 15],     dx,       dy - dyLerp, dz);
    double g100 = grad_dot(GRADIENT[s_perm(sp, h10 + iz) & 15],     dx - 1.0, dy - dyLerp, dz);
    double g010 = grad_dot(GRADIENT[s_perm(sp, h01 + iz) & 15],     dx,       dy - 1.0 - dyLerp, dz);
    double g110 = grad_dot(GRADIENT[s_perm(sp, h11 + iz) & 15],     dx - 1.0, dy - 1.0 - dyLerp, dz);
    double g001 = grad_dot(GRADIENT[s_perm(sp, h00 + iz + 1) & 15], dx,       dy - dyLerp, dz - 1.0);
    double g101 = grad_dot(GRADIENT[s_perm(sp, h10 + iz + 1) & 15], dx - 1.0, dy - dyLerp, dz - 1.0);
    double g011 = grad_dot(GRADIENT[s_perm(sp, h01 + iz + 1) & 15], dx,       dy - 1.0 - dyLerp, dz - 1.0);
    double g111 = grad_dot(GRADIENT[s_perm(sp, h11 + iz + 1) & 15], dx - 1.0, dy - 1.0 - dyLerp, dz - 1.0);

    double sx = smoothstep(dx);
    double sy = smoothstep(dy);
    double sz = smoothstep(dz);

    return lerp3(sx, sy, sz, g000, g100, g010, g110, g001, g101, g011, g111);
}

/* ================================================================
 * KERNEL: Fusión de densidad + interpolación + relleno de bloques
 *
 * Grid: dim3(DENSITY_X, DENSITY_Z, 1) — un bloque por columna XZ
 * Block: dim3(DENSITY_Y, 1, 1)        — un hilo por nivel Y
 *
 * Cada bloque:
 *  1. Carga cooperativamente la tabla de permutación de la octava actual a memoria compartida
 *  2. Computa la densidad para su columna
 *  3. Escribe las densidades a compartida, y luego interpola los bloques
 * ================================================================ */

/**
 * @brief Kernel V2 de cálculo de densidad. Utiliza Shared Memory, Constant Memory y Tiling.
 * 
 * Se lanza usando Tiling por Columnas:
 * Grid: `dim3(DENSITY_X, DENSITY_Z, 1)` -> Cada bloque procesa una columna XZ completa.
 * Block: `dim3(DENSITY_Y, 1, 1)` -> Cada hilo del bloque procesa un nivel Y distinto.
 * 
 * Flujo de ejecución:
 * 1. Mapea constantes matemáticas desde `d_params` (Constant Memory).
 * 2. Un thread cooperativo lee las permutaciones de octava actual a memoria compartida.
 * 3. Ejecuta `__syncthreads()` para asegurar que la tabla esté disponible para todos.
 * 4. Computa el ruido de cada sección (Main, Min, Max) aplicando unrolling de bucles.
 * 5. Combina el valor y aplica el gradiente vertical antes de escribir en memoria global.
 * 
 * @param perms Tablas de permutaciones en memoria global.
 * @param density_out Salida de la cuadrícula tridimensional de densidades.
 * @param base_x, base_z Offset de mundo para el chunk actual.
 * @param min_y, cell_width, cell_height Parámetros espaciales.
 */
__global__ void compute_density_v2(const GPUPermTables *perms,
                                    double *density_out,
                                    int base_x, int base_z,
                                    int min_y, int cell_width, int cell_height) {
    /* Bloque = columna XZ, hilo = nivel Y */
    int dx = blockIdx.x;  /* índice X de densidad [0..4] */
    int dz = blockIdx.y;  /* índice Z de densidad [0..4] */
    int dy = threadIdx.x; /* índice Y de densidad [0..48] */

    if (dx >= DENSITY_X || dz >= DENSITY_Z || dy >= DENSITY_Y) return;

    int world_x = base_x + dx * cell_width;
    int world_y = min_y + dy * cell_height;
    int world_z = base_z + dz * cell_width;

    /* Leer parámetros desde la memoria constante */
    double bx = (double)world_x * d_params.xzMultiplier;
    double by = (double)world_y * d_params.yMultiplier;
    double bz = (double)world_z * d_params.xzMultiplier;

    double mx = bx / d_params.xzFactor;
    double my = by / d_params.yFactor;
    double mz = bz / d_params.xzFactor;

    double ySmear = d_params.yMultiplier * d_params.smearScaleMultiplier;
    double ySmearFactor = ySmear / d_params.yFactor;

    /* Memoria compartida para la tabla de permutación (reutilizada por octava) */
    __shared__ uint8_t s_perm_table[PERM_SIZE];

    /* === Fase 1: Ruido principal (8 octavas) === */
    double mainVal = 0.0;
    double freq = 1.0;

    #pragma unroll
    for (int oct = 0; oct < 8; oct++) {
        int idx = d_params.main_num_octaves - 1 - oct;
        if (d_params.main_valid[idx]) {
            /* Cargar cooperativamente la tabla de permutación de esta octava */
            for (int i = threadIdx.x; i < PERM_SIZE; i += blockDim.x) {
                s_perm_table[i] = perms->main_perm[idx][i];
            }
            __syncthreads();

            double wx = perlin_wrap(mx * freq);
            double wy = perlin_wrap(my * freq);
            double wz = perlin_wrap(mz * freq);
            mainVal += d_improved_noise_sm(s_perm_table,
                                           d_params.main_xo[idx], d_params.main_yo[idx], d_params.main_zo[idx],
                                           wx, wy, wz,
                                           ySmearFactor * freq, my * freq) / freq;
            __syncthreads();
        }
        freq /= 2.0;
    }

    double t = (mainVal / 10.0 + 1.0) / 2.0;
    int skipMin = (t >= 1.0);
    int skipMax = (t <= 0.0);

    /* === Fase 2: Ruido de límite Mínimo/Máximo (16 octavas cada uno) === */
    double minVal = 0.0, maxVal = 0.0;
    freq = 1.0;

    #pragma unroll
    for (int oct = 0; oct < 16; oct++) {
        int idx = d_params.min_num_octaves - 1 - oct;

        double wx = perlin_wrap(bx * freq);
        double wy = perlin_wrap(by * freq);
        double wz = perlin_wrap(bz * freq);
        double yS = ySmear * freq;

        /* Ruido de límite mínimo */
        if (d_params.min_valid[idx]) {
            for (int i = threadIdx.x; i < PERM_SIZE; i += blockDim.x) {
                s_perm_table[i] = perms->min_perm[idx][i];
            }
            __syncthreads();

            if (!skipMin) {
                minVal += d_improved_noise_sm(s_perm_table,
                                              d_params.min_xo[idx], d_params.min_yo[idx], d_params.min_zo[idx],
                                              wx, wy, wz, yS, by * freq) / freq;
            }
            __syncthreads();
        }

        /* Ruido de límite máximo */
        if (d_params.max_valid[idx]) {
            for (int i = threadIdx.x; i < PERM_SIZE; i += blockDim.x) {
                s_perm_table[i] = perms->max_perm[idx][i];
            }
            __syncthreads();

            if (!skipMax) {
                maxVal += d_improved_noise_sm(s_perm_table,
                                              d_params.max_xo[idx], d_params.max_yo[idx], d_params.max_zo[idx],
                                              wx, wy, wz, yS, by * freq) / freq;
            }
            __syncthreads();
        }

        freq /= 2.0;
    }

    double density = clampedLerp(t, minVal / 512.0, maxVal / 512.0) / 128.0;
    /* Añadir gradiente de altura a la densidad para que sea sólido abajo y aire arriba */
    density += (64.0 - world_y) / 64.0;

    /* Almacenar resultado */
    int out_idx = dx * DENSITY_Y * DENSITY_Z + dy * DENSITY_Z + dz;
    density_out[out_idx] = density;
}

/**
 * @brief Kernel V2: Interpolación de densidad (Igual lógica que V1, con memoria constante).
 * 
 * Recupera la red de densidades precalculadas y decide trilinealmente 
 * el tipo de bloque a asignar. Utiliza 1 hilo por bloque (98304 hilos/chunk).
 * 
 * @param density La grilla precalculada de densidad.
 * @param blocks_out Array resultante plano de IDs de bloques.
 * @param min_y, sea_level, cell_width, cell_height, height, cells_x, cells_y, cells_z
 *        Parámetros dimensionales y configurativos del mundo.
 */
__global__ void interpolate_fill_v2(const double *density,
                                     uint8_t *blocks_out,
                                     int min_y, int sea_level,
                                     int cell_width, int cell_height, int height,
                                     int cells_x, int cells_y, int cells_z) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total = CHUNK_XZ * height * CHUNK_XZ;
    if (tid >= total) return;

    int bx = tid / (height * CHUNK_XZ);
    int rem = tid % (height * CHUNK_XZ);
    int by = rem / CHUNK_XZ;
    int bz = rem % CHUNK_XZ;

    int cx = bx / cell_width;
    int cy = by / cell_height;
    int cz = bz / cell_width;
    if (cx >= cells_x) cx = cells_x - 1;
    if (cy >= cells_y) cy = cells_y - 1;
    if (cz >= cells_z) cz = cells_z - 1;

    double tx = (double)(bx % cell_width) / (double)cell_width;
    double ty = (double)(by % cell_height) / (double)cell_height;
    double tz = (double)(bz % cell_width) / (double)cell_width;

    int dy_size = cells_y + 1;
    int dz_size = cells_z + 1;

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
    if (dens > 0.0)         block = BLOCK_STONE;
    else if (world_y < sea_level) block = BLOCK_WATER;
    else                     block = BLOCK_AIR;

    blocks_out[bx * height * CHUNK_XZ + by * CHUNK_XZ + bz] = block;
}

/* ================================================================
 * Host API
 * ================================================================ */

typedef struct {
    GPUPermTables *d_perms;
    double *d_density;
    uint8_t *d_blocks;
    int initialized;
} CUDAV2State;

/**
 * @brief Inicializa el estado para CUDA V2.
 * 
 * Carga los parámetros `ConstNoiseParams` a la Constant Memory del dispositivo
 * (`d_params`) usando `cudaMemcpyToSymbol`, y aloja la memoria para las tablas
 * de permutación globales, las cuales luego se transferirán por bloque a Shared Memory.
 * 
 * @param state Puntero al estado persistente del generador V2.
 * @param noise Configuración del ruido desde la CPU.
 */
extern "C" void cuda_v2_init(CUDAV2State *state, const BlendedNoiseData *noise) {
    ConstNoiseParams h_params;
    GPUPermTables h_perms;
    pack_noise_v2(noise, &h_params, &h_perms);

    /* Subir a la memoria constante */
    CUDA_CHECK(cudaMemcpyToSymbol(d_params, &h_params, sizeof(ConstNoiseParams)));

    /* Subir tablas de permutación a global (serán cargadas a compartida por bloque) */
    CUDA_CHECK(cudaMalloc(&state->d_perms, sizeof(GPUPermTables)));
    CUDA_CHECK(cudaMemcpy(state->d_perms, &h_perms, sizeof(GPUPermTables), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMalloc(&state->d_density, TOTAL_DENSITY_POINTS * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&state->d_blocks, TOTAL_BLOCKS * sizeof(uint8_t)));

    state->initialized = 1;
}

/**
 * @brief Genera un chunk llamando secuencialmente a los Kernels V2.
 * 
 * Flujo de ejecución:
 * 1. Calcula los parámetros y dimensiones locales.
 * 2. Lanza `compute_density_v2` organizando los hilos en Columnas (Tiling).
 * 3. Lanza `interpolate_fill_v2` para rellenar los tipos de bloque.
 * 4. Descarga el arreglo de bloques de GPU a CPU.
 * 
 * @param state Instancia inicializada de V2.
 * @param chunk_pos Posición X,Z a generar.
 * @param cfg Configuración dimensional del terreno.
 * @param blocks_out Buffer Host donde depositar el resultado final.
 */
extern "C" void cuda_v2_generate(CUDAV2State *state,
                                  ChunkPos chunk_pos,
                                  const TerrainConfig *cfg,
                                  ChunkBlocks *blocks_out) {
    int base_x = chunk_min_block_x(chunk_pos);
    int base_z = chunk_min_block_z(chunk_pos);

    int cells_x = CHUNK_XZ / cfg->cell_width;
    int cells_y = cfg->height / cfg->cell_height;
    int cells_z = CHUNK_XZ / cfg->cell_width;

    /* Kernel 1: Densidad basada en columnas (1 bloque por columna XZ, DENSITY_Y hilos/bloque) */
    dim3 grid1(DENSITY_X, DENSITY_Z, 1);    /* 5×5 = 25 bloques */
    dim3 block1(DENSITY_Y, 1, 1);            /* 49 hilos por bloque */

    compute_density_v2<<<grid1, block1>>>(
        state->d_perms, state->d_density,
        base_x, base_z,
        cfg->min_y, cfg->cell_width, cfg->cell_height);

    /* Kernel 2: Interpolación */
    int total_blocks = TOTAL_BLOCKS;
    int bs = 256;
    int gs = (total_blocks + bs - 1) / bs;

    interpolate_fill_v2<<<gs, bs>>>(
        state->d_density, state->d_blocks,
        cfg->min_y, cfg->sea_level,
        cfg->cell_width, cfg->cell_height, cfg->height,
        cells_x, cells_y, cells_z);

    CUDA_CHECK(cudaMemcpy(blocks_out->blocks, state->d_blocks,
                          TOTAL_BLOCKS * sizeof(uint8_t), cudaMemcpyDeviceToHost));
}

/**
 * @brief Libera los recursos de V2 en la memoria de la GPU.
 * @param state Estado inicializado V2.
 */
extern "C" void cuda_v2_free(CUDAV2State *state) {
    if (state->initialized) {
        cudaFree(state->d_perms);
        cudaFree(state->d_density);
        cudaFree(state->d_blocks);
        state->initialized = 0;
    }
}
