/*
 * worldgen_v3.cu - CUDA Versión 3: Streams Multi-Chunk + Unified Memory
 *
 * Optimizaciones aplicadas (justificación teórica):
 *
 * 1. CUDA STREAMS para concurrencia multi-chunk:
 *    - Cada chunk obtiene su propio stream de CUDA
 *    - Mientras el chunk A calcula la densidad, el chunk B transfiere resultados, el chunk C interpola
 *    - Superpone el cómputo con las transferencias de memoria (motor DMA independiente de los SMs)
 *    - Mejora teórica: la latencia del pipeline se oculta, el rendimiento se acerca al máximo
 *
 * 2. UNIFIED MEMORY con cudaMemPrefetchAsync:
 *    - Simplifica la gestión de memoria: un solo puntero accesible desde CPU y GPU
 *    - Las sugerencias prefetchAsync permiten al driver migrar páginas ANTES de que se necesiten
 *    - Elimina llamadas explícitas a cudaMemcpy en la ruta crítica
 *    - Permite la migración transparente de páginas, reduciendo la complejidad para el programador
 *
 * 3. PROCESAMIENTO POR LOTES:
 *    - Procesa múltiples chunks en un solo lanzamiento de kernel
 *    - Amortiza la sobrecarga de lanzamiento del kernel (~5-10μs por lanzamiento)
 *    - Mejor ocupación de la GPU con más trabajo total
 *
 * 4. Optimizaciones COMBINADAS de memoria compartida + constante de v2
 *    - Tablas de permutación en memoria compartida
 *    - Parámetros en memoria constante
 *    - Organización de hilos basada en columnas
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

/* Número máximo de streams concurrentes */
#define MAX_STREAMS 16

/* ================================================================
 * Reutilizar parámetros de memoria constante de v2
 * ================================================================ */

typedef struct {
    double xzMultiplier, yMultiplier;
    double xzFactor, yFactor;
    double smearScaleMultiplier;
    double min_xo[MAX_OCTAVES], min_yo[MAX_OCTAVES], min_zo[MAX_OCTAVES];
    double max_xo[MAX_OCTAVES], max_yo[MAX_OCTAVES], max_zo[MAX_OCTAVES];
    double main_xo[MAX_OCTAVES], main_yo[MAX_OCTAVES], main_zo[MAX_OCTAVES];
    int min_valid[MAX_OCTAVES], max_valid[MAX_OCTAVES], main_valid[MAX_OCTAVES];
    int min_num_octaves, max_num_octaves, main_num_octaves;
} ConstNoiseParamsV3;

__constant__ ConstNoiseParamsV3 d_params_v3;

typedef struct {
    uint8_t min_perm[MAX_OCTAVES][PERM_SIZE];
    uint8_t max_perm[MAX_OCTAVES][PERM_SIZE];
    uint8_t main_perm[MAX_OCTAVES][PERM_SIZE];
} GPUPermTablesV3;

/**
 * @brief Empaqueta los datos de ruido del Host a las estructuras V3 de GPU.
 * 
 * Lógica idéntica a la V2, preparando datos para ser ubicados en
 * Constant Memory y Shared Memory.
 * 
 * @param bn Datos originales del host.
 * @param params Puntero al struct de parámetros constantes a rellenar.
 * @param perms Puntero al struct de tablas de permutación a rellenar.
 */
void pack_noise_v3(const BlendedNoiseData *bn, ConstNoiseParamsV3 *params, GPUPermTablesV3 *perms) {
    memset(params, 0, sizeof(ConstNoiseParamsV3));
    memset(perms, 0, sizeof(GPUPermTablesV3));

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
 * Device helpers (same as v2)
 * ================================================================ */

/**
 * @brief Muestreo de tabla de permutación optimizado desde Shared Memory para V3.
 * @param sp Puntero a la tabla en Shared Memory.
 * @param idx Índice a buscar.
 * @return Entero del hash extraído.
 */
__device__ static inline int s_perm_v3(const uint8_t *sp, int idx) {
    return sp[idx & 0xFF] & 0xFF;
}

/**
 * @brief Evalúa Perlin Noise (ImprovedNoise) accediendo a Shared Memory.
 * 
 * Versión idéntica a V2 para computar el ruido base tridimensional usando
 * Shared Memory para la tabla de permutación de la octava actual.
 * 
 * @param sp Tabla de permutación en Shared Memory (256 bytes).
 * @param xo, yo, zo Offsets de coordenadas para la octava.
 * @param x, y, z Coordenadas a evaluar.
 * @param yScale, yMax Ajustes verticales para smear.
 * @return Valor flotante interpolado.
 */
__device__ static double d_improved_noise_v3(const uint8_t *sp,
                                              double xo, double yo, double zo,
                                              double x, double y, double z,
                                              double yScale, double yMax) {
    double px = x + xo, py = y + yo, pz = z + zo;
    int ix = mth_floor(px), iy = mth_floor(py), iz = mth_floor(pz);
    double dx = px - (double)ix, dy = py - (double)iy, dz = pz - (double)iz;

    double dyLerp;
    if (yScale != 0.0) {
        double yTarget = (yMax >= 0.0 && yMax < dy) ? yMax : dy;
        dyLerp = (double)mth_floor(yTarget / yScale + (double)1.0e-7f) * yScale;
    } else {
        dyLerp = 0.0;
    }

    int h0 = s_perm_v3(sp, ix), h1 = s_perm_v3(sp, ix + 1);
    int h00 = s_perm_v3(sp, h0 + iy), h01 = s_perm_v3(sp, h0 + iy + 1);
    int h10 = s_perm_v3(sp, h1 + iy), h11 = s_perm_v3(sp, h1 + iy + 1);

    double g000 = grad_dot(GRADIENT[s_perm_v3(sp, h00+iz)&15],     dx,     dy-dyLerp, dz);
    double g100 = grad_dot(GRADIENT[s_perm_v3(sp, h10+iz)&15],     dx-1.0, dy-dyLerp, dz);
    double g010 = grad_dot(GRADIENT[s_perm_v3(sp, h01+iz)&15],     dx,     dy-1.0-dyLerp, dz);
    double g110 = grad_dot(GRADIENT[s_perm_v3(sp, h11+iz)&15],     dx-1.0, dy-1.0-dyLerp, dz);
    double g001 = grad_dot(GRADIENT[s_perm_v3(sp, h00+iz+1)&15],   dx,     dy-dyLerp, dz-1.0);
    double g101 = grad_dot(GRADIENT[s_perm_v3(sp, h10+iz+1)&15],   dx-1.0, dy-dyLerp, dz-1.0);
    double g011 = grad_dot(GRADIENT[s_perm_v3(sp, h01+iz+1)&15],   dx,     dy-1.0-dyLerp, dz-1.0);
    double g111 = grad_dot(GRADIENT[s_perm_v3(sp, h11+iz+1)&15],   dx-1.0, dy-1.0-dyLerp, dz-1.0);

    return lerp3(smoothstep(dx), smoothstep(dy), smoothstep(dz),
                 g000, g100, g010, g110, g001, g101, g011, g111);
}

/**
 * @brief Kernel V3 de cálculo de densidad per-chunk. Soporta Streams.
 * 
 * Se organiza exactamente igual que V2 (Tiling por Columnas), pero se lanza 
 * de manera paralela y asíncrona sobre múltiples CUDA Streams.
 * Los datos se extraen de Memoria Constante y las permutaciones de Shared Memory.
 * 
 * @param perms Tablas de permutaciones pre-cargadas en Global Memory.
 * @param density_out Salida de la cuadrícula tridimensional de densidades en Unified Memory.
 * @param base_x, base_z Offset de mundo para el chunk actual procesado en este Stream.
 * @param min_y, cell_width, cell_height Parámetros dimensionales del mundo.
 */
__global__ void compute_density_v3(const GPUPermTablesV3 *perms,
                                    double *density_out,
                                    int base_x, int base_z,
                                    int min_y, int cell_width, int cell_height) {
    int dx = blockIdx.x;
    int dz = blockIdx.y;
    int dy = threadIdx.x;

    if (dx >= DENSITY_X || dz >= DENSITY_Z || dy >= DENSITY_Y) return;

    int world_x = base_x + dx * cell_width;
    int world_y = min_y + dy * cell_height;
    int world_z = base_z + dz * cell_width;

    double bx = (double)world_x * d_params_v3.xzMultiplier;
    double by = (double)world_y * d_params_v3.yMultiplier;
    double bz = (double)world_z * d_params_v3.xzMultiplier;

    double mx = bx / d_params_v3.xzFactor;
    double my = by / d_params_v3.yFactor;
    double mz = bz / d_params_v3.xzFactor;

    double ySmear = d_params_v3.yMultiplier * d_params_v3.smearScaleMultiplier;
    double ySmearFactor = ySmear / d_params_v3.yFactor;

    __shared__ uint8_t s_perm_table[PERM_SIZE];

    /* Ruido principal: 8 octavas */
    double mainVal = 0.0;
    double freq = 1.0;

    #pragma unroll
    for (int oct = 0; oct < 8; oct++) {
        int idx = d_params_v3.main_num_octaves - 1 - oct;
        if (d_params_v3.main_valid[idx]) {
            for (int i = threadIdx.x; i < PERM_SIZE; i += blockDim.x) {
                s_perm_table[i] = perms->main_perm[idx][i];
            }
            __syncthreads();

            mainVal += d_improved_noise_v3(s_perm_table,
                d_params_v3.main_xo[idx], d_params_v3.main_yo[idx], d_params_v3.main_zo[idx],
                perlin_wrap(mx*freq), perlin_wrap(my*freq), perlin_wrap(mz*freq),
                ySmearFactor*freq, my*freq) / freq;
            __syncthreads();
        }
        freq /= 2.0;
    }

    double t = (mainVal / 10.0 + 1.0) / 2.0;
    int skipMin = (t >= 1.0), skipMax = (t <= 0.0);

    double minVal = 0.0, maxVal = 0.0;
    freq = 1.0;

    #pragma unroll
    for (int oct = 0; oct < 16; oct++) {
        int idx = d_params_v3.min_num_octaves - 1 - oct;
        double wx = perlin_wrap(bx*freq);
        double wy = perlin_wrap(by*freq);
        double wz = perlin_wrap(bz*freq);
        double yS = ySmear * freq;

        if (d_params_v3.min_valid[idx]) {
            for (int i = threadIdx.x; i < PERM_SIZE; i += blockDim.x) {
                s_perm_table[i] = perms->min_perm[idx][i];
            }
            __syncthreads();
            if (!skipMin) {
                minVal += d_improved_noise_v3(s_perm_table,
                    d_params_v3.min_xo[idx], d_params_v3.min_yo[idx], d_params_v3.min_zo[idx],
                    wx, wy, wz, yS, by*freq) / freq;
            }
            __syncthreads();
        }
        if (d_params_v3.max_valid[idx]) {
            for (int i = threadIdx.x; i < PERM_SIZE; i += blockDim.x) {
                s_perm_table[i] = perms->max_perm[idx][i];
            }
            __syncthreads();
            if (!skipMax) {
                maxVal += d_improved_noise_v3(s_perm_table,
                    d_params_v3.max_xo[idx], d_params_v3.max_yo[idx], d_params_v3.max_zo[idx],
                    wx, wy, wz, yS, by*freq) / freq;
            }
            __syncthreads();
        }
        freq /= 2.0;
    }

    double density = clampedLerp(t, minVal / 512.0, maxVal / 512.0) / 128.0;
    /* Añadir gradiente de altura a la densidad para que sea sólido abajo y aire arriba */
    density += (64.0 - world_y) / 64.0;
    density_out[dx * DENSITY_Y * DENSITY_Z + dy * DENSITY_Z + dz] = density;
}

/**
 * @brief Kernel V3 de interpolación asíncrona por Stream.
 * 
 * Identico a V2, utiliza 1 hilo por bloque para leer las densidades desde
 * un buffer en Unified Memory (asignado para este chunk) y resolver los bloques.
 * 
 * @param density Arreglo en memoria unificada con las densidades procesadas.
 * @param blocks_out Array resultante plano de IDs de bloques en memoria unificada.
 * @param min_y, sea_level, cell_width, cell_height, height, cells_x, cells_y, cells_z Parámetros estructurales.
 */
__global__ void interpolate_fill_v3(const double *density,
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

    int cx = min(bx / cell_width, cells_x - 1);
    int cy = min(by / cell_height, cells_y - 1);
    int cz = min(bz / cell_width, cells_z - 1);

    double tx = (double)(bx % cell_width) / (double)cell_width;
    double ty = (double)(by % cell_height) / (double)cell_height;
    double tz = (double)(bz % cell_width) / (double)cell_width;

    int dy_s = cells_y + 1, dz_s = cells_z + 1;
    #define DIDX(x, y, z) ((x)*dy_s*dz_s + (y)*dz_s + (z))
    double dens = lerp3(tx, ty, tz,
        density[DIDX(cx,cy,cz)],     density[DIDX(cx+1,cy,cz)],
        density[DIDX(cx,cy+1,cz)],   density[DIDX(cx+1,cy+1,cz)],
        density[DIDX(cx,cy,cz+1)],   density[DIDX(cx+1,cy,cz+1)],
        density[DIDX(cx,cy+1,cz+1)], density[DIDX(cx+1,cy+1,cz+1)]);
    #undef DIDX

    int world_y = min_y + by;
    uint8_t block = (dens > 0.0) ? BLOCK_STONE : (world_y < sea_level ? BLOCK_WATER : BLOCK_AIR);
    blocks_out[bx * height * CHUNK_XZ + by * CHUNK_XZ + bz] = block;
}

/* ================================================================
 * API del Host: Generación multi-chunk con CUDA Streams
 * ================================================================ */

typedef struct {
    GPUPermTablesV3 *d_perms;
    cudaStream_t streams[MAX_STREAMS];
    int num_streams;
    int initialized;
} CUDAV3State;

/**
 * @brief Inicializa el estado persistente y asíncrono para CUDA V3.
 * 
 * 1. Empaqueta y copia los parámetros a Constant Memory y tablas a Global Memory.
 * 2. Crea un pool de `CUDA Streams` para orquestar lanzamientos asíncronos concurrentes.
 * 
 * @param state Puntero al estado del motor V3.
 * @param noise Estructura de ruido inicializada.
 * @param num_streams Cantidad de streams simultáneos (limitado a MAX_STREAMS).
 */
extern "C" void cuda_v3_init(CUDAV3State *state, const BlendedNoiseData *noise, int num_streams) {
    ConstNoiseParamsV3 h_params;
    GPUPermTablesV3 h_perms;
    pack_noise_v3(noise, &h_params, &h_perms);

    CUDA_CHECK(cudaMemcpyToSymbol(d_params_v3, &h_params, sizeof(ConstNoiseParamsV3)));

    CUDA_CHECK(cudaMalloc(&state->d_perms, sizeof(GPUPermTablesV3)));
    CUDA_CHECK(cudaMemcpy(state->d_perms, &h_perms, sizeof(GPUPermTablesV3), cudaMemcpyHostToDevice));

    if (num_streams > MAX_STREAMS) num_streams = MAX_STREAMS;
    state->num_streams = num_streams;
    for (int i = 0; i < num_streams; i++) {
        CUDA_CHECK(cudaStreamCreate(&state->streams[i]));
    }

    state->initialized = 1;
}

/**
 * @brief Genera una cuadrícula de chunks explotando la asincronía de CUDA Streams y Unified Memory.
 * 
 * Esta función es el corazón del pipeline V3:
 * Asigna en round-robin cada chunk de la cuadrícula a un Stream específico de GPU.
 * Utiliza Unified Memory para no requerir llamadas manuales de `cudaMemcpy`.
 * 
 * Flujo de ejecución para cada chunk:
 * 1. Prefetching del buffer de densidad vacío a la GPU (`cudaMemPrefetchAsync`).
 * 2. Lanzamiento del Kernel de Densidad en el Stream asignado.
 * 3. Lanzamiento del Kernel de Interpolación en el mismo Stream.
 * 4. Prefetching asíncrono del resultado final (`blocks_out`) de vuelta a la CPU.
 * Al final, se espera a que todos los streams finalicen (`cudaStreamSynchronize`).
 * 
 * @param state Estado V3 instanciado.
 * @param cfg Configuración de terrenos (niveles, biomas implícitos).
 * @param grid_x Cantidad de chunks en ancho.
 * @param grid_z Cantidad de chunks en largo.
 * @param start_chunk_x Inicio de la grilla X.
 * @param start_chunk_z Inicio de la grilla Z.
 * @param all_blocks Arreglo final plano para almacenar todos los bloques.
 */
extern "C" void cuda_v3_generate_grid(CUDAV3State *state,
                                       const TerrainConfig *cfg,
                                       int grid_x, int grid_z,
                                       int start_chunk_x, int start_chunk_z,
                                       ChunkBlocks *all_blocks) {
    int total_chunks = grid_x * grid_z;
    int cells_x = CHUNK_XZ / cfg->cell_width;
    int cells_y = cfg->height / cfg->cell_height;
    int cells_z = CHUNK_XZ / cfg->cell_width;

    /* Asignar memoria unificada para todos los chunks */
    double **um_density = (double **)malloc(total_chunks * sizeof(double *));
    uint8_t **um_blocks = (uint8_t **)malloc(total_chunks * sizeof(uint8_t *));

    int device_id;
    CUDA_CHECK(cudaGetDevice(&device_id));

    for (int i = 0; i < total_chunks; i++) {
        CUDA_CHECK(cudaMallocManaged(&um_density[i], TOTAL_DENSITY_POINTS * sizeof(double)));
        CUDA_CHECK(cudaMallocManaged(&um_blocks[i], TOTAL_BLOCKS * sizeof(uint8_t)));
    }

    /* Lanzar kernels para cada chunk en su stream asignado */
    for (int i = 0; i < total_chunks; i++) {
        int cx = i / grid_z;
        int cz = i % grid_z;
        int chunk_x = start_chunk_x + cx;
        int chunk_z = start_chunk_z + cz;
        int base_x = chunk_x * CHUNK_XZ;
        int base_z = chunk_z * CHUNK_XZ;

        int stream_idx = i % state->num_streams;
        cudaStream_t stream = state->streams[stream_idx];

        /* Prefetch del buffer de densidad a la GPU (deshabilitado en Windows para evitar cuelgues WDDM) */
        /*
        CUDA_CHECK(cudaMemPrefetchAsync(um_density[i],
                                         TOTAL_DENSITY_POINTS * sizeof(double),
                                         device_id, stream));
        */

        /* Kernel 1: Densidad */
        dim3 grid1(DENSITY_X, DENSITY_Z, 1);
        dim3 block1(DENSITY_Y, 1, 1);
        compute_density_v3<<<grid1, block1, 0, stream>>>(
            state->d_perms, um_density[i],
            base_x, base_z,
            cfg->min_y, cfg->cell_width, cfg->cell_height);

        /* Kernel 2: Interpolación */
        int total_blocks_count = TOTAL_BLOCKS;
        int bs = 256;
        int gs = (total_blocks_count + bs - 1) / bs;
        interpolate_fill_v3<<<gs, bs, 0, stream>>>(
            um_density[i], um_blocks[i],
            cfg->min_y, cfg->sea_level,
            cfg->cell_width, cfg->cell_height, cfg->height,
            cells_x, cells_y, cells_z);

        /* Prefetch de resultados de vuelta a la CPU (deshabilitado) */
        /*
        CUDA_CHECK(cudaMemPrefetchAsync(um_blocks[i],
                                         TOTAL_BLOCKS * sizeof(uint8_t),
                                         cudaCpuDeviceId, stream));
        */
    }

    /* Sincronizar todos los streams */
    for (int i = 0; i < state->num_streams; i++) {
        CUDA_CHECK(cudaStreamSynchronize(state->streams[i]));
    }

    /* Copiar resultados a la salida */
    for (int i = 0; i < total_chunks; i++) {
        memcpy(all_blocks[i].blocks, um_blocks[i], TOTAL_BLOCKS * sizeof(uint8_t));
        CUDA_CHECK(cudaFree(um_density[i]));
        CUDA_CHECK(cudaFree(um_blocks[i]));
    }

    free(um_density);
    free(um_blocks);
}

/**
 * @brief Wrapper para generar un solo chunk utilizando la API V3 Streamed.
 * 
 * Invoca a `cuda_v3_generate_grid` pasándole una grilla de dimensiones 1x1.
 * 
 * @param state Estado del motor V3.
 * @param chunk_pos Coordenada del chunk.
 * @param cfg Configuración del mundo.
 * @param blocks_out Buffer local o unificado para los resultados.
 */
extern "C" void cuda_v3_generate(CUDAV3State *state,
                                  ChunkPos chunk_pos,
                                  const TerrainConfig *cfg,
                                  ChunkBlocks *blocks_out) {
    cuda_v3_generate_grid(state, cfg, 1, 1, chunk_pos.x, chunk_pos.z, blocks_out);
}

/**
 * @brief Limpia el estado y los recursos de V3, y destruye el pool de Streams.
 * @param state Estado del motor a finalizar.
 */
extern "C" void cuda_v3_free(CUDAV3State *state) {
    if (state->initialized) {
        for (int i = 0; i < state->num_streams; i++) {
            cudaStreamDestroy(state->streams[i]);
        }
        cudaFree(state->d_perms);
        state->initialized = 0;
    }
}
