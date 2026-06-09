/*
 * worldgen_v1.cu - CUDA Version 1: Basic parallelization
 *
 * Strategy: One thread per density point.
 * - Kernel 1: compute_density_v1 → 1 thread per (x,y,z) density point
 * - Kernel 2: interpolate_fill_v1 → 1 thread per block (x,y,z)
 *
 * Optimizations applied:
 * - Massive data parallelism (1225 threads for density, 98304 for interpolation)
 * - Coalesced memory writes for block data
 *
 * Bottlenecks:
 * - Permutation table in global memory (random access pattern)
 * - No data reuse across threads
 */

#include "../common/noise.h"
#include "../common/chunk.h"
#include <stdio.h>

/* Error checking macro */
#define CUDA_CHECK(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", \
                __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(EXIT_FAILURE); \
    } \
} while(0)

/* ================================================================
 * Device-side BlendedNoise data (flat arrays for GPU)
 * ================================================================ */

/* Flat structure for GPU: all noise octave data packed contiguously */
typedef struct {
    /* Permutation tables: 3 noise sources × 16 octaves × 256 bytes */
    uint8_t min_perm[MAX_OCTAVES][PERM_SIZE];
    uint8_t max_perm[MAX_OCTAVES][PERM_SIZE];
    uint8_t main_perm[MAX_OCTAVES][PERM_SIZE];

    /* Offsets for each octave */
    double min_xo[MAX_OCTAVES], min_yo[MAX_OCTAVES], min_zo[MAX_OCTAVES];
    double max_xo[MAX_OCTAVES], max_yo[MAX_OCTAVES], max_zo[MAX_OCTAVES];
    double main_xo[MAX_OCTAVES], main_yo[MAX_OCTAVES], main_zo[MAX_OCTAVES];

    /* Valid flags */
    int min_valid[MAX_OCTAVES];
    int max_valid[MAX_OCTAVES];
    int main_valid[MAX_OCTAVES];

    /* Parameters */
    double xzMultiplier, yMultiplier;
    double xzFactor, yFactor;
    double smearScaleMultiplier;

    int min_num_octaves, max_num_octaves, main_num_octaves;
} GPUNoiseData;

/* Copy host BlendedNoiseData to GPU-friendly structure */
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
 * Device helper: ImprovedNoise sample on GPU (using flat arrays)
 * ================================================================ */

__device__ static inline int d_perm(const uint8_t *p, int idx) {
    return p[idx & 0xFF] & 0xFF;
}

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
 * Device: Full BlendedNoise computation
 * ================================================================ */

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

    /* Main noise: 8 octaves */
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

    /* Min/Max limit noise: 16 octaves each */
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
 * Kernel 1: Compute density grid (1 thread per density point)
 * ================================================================ */

__global__ void compute_density_v1(const GPUNoiseData *noise,
                                   double *density_out,
                                   int base_x, int base_z,
                                   int min_y, int cell_width, int cell_height,
                                   int density_x, int density_y, int density_z) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total = density_x * density_y * density_z;
    if (tid >= total) return;

    /* Decode 1D index to 3D grid position */
    int dx = tid / (density_y * density_z);
    int rem = tid % (density_y * density_z);
    int dy = rem / density_z;
    int dz = rem % density_z;

    int world_x = base_x + dx * cell_width;
    int world_y = min_y + dy * cell_height;
    int world_z = base_z + dz * cell_width;

    density_out[tid] = d_blended_noise(noise, world_x, world_y, world_z);
}

/* ================================================================
 * Kernel 2: Interpolate density and fill blocks
 * ================================================================ */

__global__ void interpolate_fill_v1(const double *density,
                                    uint8_t *blocks_out,
                                    int min_y, int sea_level,
                                    int cell_width, int cell_height, int height,
                                    int cells_x, int cells_y, int cells_z) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total = CHUNK_XZ * height * CHUNK_XZ;
    if (tid >= total) return;

    /* Decode to block position (x, y, z) */
    int bx = tid / (height * CHUNK_XZ);
    int rem = tid % (height * CHUNK_XZ);
    int by = rem / CHUNK_XZ;
    int bz = rem % CHUNK_XZ;

    /* Find enclosing density cell */
    int cx = bx / cell_width;
    int cy = by / cell_height;
    int cz = bz / cell_width;
    if (cx >= cells_x) cx = cells_x - 1;
    if (cy >= cells_y) cy = cells_y - 1;
    if (cz >= cells_z) cz = cells_z - 1;

    double tx = (double)(bx % cell_width) / (double)cell_width;
    double ty = (double)(by % cell_height) / (double)cell_height;
    double tz = (double)(bz % cell_width) / (double)cell_width;

    /* Density grid dimensions */
    int dy_size = cells_y + 1;
    int dz_size = cells_z + 1;

    /* Read 8 density corners */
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
 * Host API
 * ================================================================ */

/* GPU state */
typedef struct {
    GPUNoiseData *d_noise;
    double *d_density;
    uint8_t *d_blocks;
    int initialized;
} CUDAV1State;

extern "C" void cuda_v1_init(CUDAV1State *state, const BlendedNoiseData *noise) {
    GPUNoiseData h_noise;
    pack_noise_for_gpu(noise, &h_noise);

    CUDA_CHECK(cudaMalloc(&state->d_noise, sizeof(GPUNoiseData)));
    CUDA_CHECK(cudaMemcpy(state->d_noise, &h_noise, sizeof(GPUNoiseData), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMalloc(&state->d_density, TOTAL_DENSITY_POINTS * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&state->d_blocks, TOTAL_BLOCKS * sizeof(uint8_t)));

    state->initialized = 1;
}

extern "C" void cuda_v1_generate(CUDAV1State *state,
                                  ChunkPos chunk_pos,
                                  const TerrainConfig *cfg,
                                  ChunkBlocks *blocks_out) {
    int base_x = chunk_min_block_x(chunk_pos);
    int base_z = chunk_min_block_z(chunk_pos);

    int cells_x = CHUNK_XZ / cfg->cell_width;
    int cells_y = cfg->height / cfg->cell_height;
    int cells_z = CHUNK_XZ / cfg->cell_width;

    /* Kernel 1: Density computation */
    int total_density = TOTAL_DENSITY_POINTS;
    int block_size = 256;
    int grid_size = (total_density + block_size - 1) / block_size;

    compute_density_v1<<<grid_size, block_size>>>(
        state->d_noise, state->d_density,
        base_x, base_z,
        cfg->min_y, cfg->cell_width, cfg->cell_height,
        DENSITY_X, DENSITY_Y, DENSITY_Z);

    /* Kernel 2: Interpolation and block fill */
    int total_blocks = TOTAL_BLOCKS;
    grid_size = (total_blocks + block_size - 1) / block_size;

    interpolate_fill_v1<<<grid_size, block_size>>>(
        state->d_density, state->d_blocks,
        cfg->min_y, cfg->sea_level,
        cfg->cell_width, cfg->cell_height, cfg->height,
        cells_x, cells_y, cells_z);

    /* Copy results back to host */
    CUDA_CHECK(cudaMemcpy(blocks_out->blocks, state->d_blocks,
                          TOTAL_BLOCKS * sizeof(uint8_t), cudaMemcpyDeviceToHost));
}

extern "C" void cuda_v1_free(CUDAV1State *state) {
    if (state->initialized) {
        cudaFree(state->d_noise);
        cudaFree(state->d_density);
        cudaFree(state->d_blocks);
        state->initialized = 0;
    }
}
