/*
 * worldgen_cpu.c - Sequential CPU implementation of Minecraft terrain generation.
 *
 * Translates the core pipeline from:
 *   NoiseBasedChunkGenerator.doFill() → density grid → trilinear interpolation → block states
 *
 * This serves as the baseline for performance comparison with CUDA versions.
 */

#include "../common/noise.h"
#include "../common/chunk.h"

/*
 * Phase 1: Compute density grid for a chunk.
 *
 * Samples BlendedNoise at each cell corner (5×49×5 grid).
 * This matches NoiseBasedChunkGenerator.doFill() which iterates over
 * cell columns and evaluates noise at cell boundaries.
 *
 * Each density point maps to world coordinates:
 *   world_x = chunk_min_x + dx * cellWidth   (dx ∈ [0..4])
 *   world_y = minY + dy * cellHeight          (dy ∈ [0..48])
 *   world_z = chunk_min_z + dz * cellWidth    (dz ∈ [0..4])
 */
void cpu_compute_density(const BlendedNoiseData *noise,
                         ChunkPos chunk_pos,
                         const TerrainConfig *cfg,
                         DensityGrid *grid) {
    int base_x = chunk_min_block_x(chunk_pos);
    int base_z = chunk_min_block_z(chunk_pos);

    int cells_x = CHUNK_XZ / cfg->cell_width;
    int cells_y = cfg->height / cfg->cell_height;
    int cells_z = CHUNK_XZ / cfg->cell_width;

    for (int dx = 0; dx <= cells_x; dx++) {
        int world_x = base_x + dx * cfg->cell_width;
        for (int dy = 0; dy <= cells_y; dy++) {
            int world_y = cfg->min_y + dy * cfg->cell_height;
            for (int dz = 0; dz <= cells_z; dz++) {
                int world_z = base_z + dz * cfg->cell_width;

                double density = blended_noise_compute(noise, world_x, world_y, world_z);
                density_set(grid, dx, dy, dz, density);
            }
        }
    }
}

/*
 * Phase 2: Interpolate density and fill blocks.
 *
 * For each block in the chunk, find its enclosing density cell,
 * compute trilinear interpolation weights, interpolate the density
 * from 8 cell corners, and assign block type:
 *   density > 0 → STONE
 *   density ≤ 0 && world_y < sea_level → WATER
 *   otherwise → AIR
 *
 * This mirrors the inner loops of NoiseBasedChunkGenerator.doFill()
 * (lines 334-393 in the decompiled source).
 */
void cpu_interpolate_and_fill(const DensityGrid *grid,
                              const TerrainConfig *cfg,
                              ChunkBlocks *blocks) {
    int cells_x = CHUNK_XZ / cfg->cell_width;
    int cells_y = cfg->height / cfg->cell_height;
    int cells_z = CHUNK_XZ / cfg->cell_width;

    /* Iterate over every block in the chunk */
    for (int bx = 0; bx < CHUNK_XZ; bx++) {
        /* Determine cell column in X */
        int cx = bx / cfg->cell_width;
        double tx = (double)(bx % cfg->cell_width) / (double)cfg->cell_width;
        if (cx >= cells_x) cx = cells_x - 1; /* clamp */

        for (int bz = 0; bz < CHUNK_XZ; bz++) {
            /* Determine cell column in Z */
            int cz = bz / cfg->cell_width;
            double tz = (double)(bz % cfg->cell_width) / (double)cfg->cell_width;
            if (cz >= cells_z) cz = cells_z - 1;

            for (int by = 0; by < cfg->height; by++) {
                /* Determine cell in Y */
                int cy = by / cfg->cell_height;
                double ty = (double)(by % cfg->cell_height) / (double)cfg->cell_height;
                if (cy >= cells_y) cy = cells_y - 1;

                /* Get 8 corners of the density cell */
                double d000 = density_get(grid, cx,     cy,     cz);
                double d100 = density_get(grid, cx + 1, cy,     cz);
                double d010 = density_get(grid, cx,     cy + 1, cz);
                double d110 = density_get(grid, cx + 1, cy + 1, cz);
                double d001 = density_get(grid, cx,     cy,     cz + 1);
                double d101 = density_get(grid, cx + 1, cy,     cz + 1);
                double d011 = density_get(grid, cx,     cy + 1, cz + 1);
                double d111 = density_get(grid, cx + 1, cy + 1, cz + 1);

                /* Trilinear interpolation */
                double density = lerp3(tx, ty, tz,
                                       d000, d100, d010, d110,
                                       d001, d101, d011, d111);

                /* Determine block type */
                int world_y = cfg->min_y + by;
                BlockType block;
                if (density > 0.0) {
                    block = BLOCK_STONE;
                } else if (world_y < cfg->sea_level) {
                    block = BLOCK_WATER;
                } else {
                    block = BLOCK_AIR;
                }

                chunk_set_block(blocks, bx, by, bz, block);
            }
        }
    }
}

/*
 * Full CPU chunk generation pipeline.
 * Returns total time in milliseconds (excluding initialization).
 */
void cpu_generate_chunk(const BlendedNoiseData *noise,
                        ChunkPos chunk_pos,
                        const TerrainConfig *cfg,
                        DensityGrid *grid,
                        ChunkBlocks *blocks) {
    /* Phase 1: Compute density at cell corners */
    cpu_compute_density(noise, chunk_pos, cfg, grid);

    /* Phase 2: Interpolate and fill blocks */
    cpu_interpolate_and_fill(grid, cfg, blocks);
}

/*
 * Generate a grid of chunks (for benchmarking larger areas).
 */
void cpu_generate_chunk_grid(const BlendedNoiseData *noise,
                             const TerrainConfig *cfg,
                             int grid_x, int grid_z,
                             int start_chunk_x, int start_chunk_z,
                             DensityGrid *grids,
                             ChunkBlocks *chunk_blocks) {
    for (int cx = 0; cx < grid_x; cx++) {
        for (int cz = 0; cz < grid_z; cz++) {
            ChunkPos pos = { start_chunk_x + cx, start_chunk_z + cz };
            int idx = cx * grid_z + cz;
            cpu_generate_chunk(noise, pos, cfg, &grids[idx], &chunk_blocks[idx]);
        }
    }
}
