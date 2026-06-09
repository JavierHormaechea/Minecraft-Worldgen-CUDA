#ifndef CHUNK_H
#define CHUNK_H

#include "noise_tables.h"
#include <stdint.h>

/*
 * Chunk and terrain data structures.
 * Based on Minecraft's NoiseSettings and chunk layout.
 *
 * Overworld: minY=-64, height=384, cellWidth=4, cellHeight=8
 * This gives us a grid of density cells:
 *   - X: 16/4 = 4 cells  → 5 density points
 *   - Y: 384/8 = 48 cells → 49 density points
 *   - Z: 16/4 = 4 cells  → 5 density points
 */

/* Block types (simplified) */
typedef enum {
    BLOCK_AIR = 0,
    BLOCK_STONE = 1,
    BLOCK_WATER = 2,
    BLOCK_BEDROCK = 3
} BlockType;

/* Noise/terrain configuration (from NoiseSettings.java) */
typedef struct {
    int min_y;              /* -64 for overworld */
    int height;             /* 384 for overworld */
    int cell_width;         /* 4 (noiseSizeHorizontal=1 → QuartPos.toBlock(1) = 4) */
    int cell_height;        /* 8 (noiseSizeVertical=2 → QuartPos.toBlock(2) = 8) */
    int sea_level;          /* 63 for overworld */
} TerrainConfig;

/* Default overworld config */
static inline TerrainConfig terrain_config_overworld(void) {
    TerrainConfig cfg;
    cfg.min_y = -64;
    cfg.height = 384;
    cfg.cell_width = 4;
    cfg.cell_height = 8;
    cfg.sea_level = 63;
    return cfg;
}

/* Derived dimensions */
#define CHUNK_XZ 16
#define OVERWORLD_MIN_Y (-64)
#define OVERWORLD_HEIGHT 384
#define OVERWORLD_MAX_Y (OVERWORLD_MIN_Y + OVERWORLD_HEIGHT) /* 320 */
#define CELL_WIDTH 4
#define CELL_HEIGHT 8
#define CELLS_X (CHUNK_XZ / CELL_WIDTH)   /* 4 */
#define CELLS_Y (OVERWORLD_HEIGHT / CELL_HEIGHT) /* 48 */
#define CELLS_Z (CHUNK_XZ / CELL_WIDTH)   /* 4 */
#define DENSITY_X (CELLS_X + 1)  /* 5 density sample points in X */
#define DENSITY_Y (CELLS_Y + 1)  /* 49 density sample points in Y */
#define DENSITY_Z (CELLS_Z + 1)  /* 5 density sample points in Z */
#define TOTAL_DENSITY_POINTS (DENSITY_X * DENSITY_Y * DENSITY_Z) /* 1225 */
#define TOTAL_BLOCKS (CHUNK_XZ * OVERWORLD_HEIGHT * CHUNK_XZ) /* 98304 */

/* Chunk position (in chunk coordinates) */
typedef struct {
    int x, z;
} ChunkPos;

/* World-space block position from chunk position */
static inline int chunk_min_block_x(ChunkPos pos) { return pos.x * CHUNK_XZ; }
static inline int chunk_min_block_z(ChunkPos pos) { return pos.z * CHUNK_XZ; }

/*
 * Density grid for a chunk.
 * Stores noise density values at cell corners.
 * Index: [x][y][z] where x∈[0,4], y∈[0,48], z∈[0,4]
 */
typedef struct {
    double data[DENSITY_X * DENSITY_Y * DENSITY_Z];
} DensityGrid;

/* Access density grid */
HOST_DEVICE static inline double density_get(const DensityGrid *g, int x, int y, int z) {
    return g->data[x * DENSITY_Y * DENSITY_Z + y * DENSITY_Z + z];
}

HOST_DEVICE static inline void density_set(DensityGrid *g, int x, int y, int z, double val) {
    g->data[x * DENSITY_Y * DENSITY_Z + y * DENSITY_Z + z] = val;
}

/*
 * Block data for a chunk.
 * Stores one byte per block (BlockType).
 * Index: [x][y][z] where x∈[0,15], y∈[0,383], z∈[0,15]
 */
typedef struct {
    uint8_t blocks[CHUNK_XZ * OVERWORLD_HEIGHT * CHUNK_XZ];
} ChunkBlocks;

HOST_DEVICE static inline BlockType chunk_get_block(const ChunkBlocks *c, int x, int y, int z) {
    return (BlockType)c->blocks[x * OVERWORLD_HEIGHT * CHUNK_XZ + y * CHUNK_XZ + z];
}

HOST_DEVICE static inline void chunk_set_block(ChunkBlocks *c, int x, int y, int z, BlockType b) {
    c->blocks[x * OVERWORLD_HEIGHT * CHUNK_XZ + y * CHUNK_XZ + z] = (uint8_t)b;
}

/*
 * Heightmap: stores the highest solid block Y for each (x,z) column.
 * Used for visualization and verification.
 */
typedef struct {
    int heights[CHUNK_XZ * CHUNK_XZ];
} Heightmap;

static inline int heightmap_get(const Heightmap *h, int x, int z) {
    return h->heights[x * CHUNK_XZ + z];
}

static inline void heightmap_set(Heightmap *h, int x, int z, int y) {
    h->heights[x * CHUNK_XZ + z] = y;
}

/*
 * Compute heightmap from chunk block data.
 * For each column, find the highest non-air block.
 */
static inline void compute_heightmap(const ChunkBlocks *c, Heightmap *h) {
    for (int x = 0; x < CHUNK_XZ; x++) {
        for (int z = 0; z < CHUNK_XZ; z++) {
            int maxY = OVERWORLD_MIN_Y;
            for (int y = OVERWORLD_HEIGHT - 1; y >= 0; y--) {
                if (chunk_get_block(c, x, y, z) != BLOCK_AIR) {
                    maxY = y + OVERWORLD_MIN_Y;
                    break;
                }
            }
            heightmap_set(h, x, z, maxY);
        }
    }
}

#endif /* CHUNK_H */
