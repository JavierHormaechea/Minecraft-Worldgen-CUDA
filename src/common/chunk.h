#ifndef CHUNK_H
#define CHUNK_H

#include "noise_tables.h"
#include <stdint.h>

/*
 * Estructuras de datos para chunks y terreno.
 * Basado en NoiseSettings y la estructura de chunks de Minecraft.
 *
 * Overworld: minY=-64, height=384, cellWidth=4, cellHeight=8
 * Esto nos da una cuadrícula de celdas de densidad:
 *   - X: 16/4 = 4 celdas  → 5 puntos de densidad
 *   - Y: 384/8 = 48 celdas → 49 puntos de densidad
 *   - Z: 16/4 = 4 celdas  → 5 puntos de densidad
 */

/* Tipos de bloque (simplificado) */
typedef enum {
    BLOCK_AIR = 0,
    BLOCK_STONE = 1,
    BLOCK_WATER = 2,
    BLOCK_BEDROCK = 3
} BlockType;

/* Configuración de ruido/terreno (desde NoiseSettings.java) */
typedef struct {
    int min_y;              /* -64 para el overworld */
    int height;             /* 384 para el overworld */
    int cell_width;         /* 4 (noiseSizeHorizontal=1 → QuartPos.toBlock(1) = 4) */
    int cell_height;        /* 8 (noiseSizeVertical=2 → QuartPos.toBlock(2) = 8) */
    int sea_level;          /* 63 para el overworld */
} TerrainConfig;

/* Configuración por defecto para el overworld */
static inline TerrainConfig terrain_config_overworld(void) {
    TerrainConfig cfg;
    cfg.min_y = -64;
    cfg.height = 384;
    cfg.cell_width = 4;
    cfg.cell_height = 8;
    cfg.sea_level = 63;
    return cfg;
}

/* Dimensiones derivadas */
#define CHUNK_XZ 16
#define OVERWORLD_MIN_Y (-64)
#define OVERWORLD_HEIGHT 384
#define OVERWORLD_MAX_Y (OVERWORLD_MIN_Y + OVERWORLD_HEIGHT) /* 320 */
#define CELL_WIDTH 4
#define CELL_HEIGHT 8
#define CELLS_X (CHUNK_XZ / CELL_WIDTH)   /* 4 */
#define CELLS_Y (OVERWORLD_HEIGHT / CELL_HEIGHT) /* 48 */
#define CELLS_Z (CHUNK_XZ / CELL_WIDTH)   /* 4 */
#define DENSITY_X (CELLS_X + 1)  /* 5 puntos de muestra de densidad en X */
#define DENSITY_Y (CELLS_Y + 1)  /* 49 puntos de muestra de densidad en Y */
#define DENSITY_Z (CELLS_Z + 1)  /* 5 puntos de muestra de densidad en Z */
#define TOTAL_DENSITY_POINTS (DENSITY_X * DENSITY_Y * DENSITY_Z) /* 1225 */
#define TOTAL_BLOCKS (CHUNK_XZ * OVERWORLD_HEIGHT * CHUNK_XZ) /* 98304 */

/* Posición del chunk (en coordenadas de chunk) */
typedef struct {
    int x, z;
} ChunkPos;

/**
 * @brief Funciones en línea para transformar posiciones de chunk a bloque global.
 * @param pos Estructura de posición de chunk.
 * @return Coordenada absoluta del bloque mínimo (esquina) en el eje correspondiente.
 */
static inline int chunk_min_block_x(ChunkPos pos) { return pos.x * CHUNK_XZ; }
static inline int chunk_min_block_z(ChunkPos pos) { return pos.z * CHUNK_XZ; }

/*
 * Cuadrícula de densidad para un chunk.
 * Almacena valores de densidad de ruido en las esquinas de las celdas.
 * Índice: [x][y][z] donde x∈[0,4], y∈[0,48], z∈[0,4]
 */
typedef struct {
    double data[DENSITY_X * DENSITY_Y * DENSITY_Z];
} DensityGrid;

/**
 * @brief Acceso a la grilla de densidad linealizada (Lectura).
 * @param g Puntero a la grilla de densidad.
 * @param x,y,z Índices locales en la celda de densidad.
 * @return Densidad almacenada.
 */
HOST_DEVICE static inline double density_get(const DensityGrid *g, int x, int y, int z) {
    return g->data[x * DENSITY_Y * DENSITY_Z + y * DENSITY_Z + z];
}

/**
 * @brief Acceso a la grilla de densidad linealizada (Escritura).
 * @param g Puntero a la grilla de densidad.
 * @param x,y,z Índices locales.
 * @param val Valor de densidad a escribir.
 */
HOST_DEVICE static inline void density_set(DensityGrid *g, int x, int y, int z, double val) {
    g->data[x * DENSITY_Y * DENSITY_Z + y * DENSITY_Z + z] = val;
}

/*
 * Datos de bloques para un chunk.
 * Almacena un byte por bloque (BlockType).
 * Índice: [x][y][z] donde x∈[0,15], y∈[0,383], z∈[0,15]
 */
typedef struct {
    uint8_t blocks[CHUNK_XZ * OVERWORLD_HEIGHT * CHUNK_XZ];
} ChunkBlocks;

/**
 * @brief Lee un tipo de bloque del arreglo plano del chunk.
 * @param c Estructura del chunk.
 * @param x,y,z Coordenadas locales del bloque.
 * @return Enum BlockType.
 */
HOST_DEVICE static inline BlockType chunk_get_block(const ChunkBlocks *c, int x, int y, int z) {
    return (BlockType)c->blocks[x * OVERWORLD_HEIGHT * CHUNK_XZ + y * CHUNK_XZ + z];
}

/**
 * @brief Asigna un bloque al arreglo del chunk.
 * @param c Estructura del chunk a modificar.
 * @param x,y,z Coordenadas locales.
 * @param b Tipo de bloque.
 */
HOST_DEVICE static inline void chunk_set_block(ChunkBlocks *c, int x, int y, int z, BlockType b) {
    c->blocks[x * OVERWORLD_HEIGHT * CHUNK_XZ + y * CHUNK_XZ + z] = (uint8_t)b;
}

/*
 * Heightmap: almacena la coordenada Y más alta del bloque sólido para cada columna (x,z).
 * Usado para visualización y verificación.
 */
typedef struct {
    int heights[CHUNK_XZ * CHUNK_XZ];
} Heightmap;

/**
 * @brief Obtiene la altura del bloque más alto en X,Z.
 * @param h Heightmap del chunk.
 * @param x,z Coordenadas locales.
 * @return Altura absoluta Y.
 */
static inline int heightmap_get(const Heightmap *h, int x, int z) {
    return h->heights[x * CHUNK_XZ + z];
}

/**
 * @brief Guarda la altura máxima sólida.
 * @param h Heightmap a mutar.
 * @param x,z Coordenadas.
 * @param y Altura Y a asignar.
 */
static inline void heightmap_set(Heightmap *h, int x, int z, int y) {
    h->heights[x * CHUNK_XZ + z] = y;
}

/**
 * @brief Calcula el mapa de altura iterando todos los bloques de arriba abajo.
 * 
 * Flujo:
 * 1. Para cada columna (x, z).
 * 2. Comienza desde Y máximo hacia Y mínimo.
 * 3. Se detiene en el primer bloque distinto de `BLOCK_AIR` y guarda la coordenada.
 * 
 * @param c Chunk completo generado.
 * @param h Estructura de salida donde se aloja el Heightmap resultante.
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
