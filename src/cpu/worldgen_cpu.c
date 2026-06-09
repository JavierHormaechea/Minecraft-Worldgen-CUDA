/*
 * worldgen_cpu.c - Implementación secuencial de generación de terreno de Minecraft en CPU.
 *
 * Traduce el pipeline principal desde:
 *   NoiseBasedChunkGenerator.doFill() → grilla de densidad → interpolación trilineal → estados de bloque
 *
 * Esto sirve como base para la comparación de rendimiento con las versiones de CUDA.
 */

#include "../common/noise.h"
#include "../common/chunk.h"

/**
 * @brief Fase 1: Computa la grilla de densidades para un chunk.
 * 
 * Evalúa la función de ruido (BlendedNoise) en cada vértice de la grilla de celdas 
 * que componen el chunk. Añade un gradiente de altura a la densidad calculada
 * para hacer que el terreno tienda a ser sólido abajo y vacío (aire) arriba.
 * 
 * Flujo de ejecución:
 * 1. Determina las coordenadas base del chunk en el mundo.
 * 2. Itera sobre una cuadrícula de (celdas_x + 1) * (celdas_y + 1) * (celdas_z + 1) puntos.
 * 3. En cada punto, evalúa `blended_noise_compute`.
 * 4. Suma un sesgo de altura al valor devuelto y lo almacena en `DensityGrid`.
 * 
 * @param noise Puntero a la estructura de datos BlendedNoise inicializada.
 * @param chunk_pos Posición X,Z del chunk.
 * @param cfg Configuración del terreno (límites, niveles del mar, tamaños de celda).
 * @param grid Estructura DensityGrid de salida donde se almacenan las densidades resultantes.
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
                /* Añade el gradiente de altura a la densidad para que sea sólido abajo y aire arriba */
                density += (64.0 - world_y) / 64.0;
                density_set(grid, dx, dy, dz, density);
            }
        }
    }
}

/**
 * @brief Fase 2: Interpola densidad y asigna tipos de bloques a todo el chunk.
 * 
 * Para cada bloque tridimensional (x, y, z) en el chunk, calcula a qué celda 
 * de densidad corresponde y realiza una interpolación trilineal utilizando 
 * los 8 vértices (corners) de la celda de densidad previamente calculada.
 * 
 * Flujo de ejecución:
 * 1. Itera por cada bloque dentro de las dimensiones del chunk (16x384x16).
 * 2. Identifica el índice base en la celda de densidad 3D y su posición relativa (tx, ty, tz).
 * 3. Obtiene las 8 densidades correspondientes a las esquinas de esa celda.
 * 4. Calcula la densidad trilineal interpolada (`lerp3`).
 * 5. Si la densidad > 0, es `BLOCK_STONE`. 
 *    Si <= 0 pero está bajo el nivel del mar, es `BLOCK_WATER`. 
 *    En otro caso, `BLOCK_AIR`.
 * 
 * @param grid Grilla de densidades de entrada computada en Fase 1.
 * @param cfg Configuración de terreno para conocer umbrales como el nivel del mar.
 * @param blocks Estructura de salida donde se guardará el array plano de IDs de bloques.
 */
void cpu_interpolate_and_fill(const DensityGrid *grid,
                              const TerrainConfig *cfg,
                              ChunkBlocks *blocks) {
    int cells_x = CHUNK_XZ / cfg->cell_width;
    int cells_y = cfg->height / cfg->cell_height;
    int cells_z = CHUNK_XZ / cfg->cell_width;

    /* Itera sobre todos los bloques en el chunk */
    for (int bx = 0; bx < CHUNK_XZ; bx++) {
        /* Determina la columna de la celda en X */
        int cx = bx / cfg->cell_width;
        double tx = (double)(bx % cfg->cell_width) / (double)cfg->cell_width;
        if (cx >= cells_x) cx = cells_x - 1; /* limitar */

        for (int bz = 0; bz < CHUNK_XZ; bz++) {
            /* Determina la columna de la celda en Z */
            int cz = bz / cfg->cell_width;
            double tz = (double)(bz % cfg->cell_width) / (double)cfg->cell_width;
            if (cz >= cells_z) cz = cells_z - 1;

            for (int by = 0; by < cfg->height; by++) {
                /* Determina la celda en Y */
                int cy = by / cfg->cell_height;
                double ty = (double)(by % cfg->cell_height) / (double)cfg->cell_height;
                if (cy >= cells_y) cy = cells_y - 1;

                /* Obtiene las 8 esquinas de la celda de densidad */
                double d000 = density_get(grid, cx,     cy,     cz);
                double d100 = density_get(grid, cx + 1, cy,     cz);
                double d010 = density_get(grid, cx,     cy + 1, cz);
                double d110 = density_get(grid, cx + 1, cy + 1, cz);
                double d001 = density_get(grid, cx,     cy,     cz + 1);
                double d101 = density_get(grid, cx + 1, cy,     cz + 1);
                double d011 = density_get(grid, cx,     cy + 1, cz + 1);
                double d111 = density_get(grid, cx + 1, cy + 1, cz + 1);

                /* Interpolación trilineal */
                double density = lerp3(tx, ty, tz,
                                       d000, d100, d010, d110,
                                       d001, d101, d011, d111);

                /* Determina el tipo de bloque */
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

/**
 * @brief Genera un chunk completo en CPU (Pipeline completo).
 * 
 * Función de alto nivel que encapsula las dos fases necesarias para
 * la generación del terreno base de un chunk: cálculo de densidades y
 * posterior rellenado interpolado.
 * 
 * @param noise Puntero a la configuración de ruido.
 * @param chunk_pos Posición X,Z del chunk a procesar.
 * @param cfg Configuración de las dimensiones del terreno.
 * @param grid Puntero temporal de DensityGrid donde se escribirán los puntos de densidad.
 * @param blocks Puntero de salida ChunkBlocks final resultante.
 */
void cpu_generate_chunk(const BlendedNoiseData *noise,
                        ChunkPos chunk_pos,
                        const TerrainConfig *cfg,
                        DensityGrid *grid,
                        ChunkBlocks *blocks) {
    /* Fase 1: Calcula la densidad en las esquinas de las celdas */
    cpu_compute_density(noise, chunk_pos, cfg, grid);

    /* Fase 2: Interpola y rellena los bloques */
    cpu_interpolate_and_fill(grid, cfg, blocks);
}

/**
 * @brief Genera una cuadrícula de chunks de forma secuencial.
 * 
 * Utilizada principalmente en los benchmarks. Itera sobre un área 2D
 * de chunks, invocando a `cpu_generate_chunk` para cada uno.
 * 
 * Flujo de ejecución:
 * 1. Bucles anidados iterando `grid_x` por `grid_z`.
 * 2. Calcula la posición real del chunk `(start_x + cx, start_z + cz)`.
 * 3. Ejecuta la generación y la guarda en el arreglo respectivo dentro de `grids` y `chunk_blocks`.
 * 
 * @param noise Configuración del ruido base.
 * @param cfg Configuración de las dimensiones del terreno.
 * @param grid_x Cantidad de chunks en el eje X.
 * @param grid_z Cantidad de chunks en el eje Z.
 * @param start_chunk_x Offset X inicial en coordenadas de chunk.
 * @param start_chunk_z Offset Z inicial en coordenadas de chunk.
 * @param grids Arreglo de salida `DensityGrid` asignado para todos los chunks.
 * @param chunk_blocks Arreglo de salida `ChunkBlocks` asignado para todos los chunks.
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
