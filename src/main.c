/*
 * main.c - Punto de entrada para el benchmark de Minecraft WorldGen en CUDA
 *
 * Uso:
 *   ./worldgen [opciones]
 *
 * Opciones:
 *   --seed <N>          Semilla del mundo (por defecto: 12345)
 *   --chunks <NxM>      Grilla de chunks a generar (por defecto: 1x1)
 *   --version <name>    Versión a ejecutar: cpu, v1, v2, v3, all (por defecto: all)
 *   --runs <N>          Número de ejecuciones del benchmark (por defecto: 5)
 *   --verify            Verificar que la salida de CUDA coincide con la CPU
 *   --output <dir>      Directorio de salida (por defecto: output)
 *   --benchmark         Ejecutar la suite completa de benchmark
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <inttypes.h>
#include <math.h>

#include "common/noise.h"
#include "common/chunk.h"
#include "common/timer.h"

/* Incluir implementación de CPU */
#include "cpu/worldgen_cpu.c"

/* Declaraciones anticipadas para funciones CUDA (enlazadas desde archivos .cu) */
#ifdef USE_CUDA

/* V1 */
typedef struct {
    void *d_noise;
    double *d_density;
    uint8_t *d_blocks;
    int initialized;
} CUDAV1State;

extern void cuda_v1_init(CUDAV1State *state, const BlendedNoiseData *noise);
extern void cuda_v1_generate(CUDAV1State *state, ChunkPos chunk_pos,
                              const TerrainConfig *cfg, ChunkBlocks *blocks_out);
extern void cuda_v1_free(CUDAV1State *state);

/* V2 */
typedef struct {
    void *d_perms;
    double *d_density;
    uint8_t *d_blocks;
    int initialized;
} CUDAV2State;

extern void cuda_v2_init(CUDAV2State *state, const BlendedNoiseData *noise);
extern void cuda_v2_generate(CUDAV2State *state, ChunkPos chunk_pos,
                              const TerrainConfig *cfg, ChunkBlocks *blocks_out);
extern void cuda_v2_free(CUDAV2State *state);

/* V3 */
typedef struct {
    void *d_perms;
    void *streams[16];
    int num_streams;
    int initialized;
} CUDAV3State;

extern void cuda_v3_init(CUDAV3State *state, const BlendedNoiseData *noise, int num_streams);
extern void cuda_v3_generate(CUDAV3State *state, ChunkPos chunk_pos,
                              const TerrainConfig *cfg, ChunkBlocks *blocks_out);
extern void cuda_v3_generate_grid(CUDAV3State *state, const TerrainConfig *cfg,
                                   int grid_x, int grid_z,
                                   int start_chunk_x, int start_chunk_z,
                                   ChunkBlocks *all_blocks);
extern void cuda_v3_free(CUDAV3State *state);

#endif /* USE_CUDA */

/* ================================================================
 * Exportación de Heightmap a imagen PPM (sin dependencias externas)
 * ================================================================ */

/**
 * @brief Exporta el Heightmap calculado a un archivo de imagen .ppm.
 * 
 * Itera sobre la red de chunks y asigna un color a cada pixel dependiendo
 * de la elevación (Y) del bloque más alto no vacío.
 * 
 * Flujo de ejecución:
 * 1. Calcula la dimensión de la imagen completa en pixeles (`grid_x * 16` x `grid_z * 16`).
 * 2. Abre (o crea) el archivo binario PPM con la cabecera correspondiente.
 * 3. Itera sobre cada coordenada del mundo y obtiene la altura guardada en `Heightmap`.
 * 4. Normaliza la altura al rango [0, 1].
 * 5. Escoge la gradiente RGB según si está bajo el agua (azul), nivel del mar (arena/verde claro), 
 *    montañas bajas (verde oscuro), montañas altas (gris) o nevados (blanco).
 * 6. Escribe el triplete RGB al archivo.
 * 
 * @param filename Ruta destino para el archivo .ppm.
 * @param hmaps Arreglo con los Heightmaps generados de los chunks.
 * @param grid_x Cantidad de chunks horizontales en la grilla.
 * @param grid_z Cantidad de chunks verticales en la grilla.
 */
void export_heightmap_ppm(const char *filename, const Heightmap *hmaps,
                          int grid_x, int grid_z) {
    int img_w = grid_x * CHUNK_XZ;
    int img_h = grid_z * CHUNK_XZ;

    FILE *f = fopen(filename, "wb");
    if (!f) { fprintf(stderr, "Cannot open %s for writing\n", filename); return; }

    fprintf(f, "P6\n%d %d\n255\n", img_w, img_h);

    for (int pz = 0; pz < img_h; pz++) {
        for (int px = 0; px < img_w; px++) {
            int cx = px / CHUNK_XZ;
            int cz = pz / CHUNK_XZ;
            int lx = px % CHUNK_XZ;
            int lz = pz % CHUNK_XZ;

            int idx = cx * grid_z + cz;
            int h = heightmap_get(&hmaps[idx], lx, lz);

            /* Normalizar altura al rango [0, 255] */
            /* Overworld: -64 a 320 → 0 a 384 */
            double norm = (double)(h - OVERWORLD_MIN_Y) / (double)OVERWORLD_HEIGHT;
            if (norm < 0.0) norm = 0.0;
            if (norm > 1.0) norm = 1.0;

            uint8_t r, g, b;
            if (h < 63) {
                /* Bajo el nivel del mar: gradiente azul */
                double water_t = norm / (63.0 - OVERWORLD_MIN_Y) * OVERWORLD_HEIGHT;
                r = (uint8_t)(20 * water_t);
                g = (uint8_t)(40 * water_t);
                b = (uint8_t)(100 + 155 * water_t);
            } else if (h < 80) {
                /* Playa/llanuras: arenoso → verde */
                double t = (double)(h - 63) / 17.0;
                r = (uint8_t)(194 - 130 * t);
                g = (uint8_t)(178 - 40 * t);
                b = (uint8_t)(128 - 90 * t);
            } else if (h < 130) {
                /* Colinas: gradiente verde */
                double t = (double)(h - 80) / 50.0;
                r = (uint8_t)(64 + 30 * t);
                g = (uint8_t)(138 - 50 * t);
                b = (uint8_t)(38 + 20 * t);
            } else if (h < 200) {
                /* Montañas: gris → blanco */
                double t = (double)(h - 130) / 70.0;
                r = (uint8_t)(128 + 127 * t);
                g = (uint8_t)(128 + 127 * t);
                b = (uint8_t)(128 + 127 * t);
            } else {
                /* Cimas nevadas */
                r = 255; g = 255; b = 255;
            }

            fputc(r, f); fputc(g, f); fputc(b, f);
        }
    }

    fclose(f);
    printf("  Heightmap exported: %s (%dx%d)\n", filename, img_w, img_h);
}

/* ================================================================
 * Verificación: comparar salidas de CPU y GPU
 * ================================================================ */

/**
 * @brief Verifica la correctitud de los bloques generados en GPU vs CPU.
 * 
 * Realiza una comparación bloque-a-bloque en un entorno secuencial para asegurar
 * que las optimizaciones en CUDA no han roto el comportamiento matemático determinista.
 * 
 * Flujo de ejecución:
 * 1. Itera por las dimensiones completas X, Y, Z del chunk.
 * 2. Extrae el bloque de la muestra CPU y la muestra GPU.
 * 3. Si difieren, incrementa el contador y guarda la posición del primer fallo.
 * 4. Imprime el resultado en consola (PASS si hay 0 fallos, o la posición del FAIL).
 * 
 * @param cpu_blocks Bloques "Baseline" o correctos obtenidos del cálculo secuencial.
 * @param gpu_blocks Bloques a evaluar provenientes del output del Device (GPU).
 * @param gpu_label String indicando qué versión se probó (ej: "V1[0]").
 * @return Entero con la cantidad de bloques que no coinciden. 0 significa éxito total.
 */
int verify_chunks(const ChunkBlocks *cpu_blocks, const ChunkBlocks *gpu_blocks,
                  const char *gpu_label) {
    int mismatches = 0;
    int first_mismatch_x = -1, first_mismatch_y = -1, first_mismatch_z = -1;

    for (int x = 0; x < CHUNK_XZ; x++) {
        for (int y = 0; y < OVERWORLD_HEIGHT; y++) {
            for (int z = 0; z < CHUNK_XZ; z++) {
                if (chunk_get_block(cpu_blocks, x, y, z) !=
                    chunk_get_block(gpu_blocks, x, y, z)) {
                    if (mismatches == 0) {
                        first_mismatch_x = x;
                        first_mismatch_y = y;
                        first_mismatch_z = z;
                    }
                    mismatches++;
                }
            }
        }
    }

    if (mismatches == 0) {
        printf("  %-10s: PASS (all %d blocks match)\n", gpu_label, TOTAL_BLOCKS);
    } else {
        printf("  %-10s: FAIL (%d mismatches, first at [%d,%d,%d]: cpu=%d gpu=%d)\n",
               gpu_label, mismatches,
               first_mismatch_x, first_mismatch_y + OVERWORLD_MIN_Y, first_mismatch_z,
               chunk_get_block(cpu_blocks, first_mismatch_x, first_mismatch_y, first_mismatch_z),
               chunk_get_block(gpu_blocks, first_mismatch_x, first_mismatch_y, first_mismatch_z));
    }

    return mismatches;
}

/* ================================================================
 * Principal (Main)
 * ================================================================ */

/**
 * @brief Punto de entrada principal y orquestador del Benchmark.
 * 
 * Se encarga de:
 * 1. Parsear los argumentos por línea de comandos para inicializar variables clave 
 *    como la semilla, tamaño de grilla, repeticiones y versión.
 * 2. Reservar la memoria necesaria para la simulación en el host (CPU).
 * 3. Ejecutar secuencialmente las arquitecturas escogidas (CPU, V1, V2, V3).
 * 4. Controlar y registrar los tiempos de ejecución mediante `timer.h`.
 * 5. Invocar a `verify_chunks` y a `export_heightmap_ppm` como salidas del benchmark.
 * 6. Generar e imprimir las estadísticas consolidadas o un CSV resultante.
 * 
 * @param argc Cantidad de argumentos pasados en la consola.
 * @param argv Arreglo con los argumentos textuales de consola.
 * @return Código de error (0 en éxito).
 */
int main(int argc, char **argv) {
    /* Parámetros por defecto */
    uint64_t seed = 12345;
    int grid_x = 1, grid_z = 1;
    int num_runs = 5;
    int do_verify = 0;
    (void)do_verify;
    int do_benchmark = 0;
    (void)do_benchmark;
    const char *version = "all";
    const char *output_dir = "output";

    /* Parsear argumentos */
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc)
            seed = (uint64_t)atoll(argv[++i]);
        else if (strcmp(argv[i], "--chunks") == 0 && i + 1 < argc) {
            sscanf(argv[++i], "%dx%d", &grid_x, &grid_z);
        }
        else if (strcmp(argv[i], "--version") == 0 && i + 1 < argc)
            version = argv[++i];
        else if (strcmp(argv[i], "--runs") == 0 && i + 1 < argc)
            num_runs = atoi(argv[++i]);
        else if (strcmp(argv[i], "--verify") == 0)
            do_verify = 1;
        else if (strcmp(argv[i], "--benchmark") == 0)
            do_benchmark = 1;
        else if (strcmp(argv[i], "--output") == 0 && i + 1 < argc)
            output_dir = argv[++i];
        else if (strcmp(argv[i], "--help") == 0) {
            printf("Usage: %s [--seed N] [--chunks NxM] [--version cpu|v1|v2|v3|all]\n"
                   "       [--runs N] [--verify] [--benchmark] [--output dir]\n", argv[0]);
            return 0;
        }
    }

    int total_chunks = grid_x * grid_z;

    printf("=== Minecraft WorldGen CUDA Benchmark ===\n");
    printf("Seed: %" PRIu64 "\n", seed);
    printf("Chunk grid: %d x %d (%d chunks)\n", grid_x, grid_z, total_chunks);
    printf("Blocks per chunk: %d x %d x %d = %d\n",
           CHUNK_XZ, OVERWORLD_HEIGHT, CHUNK_XZ, TOTAL_BLOCKS);
    printf("Density points per chunk: %d x %d x %d = %d\n",
           DENSITY_X, DENSITY_Y, DENSITY_Z, TOTAL_DENSITY_POINTS);
    printf("Benchmark runs: %d\n", num_runs);
    printf("\n");

    /* Inicializar generador de ruido */
    printf("Initializing noise generator (seed=%" PRIu64 ")...\n", seed);
    BlendedNoiseData noise;
    blended_noise_init(&noise, seed, 1.0, 1.0, 80.0, 160.0, 8.0);

    TerrainConfig cfg = terrain_config_overworld();

    /* Asignar memoria */
    DensityGrid *cpu_grids = (DensityGrid *)calloc(total_chunks, sizeof(DensityGrid));
    ChunkBlocks *cpu_blocks = (ChunkBlocks *)calloc(total_chunks, sizeof(ChunkBlocks));
    Heightmap *cpu_hmaps = (Heightmap *)calloc(total_chunks, sizeof(Heightmap));

    if (!cpu_grids || !cpu_blocks || !cpu_hmaps) {
        fprintf(stderr, "Error: failed to allocate memory for %d chunks\n", total_chunks);
        return 1;
    }

    int run_cpu = (strcmp(version, "cpu") == 0 || strcmp(version, "all") == 0);
    int run_v1 = (strcmp(version, "v1") == 0 || strcmp(version, "all") == 0);
    int run_v2 = (strcmp(version, "v2") == 0 || strcmp(version, "all") == 0);
    int run_v3 = (strcmp(version, "v3") == 0 || strcmp(version, "all") == 0);

    BenchStats stats_cpu;
#ifdef USE_CUDA
    BenchStats stats_v1, stats_v2, stats_v3;
#endif

    /* ============ Secuencial en CPU ============ */
    if (run_cpu) {
        printf("\n--- CPU Sequential ---\n");
        bench_init(&stats_cpu, "CPU", num_runs);

        for (int run = 0; run < num_runs; run++) {
            CPUTimer timer;
            cpu_timer_start(&timer);

            cpu_generate_chunk_grid(&noise, &cfg, grid_x, grid_z, 0, 0,
                                    cpu_grids, cpu_blocks);

            double elapsed = cpu_timer_stop(&timer);
            bench_add(&stats_cpu, elapsed);
            printf("  Run %d: %.3f ms\n", run + 1, elapsed);
        }

        bench_print(&stats_cpu);

        /* Computar heightmaps y exportar */
        for (int i = 0; i < total_chunks; i++) {
            compute_heightmap(&cpu_blocks[i], &cpu_hmaps[i]);
        }

        char filename[512];
        snprintf(filename, sizeof(filename), "%s/heightmap_cpu_%dx%d.ppm",
                 output_dir, grid_x, grid_z);
        export_heightmap_ppm(filename, cpu_hmaps, grid_x, grid_z);
    }

#ifdef USE_CUDA
    /* ============ CUDA V1: Básico ============ */
    if (run_v1) {
        printf("\n--- CUDA V1 (Basic Parallelization) ---\n");
        bench_init(&stats_v1, "CUDA_V1", num_runs);

        CUDAV1State v1_state = {0};
        cuda_v1_init(&v1_state, &noise);

        ChunkBlocks *v1_blocks = (ChunkBlocks *)calloc(total_chunks, sizeof(ChunkBlocks));

        for (int run = 0; run < num_runs; run++) {
            CPUTimer timer;
            cpu_timer_start(&timer);

            for (int cx = 0; cx < grid_x; cx++) {
                for (int cz = 0; cz < grid_z; cz++) {
                    ChunkPos pos = { cx, cz };
                    int idx = cx * grid_z + cz;
                    cuda_v1_generate(&v1_state, pos, &cfg, &v1_blocks[idx]);
                }
            }

            double elapsed = cpu_timer_stop(&timer);
            bench_add(&stats_v1, elapsed);
            printf("  Run %d: %.3f ms\n", run + 1, elapsed);
        }

        bench_print(&stats_v1);

        /* Verificar contra CPU */
        if (do_verify && run_cpu) {
            printf("\nVerification (V1 vs CPU):\n");
            for (int i = 0; i < total_chunks; i++) {
                char label[32];
                snprintf(label, sizeof(label), "V1[%d]", i);
                verify_chunks(&cpu_blocks[i], &v1_blocks[i], label);
            }
        }

        /* Exportar heightmap */
        Heightmap *v1_hmaps = (Heightmap *)calloc(total_chunks, sizeof(Heightmap));
        for (int i = 0; i < total_chunks; i++)
            compute_heightmap(&v1_blocks[i], &v1_hmaps[i]);
        char fn[512];
        snprintf(fn, sizeof(fn), "%s/heightmap_v1_%dx%d.ppm", output_dir, grid_x, grid_z);
        export_heightmap_ppm(fn, v1_hmaps, grid_x, grid_z);

        free(v1_hmaps);
        free(v1_blocks);
        cuda_v1_free(&v1_state);
    }

    /* ============ CUDA V2: Memoria Compartida ============ */
    if (run_v2) {
        printf("\n--- CUDA V2 (Shared Memory + Constant Memory) ---\n");
        bench_init(&stats_v2, "CUDA_V2", num_runs);

        CUDAV2State v2_state = {0};
        cuda_v2_init(&v2_state, &noise);

        ChunkBlocks *v2_blocks = (ChunkBlocks *)calloc(total_chunks, sizeof(ChunkBlocks));

        for (int run = 0; run < num_runs; run++) {
            CPUTimer timer;
            cpu_timer_start(&timer);

            for (int cx = 0; cx < grid_x; cx++) {
                for (int cz = 0; cz < grid_z; cz++) {
                    ChunkPos pos = { cx, cz };
                    int idx = cx * grid_z + cz;
                    cuda_v2_generate(&v2_state, pos, &cfg, &v2_blocks[idx]);
                }
            }

            double elapsed = cpu_timer_stop(&timer);
            bench_add(&stats_v2, elapsed);
            printf("  Run %d: %.3f ms\n", run + 1, elapsed);
        }

        bench_print(&stats_v2);

        if (do_verify && run_cpu) {
            printf("\nVerification (V2 vs CPU):\n");
            for (int i = 0; i < total_chunks; i++) {
                char label[32];
                snprintf(label, sizeof(label), "V2[%d]", i);
                verify_chunks(&cpu_blocks[i], &v2_blocks[i], label);
            }
        }

        Heightmap *v2_hmaps = (Heightmap *)calloc(total_chunks, sizeof(Heightmap));
        for (int i = 0; i < total_chunks; i++)
            compute_heightmap(&v2_blocks[i], &v2_hmaps[i]);
        char fn[512];
        snprintf(fn, sizeof(fn), "%s/heightmap_v2_%dx%d.ppm", output_dir, grid_x, grid_z);
        export_heightmap_ppm(fn, v2_hmaps, grid_x, grid_z);

        free(v2_hmaps);
        free(v2_blocks);
        cuda_v2_free(&v2_state);
    }

    /* ============ CUDA V3: Streams ============ */
    if (run_v3) {
        printf("\n--- CUDA V3 (CUDA Streams + Unified Memory) ---\n");
        bench_init(&stats_v3, "CUDA_V3", num_runs);

        int num_streams = (total_chunks < 16) ? total_chunks : 16;
        CUDAV3State v3_state = {0};
        cuda_v3_init(&v3_state, &noise, num_streams);

        ChunkBlocks *v3_blocks = (ChunkBlocks *)calloc(total_chunks, sizeof(ChunkBlocks));

        for (int run = 0; run < num_runs; run++) {
            CPUTimer timer;
            cpu_timer_start(&timer);

            cuda_v3_generate_grid(&v3_state, &cfg, grid_x, grid_z, 0, 0, v3_blocks);

            double elapsed = cpu_timer_stop(&timer);
            bench_add(&stats_v3, elapsed);
            printf("  Run %d: %.3f ms\n", run + 1, elapsed);
        }

        bench_print(&stats_v3);

        if (do_verify && run_cpu) {
            printf("\nVerification (V3 vs CPU):\n");
            for (int i = 0; i < total_chunks; i++) {
                char label[32];
                snprintf(label, sizeof(label), "V3[%d]", i);
                verify_chunks(&cpu_blocks[i], &v3_blocks[i], label);
            }
        }

        Heightmap *v3_hmaps = (Heightmap *)calloc(total_chunks, sizeof(Heightmap));
        for (int i = 0; i < total_chunks; i++)
            compute_heightmap(&v3_blocks[i], &v3_hmaps[i]);
        char fn[512];
        snprintf(fn, sizeof(fn), "%s/heightmap_v3_%dx%d.ppm", output_dir, grid_x, grid_z);
        export_heightmap_ppm(fn, v3_hmaps, grid_x, grid_z);

        free(v3_hmaps);
        free(v3_blocks);
        cuda_v3_free(&v3_state);
    }
#else
    if (run_v1 || run_v2 || run_v3) {
        printf("\n[WARNING] CUDA not available. Compile with USE_CUDA to enable GPU versions.\n");
        printf("  To compile with CUDA: make cuda\n");
        printf("  Running CPU-only mode.\n");
    }
#endif

    /* ============ Resumen ============ */
    printf("\n========== PERFORMANCE SUMMARY ==========\n");
    printf("Chunk grid: %d x %d = %d chunks\n", grid_x, grid_z, total_chunks);
    printf("Total blocks: %d per chunk, %d total\n", TOTAL_BLOCKS, TOTAL_BLOCKS * total_chunks);
    printf("\n");

    int num_stats = 0;
    BenchStats all_stats[4];

    if (run_cpu) {
        bench_print(&stats_cpu);
        all_stats[num_stats++] = stats_cpu;
    }
#ifdef USE_CUDA
    if (run_v1) {
        bench_print(&stats_v1);
        all_stats[num_stats++] = stats_v1;
        if (run_cpu) printf("  Speedup vs CPU: %.2fx\n", bench_mean(&stats_cpu) / bench_mean(&stats_v1));
    }
    if (run_v2) {
        bench_print(&stats_v2);
        all_stats[num_stats++] = stats_v2;
        if (run_cpu) printf("  Speedup vs CPU: %.2fx\n", bench_mean(&stats_cpu) / bench_mean(&stats_v2));
    }
    if (run_v3) {
        bench_print(&stats_v3);
        all_stats[num_stats++] = stats_v3;
        if (run_cpu) printf("  Speedup vs CPU: %.2fx\n", bench_mean(&stats_cpu) / bench_mean(&stats_v3));
    }
#endif

    /* Exportar CSV */
    if (num_stats > 0) {
        char csv_fn[512];
        snprintf(csv_fn, sizeof(csv_fn), "%s/benchmark_%dx%d.csv",
                 output_dir, grid_x, grid_z);
        bench_export_csv(csv_fn, all_stats, num_stats);
    }

    printf("\n==========================================\n");

    /* Limpieza */
    for (int i = 0; i < num_stats; i++) bench_free(&all_stats[i]);
    free(cpu_grids);
    free(cpu_blocks);
    free(cpu_hmaps);

    return 0;
}
