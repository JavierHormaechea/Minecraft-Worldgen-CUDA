#ifndef TIMER_H
#define TIMER_H

#include <stdio.h>
#include <math.h>

#ifdef _WIN32
#include <windows.h>

typedef struct {
    LARGE_INTEGER start;
    LARGE_INTEGER end;
    LARGE_INTEGER freq;
} CPUTimer;

static inline void cpu_timer_start(CPUTimer *t) {
    QueryPerformanceFrequency(&t->freq);
    QueryPerformanceCounter(&t->start);
}

static inline double cpu_timer_stop(CPUTimer *t) {
    QueryPerformanceCounter(&t->end);
    return (double)(t->end.QuadPart - t->start.QuadPart) / (double)t->freq.QuadPart * 1000.0; /* ms */
}

#else
#include <time.h>

typedef struct {
    struct timespec start;
    struct timespec end;
} CPUTimer;

static inline void cpu_timer_start(CPUTimer *t) {
    clock_gettime(CLOCK_MONOTONIC, &t->start);
}

static inline double cpu_timer_stop(CPUTimer *t) {
    clock_gettime(CLOCK_MONOTONIC, &t->end);
    double ms = (t->end.tv_sec - t->start.tv_sec) * 1000.0;
    ms += (t->end.tv_nsec - t->start.tv_nsec) / 1.0e6;
    return ms;
}
#endif

/*
 * Estadísticas de benchmark para múltiples ejecuciones.
 */
typedef struct {
    double *times;     /* Arreglo de tiempos medidos en ms */
    int count;
    int capacity;
    const char *label;
} BenchStats;

static inline void bench_init(BenchStats *b, const char *label, int capacity) {
    b->times = (double *)malloc(capacity * sizeof(double));
    b->count = 0;
    b->capacity = capacity;
    b->label = label;
}

static inline void bench_add(BenchStats *b, double time_ms) {
    if (b->count < b->capacity) {
        b->times[b->count++] = time_ms;
    }
}

static inline double bench_mean(const BenchStats *b) {
    double sum = 0.0;
    for (int i = 0; i < b->count; i++) sum += b->times[i];
    return sum / b->count;
}

static inline double bench_min(const BenchStats *b) {
    double m = b->times[0];
    for (int i = 1; i < b->count; i++) if (b->times[i] < m) m = b->times[i];
    return m;
}

static inline double bench_max(const BenchStats *b) {
    double m = b->times[0];
    for (int i = 1; i < b->count; i++) if (b->times[i] > m) m = b->times[i];
    return m;
}

static inline double bench_stddev(const BenchStats *b) {
    double mean = bench_mean(b);
    double sum = 0.0;
    for (int i = 0; i < b->count; i++) {
        double d = b->times[i] - mean;
        sum += d * d;
    }
    return sqrt(sum / b->count);
}

/**
 * @brief Imprime las métricas recopiladas por consola.
 * @param b Estructura con las estadísticas calculadas (min, max, mean, stddev).
 */
static inline void bench_print(const BenchStats *b) {
    printf("  %-20s: mean=%.3f ms  min=%.3f ms  max=%.3f ms  std=%.3f ms  (n=%d)\n",
           b->label, bench_mean(b), bench_min(b), bench_max(b), bench_stddev(b), b->count);
}

static inline void bench_free(BenchStats *b) {
    free(b->times);
    b->times = NULL;
}

/**
 * @brief Exporta las métricas recopiladas a un archivo CSV.
 * 
 * Útil para realizar gráficas comparativas entre iteraciones.
 * @param filename Ruta al archivo de destino.
 * @param stats Arreglo con múltiples estadísticas de benchmark.
 * @param num_stats Cantidad de entradas de benchmark.
 */
static inline void bench_export_csv(const char *filename, BenchStats *stats, int num_stats) {
    FILE *f = fopen(filename, "w");
    if (!f) { fprintf(stderr, "Error: cannot open %s for writing\n", filename); return; }

    fprintf(f, "version,mean_ms,min_ms,max_ms,stddev_ms,runs\n");
    for (int i = 0; i < num_stats; i++) {
        fprintf(f, "%s,%.6f,%.6f,%.6f,%.6f,%d\n",
                stats[i].label,
                bench_mean(&stats[i]),
                bench_min(&stats[i]),
                bench_max(&stats[i]),
                bench_stddev(&stats[i]),
                stats[i].count);
    }
    fclose(f);
    printf("Benchmark results exported to: %s\n", filename);
}

#endif /* TIMER_H */
