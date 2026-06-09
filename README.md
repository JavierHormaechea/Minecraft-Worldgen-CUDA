# Minecraft WorldGen CUDA — Optimización de Generación de Terreno

## INF351 — Computación de Alto Desempeño
**Profesor**: Álvaro Salinas

## Descripción

Este proyecto reimplementa el pipeline de generación de terreno de Minecraft 1.21.11 en C/CUDA,
comparando una versión secuencial de CPU con 3 versiones optimizadas de GPU.

### Pipeline de generación (basado en código fuente decompilado)

```
Seed → Perlin Noise (multi-octava) → BlendedNoise (3 campos) 
     → Función de Densidad 3D → Interpolación Trilineal → Bloques
```

### Versiones implementadas

| Versión | Descripción | Optimizaciones |
|---------|-------------|----------------|
| CPU     | Secuencial, baseline | Ninguna (referencia) |
| CUDA V1 | Paralelización básica | 1 thread/punto, datos en global memory |
| CUDA V2 | Shared + Constant memory | Tablas de permutación en shared memory, parámetros en constant memory, tiling por columna, loop unrolling |
| CUDA V3 | Streams + Unified Memory | CUDA Streams para multi-chunk concurrente, Unified Memory con prefetch, batch processing |

## Compilación

### Solo CPU (sin CUDA)
```bash
make cpu
```

### Con CUDA
```bash
make cuda
```

Si necesitas especificar la arquitectura de tu GPU:
```bash
# Editar NVCCFLAGS en el Makefile, por ejemplo:
# NVCCFLAGS += -arch=sm_86  # para RTX 30xx
make cuda
```

## Ejecución

### Ejecución rápida (CPU, 1 chunk)
```bash
make run
```

### Benchmark con CUDA (todas las versiones, 1 chunk)
```bash
make run-cuda
```

### Benchmark completo (1x1 a 16x16 chunks)
```bash
make benchmark
```

### Opciones de línea de comandos
```bash
./worldgen_cuda --seed 12345 --chunks 4x4 --runs 10 --version all --verify --output output
```

| Opción | Descripción | Default |
|--------|-------------|---------|
| `--seed N` | Semilla del mundo | 12345 |
| `--chunks NxM` | Grid de chunks a generar | 1x1 |
| `--version name` | cpu, v1, v2, v3, all | all |
| `--runs N` | Iteraciones de benchmark | 5 |
| `--verify` | Verificar GPU vs CPU | disabled |
| `--output dir` | Directorio de salida | output |

## Salidas

- **Heightmaps PPM**: Imágenes de mapa de alturas con colores por bioma
- **Benchmark CSV**: Tiempos de ejecución (mean, min, max, stddev)
- **Terminal**: Resumen con speedups relativos

## Estructura del proyecto

```
src/
├── common/
│   ├── noise.h          # Estructuras de ruido (ImprovedNoise, PerlinNoise, BlendedNoise)
│   ├── noise_tables.h   # Gradientes 3D, smoothstep, lerp3
│   ├── chunk.h          # Chunk, DensityGrid, Heightmap
│   └── timer.h          # Medición de tiempo CPU/GPU
├── cpu/
│   └── worldgen_cpu.c   # Versión secuencial
├── cuda_v1/
│   └── worldgen_v1.cu   # CUDA básico
├── cuda_v2/
│   └── worldgen_v2.cu   # Shared memory + constant memory
├── cuda_v3/
│   └── worldgen_v3.cu   # Streams + Unified Memory
└── main.c               # Programa principal + benchmark
```

## Referencias

- Código fuente decompilado de Minecraft 1.21.11 (en directorio padre)
- Archivos clave: `NoiseBasedChunkGenerator.java`, `NoiseChunk.java`, `ImprovedNoise.java`, `BlendedNoise.java`
