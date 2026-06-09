# Makefile for Minecraft WorldGen CUDA Benchmark
#
# Targets:
#   make cpu       - Build CPU-only version
#   make cuda      - Build full version with CUDA support
#   make all       - Build both versions
#   make clean     - Remove build artifacts
#   make run       - Run CPU benchmark (1x1)
#   make run-cuda  - Run full benchmark with CUDA (4x4)
#   make benchmark - Run comprehensive benchmark suite

# Compilers
CC       = gcc
NVCC     = nvcc

# Flags
CFLAGS   = -O2 -Wall -Wextra -I src
LDFLAGS  = -lm

NVCCFLAGS = -O2 -I src -DUSE_CUDA
# Uncomment for specific GPU architecture:
# NVCCFLAGS += -arch=sm_75  # Turing (RTX 20xx)
# NVCCFLAGS += -arch=sm_86  # Ampere (RTX 30xx)
# NVCCFLAGS += -arch=sm_89  # Ada Lovelace (RTX 40xx)

# Output
BIN_CPU  = worldgen_cpu
BIN_CUDA = worldgen_cuda

# Source files
CPU_SRC  = src/main.c
V1_SRC   = src/cuda_v1/worldgen_v1.cu
V2_SRC   = src/cuda_v2/worldgen_v2.cu
V3_SRC   = src/cuda_v3/worldgen_v3.cu

# Output directory
OUTPUT   = output

.PHONY: all cpu cuda clean run run-cuda benchmark help

help:
	@echo "=== Minecraft WorldGen CUDA Benchmark ==="
	@echo ""
	@echo "Build targets:"
	@echo "  make cpu        Build CPU-only version"
	@echo "  make cuda       Build with CUDA support"
	@echo "  make all        Build both versions"
	@echo "  make clean      Remove build artifacts"
	@echo ""
	@echo "Run targets:"
	@echo "  make run        Run CPU benchmark (1x1 chunk)"
	@echo "  make run-cuda   Run full benchmark (1x1 chunk)"
	@echo "  make benchmark  Comprehensive benchmark suite"
	@echo ""
	@echo "Options (via environment):"
	@echo "  SEED=12345      World seed"
	@echo "  CHUNKS=4x4      Chunk grid dimensions"
	@echo "  RUNS=5          Number of benchmark iterations"

# ===== Build targets =====

cpu: $(OUTPUT) $(BIN_CPU)

$(BIN_CPU): $(CPU_SRC) src/cpu/worldgen_cpu.c src/common/*.h
	$(CC) $(CFLAGS) -o $@ $(CPU_SRC) $(LDFLAGS)

cuda: $(OUTPUT) $(BIN_CUDA)

$(BIN_CUDA): $(CPU_SRC) $(V1_SRC) $(V2_SRC) $(V3_SRC) src/common/*.h
	$(NVCC) $(NVCCFLAGS) -o $@ $(CPU_SRC) $(V1_SRC) $(V2_SRC) $(V3_SRC) $(LDFLAGS)

all: cpu cuda

$(OUTPUT):
	mkdir -p $(OUTPUT)

clean:
	rm -f $(BIN_CPU) $(BIN_CUDA)
	rm -f $(OUTPUT)/*.ppm $(OUTPUT)/*.csv

# ===== Run targets =====

SEED   ?= 12345
CHUNKS ?= 1x1
RUNS   ?= 5

run: cpu
	./$(BIN_CPU) --seed $(SEED) --chunks $(CHUNKS) --runs $(RUNS) --version cpu --output $(OUTPUT)

run-cuda: cuda
	./$(BIN_CUDA) --seed $(SEED) --chunks $(CHUNKS) --runs $(RUNS) --version all --verify --output $(OUTPUT)

# ===== Benchmark suite =====

benchmark: cuda
	@echo "===== Running Benchmark Suite ====="
	@echo ""
	@echo "--- 1x1 chunks ---"
	./$(BIN_CUDA) --seed $(SEED) --chunks 1x1 --runs 10 --version all --verify --output $(OUTPUT)
	@echo ""
	@echo "--- 2x2 chunks ---"
	./$(BIN_CUDA) --seed $(SEED) --chunks 2x2 --runs 10 --version all --output $(OUTPUT)
	@echo ""
	@echo "--- 4x4 chunks ---"
	./$(BIN_CUDA) --seed $(SEED) --chunks 4x4 --runs 5 --version all --output $(OUTPUT)
	@echo ""
	@echo "--- 8x8 chunks ---"
	./$(BIN_CUDA) --seed $(SEED) --chunks 8x8 --runs 3 --version all --output $(OUTPUT)
	@echo ""
	@echo "--- 16x16 chunks ---"
	./$(BIN_CUDA) --seed $(SEED) --chunks 16x16 --runs 2 --version all --output $(OUTPUT)
	@echo ""
	@echo "===== Benchmark Complete ====="
	@echo "Results in: $(OUTPUT)/"
