# Apple Silicon GEMM Micro-Kernel 

A bare-metal, high-performance General Matrix Multiplication (GEMM) micro-kernel engineered specifically for the Apple Silicon (M-series) AArch64 architecture. 

Written in C++ as a standalone hardware research proof of concept, this kernel achieves a **~471x speedup** over standard scalar matrix multiplication by aggressively utilizing ARM NEON intrinsics, cache-aware memory packing, and Apple's Grand Central Dispatch (GCD).

## The Optimization Journey (Phases of Development)

This kernel was developed iteratively, systematically targeting and eliminating specific hardware bottlenecks on an Apple M3 Pro. Below is the raw terminal history of the development phases:

### Phase 1: Double Memory Packing & Cache Saturation

Initial implementation using 128-bit NEON registers and a 4x4 micro-kernel. To prevent L2 cache thrashing at massive scales, I implemented in-register transposition to pack Matrix A sequentially, alongside Matrix B. While overhead negated gains at `512x512`, scaling up to `4096x4096` (exceeding the L2 cache) proved the architecture's stability, pushing the speedup to **45x** while the scalar baseline collapsed.

```text
Benchmarking Matrix Size: 4096x4096x4096...
Math Check (C[0]): Scalar = 1029.04 | NEON = 1029.04
--------------------------------------------------
Scalar Time: 195102 ms
NEON Time:   4314.35 ms
Speedup:     45.2216x faster!

```

### Phase 2: ALU Saturation (8x4 Loop Unrolling)

The 4x4 kernel left the majority of the 32 NEON registers idle. By manually unrolling the loop to an 8x4 tile, I saturated 17 vector registers per clock cycle, doubling the arithmetic throughput.

```text
Benchmarking Matrix Size: 4096x4096x4096...
Math Check (C[0]): Scalar = 1029.04 | NEON = 1029.04
--------------------------------------------------
Scalar Time: 194633 ms
NEON Time:   2197.16 ms
Speedup:     88.5842x faster!

```

### Phase 3: Hardware Concurrency (Grand Central Dispatch)

With the single-core ALU entirely maxed out, I wrapped the macro-kernel in Apple's Grand Central Dispatch (`dispatch_apply`). This perfectly load-balanced the independent 8x4 blocks across all 12 CPU cores, effectively crushing a 3.2-minute computation down to less than half a second.

```text
Benchmarking Matrix Size: 4096x4096x4096...
Math Check (C[0]): Scalar = 1029.04 | NEON = 1029.04
--------------------------------------------------
Scalar Time: 196743 ms
NEON Time:   417.486 ms
Speedup:     471.256x faster!

```

## Architectural Summary

To bypass the compiler and push the hardware directly to its physical limits, this pipeline utilizes:

1. **Amdahl's Law Mitigation (Zero-Padding):** A fully parallelized, SIMD-accelerated padding function aligns matrix dimensions to $8 \times 4$ boundaries instantly.
2. **L1 Cache Saturation:** Cache-thrashing is eliminated by transposing and sequentially packing Matrix A and Matrix B prior to execution.
3. **ALU Register Blocking:** The $8 \times 4$ unrolled micro-kernel maximizes Fused Multiply-Accumulate (FMA) throughput per clock cycle.
4. **Hardware Concurrency:** GCD seamlessly distributes the macro-blocks across all available Performance and Efficiency cores with zero OS thread-locking overhead.

## How to Run

This is a standalone proof of concept. It leverages Clang's native block support for GCD.

```bash
# Compile with heavy optimizations targeting the Apple M-series architecture
clang++ -O3 -mcpu=apple-m3 -std=c++17 apple_silicon_gemm.cpp -o apple_silicon_gemm

# Run the benchmark
./apple_silicon_gemm

```
