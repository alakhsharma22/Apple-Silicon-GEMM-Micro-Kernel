//
//  neon_gemm_double_packed_full_potential.cpp
//  ARM_NEON_Learning
//
//  Created by Alakh Sharma on 15/03/26.
//

#include <iostream>
#include <vector>
#include <chrono>
#include <random>
#include <arm_neon.h>

using namespace std;

inline void transpose_4x4_neon(float32x4_t& r0, float32x4_t& r1, float32x4_t& r2, float32x4_t& r3) {
    float32x4_t t0 = vtrn1q_f32(r0, r1);
    float32x4_t t2 = vtrn1q_f32(r2, r3);
    float32x4_t t1 = vtrn2q_f32(r0, r1);
    float32x4_t t3 = vtrn2q_f32(r2, r3);

    float64x2_t d0 = vreinterpretq_f64_f32(t0);
    float64x2_t d1 = vreinterpretq_f64_f32(t1);
    float64x2_t d2 = vreinterpretq_f64_f32(t2);
    float64x2_t d3 = vreinterpretq_f64_f32(t3);

    r0 = vreinterpretq_f32_f64(vtrn1q_f64(d0, d2));
    r1 = vreinterpretq_f32_f64(vtrn1q_f64(d1, d3));
    r2 = vreinterpretq_f32_f64(vtrn2q_f64(d0, d2));
    r3 = vreinterpretq_f32_f64(vtrn2q_f64(d1, d3));
}

// Pack A: Transposes 8x4 blocks into sequential 8-element columns
void pack_A_neon_8x4(const float* A, float* packed_A, int M, int K) {
    int index = 0;
    for (int i = 0; i < M; i += 8) {
        for (int p = 0; p < K; p += 4) {
            float32x4_t r0 = vld1q_f32(&A[(i + 0) * K + p]);
            float32x4_t r1 = vld1q_f32(&A[(i + 1) * K + p]);
            float32x4_t r2 = vld1q_f32(&A[(i + 2) * K + p]);
            float32x4_t r3 = vld1q_f32(&A[(i + 3) * K + p]);
            transpose_4x4_neon(r0, r1, r2, r3);
            
            float32x4_t r4 = vld1q_f32(&A[(i + 4) * K + p]);
            float32x4_t r5 = vld1q_f32(&A[(i + 5) * K + p]);
            float32x4_t r6 = vld1q_f32(&A[(i + 6) * K + p]);
            float32x4_t r7 = vld1q_f32(&A[(i + 7) * K + p]);
            transpose_4x4_neon(r4, r5, r6, r7);

            vst1q_f32(&packed_A[index], r0);
            vst1q_f32(&packed_A[index + 4], r4);
            index += 8;

            vst1q_f32(&packed_A[index], r1);
            vst1q_f32(&packed_A[index + 4], r5);
            index += 8;

            vst1q_f32(&packed_A[index], r2);
            vst1q_f32(&packed_A[index + 4], r6);
            index += 8;

            vst1q_f32(&packed_A[index], r3);
            vst1q_f32(&packed_A[index + 4], r7);
            index += 8;
        }
    }
}

// Pack B remains the same (1x4 sequential rows)
void pack_B_neon(const float* B, float* packed_B, int K, int N) {
    int index = 0;
    for (int j = 0; j < N; j += 4) {
        for (int p = 0; p < K; ++p) {
            float32x4_t b_row = vld1q_f32(&B[p * N + j]);
            vst1q_f32(&packed_B[index], b_row);
            index += 4;
        }
    }
}

inline void matmul_8x4_micro_kernel(const float* packed_A_ptr, const float* packed_B_ptr, float* C, int K, int ldc) {
    float32x4_t c0 = vdupq_n_f32(0.0f);
    float32x4_t c1 = vdupq_n_f32(0.0f);
    float32x4_t c2 = vdupq_n_f32(0.0f);
    float32x4_t c3 = vdupq_n_f32(0.0f);
    float32x4_t c4 = vdupq_n_f32(0.0f);
    float32x4_t c5 = vdupq_n_f32(0.0f);
    float32x4_t c6 = vdupq_n_f32(0.0f);
    float32x4_t c7 = vdupq_n_f32(0.0f);

    for (int p = 0; p < K; ++p) {
        float32x4_t b_row = vld1q_f32(packed_B_ptr);
        packed_B_ptr += 4;

        float32x4_t a0 = vdupq_n_f32(packed_A_ptr[0]);
        float32x4_t a1 = vdupq_n_f32(packed_A_ptr[1]);
        float32x4_t a2 = vdupq_n_f32(packed_A_ptr[2]);
        float32x4_t a3 = vdupq_n_f32(packed_A_ptr[3]);
        float32x4_t a4 = vdupq_n_f32(packed_A_ptr[4]);
        float32x4_t a5 = vdupq_n_f32(packed_A_ptr[5]);
        float32x4_t a6 = vdupq_n_f32(packed_A_ptr[6]);
        float32x4_t a7 = vdupq_n_f32(packed_A_ptr[7]);
        packed_A_ptr += 8;

        c0 = vmlaq_f32(c0, a0, b_row);
        c1 = vmlaq_f32(c1, a1, b_row);
        c2 = vmlaq_f32(c2, a2, b_row);
        c3 = vmlaq_f32(c3, a3, b_row);
        c4 = vmlaq_f32(c4, a4, b_row);
        c5 = vmlaq_f32(c5, a5, b_row);
        c6 = vmlaq_f32(c6, a6, b_row);
        c7 = vmlaq_f32(c7, a7, b_row);
    }

    vst1q_f32(&C[0 * ldc], c0);
    vst1q_f32(&C[1 * ldc], c1);
    vst1q_f32(&C[2 * ldc], c2);
    vst1q_f32(&C[3 * ldc], c3);
    vst1q_f32(&C[4 * ldc], c4);
    vst1q_f32(&C[5 * ldc], c5);
    vst1q_f32(&C[6 * ldc], c6);
    vst1q_f32(&C[7 * ldc], c7);
}

void matmul_neon_8x4(const vector<float>& A, const vector<float>& B, vector<float>& C, int M, int N, int K) {
    vector<float> packed_A(M * K, 0.0f);
    vector<float> packed_B(K * N, 0.0f);
    
    pack_A_neon_8x4(A.data(), packed_A.data(), M, K);
    pack_B_neon(B.data(), packed_B.data(), K, N);

    for (int i = 0; i < M; i += 8) {
        for (int j = 0; j < N; j += 4) {
            const float* A_slice_packed = &packed_A[i * K];
            const float* B_slice_packed = &packed_B[j * K];
            float* C_slice = &C[i * N + j];
            
            matmul_8x4_micro_kernel(A_slice_packed, B_slice_packed, C_slice, K, N);
        }
    }
}

void matmul_scalar(const vector<float>& A, const vector<float>& B, vector<float>& C, int M, int N, int K) {
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            float sum = 0.0f;
            for (int p = 0; p < K; ++p) {
                sum += A[i * K + p] * B[p * N + j];
            }
            C[i * N + j] = sum;
        }
    }
}

// From Gemini :

int main() {
    int M = 4096;
    int K = 4096;
    int N = 4096;

    vector<float> A(M * K);
    vector<float> B(K * N);
    vector<float> C_scalar(M * N, 0.0f);
    vector<float> C_neon(M * N, 0.0f);

    mt19937 gen(42);
    uniform_real_distribution<float> dist(0.0f, 1.0f);
    for (auto& val : A) val = dist(gen);
    for (auto& val : B) val = dist(gen);

    cout << "Benchmarking Matrix Size: " << M << "x" << N << "x" << K << "...\n\n";

    // Run Scalar
    auto start_scalar = chrono::high_resolution_clock::now();
    matmul_scalar(A, B, C_scalar, M, N, K);
    auto end_scalar = chrono::high_resolution_clock::now();
    chrono::duration<double, milli> scalar_ms = end_scalar - start_scalar;

    // Run 8x4 NEON
    auto start_neon = chrono::high_resolution_clock::now();
    matmul_neon_8x4(A, B, C_neon, M, N, K);
    auto end_neon = chrono::high_resolution_clock::now();
    chrono::duration<double, milli> neon_ms = end_neon - start_neon;

    // Output Results
    cout << "Math Check (C[0]): Scalar = " << C_scalar[0] << " | NEON = " << C_neon[0] << "\n";
    cout << "--------------------------------------------------\n";
    cout << "Scalar Time: " << scalar_ms.count() << " ms\n";
    cout << "NEON Time:   " << neon_ms.count() << " ms\n";
    cout << "Speedup:     " << scalar_ms.count() / neon_ms.count() << "x faster!\n";

    return 0;
}
