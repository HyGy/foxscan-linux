// Squared-distance kernel of the descriptor matcher (features.cpp), written as plain loops the compiler vectorises. It is
// instantiated twice with different tags: for the baseline instruction set (features.cpp) and for AVX2 + FMA
// (match_kernel_avx2.cpp, compiled with -mavx2 -mfma and only called after a run-time CPU check). Distinct tags give distinct
// symbols, so the two code generations never meet at link time.
#pragma once

namespace fox::fusion {

struct GenericIsa {};
struct Avx2Isa {};

// D(i, j) = na[i] + nb[j] - 2 * sum_c A(i, c) * Bt(c, j); A is n x dims (row-major), Bt is dims x m (row-major).
template <class Isa>
void squaredDistances(const float* A, int n, const float* Bt, int m, int dims, const float* na, const float* nb, float* D) {
  for (int i = 0; i < n; ++i) {
    float* d = D + static_cast<long>(i) * m;
    for (int j = 0; j < m; ++j) d[j] = na[i] + nb[j];
    for (int c = 0; c < dims; ++c) {
      const float f = -2.0f * A[static_cast<long>(i) * dims + c];
      const float* bt = Bt + static_cast<long>(c) * m;
      for (int j = 0; j < m; ++j) d[j] += f * bt[j];
    }
  }
}

// AVX2 + FMA build of the kernel (nullptr when the compiler cannot build it).
using DistanceKernel = void (*)(const float*, int, const float*, int, int, const float*, const float*, float*);
DistanceKernel avx2DistanceKernel();

}  // namespace fox::fusion
