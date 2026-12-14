// Compiled with -mavx2 -mfma (see CMakeLists.txt); only reached after a run-time CPU feature check.
#include "fusion/match_kernel.h"

namespace fox::fusion {

DistanceKernel avx2DistanceKernel() { return &squaredDistances<Avx2Isa>; }

}  // namespace fox::fusion
