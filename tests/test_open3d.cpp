#include <gtest/gtest.h>

#include <open3d/Open3D.h>
#include <open3d/core/CUDAUtils.h>

namespace o3c = open3d::core;

TEST(Open3D, Version) { EXPECT_EQ(std::string(OPEN3D_VERSION), "0.20.0"); }

TEST(Open3D, CpuTensorSum) {
  o3c::Tensor t = o3c::Tensor::Ones({4, 5}, o3c::Float32, o3c::Device("CPU:0"));
  EXPECT_FLOAT_EQ(t.Sum({0, 1}).Item<float>(), 20.0f);
}

// CUDA is an optional acceleration (the client must also run without NVIDIA), so these tests skip without a device.
TEST(Open3D, CudaDeviceCount) {
  if (!o3c::cuda::IsAvailable()) GTEST_SKIP() << "no CUDA device (optional)";
  EXPECT_GE(o3c::cuda::DeviceCount(), 1);
}

TEST(Open3D, CudaTensorOnDevice0) {
  if (!o3c::cuda::IsAvailable()) GTEST_SKIP() << "no CUDA device (optional)";
  const o3c::Device dev("CUDA:0");
  o3c::Tensor t = o3c::Tensor::Ones({1024, 4}, o3c::Float32, dev);
  EXPECT_EQ(t.GetDevice(), dev);
  EXPECT_FLOAT_EQ(t.Sum({0, 1}).To(o3c::Device("CPU:0")).Item<float>(), 4096.0f);
}
