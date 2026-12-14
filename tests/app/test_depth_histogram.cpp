#include <gtest/gtest.h>

#include <limits>

#include "app/depth_histogram.h"

using fox::app::depthHistogram;

TEST(DepthHistogram, BinsByDepthAndIgnoresOutOfRange) {
  std::vector<Eigen::Vector3f> p = {{0, 0, 250.f}, {0, 0, 260.f}, {0, 0, 305.f}, {0, 0, 399.f}, {0, 0, 400.f},
                                    {0, 0, 249.9f}, {0, 0, 400.1f}, {0, 0, std::numeric_limits<float>::quiet_NaN()}};
  const auto h = depthHistogram(p, 250, 400, 15);  // 10 mm bins
  ASSERT_EQ(h.bins.size(), 15u);
  EXPECT_EQ(h.bins[0], 1);   // 250 only; 260 is bin 1
  EXPECT_EQ(h.bins[1], 1);
  EXPECT_EQ(h.counted, 5);
}

TEST(DepthHistogram, ExactBoundariesAndMax) {
  std::vector<Eigen::Vector3f> p = {{0, 0, 250.f}, {0, 0, 260.f}, {0, 0, 261.f}, {0, 0, 400.f}};
  const auto h = depthHistogram(p, 250, 400, 15);
  EXPECT_EQ(h.bins[0], 1);
  EXPECT_EQ(h.bins[1], 2);
  EXPECT_EQ(h.bins[14], 1);  // z == zMax is in the last bin
  EXPECT_EQ(h.maxCount, 2);
}

TEST(DepthHistogram, DegenerateInputs) {
  EXPECT_TRUE(depthHistogram({}, 250, 400, 0).bins.empty());
  EXPECT_TRUE(depthHistogram({}, 400, 250, 10).bins.empty());
  const auto h = depthHistogram({}, 250, 400, 10);
  EXPECT_EQ(h.bins.size(), 10u);
  EXPECT_EQ(h.maxCount, 0);
}
