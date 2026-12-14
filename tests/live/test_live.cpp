#include <gtest/gtest.h>

#include <thread>

#include "pipeline.h"

using namespace fox::live;

TEST(DropQueue, FifoWithoutOverflow) {
  DropQueue<int> q(3);
  EXPECT_FALSE(q.push(1));
  EXPECT_FALSE(q.push(2));
  EXPECT_EQ(*q.pop(), 1);
  EXPECT_EQ(*q.pop(), 2);
  EXPECT_EQ(q.drops(), 0u);
}

TEST(DropQueue, DropsOldestAndCounts) {
  DropQueue<int> q(2);
  q.push(1);
  q.push(2);
  EXPECT_TRUE(q.push(3));
  EXPECT_TRUE(q.push(4));
  EXPECT_EQ(q.drops(), 2u);
  EXPECT_EQ(q.pushed(), 4u);
  EXPECT_EQ(*q.pop(), 3);
  EXPECT_EQ(*q.pop(), 4);
}

TEST(DropQueue, CloseDrainsThenEnds) {
  DropQueue<int> q(4);
  q.push(7);
  q.close();
  EXPECT_FALSE(q.push(8));  // ignored after close
  EXPECT_EQ(*q.pop(), 7);
  EXPECT_FALSE(q.pop().has_value());
}

TEST(DropQueue, CapacityZeroBecomesOne) {
  DropQueue<int> q(0);
  q.push(1);
  q.push(2);
  EXPECT_EQ(q.size(), 1u);
  EXPECT_EQ(*q.pop(), 2);
}

TEST(DropQueue, ConsumerWakesOnPushAndClose) {
  DropQueue<int> q(2);
  int sum = 0;
  std::thread c([&] { while (auto v = q.pop()) sum += *v; });
  q.push(5);
  q.push(6);
  q.close();
  c.join();
  EXPECT_LE(sum, 11);
  EXPECT_EQ(q.pushed(), 2u);
}

TEST(DropQueue, SlowConsumerAccountsForEveryItem) {
  DropQueue<int> q(2);
  uint64_t consumed = 0;
  std::thread c([&] {
    while (q.pop()) {
      ++consumed;
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
  });
  for (int i = 0; i < 100; ++i) q.push(i);
  q.close();
  c.join();
  EXPECT_EQ(consumed + q.drops(), 100u);
  EXPECT_GT(q.drops(), 0u);
}

TEST(Stats, Percentiles) {
  std::vector<double> v{10, 20, 30, 40, 50};
  EXPECT_DOUBLE_EQ(percentile(v, 0), 10);
  EXPECT_DOUBLE_EQ(percentile(v, 50), 30);
  EXPECT_DOUBLE_EQ(percentile(v, 100), 50);
  EXPECT_DOUBLE_EQ(percentile(v, 25), 20);
  EXPECT_DOUBLE_EQ(percentile(v, 95), 48);
  EXPECT_DOUBLE_EQ(percentile({}, 50), 0);
  EXPECT_DOUBLE_EQ(percentile({4}, 95), 4);
}

TEST(Stats, SummarizeUnsorted) {
  const SeriesSummary s = summarize({5, 1, 9, 3});
  EXPECT_EQ(s.n, 4u);
  EXPECT_DOUBLE_EQ(s.min, 1);
  EXPECT_DOUBLE_EQ(s.max, 9);
  EXPECT_DOUBLE_EQ(s.mean, 4.5);
  EXPECT_DOUBLE_EQ(s.p50, 4);
  EXPECT_EQ(summarize({}).n, 0u);
}

TEST(Stats, DecodeStatsAndRate) {
  DecodeStats d;
  d.add(0, 5.0, 400);
  d.add(2, 4.0, 0);
  EXPECT_EQ(d.ok, 1u);
  EXPECT_EQ(d.failed, 1u);
  EXPECT_EQ(d.points.size(), 2u);
  EXPECT_DOUBLE_EQ(rateHz(11, 1.0), 10.0);
  EXPECT_DOUBLE_EQ(rateHz(1, 1.0), 0.0);
  EXPECT_DOUBLE_EQ(rateHz(5, 0.0), 0.0);
}
