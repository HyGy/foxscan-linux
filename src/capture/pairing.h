#pragma once
// Factory A/B frame pairing (JMDeviceCore SyncImagesThread): compare the queue heads by host timestamp.
#include <deque>

#include "capture/types.h"

namespace fox::capture {

enum class PairStep {
  NeedMore,  // a queue is empty: wait for more frames
  Paired,    // |tB - tA| <= window: both heads popped into `out`
  DroppedB,  // B head too old (delta <= -(window+1)): popped and discarded (factory "drop text")
  DroppedA,  // A head too old (delta >= window+1): popped and discarded (factory "drop code")
};

// delta = tB - tA in ms. Does one decision; call repeatedly until NeedMore. `deltaMs` (optional) receives the delta.
PairStep pairStep(std::deque<FramePtr>& a, std::deque<FramePtr>& b, int windowMs, FramePair* out,
                  int* deltaMs = nullptr);

}  // namespace fox::capture
