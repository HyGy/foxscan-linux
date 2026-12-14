#include "capture/pairing.h"

namespace fox::capture {

PairStep pairStep(std::deque<FramePtr>& a, std::deque<FramePtr>& b, int windowMs, FramePair* out, int* deltaMs) {
  if (a.empty() || b.empty()) return PairStep::NeedMore;
  const int delta = static_cast<int>(b.front()->host_ms - a.front()->host_ms);
  if (deltaMs) *deltaMs = delta;
  if (delta <= -(windowMs + 1)) {
    b.pop_front();
    return PairStep::DroppedB;
  }
  if (delta >= windowMs + 1) {
    a.pop_front();
    return PairStep::DroppedA;
  }
  if (out) {
    out->a = std::move(a.front());
    out->b = std::move(b.front());
  }
  a.pop_front();
  b.pop_front();
  return PairStep::Paired;
}

}  // namespace fox::capture
