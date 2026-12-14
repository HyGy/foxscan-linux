// Application glue for the alignment of several scans (task 14): parameters scaled to the object, the report of one
// alignment run, parsing of typed marker pairs. The engine runs the tasks (ScanEngine::alignToReference / alignByMarkers).
#pragma once
#include <string>
#include <vector>

#include "align/align.h"

namespace fox::app {

// Factory parameters (voxel 10 mm, delta 5 mm) suit large objects; a small object needs finer values. voxel =
// clamp(bounding-box diagonal of `reference` / 24, 1.5, 10) mm, delta = voxel / 2, RANSAC distance = 1.5 voxel.
// Measured on three table scans of the 3D-printed frog (diagonal 79 mm, docs/tasks/14-multi-scan-align.md): the former
// diagonal / 12 = 6.6 mm put the scans together wrongly; 4 / 3.95 / 3.3 mm gave the same correct result, 3.3 the lowest RMS.
fox::align::AlignParams alignParamsFor(const fox::exp::PointSet& reference);

// Outcome per scan of one automatic alignment run.
struct AlignItem {
  int scanId = -1;
  bool aligned = false;
  fox::exp::Status status;  // the reason when not aligned (align.error.* key)
  double overlap = 0;       // fraction (0..1) of the smaller scan within delta/2 of the other
  double rmse = 0;          // mm
  int parent = -1;          // scan id it was registered against
};

struct AlignReport {
  int reference = -1;
  std::vector<AlignItem> items;  // the targets, in request order
  double rmsAllEdges = 0;        // mm
  double voxel = 0, delta = 0;   // the parameters used
  int alignedCount() const {
    int n = 0;
    for (const auto& i : items) n += i.aligned ? 1 : 0;
    return n;
  }
};

struct ManualAlignReport {
  double pairRms = 0, pairRmsAfterIcp = 0;  // mm
  bool icpUsed = false;
};

// Text -> marker pairs. One pair per line: "sx sy sz dx dy dz" (numbers separated by blanks, commas or semicolons;
// empty lines and lines starting with '#' are ignored). Error: key "app.align.parseError" {line number}.
fox::exp::Status parseMarkerPairs(const std::string& text, std::vector<fox::align::MarkerPair>* out);
std::string formatMarkerPairs(const std::vector<fox::align::MarkerPair>& pairs);

}  // namespace fox::app
