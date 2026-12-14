// Translates engine snapshots (ModelSnapshot / PreviewFrame) into viewport layers. Factory live view: every recent tracked
// frame is its own point set, the newest one bright green, larger and always on top; the merged base batch is re-uploaded
// only when its version changes.
#pragma once
#include <QMatrix4x4>
#include <map>
#include <set>

#include "app/engine.h"
#include "viewport.h"

namespace fox::studio {

// Viewport colouring: the camera-B values of the points ("texture") or one colour per scan, the swatch of the scan list
// ("scan", as the factory; the swatch colour is modulated by the point's grey value to keep the surface readable).
enum class ColorMode { Texture, Scan };

class SceneSync {
 public:
  // Returns the number of points shown from the snapshot (for the Vertex counter). Changing `mode` re-uploads the layers.
  size_t applyModel(Viewport& vp, const fox::app::ModelSnapshot& m, bool scanning, bool colour, ColorMode mode = ColorMode::Texture);
  void showPreviewFrame(Viewport& vp, const fox::app::PreviewFrame& f);
  void removePreviewFrame(Viewport& vp);
  void reset(Viewport& vp);
  // Point size factor and colour brightness of the texture / uniform colours; the caller resets the scene after a change.
  void setPointStyle(float scale, float brightness) {
    pointScale_ = scale;
    brightness_ = brightness;
  }

  static QMatrix4x4 toQt(const Eigen::Matrix4d& m);

 private:
  struct Shown { bool newest = false; };
  std::map<int, Shown> frames_;
  uint64_t baseShown_ = 0;
  bool haveBase_ = false;
  ColorMode shownMode_ = ColorMode::Texture;
  float pointScale_ = 1.0f, brightness_ = 0.85f;
};

// Display point sizes (factory 2.0 / 2.2) scaled to pixels.
constexpr float kPointScale = 1.6f;

}  // namespace fox::studio
