#include "studio_scene.h"

#include <algorithm>

#include "app/live_view.h"
#include "theme.h"

namespace fox::studio {

namespace {
// Swatch colour shaded by the grey value of the point (0.7 .. 1.0).
GlVertex scanVertex(const Eigen::Vector3f& p, const std::vector<cv::Vec3b>& cols, size_t i, const QColor& c) {
  double luma = 0.8;
  if (i < cols.size()) luma = (0.114 * cols[i][0] + 0.587 * cols[i][1] + 0.299 * cols[i][2]) / 255.0;
  const double k = 0.7 + 0.3 * std::clamp(luma, 0.0, 1.0);
  return GlVertex{p.x(), p.y(), p.z(), static_cast<unsigned char>(c.red() * k), static_cast<unsigned char>(c.green() * k),
                  static_cast<unsigned char>(c.blue() * k), 255};
}

GlVertex vertex(const Eigen::Vector3f& p, const std::vector<cv::Vec3b>& cols, size_t i, bool colour, float k) {
  GlVertex v{p.x(), p.y(), p.z(), 0, 118, 170, 255};
  if (colour && i < cols.size()) {
    v.r = cols[i][2];
    v.g = cols[i][1];
    v.b = cols[i][0];
  } else {
    v.r = fox::app::kUniformFrameColor.r;
    v.g = fox::app::kUniformFrameColor.g;
    v.b = fox::app::kUniformFrameColor.b;
  }
  v.r = static_cast<unsigned char>(v.r * k);
  v.g = static_cast<unsigned char>(v.g * k);
  v.b = static_cast<unsigned char>(v.b * k);
  return v;
}
}  // namespace

QMatrix4x4 SceneSync::toQt(const Eigen::Matrix4d& m) {
  QMatrix4x4 q;
  for (int r = 0; r < 4; ++r)
    for (int c = 0; c < 4; ++c) q(r, c) = static_cast<float>(m(r, c));
  return q;
}

size_t SceneSync::applyModel(Viewport& vp, const fox::app::ModelSnapshot& m, bool scanning, bool colour, ColorMode mode) {
  size_t shown = 0;
  if (mode != shownMode_) {  // every layer is rebuilt with the other colours
    for (const auto& kv : frames_) vp.removeLayer("lf_" + QString::number(kv.first));
    frames_.clear();
    haveBase_ = false;
    shownMode_ = mode;
  }
  const uint64_t ver = m.base ? m.base->version : 0;
  if (!m.base || m.base->points.empty()) {
    if (haveBase_) vp.removeLayer("base");
    haveBase_ = false;
    baseShown_ = 0;
  } else if (!haveBase_ || ver != baseShown_) {
    std::vector<GlVertex> v;
    v.reserve(m.base->points.size());
    if (mode == ColorMode::Scan) {
      for (const auto& r : m.base->ranges) {
        const QColor c = scanSwatch(r.scanId);
        for (size_t i = r.begin; i < r.end && i < m.base->points.size(); ++i) v.push_back(scanVertex(m.base->points[i], m.base->colors, i, c));
      }
    } else {
      for (size_t i = 0; i < m.base->points.size(); ++i) v.push_back(vertex(m.base->points[i], m.base->colors, i, colour, brightness_));
    }
    vp.setLayer("base", std::move(v), fox::app::kOldFramePointSize * pointScale_);
    haveBase_ = true;
    baseShown_ = ver;
  }
  if (m.base) shown += m.base->points.size();

  std::set<int> now;
  for (const auto& f : m.recent) now.insert(f->index);
  for (auto it = frames_.begin(); it != frames_.end();) {
    if (!now.count(it->first)) {
      vp.removeLayer("lf_" + QString::number(it->first));
      it = frames_.erase(it);
    } else {
      ++it;
    }
  }
  const int newest = scanning && !m.recent.empty() ? m.recent.back()->index : -1;
  const QMatrix4x4 model = toQt(m.recentTransform);
  for (const auto& f : m.recent) {
    shown += f->points.size();
    const bool isNewest = f->index == newest;
    auto it = frames_.find(f->index);
    if (it != frames_.end() && it->second.newest == isNewest) continue;
    std::vector<GlVertex> v;
    v.reserve(f->points.size());
    for (size_t i = 0; i < f->points.size(); ++i) {
      GlVertex g = mode == ColorMode::Scan ? scanVertex(f->points[i], f->colors, i, scanSwatch(m.openScanId)) : vertex(f->points[i], f->colors, i, colour, brightness_);
      if (isNewest) {
        g.r = fox::app::kNewestFrameColor.r;
        g.g = fox::app::kNewestFrameColor.g;
        g.b = fox::app::kNewestFrameColor.b;
      }
      v.push_back(g);
    }
    const float size = (isNewest ? fox::app::kNewestFramePointSize : fox::app::kOldFramePointSize) * pointScale_;
    vp.setLayer("lf_" + QString::number(f->index), std::move(v), size, model, isNewest);
    frames_[f->index] = Shown{isNewest};
  }
  return shown;
}

void SceneSync::showPreviewFrame(Viewport& vp, const fox::app::PreviewFrame& f) {
  std::vector<GlVertex> v;
  v.reserve(f.points.size());
  for (size_t i = 0; i < f.points.size(); ++i) v.push_back(vertex(f.points[i], f.colors, i, true, brightness_));
  vp.setLayer("preview", std::move(v), fox::app::kOldFramePointSize * pointScale_);
}

void SceneSync::removePreviewFrame(Viewport& vp) {
  if (vp.hasLayer("preview")) vp.removeLayer("preview");
}

void SceneSync::reset(Viewport& vp) {
  vp.clearLayers();
  frames_.clear();
  baseShown_ = 0;
  haveBase_ = false;
}

}  // namespace fox::studio
