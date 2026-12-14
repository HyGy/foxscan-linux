// MainWindow: measure tool (two-point distance in mm, picked from the visible meshes or, without a mesh, from the point cloud).
#include <QAction>
#include <QShortcut>
#include <QToolButton>
#include <future>
#include <thread>

#include "main_window.h"
#include "overlays.h"

namespace fox::studio {

namespace pick = fox::app::pick;

void MainWindow::buildPickIndex() {
  for (const fox::app::MeshObject& o : meshes_.objects()) {
    if (!o.mesh) continue;
    auto it = pickMeshes_.find(o.id);
    if (it != pickMeshes_.end() && it->second.mesh == o.mesh) continue;
    // the hierarchy of a 400 000 triangle mesh takes a fraction of a second: built on a worker, never on the GUI thread
    auto prom = std::make_shared<std::promise<std::shared_ptr<pick::MeshBvh>>>();
    PickMesh pm;
    pm.mesh = o.mesh;
    pm.bvh = prom->get_future().share();
    pickMeshes_[o.id] = pm;
    std::thread([mesh = o.mesh, prom] {
      try {
        auto b = std::make_shared<pick::MeshBvh>();
        b->build(*mesh);
        prom->set_value(b);
      } catch (...) {
        prom->set_exception(std::current_exception());
      }
    }).detach();
  }
}

void MainWindow::setMeasureMode(bool on) {
  if (on && alignMode_) setAlignMode(false);
  measureMode_ = on;
  actMeasure_->setChecked(on);
  viewport_->setPickMode(on);
  if (on) {
    setSelectShape(0);
    viewport_->setCursor(Qt::CrossCursor);
    buildPickIndex();
  } else {
    cancelPending();
    if (shape_ == 0) viewport_->setCursor(Qt::ArrowCursor);
  }
  scheduleRefresh();
}

void MainWindow::cancelPending() {
  if (alignPending_) {
    cancelAlignPending();
    return;
  }
  if (!measurePending_) return;
  measurePending_ = false;
  escShortcut_->setEnabled(false);
  measureOverlay_->setPending(false, QVector3D());
  report(jm::log::Level::Info, "studio.info.measureCancelled");
}

bool MainWindow::pickAt(const QPointF& pos, Eigen::Vector3d* out, std::string* source) {
  fox::app::edit::ScreenView v;
  const QMatrix4x4 m = viewport_->viewProjection();
  for (int r = 0; r < 4; ++r)
    for (int c = 0; c < 4; ++c) v.viewProj(r, c) = double(m(r, c));
  v.width = std::max(1, viewport_->width());
  v.height = std::max(1, viewport_->height());
  bool building = false, found = false;
  double bestT = 1e300;
  pick::Ray ray;
  if (pick::pixelRay(v, pos.x(), pos.y(), &ray)) {
    for (const fox::app::MeshObject& o : meshes_.objects()) {
      if (!o.visible) continue;
      auto it = pickMeshes_.find(o.id);
      if (it == pickMeshes_.end()) continue;
      if (it->second.bvh.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
        building = true;
        continue;
      }
      try {
        pick::MeshHit h;
        if (it->second.bvh.get()->intersect(ray, &h) && h.t < bestT) {
          bestT = h.t;
          *out = h.point;
          found = true;
          *source = "mesh";
        }
      } catch (...) {
      }
    }
  }
  if (found) return true;
  if (building) {
    report(jm::log::Level::Info, "studio.info.pickBuilding");
    return false;
  }
  if (pickBase_ && !pickBase_->points.empty()) {
    pick::PointHit h;
    if (pick::pickPoint(pickBase_->points, v, pos.x(), pos.y(), 8.0, &h)) {
      *out = h.point;
      *source = "points";
      return true;
    }
  }
  return false;
}

void MainWindow::onViewportClick(const QPointF& pos) {
  if (planePicking_) {
    onPlanePick(pos);
    return;
  }
  if (alignMode_) {
    onAlignClick(pos);
    return;
  }
  if (!measureMode_) return;
  Eigen::Vector3d p;
  std::string src;
  if (!pickAt(pos, &p, &src)) {
    report(jm::log::Level::Info, "studio.info.pickMiss");
    return;
  }
  lastPickSource_ = src;
  if (!measurePending_) {
    measurePending_ = true;
    measureFirst_ = p;
    escShortcut_->setEnabled(true);
    measureOverlay_->setPending(true, QVector3D(float(p.x()), float(p.y()), float(p.z())));
    return;
  }
  measurePending_ = false;
  escShortcut_->setEnabled(false);
  measureOverlay_->setPending(false, QVector3D());
  pick::Measurement m;
  m.id = nextMeasureId_++;
  m.a = measureFirst_;
  m.b = p;
  measurements_.push_back(m);
  selectedMeasures_ = {m.id};
  selectedMeshes_.clear();
  const Eigen::Vector3d d = m.delta();
  auto f = [](double x) { return QString::number(x, 'f', 1).toStdString(); };
  report(jm::log::Level::Info, "studio.info.measured", {std::to_string(m.id), f(m.distanceMm()), f(d.x()), f(d.y()), f(d.z())});
  syncMeasureOverlay();
}

void MainWindow::syncMeasureOverlay(bool rebuildList) {
  QVector<MeasureOverlay::Item> items;
  for (const auto& m : measurements_) {
    MeasureOverlay::Item it;
    it.a = QVector3D(float(m.a.x()), float(m.a.y()), float(m.a.z()));
    it.b = QVector3D(float(m.b.x()), float(m.b.y()), float(m.b.z()));
    it.label = tr("studio.measure.label", {QString::number(m.distanceMm(), 'f', 1).toStdString()});
    it.selected = selectedMeasures_.count(m.id) > 0;
    items.push_back(it);
  }
  measureOverlay_->setItems(items);
  if (!rebuildList) return;
  seenListing_ = 0;
  scheduleRefresh();
}

void MainWindow::deleteSelectedMeasurements() {
  if (selectedMeasures_.empty()) return;
  const size_t before = measurements_.size();
  measurements_.erase(std::remove_if(measurements_.begin(), measurements_.end(), [&](const pick::Measurement& m) { return selectedMeasures_.count(m.id) > 0; }),
                      measurements_.end());
  selectedMeasures_.clear();
  report(jm::log::Level::Info, "studio.info.measureDeleted", {std::to_string(before - measurements_.size())});
  syncMeasureOverlay();
}

void MainWindow::clearMeasurements() {
  if (!measureOverlay_) return;
  measurements_.clear();
  selectedMeasures_.clear();
  measurePending_ = false;
  if (escShortcut_) escShortcut_->setEnabled(false);
  measureOverlay_->setPending(false, QVector3D());
  syncMeasureOverlay();
}

}  // namespace fox::studio
