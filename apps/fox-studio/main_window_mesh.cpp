// MainWindow: mesh objects (Fusion step of the Process panel, viewport sync, display modes, delete / undo, export of an object).
#include <QAction>
#include <QCheckBox>
#include <QFileDialog>
#include <QPushButton>
#include <QToolButton>
#include <algorithm>
#include <chrono>
#include <filesystem>

#include "app/export_task.h"
#include "export/io.h"
#include "main_window.h"
#include "theme.h"

using fox::app::Action;
using fox::app::TaskOutcome;
namespace fs = std::filesystem;

namespace fox::studio {

QColor MainWindow::meshColor(int index) const {
  return index == 1 ? QColor(0xc4, 0xc4, 0xc4) : QColor(0x0a, 0x7f, 0xc0);  // factory blue, neutral grey
}

int MainWindow::engineUndoDepth() const { return editInfo_ ? static_cast<int>(editInfo_->undoLabels.size()) : 0; }

// The newest of the two histories is undone first: a mesh operation is the newest when its stamp (the depth of the scan edit
// history when it was made) is at least the current depth.
bool MainWindow::meshUndoFirst() const {
  if (!meshes_.canUndo()) return false;
  const bool engine = editInfo_ && !editInfo_->undoLabels.empty();
  return !engine || meshes_.undoStamp() >= engineUndoDepth();
}

bool MainWindow::meshRedoFirst() const {
  if (!meshes_.canRedo()) return false;
  const bool engine = editInfo_ && !editInfo_->redoLabels.empty();
  return !engine || meshes_.redoStamp() == engineUndoDepth();
}

void MainWindow::undoMeshOp() {
  if (!meshes_.undo()) return;
  report(jm::log::Level::Info, "studio.info.meshUndone");
  syncMeshes();
}

void MainWindow::redoMeshOp() {
  if (!meshes_.redo()) return;
  report(jm::log::Level::Info, "studio.info.meshRedone");
  syncMeshes();
}

// Mirrors the mesh set into the viewport (uploads new meshes once, toggles visibility / colour, drops deleted ones) and refreshes
// the list. Cheap when nothing changed.
void MainWindow::syncMeshes() {
  if (meshes_.revision() == meshSyncedRev_) return;
  meshSyncedRev_ = meshes_.revision();
  for (auto it = meshShown_.begin(); it != meshShown_.end();) {
    if (!meshes_.find(it->first)) {
      viewport_->removeMesh("mesh_" + QString::number(it->first));
      pickMeshes_.erase(it->first);
      it = meshShown_.erase(it);
    } else {
      ++it;
    }
  }
  bool added = false;
  for (const fox::app::MeshObject& o : meshes_.objects()) {
    const QString key = "mesh_" + QString::number(o.id);
    auto it = meshShown_.find(o.id);
    if (it == meshShown_.end() || it->second.mesh != o.mesh) {
      if (!o.mesh) continue;
      const fox::exp::TriMesh& m = *o.mesh;
      std::vector<MeshVertex> verts(m.vertices.size());
      const bool hasN = m.normals.size() == m.vertices.size();
      for (size_t i = 0; i < verts.size(); ++i) {
        verts[i] = MeshVertex{m.vertices[i].x(), m.vertices[i].y(), m.vertices[i].z(), hasN ? m.normals[i].x() : 0.f, hasN ? m.normals[i].y() : 0.f,
                              hasN ? m.normals[i].z() : 1.f};
      }
      std::vector<uint32_t> idx(m.triangles.size() * 3);
      for (size_t i = 0; i < m.triangles.size(); ++i)
        for (int k = 0; k < 3; ++k) idx[3 * i + k] = static_cast<uint32_t>(m.triangles[i][k]);
      viewport_->setMesh(key, std::move(verts), std::move(idx), meshColor(o.colorIndex), o.visible);
      meshShown_[o.id] = MeshShown{o.mesh, o.visible, o.colorIndex};
      added = true;
    } else {
      if (it->second.visible != o.visible) {
        viewport_->setMeshVisible(key, o.visible);
        it->second.visible = o.visible;
      }
      if (it->second.colorIndex != o.colorIndex) {
        viewport_->setMeshColor(key, meshColor(o.colorIndex));
        it->second.colorIndex = o.colorIndex;
      }
    }
  }
  if (added) {
    if (measureMode_) buildPickIndex();
    if (!cameraPlaced_ || meshes_.objects().size() == 1) fitView();
  }
  seenListing_ = 0;  // the list is rebuilt
  scheduleRefresh();
}

void MainWindow::setMeshDisplay(MeshDisplay m) {
  viewport_->setMeshDisplay(m);
  actMeshSolid_->setChecked(m == MeshDisplay::Solid);
  actMeshWire_->setChecked(m == MeshDisplay::Wire);
  actMeshSolidWire_->setChecked(m == MeshDisplay::SolidWire);
  actMeshPoints_->setChecked(m == MeshDisplay::Points);
}

void MainWindow::setMeshColour(int index) {
  meshColorDefault_ = index;
  actMeshBlue_->setChecked(index == 0);
  actMeshGrey_->setChecked(index == 1);
  for (const auto& o : meshes_.objects()) meshes_.setColorIndex(o.id, index);
  syncMeshes();
}

void MainWindow::deleteSelectedMeshes() {
  if (selectedMeshes_.empty()) return;
  const std::set<int> ids = selectedMeshes_;
  selectedMeshes_.clear();
  int n = 0;
  for (int id : ids) n += meshes_.remove(id, engineUndoDepth()) ? 1 : 0;
  if (n) report(jm::log::Level::Info, "studio.info.meshDeleted", {std::to_string(n)});
  syncMeshes();
}

void MainWindow::exportMeshObject() {
  if (selectedMeshes_.size() != 1) return;
  const int id = *selectedMeshes_.begin();
  const fox::app::MeshObject* o = meshes_.find(id);
  if (!o) return;
  const QString start = QString::fromStdString((fs::path(settings_.scan.exportDir) / (o->name + ".ply")).string());
  QString filter;
  QString path = QFileDialog::getSaveFileName(this, tr("studio.export.meshDialog"), start, "PLY (*.ply);;STL (*.stl);;OBJ (*.obj)", &filter);
  if (path.isEmpty()) return;
  if (fs::path(path.toStdString()).extension().empty()) path += filter.startsWith("STL") ? ".stl" : filter.startsWith("OBJ") ? ".obj" : ".ply";
  exportMeshTo(id, path.toStdString());
}

void MainWindow::exportMeshTo(int id, const std::string& path) {
  const fox::app::MeshObject* o = meshes_.find(id);
  if (!o || !o->mesh) return;
  const auto ok = session_.apply(Action::Export);
  if (!ok) {
    report(jm::log::Level::Warn, ok.errorKey);
    return;
  }
  auto mesh = o->mesh;
  startTask("app.task.export",
            [mesh, path](fox::app::TaskContext& ctx) -> TaskOutcome {
              ctx.progress(0.0, "export.stage.write");
              const fox::exp::Status st = fox::exp::writeMesh(path, *mesh, [&ctx](double f, const char* stage) {
                ctx.progress(f, stage ? stage : "");
                return !ctx.cancelled();
              });
              if (st.ok) return TaskOutcome::success();
              return st.cancelled ? TaskOutcome::cancel() : TaskOutcome::error(st.key, st.args);
            },
            [this, path](const TaskOutcome& oc) {
              session_.onExportFinished();
              if (oc.ok) report(jm::log::Level::Info, "app.info.exported", {path});
              else reportOutcome(oc);
            });
}

}  // namespace fox::studio
