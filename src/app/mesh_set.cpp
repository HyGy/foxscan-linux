#include "app/mesh_set.h"

#include <algorithm>

namespace fox::app {

namespace {
size_t trianglesOf(const MeshObject& o) { return o.mesh ? o.mesh->triangles.size() : 0; }
}  // namespace

int MeshSet::add(std::shared_ptr<const fox::exp::TriMesh> mesh, std::string name, int stamp) {
  MeshObject o;
  o.id = nextId_++;
  o.name = name.empty() ? "Fusion_M_" + std::to_string(o.id) : std::move(name);
  o.colorIndex = 0;
  o.mesh = std::move(mesh);
  objects_.push_back(o);
  undo_.push_back(Op{true, o, objects_.size() - 1, stamp});
  redo_.clear();
  ++revision_;
  return o.id;
}

bool MeshSet::remove(int id, int stamp) {
  auto it = std::find_if(objects_.begin(), objects_.end(), [id](const MeshObject& o) { return o.id == id; });
  if (it == objects_.end()) return false;
  undo_.push_back(Op{false, *it, static_cast<size_t>(it - objects_.begin()), stamp});
  objects_.erase(it);
  redo_.clear();
  ++revision_;
  return true;
}

bool MeshSet::setVisible(int id, bool visible) {
  for (MeshObject& o : objects_)
    if (o.id == id) {
      if (o.visible != visible) {
        o.visible = visible;
        ++revision_;
      }
      return true;
    }
  return false;
}

bool MeshSet::rename(int id, const std::string& name) {
  if (name.empty()) return false;
  for (MeshObject& o : objects_)
    if (o.id == id) {
      if (o.name != name) {
        o.name = name;
        ++revision_;
      }
      return true;
    }
  return false;
}

bool MeshSet::setColorIndex(int id, int index) {
  for (MeshObject& o : objects_)
    if (o.id == id) {
      o.colorIndex = index;
      ++revision_;
      return true;
    }
  return false;
}

const MeshObject* MeshSet::find(int id) const {
  for (const MeshObject& o : objects_)
    if (o.id == id) return &o;
  return nullptr;
}

size_t MeshSet::visibleTriangles() const {
  size_t n = 0;
  for (const MeshObject& o : objects_)
    if (o.visible) n += trianglesOf(o);
  return n;
}

size_t MeshSet::totalTriangles() const {
  size_t n = 0;
  for (const MeshObject& o : objects_) n += trianglesOf(o);
  return n;
}

std::string MeshSet::undoLabel() const {
  if (undo_.empty()) return {};
  return undo_.back().added ? "studio.history.meshAdd" : "studio.history.meshDelete";
}

std::string MeshSet::redoLabel() const {
  if (redo_.empty()) return {};
  return redo_.back().added ? "studio.history.meshAdd" : "studio.history.meshDelete";
}

bool MeshSet::undo() {
  if (undo_.empty()) return false;
  Op op = std::move(undo_.back());
  undo_.pop_back();
  if (op.added) {
    auto it = std::find_if(objects_.begin(), objects_.end(), [&](const MeshObject& o) { return o.id == op.object.id; });
    if (it != objects_.end()) {
      op.object = *it;  // keep later renames / visibility for the redo
      objects_.erase(it);
    }
  } else {
    const size_t pos = std::min(op.position, objects_.size());
    objects_.insert(objects_.begin() + static_cast<std::ptrdiff_t>(pos), op.object);
  }
  redo_.push_back(std::move(op));
  ++revision_;
  return true;
}

bool MeshSet::redo() {
  if (redo_.empty()) return false;
  Op op = std::move(redo_.back());
  redo_.pop_back();
  if (op.added) {
    const size_t pos = std::min(op.position, objects_.size());
    objects_.insert(objects_.begin() + static_cast<std::ptrdiff_t>(pos), op.object);
  } else {
    auto it = std::find_if(objects_.begin(), objects_.end(), [&](const MeshObject& o) { return o.id == op.object.id; });
    if (it != objects_.end()) {
      op.object = *it;
      objects_.erase(it);
    }
  }
  undo_.push_back(std::move(op));
  ++revision_;
  return true;
}

void MeshSet::clearHistory() {
  undo_.clear();
  redo_.clear();
}

void MeshSet::clear() {
  objects_.clear();
  clearHistory();
  nextId_ = 1;
  ++revision_;
}

void MeshSet::load(std::vector<MeshObject> objects, int nextId) {
  objects_ = std::move(objects);
  clearHistory();
  int maxId = 0;
  for (const MeshObject& o : objects_) maxId = std::max(maxId, o.id);
  nextId_ = std::max(nextId, maxId + 1);
  ++revision_;
}

}  // namespace fox::app
