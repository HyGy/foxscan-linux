// Mesh objects of a session (task 18, phase A3): triangle meshes made by the Fusion step (or loaded from a project) live next
// to the scans, they never replace scan data. Plain data + a small undo history for add / delete; GUI thread only (the
// meshes themselves are immutable and shared, so an undo costs nothing).
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "export/mesh.h"

namespace fox::app {

struct MeshObject {
  int id = 0;                 // unique in the session, never reused
  std::string name;           // e.g. "Fusion_M_3"
  bool visible = true;
  int colorIndex = 0;         // palette index of the swatch (the viewport's colour mode may override it)
  std::shared_ptr<const fox::exp::TriMesh> mesh;
};

class MeshSet {
 public:
  // Adds a mesh; an empty name becomes "Fusion_M_<id>". Returns the id. `stamp` is the caller's edit-history depth at that
  // moment (see undoStamp()). Clears the redo list.
  int add(std::shared_ptr<const fox::exp::TriMesh> mesh, std::string name = {}, int stamp = 0);
  // Deletes a mesh (undoable). False if unknown.
  bool remove(int id, int stamp = 0);
  bool setVisible(int id, bool visible);  // not part of the history (like the eye of a scan)
  bool rename(int id, const std::string& name);
  bool setColorIndex(int id, int index);

  const std::vector<MeshObject>& objects() const { return objects_; }
  const MeshObject* find(int id) const;
  size_t visibleTriangles() const;  // real triangle count of the visible meshes
  size_t totalTriangles() const;
  int nextId() const { return nextId_; }
  // Changes whenever anything that is saved (objects, names, visibility, colours) changes; undo / redo change it too.
  uint64_t revision() const { return revision_; }

  // Undo / redo of add and delete. The history is shared with other edit histories by stamps: every operation stores the stamp
  // the caller gave it (the depth of the scan edit history), the caller undoes the mesh operation when undoStamp() >= its own
  // depth (the mesh operation is the newest one) and redoes it when redoStamp() == its depth.
  bool canUndo() const { return !undo_.empty(); }
  bool canRedo() const { return !redo_.empty(); }
  int undoStamp() const { return undo_.empty() ? -1 : undo_.back().stamp; }
  int redoStamp() const { return redo_.empty() ? -1 : redo_.back().stamp; }
  std::string undoLabel() const;  // i18n key of the operation that undo() would revert
  std::string redoLabel() const;
  bool undo();
  bool redo();
  void clearHistory();

  void clear();  // new project: no objects, ids restart
  // Replaces everything (project load). `nextId` is raised to max(id) + 1.
  void load(std::vector<MeshObject> objects, int nextId);

 private:
  struct Op {
    bool added = false;  // true: the mesh was added (undo removes it), false: it was deleted (undo restores it)
    MeshObject object;
    size_t position = 0;
    int stamp = 0;
  };
  std::vector<MeshObject> objects_;
  std::vector<Op> undo_, redo_;
  int nextId_ = 1;
  uint64_t revision_ = 1;
};

}  // namespace fox::app
