// File writers and readers (binary PLY, binary STL, OBJ, ASC). Coordinates are written as given (millimetres).
// All functions return a Status (never throw). Writers can be cancelled through the progress callback; a
// cancelled write removes the partial file.
//
// Coordinate frame: the scanner/world frame of the fusion module (right-handed, the frame of camera A of the first
// tracked frame, mm); the exports do not re-orient anything.
#pragma once
#include <string>

#include "export/mesh.h"

namespace fox::exp {

enum class Format { Ply, Stl, Obj, Asc };

// Lower-case extension -> format ("ply", "stl", "obj", "asc"; leading dot allowed). Returns false if unknown.
bool formatFromExtension(const std::string& ext, Format& out);

// PLY: binary little endian, float32 x y z [nx ny nz] (+ faces as uchar-counted int lists).
Status writePly(const std::string& path, const PointSet& pts, const Progress& progress = {});
Status writePly(const std::string& path, const TriMesh& mesh, const Progress& progress = {});
// STL: binary, float32 millimetres, per-facet normals from the triangle winding.
Status writeStl(const std::string& path, const TriMesh& mesh, const Progress& progress = {});
// OBJ: "v", "vn" (if present) and "f a//a b//b c//c" (or "f a b c" without normals), 1-based.
Status writeObj(const std::string& path, const TriMesh& mesh, const Progress& progress = {});
// ASC: text, one point per line "x y z" or "x y z nx ny nz".
Status writeAsc(const std::string& path, const PointSet& pts, const Progress& progress = {});

// Writes the mesh in the format given by the path extension (ply/stl/obj). A point cloud goes to ply/asc.
Status writeMesh(const std::string& path, const TriMesh& mesh, const Progress& progress = {});
Status writeCloud(const std::string& path, const PointSet& pts, const Progress& progress = {});

// Readers. PLY: binary little endian or ascii, float/double x y z [nx ny nz], other vertex properties are skipped;
// faces (if any) go to `mesh` when it is not null.
Status readPly(const std::string& path, PointSet* pts, TriMesh* mesh = nullptr);
Status readStl(const std::string& path, TriMesh& mesh);  // binary STL; identical vertices are merged
Status readObj(const std::string& path, TriMesh& mesh);  // v / vn / f (triangles; quads are split)
Status readAsc(const std::string& path, PointSet& pts);

}  // namespace fox::exp
