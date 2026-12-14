// Project save / load (task 15): a project is a folder with a JSON manifest (`project.json`, versioned), one binary file
// per scan with the frame data, and an optional merged-cloud cache. No GUI, no tracker: the plain ScanData of
// app/scan_data.h is written and read back. Loaded scans are closed scans (the factory tracker state cannot be
// restored: Fusion has no import of frames), they can be shown, aligned, edited and exported.
//
// All functions return a Status (never throw): `key` is an i18n key "project.error.*". Save is atomic (a temp folder is
// built next to the target and swapped in); a cancelled or failed save leaves an existing project untouched.
#pragma once
#include <string>
#include <vector>

#include "app/mesh_set.h"
#include "app/scan_data.h"
#include "export/mesh.h"

namespace fox::project {

using fox::exp::Progress;
using fox::exp::Status;

constexpr int kFormatVersion = 1;
constexpr const char* kManifestName = "project.json";
constexpr const char* kFolderExtension = ".foxproj";
constexpr const char* kCalibrationName = "calib.txt";

// Settings that were active when the project was saved (informative; the GUI may restore the mode).
struct ProjectSettings {
  std::string scanMode = "table";  // "table" | "hand"
  std::string calibrationFile;     // reference only (path as used); the calibration itself is `Project::calibrationText`
};

// Optional cache of the merged cloud of the visible scans. `signature` is signature(scans) of the data it was built
// from; a loaded cache is only fresh when it equals signature() of the loaded scans.
struct MergedCache {
  fox::exp::PointSet cloud;
  double voxelMm = 0;
  std::string signature;
};

struct Project {
  std::string name;  // display name; empty = the folder name
  ProjectSettings settings;
  std::vector<fox::app::ScanData> scans;
  int nextScanId = 1;  // ids are never reused; at least max(scan id) + 1 after load
  // Mesh objects (A3): optional and additive. The manifest gets "meshes" / "nextMeshId" only when there are meshes, files go to
  // meshes/mesh_<id>.ply; a project without them (all older projects) loads with an empty list. A damaged mesh file does not
  // fail the load (the mesh can be made again from the scans): it is skipped and named in `meshWarnings`.
  std::vector<fox::app::MeshObject> meshes;
  int nextMeshId = 1;
  std::vector<std::string> meshWarnings;  // load only: relative file names of skipped meshes
  // Copy of the calibration used for the scans (written as `calib.txt` in the project folder, same text as the factory
  // JMStudio project's calib.txt). Optional and additive: manifest key "calibration" {file, sn, bytes, crc32}; old
  // projects have none. A missing or damaged calib.txt never fails the load: `calibrationText` stays empty and the
  // problem is named in `calibrationWarning` (load only).
  std::string calibrationText;
  std::string calibrationSn;       // device SN of that calibration (footer DevID), informative
  std::string calibrationWarning;  // load only: "calib.txt" when the file was listed but unusable
  bool hasCache = false;
  MergedCache cache;
  bool cacheFresh = false;  // load only: the cache matches the scans
};

// CRC32 over ids, names, visibility, transforms, frame counts and poses (not the cloud data): changes whenever an edit
// would invalidate a merged cache.
std::string signature(const std::vector<fox::app::ScanData>& scans);

// True if `dir` contains a project manifest.
bool isProject(const std::string& dir);

// Writes the project to the folder `dir` (created or atomically replaced). Progress stages "project.stage.*".
Status save(const std::string& dir, const Project& p, const Progress& progress = {});

// Reads a project. On success `out` is replaced; on failure it is left empty. Older versions are migrated in memory
// (the files are never rewritten by a load).
Status load(const std::string& dir, Project& out, const Progress& progress = {});

// Migration hook: upgrades manifest JSON text from its own version to kFormatVersion, one step at a time. Returns the
// original version in `fromVersion`. Errors: not JSON / no version ("project.error.manifest"), newer than supported
// ("project.error.newer").
Status migrateManifest(const std::string& jsonIn, std::string& jsonOut, int* fromVersion = nullptr);

}  // namespace fox::project
