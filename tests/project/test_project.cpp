#include <gtest/gtest.h>

#include <filesystem>
#include <functional>
#include <fstream>
#include <random>
#include <sstream>

#include <nlohmann/json.hpp>

#include "project/project.h"

namespace fs = std::filesystem;
using namespace fox::project;
using fox::app::ScanData;
using fox::app::ScanFrame;

namespace {

fs::path tmpDir(const std::string& name) {
  fs::path p = fs::path(JM_TEST_TMP_DIR) / name;
  std::error_code ec;
  fs::remove_all(p, ec);
  fs::create_directories(p);
  return p;
}

Eigen::Matrix4d randomPose(std::mt19937& rng) {
  std::uniform_real_distribution<double> u(-1, 1);
  Eigen::Matrix4d m = Eigen::Matrix4d::Identity();
  const Eigen::Quaterniond q(u(rng) + 2, u(rng), u(rng), u(rng));
  m.topLeftCorner<3, 3>() = q.normalized().toRotationMatrix();
  m.topRightCorner<3, 1>() = Eigen::Vector3d(u(rng), u(rng), u(rng)) * 300.0;
  return m;
}

Project sample(int scans = 3, int frames = 4) {
  std::mt19937 rng(7);
  std::uniform_real_distribution<float> u(-100.f, 100.f);
  Project p;
  p.name = "Test \xC3\xA1rv\xC3\xADzt\xC5\xB1r\xC5\x91";  // non-ASCII name
  p.settings.scanMode = "hand";
  p.settings.calibrationFile = "/some/where/calib.json";
  int id = 1;
  for (int s = 0; s < scans; ++s) {
    ScanData sd;
    sd.id = id;
    id += 2;  // gaps in the ids
    sd.name = s == 1 ? "" : "scan " + std::to_string(s);
    sd.visible = s != 1;
    sd.transform = randomPose(rng);
    for (int f = 0; f < frames; ++f) {
      ScanFrame fr;
      fr.pairId = 100 * s + f;
      fr.keyframe = f % 2 == 0;
      fr.pose = randomPose(rng);
      const int n = f == 3 ? 0 : 50 + 7 * f;  // an empty frame as well
      for (int i = 0; i < n; ++i) {
        fr.points.emplace_back(u(rng), u(rng), u(rng));
        fr.normals.emplace_back(0.f, 0.f, 1.f);
        fr.colors.emplace_back(uint8_t(i), uint8_t(2 * i), uint8_t(3 * i));
      }
      sd.frames.push_back(std::move(fr));
    }
    p.scans.push_back(std::move(sd));
  }
  p.nextScanId = 9;
  return p;
}

void expectEqual(const Project& a, const Project& b) {
  EXPECT_EQ(a.name, b.name);
  EXPECT_EQ(a.settings.scanMode, b.settings.scanMode);
  EXPECT_EQ(a.settings.calibrationFile, b.settings.calibrationFile);
  EXPECT_EQ(a.nextScanId, b.nextScanId);
  ASSERT_EQ(a.scans.size(), b.scans.size());
  for (size_t i = 0; i < a.scans.size(); ++i) {
    const ScanData &x = a.scans[i], &y = b.scans[i];
    EXPECT_EQ(x.id, y.id);
    EXPECT_EQ(x.name, y.name);
    EXPECT_EQ(x.visible, y.visible);
    EXPECT_TRUE(x.transform == y.transform);  // exact
    ASSERT_EQ(x.frames.size(), y.frames.size());
    for (size_t k = 0; k < x.frames.size(); ++k) {
      const ScanFrame &f = x.frames[k], &g = y.frames[k];
      EXPECT_EQ(f.pairId, g.pairId);
      EXPECT_EQ(f.keyframe, g.keyframe);
      EXPECT_TRUE(f.pose == g.pose);
      EXPECT_TRUE(f.points == g.points);
      EXPECT_TRUE(f.normals == g.normals);
      EXPECT_TRUE(f.colors == g.colors);
    }
  }
}

std::string slurp(const fs::path& p) {
  std::ifstream f(p, std::ios::binary);
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}
void spit(const fs::path& p, const std::string& s) {
  std::ofstream f(p, std::ios::binary | std::ios::trunc);
  f << s;
}

}  // namespace

TEST(Project, RoundTrip) {
  const fs::path d = tmpDir("roundtrip") / "p.foxproj";
  const Project p = sample();
  std::vector<double> fractions;
  ASSERT_TRUE(save(d.string(), p, [&](double f, const char*) {
    fractions.push_back(f);
    return true;
  }));
  EXPECT_FALSE(fractions.empty());
  EXPECT_NEAR(fractions.back(), 1.0, 1e-9);
  EXPECT_TRUE(isProject(d.string()));
  Project q;
  const Status st = load(d.string(), q);
  ASSERT_TRUE(st) << st.key;
  expectEqual(p, q);
  EXPECT_FALSE(q.hasCache);
  // no temporary folders left behind
  int entries = 0;
  for (const auto& e : fs::directory_iterator(d.parent_path())) {
    (void)e;
    ++entries;
  }
  EXPECT_EQ(entries, 1);
}

TEST(Project, EmptyProjectAndNameFallback) {
  const fs::path d = tmpDir("empty") / "my scan.foxproj";
  Project p;
  p.settings.scanMode = "table";
  ASSERT_TRUE(save(d.string(), p));
  Project q;
  ASSERT_TRUE(load(d.string(), q));
  EXPECT_TRUE(q.scans.empty());
  EXPECT_EQ(q.name, "my scan");  // folder name without extension
  EXPECT_EQ(q.nextScanId, 1);
}

TEST(Project, MergedCacheFreshness) {
  const fs::path d = tmpDir("cache") / "p.foxproj";
  Project p = sample(2, 2);
  p.hasCache = true;
  p.cache.voxelMm = 1.5;
  p.cache.signature = signature(p.scans);
  p.cache.cloud.points = {{1, 2, 3}, {4, 5, 6}};
  p.cache.cloud.normals = {{0, 0, 1}, {0, 1, 0}};
  ASSERT_TRUE(save(d.string(), p));
  Project q;
  ASSERT_TRUE(load(d.string(), q));
  ASSERT_TRUE(q.hasCache);
  EXPECT_TRUE(q.cacheFresh);
  EXPECT_EQ(q.cache.cloud.points.size(), 2u);
  EXPECT_FLOAT_EQ(q.cache.cloud.points[1].z(), 6.f);
  EXPECT_DOUBLE_EQ(q.cache.voxelMm, 1.5);
  // a changed transform makes the cache stale, a changed signature is detected
  const std::string s0 = signature(p.scans);
  p.scans[0].transform(0, 3) += 1.0;
  EXPECT_NE(signature(p.scans), s0);
  p.scans[0].transform(0, 3) -= 1.0;
  p.scans[1].visible = !p.scans[1].visible;
  EXPECT_NE(signature(p.scans), s0);
  // damaged cache: dropped, load still succeeds
  spit(d / "cache" / "merged.ply", "garbage");
  Project r;
  ASSERT_TRUE(load(d.string(), r));
  EXPECT_FALSE(r.hasCache);
  EXPECT_EQ(r.scans.size(), 2u);
}

TEST(Project, OverwriteReplacesAtomically) {
  const fs::path d = tmpDir("overwrite") / "p.foxproj";
  ASSERT_TRUE(save(d.string(), sample(2, 2)));
  Project b = sample(3, 3);
  b.name = "second";
  ASSERT_TRUE(save(d.string(), b));
  Project q;
  ASSERT_TRUE(load(d.string(), q));
  expectEqual(b, q);
  for (const auto& e : fs::directory_iterator(d.parent_path())) EXPECT_EQ(e.path(), d);
}

TEST(Project, CancelledSaveLeavesExistingProjectIntact) {
  const fs::path d = tmpDir("cancel") / "p.foxproj";
  const Project a = sample(2, 2);
  ASSERT_TRUE(save(d.string(), a));
  int calls = 0;
  const Status st = save(d.string(), sample(3, 3), [&](double, const char*) { return ++calls < 3; });
  EXPECT_FALSE(st);
  EXPECT_TRUE(st.cancelled);
  Project q;
  ASSERT_TRUE(load(d.string(), q));
  expectEqual(a, q);
  for (const auto& e : fs::directory_iterator(d.parent_path())) EXPECT_EQ(e.path(), d);  // no temp folder
  // cancel for a new project: nothing is created
  const fs::path d2 = d.parent_path() / "new.foxproj";
  EXPECT_TRUE(save(d2.string(), a, [](double, const char*) { return false; }).cancelled);
  EXPECT_FALSE(fs::exists(d2));
}

TEST(Project, RefusesToOverwriteForeignFolder) {
  const fs::path d = tmpDir("foreign") / "docs";
  fs::create_directories(d);
  spit(d / "important.txt", "keep me");
  const Status st = save(d.string(), sample(1, 1));
  EXPECT_FALSE(st);
  EXPECT_EQ(st.key, "project.error.notProject");
  EXPECT_EQ(slurp(d / "important.txt"), "keep me");
  // an empty existing folder is fine
  const fs::path e = d.parent_path() / "emptydir";
  fs::create_directories(e);
  EXPECT_TRUE(save(e.string(), sample(1, 1)));
  // a regular file is refused
  spit(d.parent_path() / "file", "x");
  EXPECT_FALSE(save((d.parent_path() / "file").string(), sample(1, 1)));
}

TEST(Project, InvalidDataIsRejectedBeforeWriting) {
  const fs::path d = tmpDir("invalid") / "p.foxproj";
  Project p = sample(2, 1);
  p.scans[1].id = p.scans[0].id;
  EXPECT_EQ(save(d.string(), p).key, "project.error.invalid");
  p = sample(1, 1);
  p.scans[0].frames[0].normals.pop_back();
  EXPECT_EQ(save(d.string(), p).key, "project.error.invalid");
  p = sample(1, 1);
  p.scans[0].transform(0, 0) = std::nan("");
  EXPECT_EQ(save(d.string(), p).key, "project.error.invalid");
  EXPECT_FALSE(fs::exists(d));
}

TEST(Project, MigrationIdentityForCurrentVersion) {
  const fs::path d = tmpDir("mig1") / "p.foxproj";
  ASSERT_TRUE(save(d.string(), sample(2, 2)));
  const std::string text = slurp(d / kManifestName);
  std::string out;
  int from = -1;
  ASSERT_TRUE(migrateManifest(text, out, &from));
  EXPECT_EQ(from, kFormatVersion);
  EXPECT_EQ(nlohmann::json::parse(text), nlohmann::json::parse(out));
}

// Synthetic version-0 manifest: "matrix" instead of "transform", no "nextScanId". The data file is a v1 file written
// by save(), the manifest is rewritten into the old shape.
TEST(Project, MigrationFromSyntheticVersion0) {
  const fs::path d = tmpDir("mig0") / "p.foxproj";
  const Project p = sample(2, 2);
  ASSERT_TRUE(save(d.string(), p));
  nlohmann::json j = nlohmann::json::parse(slurp(d / kManifestName));
  j["version"] = 0;
  j.erase("nextScanId");
  for (auto& s : j["scans"]) {
    s["matrix"] = s["transform"];
    s.erase("transform");
  }
  spit(d / kManifestName, j.dump());
  Project q;
  const Status st = load(d.string(), q);
  ASSERT_TRUE(st) << st.key;
  ASSERT_EQ(q.scans.size(), 2u);
  EXPECT_TRUE(q.scans[0].transform == p.scans[0].transform);
  EXPECT_TRUE(q.scans[1].transform == p.scans[1].transform);
  EXPECT_EQ(q.nextScanId, p.scans.back().id + 1);
  EXPECT_EQ(q.scans[1].frames.size(), 2u);
  // the load did not rewrite the files
  EXPECT_EQ(nlohmann::json::parse(slurp(d / kManifestName))["version"], 0);
}

TEST(Project, NewerVersionGivesClearError) {
  const fs::path d = tmpDir("newer") / "p.foxproj";
  ASSERT_TRUE(save(d.string(), sample(1, 1)));
  nlohmann::json j = nlohmann::json::parse(slurp(d / kManifestName));
  j["version"] = kFormatVersion + 1;
  spit(d / kManifestName, j.dump());
  Project q;
  const Status st = load(d.string(), q);
  EXPECT_FALSE(st);
  EXPECT_EQ(st.key, "project.error.newer");
  ASSERT_EQ(st.args.size(), 2u);
  EXPECT_EQ(st.args[0], std::to_string(kFormatVersion + 1));
  EXPECT_TRUE(q.scans.empty());
}

TEST(Project, CorruptedFilesFailCleanly) {
  const fs::path base = tmpDir("corrupt");
  const fs::path good = base / "good.foxproj";
  ASSERT_TRUE(save(good.string(), sample(2, 3)));
  const std::string manifest = slurp(good / kManifestName);
  const std::string data = slurp(good / "scans" / "scan_1.bin");
  ASSERT_GT(data.size(), 100u);

  auto fresh = [&](const char* name) {
    const fs::path d = base / name;
    fs::remove_all(d);
    fs::copy(good, d, fs::copy_options::recursive);
    return d;
  };
  auto expectFail = [&](const fs::path& d, const char* what) {
    Project q;
    const Status st = load(d.string(), q);
    EXPECT_FALSE(st) << what;
    EXPECT_FALSE(st.key.empty()) << what;
    EXPECT_TRUE(q.scans.empty()) << what;
  };

  {  // truncated data file
    const fs::path d = fresh("trunc");
    spit(d / "scans" / "scan_1.bin", data.substr(0, data.size() / 2));
    expectFail(d, "truncated data");
  }
  {  // one flipped byte
    const fs::path d = fresh("flip");
    std::string x = data;
    x[x.size() / 2] ^= 0x40;
    spit(d / "scans" / "scan_1.bin", x);
    expectFail(d, "flipped byte");
  }
  {  // missing data file
    const fs::path d = fresh("missing");
    fs::remove(d / "scans" / "scan_3.bin");
    expectFail(d, "missing data");
  }
  {  // empty data file
    const fs::path d = fresh("emptyfile");
    spit(d / "scans" / "scan_1.bin", "");
    expectFail(d, "empty data");
  }
  for (const size_t cut : {size_t(0), size_t(1), manifest.size() / 3, manifest.size() - 2}) {  // truncated manifest
    const fs::path d = fresh("tm");
    spit(d / kManifestName, manifest.substr(0, cut));
    expectFail(d, "truncated manifest");
  }
  {  // not JSON
    const fs::path d = fresh("garbage");
    spit(d / kManifestName, "\x01\x02 not json");
    expectFail(d, "garbage manifest");
  }
  // field-level damage that a CRC cannot catch: the manifest itself is edited
  const std::vector<std::pair<const char*, std::function<void(nlohmann::json&)>>> edits = {
      {"no scans", [](nlohmann::json& j) { j.erase("scans"); }},
      {"scans not list", [](nlohmann::json& j) { j["scans"] = 5; }},
      {"huge point count", [](nlohmann::json& j) { j["scans"][0]["frames"][0]["points"] = 4000000000ll; }},
      {"negative count", [](nlohmann::json& j) { j["scans"][0]["frames"][0]["points"] = -3; }},
      {"bad offset", [](nlohmann::json& j) { j["scans"][0]["frames"][1]["offset"] = 3; }},
      {"short pose", [](nlohmann::json& j) { j["scans"][0]["frames"][0]["pose"] = nlohmann::json::array({1, 2}); }},
      {"bad transform type", [](nlohmann::json& j) { j["scans"][0]["transform"] = "x"; }},
      {"wrong crc", [](nlohmann::json& j) { j["scans"][0]["file"]["crc32"] = "00000000"; }},
      {"path escape", [](nlohmann::json& j) { j["scans"][0]["file"]["path"] = "../x.bin"; }},
      {"duplicate id", [](nlohmann::json& j) { j["scans"][1]["id"] = j["scans"][0]["id"]; }},
      {"wrong format", [](nlohmann::json& j) { j["format"] = "other"; }},
      {"no version", [](nlohmann::json& j) { j.erase("version"); }},
  };
  int n = 0;
  for (const auto& [what, fn] : edits) {
    const fs::path d = fresh(("edit" + std::to_string(n++)).c_str());
    nlohmann::json j = nlohmann::json::parse(manifest);
    fn(j);
    spit(d / kManifestName, j.dump());
    expectFail(d, what);
  }
  // not a project at all
  expectFail(base.string(), "folder without manifest");
  expectFail((base / "nope").string(), "missing folder");
}

TEST(Project, CancelledLoad) {
  const fs::path d = tmpDir("loadcancel") / "p.foxproj";
  ASSERT_TRUE(save(d.string(), sample(2, 3)));
  Project q;
  const Status st = load(d.string(), q, [](double f, const char*) { return f < 0.1; });
  EXPECT_TRUE(st.cancelled);
  EXPECT_TRUE(q.scans.empty());
}

// ---- mesh objects (task 18, A3): additive manifest keys, old projects and projects without meshes still load

namespace {
std::shared_ptr<const fox::exp::TriMesh> tetra(float s) {
  auto m = std::make_shared<fox::exp::TriMesh>();
  m->vertices = {{0, 0, 0}, {s, 0, 0}, {0, s, 0}, {0, 0, s}};
  m->triangles = {{0, 2, 1}, {0, 1, 3}, {0, 3, 2}, {1, 2, 3}};
  fox::exp::computeNormals(*m);
  return m;
}
}  // namespace

TEST(ProjectMeshes, RoundTripKeepsMeshesNamesVisibilityAndIds) {
  const fs::path d = tmpDir("meshes") / "p.foxproj";
  Project p = sample(2, 2);
  p.meshes.push_back({3, "Fusion_M_3", true, 0, tetra(10.f)});
  p.meshes.push_back({7, "my mesh", false, 1, tetra(25.f)});
  p.nextMeshId = 9;
  ASSERT_TRUE(save(d.string(), p));
  EXPECT_TRUE(fs::exists(d / "meshes" / "mesh_3.ply"));
  Project q;
  const Status st = load(d.string(), q);
  ASSERT_TRUE(st) << st.key;
  ASSERT_EQ(q.meshes.size(), 2u);
  EXPECT_EQ(q.meshes[0].id, 3);
  EXPECT_EQ(q.meshes[0].name, "Fusion_M_3");
  EXPECT_TRUE(q.meshes[0].visible);
  EXPECT_EQ(q.meshes[1].id, 7);
  EXPECT_FALSE(q.meshes[1].visible);
  EXPECT_EQ(q.meshes[1].colorIndex, 1);
  EXPECT_EQ(q.meshes[1].mesh->triangles, p.meshes[1].mesh->triangles);
  EXPECT_EQ(q.meshes[1].mesh->vertices, p.meshes[1].mesh->vertices);
  EXPECT_EQ(q.meshes[1].mesh->normals.size(), 4u);
  EXPECT_EQ(q.nextMeshId, 9);
  EXPECT_TRUE(q.meshWarnings.empty());
  expectEqual(p, q);  // the scans are unchanged
}

TEST(ProjectMeshes, ProjectWithoutMeshesWritesNoMeshKeys) {
  const fs::path d = tmpDir("nomeshes") / "p.foxproj";
  ASSERT_TRUE(save(d.string(), sample(2, 2)));
  const nlohmann::json j = nlohmann::json::parse(slurp(d / kManifestName));
  EXPECT_FALSE(j.contains("meshes"));
  EXPECT_FALSE(j.contains("nextMeshId"));
  EXPECT_FALSE(fs::exists(d / "meshes"));
  EXPECT_EQ(j["version"], kFormatVersion);  // additive: the version number did not change
}

TEST(ProjectMeshes, OldManifestWithoutMeshesLoadsAndUnknownKeysAreIgnoredByOldReaders) {
  // An old project (version 0 manifest, no mesh keys) loads with an empty mesh list.
  const fs::path d = tmpDir("oldmeshes") / "p.foxproj";
  ASSERT_TRUE(save(d.string(), sample(2, 2)));
  nlohmann::json j = nlohmann::json::parse(slurp(d / kManifestName));
  j["version"] = 0;
  j.erase("nextScanId");
  for (auto& s : j["scans"]) {
    s["matrix"] = s["transform"];
    s.erase("transform");
  }
  spit(d / kManifestName, j.dump());
  Project q;
  ASSERT_TRUE(load(d.string(), q));
  EXPECT_TRUE(q.meshes.empty());
  EXPECT_EQ(q.nextMeshId, 1);
  EXPECT_EQ(q.scans.size(), 2u);
}

TEST(ProjectMeshes, DamagedMeshIsSkippedAndReportedNotFatal) {
  const fs::path d = tmpDir("badmesh") / "p.foxproj";
  Project p = sample(1, 2);
  p.meshes.push_back({1, "a", true, 0, tetra(10.f)});
  p.meshes.push_back({2, "b", true, 0, tetra(12.f)});
  ASSERT_TRUE(save(d.string(), p));
  spit(d / "meshes" / "mesh_1.ply", "garbage");
  Project q;
  const Status st = load(d.string(), q);
  ASSERT_TRUE(st) << st.key;
  ASSERT_EQ(q.meshes.size(), 1u);
  EXPECT_EQ(q.meshes[0].id, 2);
  ASSERT_EQ(q.meshWarnings.size(), 1u);
  EXPECT_EQ(q.meshWarnings[0], "meshes/mesh_1.ply");
  EXPECT_EQ(q.nextMeshId, 3);
}

TEST(ProjectMeshes, InvalidMeshIsRejectedBeforeWriting) {
  const fs::path d = tmpDir("invalidmesh") / "p.foxproj";
  Project p = sample(1, 1);
  auto m = std::make_shared<fox::exp::TriMesh>();
  m->vertices = {{0, 0, 0}};
  m->triangles = {{0, 1, 2}};  // indices out of range
  p.meshes.push_back({1, "bad", true, 0, m});
  EXPECT_FALSE(save(d.string(), p));
  EXPECT_FALSE(fs::exists(d));
}

// ---------------------------------------------------------------- calibration copy (additive, format version stays 1)

TEST(ProjectCalibration, RoundTripWritesCalibTxt) {
  const fs::path d = tmpDir("calib_roundtrip") / "p.foxproj";
  Project p = sample(1, 2);
  p.calibrationText = "1 2 3\r\n***DevID:JMM0000000***CalibrateDate:2026-04-18_14-08-05\n";
  p.calibrationSn = "JMM0000000";
  ASSERT_TRUE(save(d.string(), p));
  EXPECT_TRUE(fs::exists(d / "calib.txt"));
  Project q;
  ASSERT_TRUE(load(d.string(), q));
  EXPECT_EQ(q.calibrationText, p.calibrationText);  // byte-exact incl. CRLF
  EXPECT_EQ(q.calibrationSn, "JMM0000000");
  EXPECT_TRUE(q.calibrationWarning.empty());
  std::ifstream f(d / "project.json");
  const auto j = nlohmann::json::parse(f);
  EXPECT_EQ(j["version"], 1);  // format version unchanged
}

TEST(ProjectCalibration, OldProjectWithoutCalibrationStillOpens) {
  // Old -> new: a manifest written before the feature has no "calibration" key and no calib.txt.
  const fs::path d = tmpDir("calib_old") / "p.foxproj";
  Project p = sample(1, 2);
  ASSERT_TRUE(save(d.string(), p));
  EXPECT_FALSE(fs::exists(d / "calib.txt"));
  std::ifstream f(d / "project.json");
  const auto j = nlohmann::json::parse(f);
  EXPECT_FALSE(j.contains("calibration"));
  Project q;
  ASSERT_TRUE(load(d.string(), q));
  EXPECT_TRUE(q.calibrationText.empty());
  EXPECT_TRUE(q.calibrationWarning.empty());
  EXPECT_EQ(q.scans.size(), 1u);
}

TEST(ProjectCalibration, NewProjectKeepsEveryKeyAnOldReaderNeeds) {
  // New -> old: the only changes are an extra manifest key and an extra file, both ignored by a reader that does not
  // know them; every earlier key is still written and the version is 1.
  const fs::path d = tmpDir("calib_new_old") / "p.foxproj";
  Project p = sample(1, 2);
  p.calibrationText = "x";
  p.calibrationSn = "SN1";
  ASSERT_TRUE(save(d.string(), p));
  std::ifstream f(d / "project.json");
  auto j = nlohmann::json::parse(f);
  for (const char* k : {"format", "version", "name", "settings", "nextScanId", "scans"}) EXPECT_TRUE(j.contains(k)) << k;
  EXPECT_TRUE(j["settings"].contains("calibrationFile"));
  // Simulate the old reader by dropping the new key: the project loads and equals the saved scans.
  j.erase("calibration");
  std::ofstream(d / "project.json") << j.dump(1);
  Project q;
  ASSERT_TRUE(load(d.string(), q));
  EXPECT_TRUE(q.calibrationText.empty());
  EXPECT_EQ(q.scans.size(), p.scans.size());
}

TEST(ProjectCalibration, DamagedOrMissingCalibIsAWarningNotAFailure) {
  const fs::path base = tmpDir("calib_damaged");
  Project p = sample(1, 2);
  p.calibrationText = "calibration text";
  p.calibrationSn = "SN1";
  {
    const fs::path d = base / "a.foxproj";
    ASSERT_TRUE(save(d.string(), p));
    std::ofstream(d / "calib.txt", std::ios::binary | std::ios::trunc) << "tampered text!!";
    Project q;
    ASSERT_TRUE(load(d.string(), q));
    EXPECT_TRUE(q.calibrationText.empty());
    EXPECT_EQ(q.calibrationWarning, "calib.txt");
    EXPECT_EQ(q.scans.size(), 1u);
  }
  {
    const fs::path d = base / "b.foxproj";
    ASSERT_TRUE(save(d.string(), p));
    fs::remove(d / "calib.txt");
    Project q;
    ASSERT_TRUE(load(d.string(), q));
    EXPECT_TRUE(q.calibrationText.empty());
    EXPECT_FALSE(q.calibrationWarning.empty());
  }
}
