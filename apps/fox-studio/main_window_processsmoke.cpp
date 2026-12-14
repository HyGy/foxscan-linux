// --process-smoke DIR: headless check of the Process panel on a loaded project (xvfb, software GL). It ticks the steps like a user,
// presses the Process button and checks the results: noise removal + undo, Fusion with all mesh steps, cancel, mesh steps on a
// selected mesh, "no mesh yet" (Fusion runs first), undo / redo of the new objects, save / reopen. A 10 ms timer measures the
// event-loop latency over the whole run.
#include <QApplication>
#include <QCheckBox>
#include <QComboBox>
#include <QDoubleSpinBox>
#include <QLabel>
#include <QPixmap>
#include <QPushButton>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <future>

#include "export/mesh.h"
#include "export/mesh_ops.h"
#include "main_window.h"

namespace fs = std::filesystem;

namespace fox::studio {

namespace {
long rssMb() {
  std::ifstream f("/proc/self/status");
  std::string line;
  while (std::getline(f, line))
    if (line.rfind("VmRSS:", 0) == 0) return std::atol(line.c_str() + 6) / 1024;
  return -1;
}

struct MeshFacts {
  size_t triangles = 0, vertices = 0, holes = 0, components = 0;
  double roughness = 0, area = 0;
  Eigen::Vector3f extent = Eigen::Vector3f::Zero();
};

MeshFacts factsOf(const fox::exp::TriMesh& m) {
  MeshFacts f;
  const fox::exp::MeshStats st = fox::exp::analyseMesh(m);
  f.triangles = st.triangles;
  f.vertices = st.vertices;
  f.holes = st.holes;
  f.components = st.components;
  f.area = st.area;
  f.roughness = fox::exp::meshRoughness(m);
  if (!m.vertices.empty()) {
    Eigen::Vector3f lo = m.vertices[0], hi = m.vertices[0];
    for (const auto& v : m.vertices) {
      lo = lo.cwiseMin(v);
      hi = hi.cwiseMax(v);
    }
    f.extent = hi - lo;
  }
  return f;
}
}  // namespace

void MainWindow::processSmokeRun() {
  using namespace std::chrono;
  processSmokeRunning_ = true;
  int fails = 0;
  auto check = [&](bool c, const std::string& what) {
    std::printf("process-smoke: %s %s\n", c ? "ok  " : "FAIL", what.c_str());
    if (!c) ++fails;
  };
  auto waitUntil = [&](const std::function<bool()>& pred, int ms) {
    const auto t0 = steady_clock::now();
    while (!pred()) {
      QApplication::processEvents(QEventLoop::AllEvents, 20);
      if (duration_cast<milliseconds>(steady_clock::now() - t0).count() > ms) return false;
    }
    return true;
  };
  auto idle = [&] { return !runner_.busy() && !session_.exporting(); };
  const fs::path dir = opt_.processSmokeDir;
  fs::create_directories(dir);
  const std::string shotBase = opt_.shotPath.empty() ? (dir / "shot").string() : fs::path(opt_.shotPath).replace_extension("").string();
  LatencyProbe probe(this);
  auto shot = [&](const std::string& name) {  // grabbing renders the mesh with software GL (100+ ms): not part of the latency measurement
    probe.stop();
    QApplication::processEvents();
    const QPixmap pm = grab();
    probe.start();
    const std::string path = shotBase + "_" + name + ".png";
    pm.save(QString::fromStdString(path));
    std::printf("process-smoke: shot %s (%dx%d)\n", path.c_str(), pm.width(), pm.height());
  };
  auto totalPoints = [&] {
    size_t n = 0;
    for (const auto& s : engine_.snapshotScans())
      for (const auto& f : s.frames) n += f.points.size();
    return n;
  };
  auto setSteps = [&](bool noise, bool fusion, bool floating, bool gaps, bool simplify, bool denoise) {
    chkNoise_->setChecked(noise);
    chkFusion_->setChecked(fusion);
    chkFloating_->setChecked(floating);
    chkGaps_->setChecked(gaps);
    chkSimplify_->setChecked(simplify);
    chkDenoise_->setChecked(denoise);
  };
  auto pick = [&](QComboBox* c, const char* data) {
    const int i = c->findData(QString::fromUtf8(data));
    if (i >= 0) c->setCurrentIndex(i);
    return i >= 0;
  };
  auto scansVisible = [&](bool on) {
    std::vector<int> ids;
    for (const auto& sc : listing_->scans) ids.push_back(sc.id);
    for (int id : ids) engine_.setScanVisible(id, on);
    waitUntil([&] { return false; }, 400);
    refresh();
  };
  auto showOnly = [&](int id) {  // one mesh object, no scan points, fitted: for screenshots
    for (const auto& o : meshes_.objects()) meshes_.setVisible(o.id, o.id == id);
    syncMeshes();
    scansVisible(false);
    fitView();
  };
  auto press = [&] {
    refresh();
    if (!btnProcess_->isEnabled()) return false;
    btnProcess_->click();
    return true;
  };
  // The analysis of a 600 k triangle mesh takes seconds: it runs off the GUI thread so the latency probe measures the application.
  auto facts = [&](int id) {
    const fox::app::MeshObject* o = meshes_.find(id);
    if (!o || !o->mesh) return MeshFacts();
    auto fut = std::async(std::launch::async, [m = o->mesh] { return factsOf(*m); });
    while (fut.wait_for(milliseconds(5)) != std::future_status::ready) QApplication::processEvents(QEventLoop::AllEvents, 5);
    return fut.get();
  };

  probe.start();
  viewport_->setPerfMeasure(true);
  modeTabs_->setCurrentIndex(2);
  QApplication::processEvents();
  if (opt_.meshRes > 0) {
    settings_.scan.exportResolutionMm = opt_.meshRes;
    settings_.scan.exportFactoryLevel = false;
    settings_.scan.exportVoxelMm = std::min(settings_.scan.exportVoxelMm, opt_.meshRes * 0.5);
  }
  const long rss0 = rssMb();
  const size_t points0 = totalPoints();
  std::printf("process-smoke: project has %zu points in %zu scan(s), RSS %ld MB\n", points0, listing_ ? listing_->scans.size() : size_t(0), rss0);
  check(points0 > 0 && meshes_.objects().empty(), "project loaded without mesh objects");

  // ---- defaults of the panel (from the settings) and the texture step
  check(chkNoise_->isChecked() && chkFusion_->isChecked() && chkFloating_->isChecked() && !chkGaps_->isChecked() && !chkSimplify_->isChecked() && !chkDenoise_->isChecked(),
        "default ticks: noise, fusion, floating parts");
  check(!chkTexture_->isEnabled() && !chkTexture_->isChecked() && !chkTexture_->toolTip().isEmpty(), "TextureMapping is disabled with a tooltip");
  check(std::abs(spnGaps_->value() - 6.0) < 1e-9, "Repair Gaps default perimeter 6 mm (real gaps stay open)");
  check(chkGaps_->toolTip().contains("eye") || chkGaps_->toolTip().contains("szem"), "Repair Gaps tooltip explains the open real gaps");

  // ---- nothing ticked: refused
  setSteps(false, false, false, false, false, false);
  refresh();
  check(!btnProcess_->isEnabled(), "Process button disabled when no step is ticked");
  runProcess();
  check(!runner_.busy() && meshes_.objects().empty(), "pressing Process with no step does nothing");

  // ---- A. Statistical noise removal alone
  shot("0_before");
  setSteps(true, false, false, false, false, false);
  probe.takeWindowMax();
  auto t0 = steady_clock::now();
  check(press(), "Process button enabled");
  check(waitUntil([&] { return idle() && totalPoints() != points0; }, 120000) || idle(), "noise removal task finished");
  const double noiseSecs = duration<double>(steady_clock::now() - t0).count();
  const size_t points1 = totalPoints();
  const double removedPct = 100.0 * double(points0 - points1) / double(points0);
  std::printf("process-smoke: noise removal (20 neighbours, ratio 2.0) removed %zu of %zu points (%.2f %%) in %.1f s, loop latency max %.0f ms\n", points0 - points1, points0,
              removedPct, noiseSecs, probe.takeWindowMax());
  check(points1 < points0 && removedPct < 10.0, "noise removal removed some points but under 10 %");
  refresh();
  check(editInfo_ && !editInfo_->undoLabels.empty() && editInfo_->undoLabels.front() == "studio.edit.noise", "noise removal is the newest history entry");
  check(meshes_.objects().empty(), "noise removal alone creates no mesh");
  shot("1_after_noise");
  doUndo();
  check(waitUntil([&] { return totalPoints() == points0; }, 10000), "Ctrl+Z restores all points exactly");
  doRedo();
  check(waitUntil([&] { return totalPoints() == points1; }, 10000), "redo removes them again");

  // ---- B. Fusion + every mesh step, one run
  setSteps(true, true, true, true, true, true);
  check(pick(cmbFloating_, "area1") && pick(cmbSimplify_, "p50") && pick(cmbDenoiseMethod_, "generic") && pick(cmbDenoiseLevel_, "moderate"), "presets selectable");
  spnGaps_->setValue(6.0);
  probe.takeWindowMax();
  t0 = steady_clock::now();
  check(press(), "Process button enabled with all steps");
  const bool stage1 = waitUntil([&] { return meshes_.objects().size() == 2 && idle(); }, 600000);
  const double allSecs = duration<double>(steady_clock::now() - t0).count();
  check(stage1, "one run yields two new mesh objects (Fusion result and the processed copy)");
  if (!stage1) {
    processSmokeDone_ = true;
    return finishRun(1);
  }
  const size_t points2 = totalPoints();
  std::printf("process-smoke: the second noise pass of the run removed %zu more points\n", points1 - points2);
  const fox::app::MeshObject fusionObj = meshes_.objects()[0], finalObj = meshes_.objects()[1];
  const MeshFacts ff = facts(fusionObj.id), fp = facts(finalObj.id);
  const long rss1 = rssMb();
  std::printf("process-smoke: all steps in %.1f s, loop latency max %.0f ms, RSS %ld MB\n", allSecs, probe.takeWindowMax(), rss1);
  std::printf("process-smoke: %s: %zu tri, %zu vertices, %zu holes, %zu parts, roughness %.4f mm, bbox %.1f x %.1f x %.1f mm, area %.0f mm2\n", fusionObj.name.c_str(), ff.triangles,
              ff.vertices, ff.holes, ff.components, ff.roughness, ff.extent.x(), ff.extent.y(), ff.extent.z(), ff.area);
  std::printf("process-smoke: %s: %zu tri, %zu vertices, %zu holes, %zu parts, roughness %.4f mm, bbox %.1f x %.1f x %.1f mm, area %.0f mm2\n", finalObj.name.c_str(), fp.triangles,
              fp.vertices, fp.holes, fp.components, fp.roughness, fp.extent.x(), fp.extent.y(), fp.extent.z(), fp.area);
  const double shrink = (ff.extent - fp.extent).cwiseAbs().maxCoeff();
  std::printf("process-smoke: largest bbox change %.2f mm, area change %.2f %%\n", shrink, 100.0 * (fp.area - ff.area) / ff.area);
  check(fusionObj.name.rfind("Fusion_M_", 0) == 0 && finalObj.name == fusionObj.name + "_P", "names: Fusion_M_<n> and Fusion_M_<n>_P");
  check(!fusionObj.visible && meshes_.find(finalObj.id)->visible, "the source mesh is hidden, the processed copy shown");
  check(fp.triangles < ff.triangles && std::abs(double(fp.triangles) / double(ff.triangles) - 0.5) < 0.08, "Simplify 50 %: " + std::to_string(fp.triangles) + " of " + std::to_string(ff.triangles));
  check(fp.holes <= ff.holes, "no new holes were created");
  check(shrink < 2.0, "bounding box changes by less than 2 mm");
  check(fusionObj.mesh->triangles.size() == ff.triangles, "the source mesh is untouched");
  refresh();
  check(faceLabel_->text().contains(QString::number(fp.triangles)), "face counter shows the visible (processed) mesh: " + faceLabel_->text().toStdString());
  {
    std::vector<int> ids;
    for (const auto& s : listing_->scans) ids.push_back(s.id);
    for (int id : ids) engine_.setScanVisible(id, false);
    waitUntil([&] { return false; }, 400);
    refresh();
    fitView();
    shot("2_processed_only");
    meshes_.setVisible(fusionObj.id, true);
    meshes_.setVisible(finalObj.id, false);
    syncMeshes();
    refresh();
    shot("3_source_only");
    meshes_.setVisible(fusionObj.id, false);
    meshes_.setVisible(finalObj.id, true);
    syncMeshes();
    setMeshDisplay(MeshDisplay::SolidWire);
    refresh();
    shot("4_processed_solidwire");
    setMeshDisplay(MeshDisplay::Solid);
    for (int id : ids) engine_.setScanVisible(id, true);
    waitUntil([&] { return false; }, 400);
    refresh();
  }

  // ---- C. cancel in the middle of a run
  setSteps(false, true, true, true, true, true);
  const size_t objectsBefore = meshes_.objects().size();
  check(press(), "Process pressed again");
  waitUntil([&] { return false; }, 300);
  const auto tc = steady_clock::now();
  probe.takeWindowMax();
  runner_.cancel();
  const bool stopped = waitUntil([&] { return idle(); }, 30000);
  std::printf("process-smoke: cancel: task ended %.0f ms after Cancel, loop latency max %.0f ms\n", duration<double, std::milli>(steady_clock::now() - tc).count(), probe.takeWindowMax());
  waitUntil([&] { return false; }, 200);
  check(stopped && meshes_.objects().size() == objectsBefore, "cancelled run adds no mesh object");

  // ---- D. mesh steps on the selected mesh only (no Fusion): a new object, the source stays; a bigger gap limit
  selectedMeshes_ = {fusionObj.id};
  setSteps(false, false, false, true, true, false);
  spnGaps_->setValue(60.0);
  pick(cmbSimplify_, "p25");
  check(press(), "Process pressed for mesh steps on the selected mesh");
  check(waitUntil([&] { return meshes_.objects().size() == objectsBefore + 1 && idle(); }, 120000), "a new mesh object appears");
  const fox::app::MeshObject third = meshes_.objects().back();
  const MeshFacts f3 = facts(third.id);
  std::printf("process-smoke: gaps 60 mm + simplify 25 %% on %s -> %s: %zu tri (source %zu), holes %zu (source %zu)\n", fusionObj.name.c_str(), third.name.c_str(), f3.triangles,
              ff.triangles, f3.holes, ff.holes);
  check(third.name == fusionObj.name + "_P2", "named after its source mesh, unique (_P2)");
  check(std::abs(double(f3.triangles) / double(ff.triangles) - 0.25) < 0.06 || f3.triangles < ff.triangles / 3, "Simplify 25 %");
  check(f3.holes <= ff.holes, "a larger gap limit does not add holes (" + std::to_string(ff.holes) + " -> " + std::to_string(f3.holes) + ")");
  check(meshes_.find(fusionObj.id) && meshes_.find(fusionObj.id)->mesh->triangles.size() == ff.triangles, "the source object stays as it was");
  spnGaps_->setValue(6.0);

  // ---- D2. Mesh Denoising alone on the Fusion mesh (same tessellation, so the roughness is comparable)
  for (const auto& [method, level] : std::vector<std::pair<const char*, const char*>>{{"generic", "low"}, {"generic", "moderate"}, {"generic", "high"},
                                                                                     {"advanced", "low"}, {"advanced", "moderate"}, {"advanced", "high"}}) {
    selectedMeshes_ = {fusionObj.id};
    setSteps(false, false, false, false, false, true);
    pick(cmbDenoiseMethod_, method);
    pick(cmbDenoiseLevel_, level);
    const size_t n0 = meshes_.objects().size();
    t0 = steady_clock::now();
    check(press(), std::string("Process pressed for ") + method + " denoising");
    check(waitUntil([&] { return meshes_.objects().size() == n0 + 1 && idle(); }, 120000), "denoised copy appears");
    const double secs = duration<double>(steady_clock::now() - t0).count();
    const fox::app::MeshObject dn = meshes_.objects().back();
    const MeshFacts fd = facts(dn.id);
    const double sh = (ff.extent - fd.extent).cwiseAbs().maxCoeff();
    std::printf("process-smoke: denoise %s/%s on %zu tri in %.1f s: roughness %.4f -> %.4f mm (%.0f %%), largest bbox change %.2f mm, area %.2f %%\n", method, level,
                ff.triangles, secs, ff.roughness, fd.roughness, 100.0 * fd.roughness / ff.roughness, sh, 100.0 * (fd.area - ff.area) / ff.area);
    check(fd.triangles == ff.triangles, "denoising keeps the triangle count");
    check(fd.roughness < ff.roughness, "roughness falls");
    check(sh < 1.0, "bounding box changes by less than 1 mm");
    if (std::string(level) == "high") {
      showOnly(dn.id);
      shot(std::string("5_denoise_") + method + "_high");
      scansVisible(true);
    }
    meshes_.setVisible(dn.id, false);
  }
  pick(cmbDenoiseMethod_, "generic");
  pick(cmbDenoiseLevel_, "low");

  // ---- E. no mesh at all: Fusion runs first
  selectedMeshes_.clear();
  for (const auto& o : meshes_.objects()) selectedMeshes_.insert(o.id);
  deleteSelectedMeshes();
  check(meshes_.objects().empty(), "all mesh objects deleted");
  setSteps(false, false, true, false, false, false);
  check(press(), "Process pressed with only a mesh step and no mesh");
  check(waitUntil([&] { return meshes_.objects().size() == 2 && idle(); }, 600000), "Fusion ran first, then the step: two objects");
  check(meshes_.objects().size() == 2 && meshes_.objects()[1].name == meshes_.objects()[0].name + "_P", "second one is the processed copy");

  // ---- F. undo / redo of the results through the history
  const size_t n2 = meshes_.objects().size();
  doUndo();
  check(meshes_.objects().size() == n2 - 1, "Ctrl+Z removes the processed copy");
  doUndo();
  check(meshes_.objects().size() == n2 - 2, "Ctrl+Z removes the Fusion mesh");
  doRedo();
  doRedo();
  check(meshes_.objects().size() == n2, "redo brings both back");

  // ---- G. save and reopen with the new meshes
  std::vector<std::pair<std::string, size_t>> before;
  for (const auto& o : meshes_.objects()) before.push_back({o.name, o.mesh->triangles.size()});
  const std::string proj = (dir / "saved.foxproj").string();
  saveProjectTo(proj);
  check(waitUntil([&] { return projectSaves_ >= 1 && idle(); }, 120000), "project saved with the processed meshes");
  const int loads0 = projectLoads_;
  openProject(proj);
  check(waitUntil([&] { return projectLoads_ > loads0 && idle(); }, 120000), "project reopened");
  bool same = meshes_.objects().size() == before.size();
  for (size_t i = 0; same && i < before.size(); ++i)
    same = meshes_.objects()[i].name == before[i].first && meshes_.objects()[i].mesh->triangles.size() == before[i].second;
  check(same, "reopened project has the same mesh objects (names and triangle counts)");
  check(totalPoints() == points2, "scan points after reopen equal the points after the noise removal");

  const LatencyProbe::Stats ls = probe.stats();
  std::printf("process-smoke: event-loop latency over the run: %zu ticks, p50 %.1f ms, p99 %.1f ms, max %.1f ms (at %.1f s)\n", ls.n, ls.p50Ms, ls.p99Ms, ls.maxMs, ls.maxAtSec);
  for (const auto& sl : probe.slowTicks()) std::printf("process-smoke:   slow tick at %.1f s: %.0f ms\n", sl.atSec, sl.lateMs);
  check(ls.maxMs < 200.0, "event-loop latency below 200 ms");
  std::printf("process-smoke: RSS start %ld MB, end %ld MB\n", rss0, rssMb());
  std::printf("process-smoke: %s (%d failed checks)\n", fails ? "FAILED" : "OK", fails);
  probe.stop();
  processSmokeDone_ = true;
  finishRun(fails ? 1 : 0);
}

}  // namespace fox::studio
