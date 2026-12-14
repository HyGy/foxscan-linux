// --mesh-smoke DIR: headless check of the mesh view and the measure tool on a loaded project (xvfb, software GL). It drives the
// real code paths (Fusion task, project save / open, export, delete / undo, synthetic Qt mouse and key events on the viewport).
#include <QApplication>
#include <QKeyEvent>
#include <QLabel>
#include <QMouseEvent>
#include <QPixmap>
#include <QTreeWidget>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>

#include "export/io.h"
#include "main_window.h"

using fox::app::Phase;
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
}  // namespace

void MainWindow::meshSmokeRun() {
  using namespace std::chrono;
  meshSmokeRunning_ = true;
  int fails = 0;
  auto check = [&](bool c, const std::string& what) {
    std::printf("mesh-smoke: %s %s\n", c ? "ok  " : "FAIL", what.c_str());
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
  const fs::path dir = opt_.meshSmokeDir;
  fs::create_directories(dir);
  const std::string shotBase = opt_.shotPath.empty() ? (dir / "shot").string() : fs::path(opt_.shotPath).replace_extension("").string();
  auto shot = [&](const std::string& name) {
    QApplication::processEvents();
    const QPixmap pm = grab();
    const std::string path = shotBase + "_" + name + ".png";
    pm.save(QString::fromStdString(path));
    std::printf("mesh-smoke: shot %s (%dx%d)\n", path.c_str(), pm.width(), pm.height());
  };
  auto frameStats = [&](const char* what) {
    viewport_->grabFramebuffer();  // make sure everything is uploaded
    const ViewportPerf a = viewport_->perf();
    const int n = 20;
    for (int i = 0; i < n; ++i) viewport_->grabFramebuffer();
    const ViewportPerf b = viewport_->perf();
    std::printf("mesh-smoke: frame time %s: %.1f ms mean over %d frames (%zu triangles, %zu points drawn)\n", what,
                (b.frameMsSum - a.frameMsSum) / std::max(1, b.frames - a.frames), b.frames - a.frames, b.triangles, b.points);
  };

  viewport_->setPerfMeasure(true);
  modeTabs_->setCurrentIndex(2);
  QApplication::processEvents();
  const long rss0 = rssMb();
  check(meshes_.objects().empty(), "project opens without mesh objects (old project)");

  // ---- Fusion
  if (opt_.meshRes > 0) {
    settings_.scan.exportResolutionMm = opt_.meshRes;
    settings_.scan.exportFactoryLevel = false;
    settings_.scan.exportVoxelMm = std::min(settings_.scan.exportVoxelMm, opt_.meshRes * 0.5);  // dense input so the resolution can show
  }
  {  // cancel in the middle of the Fusion task: no mesh object appears, the app is idle again quickly
    runFusion();
    waitUntil([&] { return false; }, 300);
    const auto tc = steady_clock::now();
    runner_.cancel();
    const bool stopped = waitUntil([&] { return idle(); }, 20000);
    std::printf("mesh-smoke: Fusion cancelled after 300 ms, task ended %.0f ms later\n", duration<double, std::milli>(steady_clock::now() - tc).count());
    waitUntil([&] { return false; }, 200);
    check(stopped && meshes_.objects().empty(), "cancelled Fusion leaves no mesh object");
  }
  const auto tf = steady_clock::now();
  const ViewportPerf p0 = viewport_->perf();
  runFusion();
  check(waitUntil([&] { return meshes_.objects().size() == 1 && idle(); }, 600000), "Fusion creates one mesh object");
  if (meshes_.objects().empty()) {
    std::printf("mesh-smoke: no mesh, stop\n");
    meshSmokeDone_ = true;
    return finishRun(1);
  }
  const fox::app::MeshObject mo = meshes_.objects().front();
  const size_t tris = mo.mesh->triangles.size();
  std::printf("mesh-smoke: Fusion %.1f s -> %s: %zu triangles, %zu vertices, scan points %zu\n", duration<double>(steady_clock::now() - tf).count(),
              mo.name.c_str(), tris, mo.mesh->vertices.size(), shownPoints_);
  check(mo.name.rfind("Fusion_M_", 0) == 0, "name is Fusion_M_<n>");
  check(listing_ && !listing_->scans.empty(), "scans are still there");
  const long rss1 = rssMb();
  waitUntil([&] { return viewport_->hasMesh("mesh_" + QString::number(mo.id)); }, 5000);
  viewport_->grabFramebuffer();
  const ViewportPerf p1 = viewport_->perf();
  std::printf("mesh-smoke: GL upload of the mesh %.1f ms (%d uploads), RSS before %ld MB, after Fusion %ld MB\n", p1.meshUploadMsSum - p0.meshUploadMsSum,
              p1.meshUploads - p0.meshUploads, rss0, rss1);
  QApplication::processEvents();
  refresh();
  check(faceLabel_->text().contains(QString::number(tris)), "face counter shows the triangle count: " + faceLabel_->text().toStdString());
  check(viewport_->visibleMeshTriangles() == tris, "viewport holds the mesh");
  bool listed = false;
  for (int i = 0; i < list_->topLevelItemCount(); ++i) listed |= list_->topLevelItem(i)->text(0) == QString::fromStdString(mo.name);
  check(listed, "mesh object is in the scan list");
  fitView();
  shot("1_solid_with_points");
  frameStats("solid + points");

  // ---- display modes
  setMeshDisplay(MeshDisplay::Wire);
  shot("2_wire");
  frameStats("wireframe");
  setMeshDisplay(MeshDisplay::SolidWire);
  shot("3_solidwire");
  frameStats("solid+wire");
  setMeshDisplay(MeshDisplay::Points);
  shot("4_points");
  frameStats("points");
  setMeshDisplay(MeshDisplay::Solid);
  actMeshBack_->setChecked(true);
  viewport_->setMeshHighlightBack(true);
  shot("5_backfaces");
  actMeshBack_->setChecked(false);
  viewport_->setMeshHighlightBack(false);
  setMeshColour(1);
  shot("6_grey");
  setMeshColour(0);
  // hide the scans, mesh alone
  {
    std::vector<int> ids;
    for (const auto& s : listing_->scans) ids.push_back(s.id);
    for (int id : ids) engine_.setScanVisible(id, false);
    waitUntil([&] { return false; }, 400);
    refresh();
    shot("7_mesh_only");
    frameStats("solid, mesh only");
    for (int id : ids) engine_.setScanVisible(id, true);
    waitUntil([&] { return false; }, 400);
  }
  // eye of the mesh
  meshes_.setVisible(mo.id, false);
  syncMeshes();
  refresh();
  check(faceLabel_->text().contains(" 0"), "hidden mesh: face counter 0 (" + faceLabel_->text().toStdString() + ")");
  shot("8_mesh_hidden");
  meshes_.setVisible(mo.id, true);
  syncMeshes();
  refresh();

  {  // how long the GUI thread needs to turn the mesh into GL arrays (the part of syncMeshes that runs on it)
    meshShown_.clear();
    meshSyncedRev_ = 0;
    const auto ts = steady_clock::now();
    syncMeshes();
    std::printf("mesh-smoke: GUI-thread cost of showing a %zu triangle mesh (arrays + list refresh): %.1f ms\n", tris, duration<double, std::milli>(steady_clock::now() - ts).count());
  }
  // ---- save / reopen / compat
  const std::string proj = (dir / "saved.foxproj").string();
  saveProjectTo(proj);
  check(waitUntil([&] { return projectSaves_ >= 1 && idle(); }, 120000), "project saved");
  check(fs::exists(fs::path(proj) / "meshes" / ("mesh_" + std::to_string(mo.id) + ".ply")), "meshes/mesh_<id>.ply written");
  check(!projectModified(), "not modified after save");
  const int loads0 = projectLoads_;
  const auto tl = steady_clock::now();
  openProject(proj);
  check(waitUntil([&] { return projectLoads_ > loads0 && idle(); }, 120000), "project reopened");
  std::printf("mesh-smoke: reopen (incl. mesh read) %.0f ms\n", duration<double, std::milli>(steady_clock::now() - tl).count());
  check(meshes_.objects().size() == 1 && meshes_.objects()[0].mesh->triangles.size() == tris, "mesh back after reopen with the same triangle count");
  check(meshes_.objects().size() == 1 && meshes_.objects()[0].name == mo.name, "name kept");
  check(meshes_.objects().size() == 1 && meshes_.objects()[0].mesh->vertices == mo.mesh->vertices, "vertices identical");
  waitUntil([&] { return viewport_->hasMesh("mesh_" + QString::number(mo.id)); }, 5000);
  refresh();
  check(viewport_->visibleMeshTriangles() == tris, "reopened mesh is in the viewport");

  // ---- export of the mesh object
  const int mid = meshes_.objects().front().id;
  for (const char* ext : {"ply", "stl", "obj"}) {
    const std::string path = (dir / (std::string("export.") + ext)).string();
    exportMeshTo(mid, path);
    const bool done = waitUntil([&] { return idle(); }, 60000);
    check(done && fs::exists(path) && fs::file_size(path) > 100, std::string("exported ") + path + " (" + std::to_string(fs::exists(path) ? fs::file_size(path) / 1000 : 0) + " kB)");
    fox::exp::TriMesh back;
    const bool rd = std::string(ext) == "stl" ? fox::exp::readStl(path, back).ok : std::string(ext) == "obj" ? fox::exp::readObj(path, back).ok : fox::exp::readPly(path, nullptr, &back).ok;
    check(rd && back.triangles.size() == tris, std::string(ext) + " read back with the same triangle count");
  }

  // ---- delete / undo / redo
  selectedMeshes_ = {mid};
  deleteSelected();
  refresh();
  check(meshes_.objects().empty() && viewport_->visibleMeshTriangles() == 0, "delete removes the mesh object and its GPU buffers");
  check(projectModified(), "delete marks the project modified");
  doUndo();
  waitUntil([&] { return idle(); }, 2000);
  check(meshes_.objects().size() == 1 && viewport_->visibleMeshTriangles() == tris, "undo brings the mesh back");
  doRedo();
  check(meshes_.objects().empty(), "redo deletes it again");
  doUndo();
  check(meshes_.objects().size() == 1, "undo again");
  waitUntil([&] { return viewport_->hasMesh("mesh_" + QString::number(mid)); }, 5000);
  refresh();
  fitView();

  // ---- measure tool
  setMeasureMode(true);
  check(waitUntil([&] { return !pickMeshes_.empty() && pickMeshes_.begin()->second.bvh.wait_for(std::chrono::seconds(0)) == std::future_status::ready; }, 20000),
        "picking hierarchy built in the background");
  const auto& mesh = *meshes_.objects().front().mesh;
  Eigen::Vector3f lo = mesh.vertices[0], hi = mesh.vertices[0];
  for (const auto& v : mesh.vertices) {
    lo = lo.cwiseMin(v);
    hi = hi.cwiseMax(v);
  }
  std::printf("mesh-smoke: mesh bounding box %.1f x %.1f x %.1f mm (x y z)\n", hi.x() - lo.x(), hi.y() - lo.y(), hi.z() - lo.z());
  const QMatrix4x4 vp = viewport_->viewProjection();
  const int W = viewport_->width(), H = viewport_->height();
  auto toScreen = [&](const Eigen::Vector3f& p) {
    const QVector4D c = vp * QVector4D(p.x(), p.y(), p.z(), 1.f);
    return QPointF((c.x() / c.w() * 0.5 + 0.5) * W, (0.5 - c.y() / c.w() * 0.5) * H);
  };
  // silhouette extremes in screen space (the camera looks along +z, up = -y)
  size_t iTop = 0, iBot = 0, iL = 0, iR = 0;
  for (size_t i = 0; i < mesh.vertices.size(); ++i) {
    const QPointF s = toScreen(mesh.vertices[i]);
    if (s.y() < toScreen(mesh.vertices[iTop]).y()) iTop = i;
    if (s.y() > toScreen(mesh.vertices[iBot]).y()) iBot = i;
    if (s.x() < toScreen(mesh.vertices[iL]).x()) iL = i;
    if (s.x() > toScreen(mesh.vertices[iR]).x()) iR = i;
  }
  auto click = [&](QPointF p) {
    QMouseEvent mv(QEvent::MouseMove, p, p, Qt::NoButton, Qt::NoButton, Qt::NoModifier);
    QApplication::sendEvent(viewport_, &mv);
    QMouseEvent pr(QEvent::MouseButtonPress, p, p, Qt::LeftButton, Qt::LeftButton, Qt::NoModifier);
    QApplication::sendEvent(viewport_, &pr);
    QMouseEvent re(QEvent::MouseButtonRelease, p, p, Qt::LeftButton, Qt::NoButton, Qt::NoModifier);
    QApplication::sendEvent(viewport_, &re);
    QApplication::processEvents();
  };
  // a hair inside the silhouette so the ray surely hits the surface
  auto inside = [&](size_t i, double dx, double dy) {
    const QPointF c = toScreen(mesh.vertices[i]);
    return QPointF(c.x() + dx, c.y() + dy);
  };
  // 1) Esc cancels a pending measurement
  click(inside(iTop, 0, 8));
  check(measurePending_, "first click starts a measurement");
  QKeyEvent esc(QEvent::KeyPress, Qt::Key_Escape, Qt::NoModifier);
  QApplication::sendEvent(viewport_, &esc);
  check(!measurePending_ && measurements_.empty(), "Esc cancels the pending measurement");
  // 2) height and width of the object
  click(inside(iTop, 0, 8));
  click(inside(iBot, 0, -8));
  check(measurements_.size() == 1, "second click completes the height measurement");
  const double mh = measurements_.empty() ? 0 : measurements_.back().distanceMm();
  const Eigen::Vector3d dh = measurements_.empty() ? Eigen::Vector3d::Zero() : measurements_.back().delta();
  std::printf("mesh-smoke: measured height (top to bottom, screen silhouette) %.1f mm (dx %.1f dy %.1f dz %.1f); mesh bbox y extent %.1f mm; source %s\n", mh,
              dh.x(), dh.y(), dh.z(), hi.y() - lo.y(), lastPickSource_.c_str());
  check(lastPickSource_ == "mesh", "picked from the mesh");
  click(inside(iL, 8, 0));
  click(inside(iR, -8, 0));
  check(measurements_.size() == 2, "second measurement coexists");
  if (measurements_.size() == 2)
    std::printf("mesh-smoke: measured width (left to right) %.1f mm; mesh bbox x extent %.1f mm\n", measurements_[1].distanceMm(), hi.x() - lo.x());
  refresh();
  bool listedM = false;
  for (int i = 0; i < list_->topLevelItemCount(); ++i) listedM |= list_->topLevelItem(i)->text(0) == tr("studio.list.measurements");
  check(listedM, "measurements are listed");
  shot("9_measure_mesh");
  // 3) Del removes the selected one
  selectedMeasures_ = {measurements_.front().id};
  deleteSelected();
  check(measurements_.size() == 1, "Del removes the selected measurement");
  // 4) the point cloud fallback: hide the mesh
  meshes_.setVisible(mid, false);
  syncMeshes();
  refresh();
  click(inside(iTop, 0, 6));
  click(inside(iBot, 0, -6));
  check(measurements_.size() == 2 && lastPickSource_ == "points", "without a visible mesh the point cloud is picked (source " + lastPickSource_ + ")");
  if (measurements_.size() == 2) std::printf("mesh-smoke: point-cloud measurement %.1f mm\n", measurements_.back().distanceMm());
  shot("10_measure_points");
  meshes_.setVisible(mid, true);
  syncMeshes();
  // 5) clear
  clearMeasurements();
  check(measurements_.empty(), "clear removes all measurements");
  setMeasureMode(false);
  // lasso still works with a mesh present (acts on scans)
  setSelectShape(1);
  check(viewport_->selectShape() == SelectShape::Lasso, "lasso tool can be selected with a mesh present");
  std::printf("mesh-smoke: %s (%d failed checks)\n", fails ? "FAILED" : "OK", fails);
  meshSmokeDone_ = true;
  finishRun(fails ? 1 : 0);
}

}  // namespace fox::studio
