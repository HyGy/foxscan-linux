// Calibration handling of fox-studio: selection by the scanner's serial number, the Calibration dialog (Device menu, opened
// automatically when a detected scanner has no valid calibration), the confirmed background download (only with a vendor
// key in the local config), the calibration copy stored in / restored from projects, and the --calib-smoke check.
#include <QApplication>
#include <QMessageBox>
#include <QPixmap>
#include <QTimer>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>

#include "calib/calib.h"
#include "capture/discovery.h"
#include "cloud/downloader.h"
#include "cloud/store.h"
#include "main_window.h"

namespace fs = std::filesystem;
using fox::app::TaskOutcome;

namespace fox::studio {

namespace {
bool readAll(const std::string& path, std::string& out) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  std::ostringstream ss;
  ss << f.rdbuf();
  out = ss.str();
  return true;
}
}  // namespace

std::string MainWindow::calibDir() const { return jm::cloud::defaultCalibDir(); }

// The connected scanner's serial number (USB serial of the Fox cameras); empty when none is detected or a recording is replayed.
std::string MainWindow::detectedSn() const {
  if (!opt_.fakeSn.empty()) return opt_.fakeSn;
  if (!opt_.replayDir.empty()) return {};
  try {
    fox::capture::UsbCamera a, b;
    if (fox::capture::pickFoxPair(fox::capture::listFoxCameras(), &a, &b) && jm::cloud::isValidSn(a.serial)) return a.serial;
  } catch (...) {
  }
  return {};
}

// SN whose calibration is wanted: the detected scanner, else the one of the opened project.
std::string MainWindow::wantedSn() const {
  const std::string d = detectedSn();
  return d.empty() ? projectCalibSn_ : d;
}

bool MainWindow::calibOverridden() const { return !opt_.calibOverride.empty() || !settings_.scan.calibrationFile.empty(); }

bool MainWindow::downloadKeyAvailable() const {
  try {
    return jm::settings::loadSecrets(opt_.localConfig).secrets.hasCalibSignKey();
  } catch (...) {
    return false;
  }
}

void MainWindow::syncCalibDialog() {
  if (!calibDlg_) return;
  calibDlg_->setDetectedSn(detectedSn());
  calibDlg_->setDownloadAvailable(downloadKeyAvailable(), tr("studio.calib.downloadNoKey"));
  calibDlg_->setDownloadBusy(calibDownloading_);
}

void MainWindow::openCalibrationDialog() {
  if (!calibDlg_) {
    calibDlg_ = new CalibrationDialog(
        this, [this](const char* k) { return tr(k); }, [this] { return calibDir(); }, detectedSn());
    calibDlg_->setAttribute(Qt::WA_DeleteOnClose, false);
    connect(calibDlg_, &CalibrationDialog::downloadRequested, this, [this](const QString& sn) { startCalibDownload(sn.toStdString()); });
    connect(calibDlg_, &CalibrationDialog::imported, this, [this](const QString& sn) {
      report(jm::log::Level::Info, "studio.calib.imported", {sn.toStdString(), jm::cloud::calibPath(calibDir(), sn.toStdString())});
      scheduleRefresh();
    });
  }
  syncCalibDialog();
  calibDlg_->show();
  calibDlg_->raise();
}

// At start-up: a scanner is plugged in but its calibration is missing or damaged -> the dialog instead of a later error.
void MainWindow::checkCalibrationAtStartup() {
  if (automated() || !opt_.openProject.empty() || calibOverridden() || !opt_.replayDir.empty()) return;
  const std::string sn = detectedSn();
  if (sn.empty()) return;
  if (jm::cloud::calibrationStatus(calibDir(), sn).state == jm::cloud::CalibState::Valid) return;
  report(jm::log::Level::Info, "studio.calib.needed", {sn});
  openCalibrationDialog();
}

// "Download from server": shows the (masked) request, asks, then runs the standard polite downloader as a cancellable task.
QString MainWindow::calibDownloadPreview(const std::string& sn) const {
  const auto sec = jm::settings::loadSecrets(opt_.localConfig);
  if (!sec.secrets.hasCalibSignKey()) return {};
  return QString::fromStdString(jm::cloud::describeRequest(jm::cloud::buildFindRequest(sn, sec.secrets.calibSignKey, jm::cloud::kDefaultBaseUrl)));
}

void MainWindow::startCalibDownload(const std::string& sn) {
  if (!jm::cloud::isValidSn(sn)) {
    report(jm::log::Level::Warn, "error.cloud.badSn");
    return;
  }
  if (runner_.busy()) {
    report(jm::log::Level::Warn, "app.error.taskRunning");
    return;
  }
  const auto sec = jm::settings::loadSecrets(opt_.localConfig);
  if (!sec.secrets.hasCalibSignKey()) {
    report(jm::log::Level::Warn, "error.cloud.noKey");
    syncCalibDialog();
    return;
  }
  QString body = tr("studio.calib.confirmBody");
  body.replace("{0}", QString::fromStdString(sn)).replace("{1}", calibDownloadPreview(sn));
  if (QMessageBox::question(calibDlg_ ? static_cast<QWidget*>(calibDlg_) : this, tr("studio.calib.confirmTitle"), body) != QMessageBox::Yes) return;
  const std::string key = sec.secrets.calibSignKey;  // copied into the task; never logged
  const std::string dir = calibDir();
  calibDownloading_ = true;
  syncCalibDialog();
  startTask("app.task.calibDownload",
            [sn, key, dir](fox::app::TaskContext& ctx) -> TaskOutcome {
              static const char* stages[] = {"cloud.stage.cache", "cloud.stage.find", "cloud.stage.download", "cloud.stage.validate", "cloud.stage.done"};
              jm::cloud::CurlTransport transport;
              jm::cloud::DownloadOptions o;
              o.sn = sn;
              o.key = key;
              o.cacheDir = dir;
              o.cancelled = [&ctx] { return ctx.cancelled(); };
              o.progress = [&ctx](jm::cloud::Stage s, double f) { ctx.progress(f, stages[static_cast<int>(s)]); };
              const auto r = jm::cloud::ensureCalibration(o, transport);
              if (r.cancelled) return TaskOutcome::cancel();
              if (!r.ok()) return TaskOutcome::error(r.error.key, r.error.args);
              return TaskOutcome::success();
            },
            [this, sn](const TaskOutcome& o) {
              calibDownloading_ = false;
              syncCalibDialog();
              if (o.ok) report(jm::log::Level::Info, "studio.calib.downloaded", {sn});
              else if (o.cancelled) report(jm::log::Level::Info, "studio.calib.downloadCancelled");
              else reportOutcome(o);
            });
}

// The calibration text to store in a saved project: the one the running engine uses, else the one of the opened project,
// else the override file, else the stored file of the wanted SN. Empty when none is known (the project then has none).
void MainWindow::fillProjectCalibration(std::string* text, std::string* sn) const {
  std::string t;
  if (engineReady_ && !calibFileInUse_.empty()) readAll(calibFileInUse_, t);
  if (t.empty() && !projectCalibText_.empty()) t = projectCalibText_;
  if (t.empty()) {
    const std::string over = opt_.calibOverride.empty() ? settings_.scan.calibrationFile : opt_.calibOverride;
    if (!over.empty()) readAll(over, t);
  }
  if (t.empty()) {
    const std::string f = jm::cloud::selectStoredCalibration(calibDir(), wantedSn());
    if (!f.empty()) readAll(f, t);
  }
  const auto parsed = fox::parseCalibration(t);
  if (t.empty() || !parsed.ok) {
    text->clear();
    sn->clear();
    return;
  }
  *text = std::move(t);
  *sn = parsed.calib.devId;
}

// A project that carries its calibration: put it into the local store when the store has no valid file for that SN, and
// prefer that SN when no scanner is connected.
void MainWindow::restoreProjectCalibration(const fox::project::Project& p) {
  projectCalibText_ = p.calibrationText;
  projectCalibSn_.clear();
  if (!p.calibrationWarning.empty()) report(jm::log::Level::Warn, "studio.calib.projectDamaged", {p.calibrationWarning});
  if (p.calibrationText.empty()) return;
  const auto r = jm::cloud::ensureStoredFromText(calibDir(), p.calibrationText, p.calibrationSn);
  if (r.error) {
    std::vector<std::string> a = r.error.args;
    jm::log::warn("calib", "project calibration not usable: " + r.error.detail);
    report(jm::log::Level::Warn, r.error.key, a);
    projectCalibText_.clear();
    return;
  }
  const auto parsed = fox::parseCalibration(p.calibrationText);
  projectCalibSn_ = parsed.ok && !parsed.calib.devId.empty() ? parsed.calib.devId : p.calibrationSn;
  if (r.stored) report(jm::log::Level::Info, "studio.calib.restored", {projectCalibSn_, r.path});
  if (calibDlg_) syncCalibDialog();
}

// ---------------------------------------------------------------- --calib-smoke

namespace {
struct Checks {
  std::FILE* log = nullptr;
  int failed = 0, total = 0;
  void ok(bool c, const std::string& what) {
    ++total;
    if (!c) ++failed;
    std::printf("[calib-smoke] %s: %s\n", c ? "ok  " : "FAIL", what.c_str());
    if (log) std::fprintf(log, "%s: %s\n", c ? "ok  " : "FAIL", what.c_str());
  }
};
}  // namespace

// --open PROJECT --calib-smoke DIR --calib-src ORIGINAL_PROJECT_COPY: empty store -> dialog "missing" -> import from the copy of a
// factory project folder -> "valid" -> save a project -> reopen it from another empty store -> the calibration is restored.
// Never touches the network or a camera; the store location is switched with XDG_DATA_HOME below DIR.
void MainWindow::calibSmokeRun() {
  calibSmokeRunning_ = true;
  Checks c;
  const fs::path dir = opt_.calibSmokeDir;
  std::error_code ec;
  fs::remove_all(dir, ec);
  fs::create_directories(dir, ec);
  c.log = std::fopen((dir / "calib_smoke.log").string().c_str(), "w");
  auto spin = [&](auto cond, int ms) {
    const auto t0 = std::chrono::steady_clock::now();
    while (!cond() && std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() < ms) {
      QApplication::processEvents(QEventLoop::AllEvents, 20);
      QApplication::sendPostedEvents();
    }
    return cond();
  };
  auto shot = [&](const char* name) {
    if (calibDlg_) calibDlg_->grab().save(QString::fromStdString((dir / name).string()));
  };
  const fs::path src = opt_.calibSrc;
  std::string origText;
  readAll((src / "calib.txt").string(), origText);
  c.ok(!origText.empty(), "original calib.txt readable: " + (src / "calib.txt").string());

  const std::string sn = opt_.fakeSn;
  const fs::path storeA = dir / "storeA", storeB = dir / "storeB";
  setenv("XDG_DATA_HOME", storeA.string().c_str(), 1);
  c.ok(spin([&] { return projectLoads_ >= 1 && !runner_.busy(); }, 60000), "project opened (scans present)");

  // 1. empty store: the dialog says "missing" and offers the hint
  openCalibrationDialog();
  c.ok(calibDlg_ && calibDlg_->stateName() == "missing", "empty store: state missing");
  c.ok(calibDlg_->targetSn() == sn, "dialog shows the detected SN " + sn);
  c.ok(!calibDlg_->downloadEnabled() && !calibDlg_->downloadTip().isEmpty(), "download disabled with a tooltip when there is no vendor key");
  shot("01_missing.png");
  // 2. a file of another scanner is refused
  fs::create_directories(dir / "other", ec);
  {
    std::string t = origText;
    const auto p = t.find("DevID:" + sn);
    if (p != std::string::npos) t.replace(p, 6 + sn.size(), "DevID:OTHER9");
    std::ofstream(dir / "other" / "calib_OTHER9.txt", std::ios::binary) << t;
  }
  QString msg;
  const bool otherOk = calibDlg_->importFrom(QString::fromStdString((dir / "other" / "calib_OTHER9.txt").string()), &msg);
  c.ok(!otherOk, "file of another device refused: " + msg.toStdString());
  c.ok(calibDlg_->stateName() == "missing", "still missing after the refused import");
  // 3. import from the (copy of the) factory project folder
  const bool srcOk = calibDlg_->importFrom(QString::fromStdString(src.string()), &msg);
  c.ok(srcOk, "import from project folder: " + msg.toStdString());
  c.ok(calibDlg_->stateName() == "valid", "state valid after the import");
  std::string stored;
  readAll(jm::cloud::calibPath(calibDir(), sn), stored);
  c.ok(!stored.empty() && stored == origText, "stored file is byte-identical to the factory calib.txt");
  c.ok(wantedSn() == sn && !jm::cloud::selectStoredCalibration(calibDir(), wantedSn()).empty(), "automatic selection by SN finds it");
  shot("02_valid.png");
  // 4. the download button follows the vendor key; the confirmation text hides the secret (nothing is sent)
  {
    const fs::path cfg = dir / "local_fake.json";
    std::ofstream(cfg) << "{\"vendor\": {\"calibSignKey\": \"FAKE-SMOKE-KEY-123\"}}";
    const std::string keepCfg = opt_.localConfig;
    opt_.localConfig = cfg.string();
    syncCalibDialog();
    c.ok(calibDlg_->downloadVisible() && calibDlg_->downloadEnabled(), "download enabled when a (fake) key exists");
    const QString prev = calibDownloadPreview(sn);
    c.ok(prev.contains("***") && !prev.contains("FAKE-SMOKE-KEY-123"), "request preview masks the sign and never shows the key");
    opt_.localConfig = keepCfg;
    syncCalibDialog();
  }
  // 5. save the project: it carries calib.txt
  const std::string saved = (dir / "saved.foxproj").string();
  const int savesBefore = projectSaves_;
  saveProjectTo(saved);
  c.ok(spin([&] { return projectSaves_ > savesBefore; }, 60000), "project saved");
  std::string inProject;
  readAll(saved + "/calib.txt", inProject);
  c.ok(!inProject.empty() && inProject == origText, "saved project contains calib.txt identical to the factory file");
  // 6. reopen from another empty store: the calibration comes out of the project
  setenv("XDG_DATA_HOME", storeB.string().c_str(), 1);
  c.ok(calibDir().rfind(storeB.string(), 0) == 0, "store switched: " + calibDir());
  syncCalibDialog();
  c.ok(calibDlg_->stateName() == "missing", "second store is empty: missing");
  const int loadsBefore = projectLoads_;
  openProject(saved);
  c.ok(spin([&] { return projectLoads_ > loadsBefore && !runner_.busy(); }, 60000), "project reopened");
  std::string restored;
  readAll(jm::cloud::calibPath(calibDir(), sn), restored);
  c.ok(!restored.empty() && restored == origText, "calibration restored into the empty store from the project");
  syncCalibDialog();
  c.ok(calibDlg_->stateName() == "valid", "dialog shows valid after the restore");
  shot("03_restored.png");
  // 7. old project without calibration still opens and does not touch the store
  {
    fs::copy(saved, dir / "old.foxproj", fs::copy_options::recursive, ec);
    fs::remove(dir / "old.foxproj" / "calib.txt", ec);
    fs::remove(jm::cloud::calibPath(calibDir(), sn), ec);
    const int l2 = projectLoads_;
    openProject((dir / "old.foxproj").string());
    spin([&] { return projectLoads_ > l2 && !runner_.busy(); }, 60000);
    c.ok(projectLoads_ > l2, "project with a missing calib.txt (damaged / old) still opens");
    c.ok(!fs::exists(jm::cloud::calibPath(calibDir(), sn)), "nothing is invented for it: store stays empty");
  }
  if (calibDlg_) calibDlg_->close();
  if (c.log) std::fclose(c.log);
  std::printf("[calib-smoke] %d checks, %d failed\n", c.total, c.failed);
  calibSmokeDone_ = true;
  if (!opt_.shotPath.empty()) saveShot();
  finishRun(c.failed == 0 ? 0 : 1);
}

}  // namespace fox::studio
