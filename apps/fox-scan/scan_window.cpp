#include "scan_window.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <sstream>

#include <Eigen/Geometry>

#include "app/export_task.h"
#include "app/frame_source.h"
#include "open3d/geometry/Image.h"
#include "open3d/geometry/PointCloud.h"
#include "open3d/visualization/gui/Application.h"
#include "open3d/visualization/gui/Button.h"
#include "open3d/visualization/gui/Checkbox.h"
#include "open3d/visualization/gui/Combobox.h"
#include "open3d/visualization/gui/Dialog.h"
#include "open3d/visualization/gui/FileDialog.h"
#include "open3d/visualization/gui/ImageWidget.h"
#include "open3d/visualization/gui/Label.h"
#include "open3d/visualization/gui/Layout.h"
#include "open3d/visualization/gui/ListView.h"
#include "open3d/visualization/gui/NumberEdit.h"
#include "open3d/visualization/gui/ProgressBar.h"
#include "open3d/visualization/gui/SceneWidget.h"
#include "open3d/visualization/gui/Slider.h"
#include "open3d/visualization/gui/TextEdit.h"
#include "open3d/visualization/gui/Theme.h"
#include "open3d/visualization/rendering/Camera.h"
#include "open3d/visualization/rendering/MaterialRecord.h"
#include "open3d/visualization/rendering/Open3DScene.h"

namespace gui = open3d::visualization::gui;
namespace rend = open3d::visualization::rendering;
namespace fs = std::filesystem;
using fox::app::Action;
using fox::app::Phase;
using fox::app::TaskOutcome;

namespace fox::scan {

namespace {

std::shared_ptr<open3d::geometry::Image> toImage(const cv::Mat& rgb) {
  auto img = std::make_shared<open3d::geometry::Image>();
  img->Prepare(rgb.cols, rgb.rows, 3, 1);
  for (int y = 0; y < rgb.rows; ++y) std::memcpy(img->data_.data() + size_t(y) * rgb.cols * 3, rgb.ptr(y), size_t(rgb.cols) * 3);
  return img;
}

std::shared_ptr<open3d::geometry::Image> placeholder(int w, int h) {
  auto img = std::make_shared<open3d::geometry::Image>();
  img->Prepare(w, h, 3, 1);
  std::fill(img->data_.begin(), img->data_.end(), uint8_t(40));
  return img;
}

std::string homeDir() {
  const char* h = std::getenv("HOME");
  return h ? h : ".";
}

const char* kExportExt[] = {".ply", ".stl", ".obj", ".ply", ".asc"};

}  // namespace

struct ScanWindow::Widgets {
  std::shared_ptr<gui::ScrollableVert> left;
  std::shared_ptr<gui::VGrid> grid;
  std::shared_ptr<gui::SceneWidget> scene;
  std::shared_ptr<gui::Vert> bar, msgPanel;
  std::shared_ptr<gui::ScrollableVert> right;
  std::shared_ptr<gui::Label> titleA, titleB, titleMsg, status1, status2, status3, taskText, hint, cameraState, summary, slamLabel;
  std::shared_ptr<gui::Label> titleScans, titleFrames, selCount;
  std::shared_ptr<gui::ListView> scanList, frameList;
  std::shared_ptr<gui::Checkbox> chkVisible, chkKeyOnly, chkViewKey, chkFollow, chkColor;
  std::shared_ptr<gui::Button> newScan, deleteScan, moveNew, copyNew, selAll, invert, deleteExcess, continueNoPlane, align, undoAlign, alignManual, finishPick;
  std::shared_ptr<gui::Label> turntableState, alignTitle;
  std::shared_ptr<gui::NumberEdit> setMinFirst;
  std::shared_ptr<gui::ImageWidget> imgA, imgB;
  std::shared_ptr<gui::Button> connect, start, pause, stop, reset, exportBtn, settings, resetView, clearMsg, cancel;
  std::shared_ptr<gui::Button> saveProj, saveProjAs, openProj;
  std::shared_ptr<gui::ProgressBar> progress;
  std::shared_ptr<gui::ListView> messages;
  // Dialog state
  std::shared_ptr<gui::Combobox> setLang, setExposure, setMode, setGpu, setDevice, expType, setOrient, setRot;
  std::shared_ptr<gui::TextEdit> setCalib, setRecDir;
  std::shared_ptr<gui::NumberEdit> setFrames, expRes, expGap, expVoxel, expTrim, expIsland, expFill, expKeep, setTtUp, setTtDown, setTtRadius;
  std::shared_ptr<gui::Checkbox> setTtEnable, setRecRaw;
  std::shared_ptr<gui::Combobox> manSrc;
  std::shared_ptr<gui::ListView> manPairs;
  std::shared_ptr<gui::TextEdit> manLine;
  std::shared_ptr<gui::Checkbox> manRefine;
  std::shared_ptr<gui::Label> manInfo;
  std::shared_ptr<gui::Checkbox> expWatertight, expFactoryLevel;
  // Scan options (factory Easy Scan panel)
  std::shared_ptr<gui::Label> optTitle, optBrightness, optSensitivity, optQuality, optSlam;
  std::shared_ptr<gui::Slider> sldBrightness, sldSensitivity;
  std::shared_ptr<gui::Combobox> cmbQuality, cmbSlam, expPreset;
  std::string lastStatus1, lastStatus2, lastStatus3;
  std::chrono::steady_clock::time_point smokeStart = std::chrono::steady_clock::now(), smokeEnd{};
};

ScanWindow::ScanWindow(const Options& opt, jm::settings::Settings settings, const jm::i18n::Translator& ui,
                       const jm::i18n::Translator& en, fox::app::MessageBoard& board)
    : gui::Window(ui.tr("app.title"), 1500, 900),
      opt_(opt), settings_(std::move(settings)), ui_(ui), en_(en), board_(board), w_(std::make_unique<Widgets>()) {
  session_.setMode(settings_.scan.scanMode == "hand" ? fox::app::ScanMode::Hand : fox::app::ScanMode::Table);
  session_.setFrameLimit(settings_.scan.scanFrameCount);
  SetSize(gui::Size(int(1800 * GetScaling()), int(1100 * GetScaling())));
  buildUi();
  applyTexts();
  engine_.setUpdateCallback([this] { scheduleRefresh(); });
  closeConfirmed_ = !opt_.smokeOutput.empty();  // the automated run never waits for an answer
  SetOnClose([this] {
    if (!closeConfirmed_ && projectModified()) {
      askUnsaved([this] {
        closeConfirmed_ = true;
        Close();
      });
      return false;
    }
    shutdown();
    return true;
  });
  follow_ = settings_.view.followCamera;
  w_->chkFollow->SetChecked(follow_);
  SetOnTickEvent([this] {
    if (!opt_.smokeOutput.empty()) smokeStep();
    return followTick();
  });
  updateButtons();
}

ScanWindow::~ScanWindow() { shutdown(); }

void ScanWindow::shutdown() {
  if (shutDown_) return;
  shutDown_ = true;
  alive_->store(false);
  runner_.cancel();
  runner_.wait();
  engine_.stop();
  // Filament refuses to destroy a material instance that a renderable still uses: empty the scene first.
  if (w_ && w_->scene && w_->scene->GetScene()) {
    w_->scene->GetScene()->ShowAxes(false);
    w_->scene->GetScene()->ClearGeometry();
  }
}

void ScanWindow::post(std::function<void()> f) {
  auto alive = alive_;
  gui::Application::GetInstance().PostToMainThread(this, [alive, f = std::move(f)] {
    if (alive->load()) f();
  });
}

void ScanWindow::scheduleRefresh() {
  if (refreshPending_.exchange(true)) return;
  post([this] {
    refreshPending_ = false;
    refresh();
  });
}

void ScanWindow::report(jm::log::Level l, const std::string& key, const std::vector<std::string>& args) {
  board_.report(l, key, args);
  scheduleRefresh();
}

void ScanWindow::reportOutcome(const TaskOutcome& o) {
  if (o.ok) return;
  report(o.cancelled ? jm::log::Level::Info : jm::log::Level::Error, o.key, o.args);
}

// ---------------------------------------------------------------- UI construction

void ScanWindow::buildUi() {
  const auto& theme = GetTheme();
  const int em = theme.font_size;
  w_->left = std::make_shared<gui::ScrollableVert>(em / 2, gui::Margins(em / 2));
  w_->scene = std::make_shared<gui::SceneWidget>();
  w_->scene->SetScene(std::make_shared<rend::Open3DScene>(GetRenderer()));
  w_->scene->GetScene()->SetBackground({0.08f, 0.08f, 0.1f, 1.f});
  w_->scene->GetScene()->ShowAxes(true);
  w_->scene->SetViewControls(gui::SceneWidget::Controls::ROTATE_CAMERA);

  w_->grid = std::make_shared<gui::VGrid>(2, em / 3);
  auto mk = [&](std::shared_ptr<gui::Button>& b, void (ScanWindow::*fn)()) {
    b = std::make_shared<gui::Button>("");
    b->SetOnClicked([this, fn] { (this->*fn)(); });
    w_->grid->AddChild(b);
  };
  w_->titleA = std::make_shared<gui::Label>("");
  w_->imgA = std::make_shared<gui::ImageWidget>(placeholder(384, 216));
  w_->titleB = std::make_shared<gui::Label>("");
  w_->imgB = std::make_shared<gui::ImageWidget>(placeholder(288, 162));
  mk(w_->connect, &ScanWindow::doConnect);
  mk(w_->start, &ScanWindow::doStart);
  mk(w_->pause, &ScanWindow::doPauseResume);
  w_->stop = std::make_shared<gui::Button>("");
  w_->stop->SetOnClicked([this] { doStop(false); });
  w_->grid->AddChild(w_->stop);
  mk(w_->reset, &ScanWindow::doReset);
  mk(w_->exportBtn, &ScanWindow::doExportDialog);
  w_->saveProj = std::make_shared<gui::Button>("");
  w_->saveProj->SetOnClicked([this] { doSaveProject(false); });
  w_->grid->AddChild(w_->saveProj);
  w_->saveProjAs = std::make_shared<gui::Button>("");
  w_->saveProjAs->SetOnClicked([this] { doSaveProject(true); });
  w_->grid->AddChild(w_->saveProjAs);
  mk(w_->openProj, &ScanWindow::doOpenProject);
  mk(w_->settings, &ScanWindow::showSettings);
  mk(w_->resetView, &ScanWindow::resetCamera);
  w_->cameraState = std::make_shared<gui::Label>("");
  w_->left->AddChild(w_->cameraState);
  w_->slamLabel = std::make_shared<gui::Label>("");
  w_->left->AddChild(w_->slamLabel);
  w_->left->AddChild(w_->grid);
  // Scan options of the factory Easy Scan panel (set before the scan; locked while scanning).
  w_->optTitle = std::make_shared<gui::Label>("");
  w_->optBrightness = std::make_shared<gui::Label>("");
  w_->optSensitivity = std::make_shared<gui::Label>("");
  w_->optQuality = std::make_shared<gui::Label>("");
  w_->optSlam = std::make_shared<gui::Label>("");
  w_->sldBrightness = std::make_shared<gui::Slider>(gui::Slider::INT);
  w_->sldBrightness->SetLimits(1, 9);
  w_->sldBrightness->SetValue(settings_.scan.brightness);
  w_->sldSensitivity = std::make_shared<gui::Slider>(gui::Slider::INT);
  w_->sldSensitivity->SetLimits(1, 10);
  w_->sldSensitivity->SetValue(settings_.scan.sensitivity);
  w_->cmbQuality = std::make_shared<gui::Combobox>();
  w_->cmbQuality->AddItem(tr("app.opt.quality.normal").c_str());
  w_->cmbQuality->AddItem(tr("app.opt.quality.fine").c_str());
  w_->cmbQuality->SetSelectedIndex(settings_.scan.quality == "fine" ? 1 : 0);
  w_->cmbSlam = std::make_shared<gui::Combobox>();
  w_->cmbSlam->AddItem(tr("app.opt.slam.texture").c_str());
  w_->cmbSlam->AddItem(tr("app.opt.slam.geometry").c_str());
  w_->cmbSlam->SetSelectedIndex(settings_.scan.slamMode == "geometry" ? 1 : 0);
  w_->optBrightness->SetTooltip(tr("app.opt.brightness.tip").c_str());
  w_->sldBrightness->SetTooltip(tr("app.opt.brightness.tip").c_str());
  w_->optSensitivity->SetTooltip(tr("app.opt.sensitivity.tip").c_str());
  w_->sldSensitivity->SetTooltip(tr("app.opt.sensitivity.tip").c_str());
  w_->optQuality->SetTooltip(tr("app.opt.quality.tip").c_str());
  w_->cmbQuality->SetTooltip(tr("app.opt.quality.tip").c_str());
  w_->optSlam->SetTooltip(tr("app.opt.slam.tip").c_str());
  w_->cmbSlam->SetTooltip(tr("app.opt.slam.tip").c_str());
  w_->sldBrightness->SetOnValueChanged([this](double) { onScanOptionChanged(); });
  w_->sldSensitivity->SetOnValueChanged([this](double) { onScanOptionChanged(); });
  w_->cmbQuality->SetOnValueChanged([this](const char*, int) { onScanOptionChanged(); });
  w_->cmbSlam->SetOnValueChanged([this](const char*, int) { onScanOptionChanged(); });
  w_->left->AddFixed(em / 3);
  w_->left->AddChild(w_->optTitle);
  w_->left->AddChild(w_->optBrightness);
  w_->left->AddChild(w_->sldBrightness);
  w_->left->AddChild(w_->optSensitivity);
  w_->left->AddChild(w_->sldSensitivity);
  w_->left->AddChild(w_->optQuality);
  w_->left->AddChild(w_->cmbQuality);
  w_->left->AddChild(w_->optSlam);
  w_->left->AddChild(w_->cmbSlam);
  w_->chkColor = std::make_shared<gui::Checkbox>(tr("app.opt.colorScanning").c_str());
  w_->chkColor->SetChecked(fox::app::effectiveColorScanning(settings_));
  w_->chkColor->SetTooltip(tr("app.opt.colorScanning.tip").c_str());
  w_->chkColor->SetOnChecked([this](bool on) { onColorScanningToggled(on); });
  w_->left->AddChild(w_->chkColor);
  w_->left->AddFixed(em / 3);
  w_->chkFollow = std::make_shared<gui::Checkbox>(tr("app.chk.follow").c_str());
  w_->chkFollow->SetOnChecked([this](bool on) {
    follow_ = on;
    if (!on) followHaveTarget_ = followHaveCur_ = false;
  });
  w_->left->AddChild(w_->chkFollow);
  w_->hint = std::make_shared<gui::Label>("");
  w_->left->AddChild(w_->hint);
  w_->summary = std::make_shared<gui::Label>("");
  w_->left->AddChild(w_->summary);
  w_->left->AddFixed(em / 3);
  w_->left->AddChild(w_->titleA);
  w_->left->AddChild(w_->imgA);
  w_->left->AddChild(w_->titleB);
  w_->left->AddChild(w_->imgB);
  w_->left->AddFixed(em / 3);
  w_->titleMsg = std::make_shared<gui::Label>("");
  w_->messages = std::make_shared<gui::ListView>();
  w_->messages->SetMaxVisibleItems(4);
  w_->clearMsg = std::make_shared<gui::Button>("");
  w_->clearMsg->SetOnClicked([this] {
    board_.clear();
    scheduleRefresh();
  });
  w_->msgPanel = std::make_shared<gui::Vert>(em / 4, gui::Margins(em / 2, em / 4));
  auto msgHead = std::make_shared<gui::Horiz>(em);
  msgHead->AddChild(w_->titleMsg);
  msgHead->AddStretch();
  msgHead->AddChild(w_->clearMsg);
  w_->msgPanel->AddChild(msgHead);
  w_->msgPanel->AddChild(w_->messages);

  // Status bar: always visible, shows the background task progress in every state.
  w_->bar = std::make_shared<gui::Vert>(0, gui::Margins(em / 2, em / 4));
  w_->status1 = std::make_shared<gui::Label>("");
  w_->status2 = std::make_shared<gui::Label>("");
  w_->taskText = std::make_shared<gui::Label>("");
  w_->progress = std::make_shared<gui::ProgressBar>();
  w_->cancel = std::make_shared<gui::Button>("");
  w_->cancel->SetOnClicked([this] {
    runner_.cancel();
    scheduleRefresh();
  });
  auto row1 = std::make_shared<gui::Horiz>(em);
  row1->AddChild(w_->status1);
  row1->AddStretch();
  row1->AddChild(w_->taskText);
  auto row2 = std::make_shared<gui::Horiz>(em);
  row2->AddChild(w_->status2);
  row2->AddStretch();
  row2->AddChild(w_->cancel);
  w_->status3 = std::make_shared<gui::Label>("");
  w_->status3->SetTextColor(gui::Color(1.f, 0.55f, 0.2f));
  w_->bar->AddChild(row1);
  w_->bar->AddChild(row2);
  w_->bar->AddChild(w_->status3);
  w_->bar->AddChild(w_->progress);

  // Scan list panel (right): scans of the session, frames of the selected scan, move/copy to a new scan.
  w_->right = std::make_shared<gui::ScrollableVert>(em / 2, gui::Margins(em / 2));
  w_->titleScans = std::make_shared<gui::Label>("");
  w_->scanList = std::make_shared<gui::ListView>();
  w_->scanList->SetMaxVisibleItems(5);
  w_->scanList->SetOnValueChanged([this](const char*, bool) {
    const int row = w_->scanList->GetSelectedIndex();
    if (row >= 0 && row < int(scanRowIds_.size()) && scanRowIds_[row] != selScan_) {
      selScan_ = scanRowIds_[row];
      selFrames_.clear();
    }
    panelDirty_ = true;
    scheduleRefresh();
  });
  w_->chkVisible = std::make_shared<gui::Checkbox>(tr("app.chk.visible").c_str());
  w_->chkVisible->SetOnChecked([this](bool on) {
    if (selScan_ < 0 || session_.phase() == Phase::Optimising) return;
    const auto r = engine_.setScanVisible(selScan_, on);
    if (!r.ok) report(jm::log::Level::Warn, r.errorKey);
    panelDirty_ = true;
  });
  w_->newScan = std::make_shared<gui::Button>("");
  w_->newScan->SetOnClicked([this] { doNewScan(); });
  w_->deleteScan = std::make_shared<gui::Button>("");
  w_->deleteScan->SetOnClicked([this] { doDeleteScan(); });
  w_->titleFrames = std::make_shared<gui::Label>("");
  w_->chkKeyOnly = std::make_shared<gui::Checkbox>(tr("app.chk.keyOnly").c_str());
  w_->chkKeyOnly->SetOnChecked([this](bool on) {
    keyOnly_ = on;
    panelDirty_ = true;
    scheduleRefresh();
  });
  w_->chkViewKey = std::make_shared<gui::Checkbox>(tr("app.chk.viewKey").c_str());
  w_->chkViewKey->SetChecked(viewKey_);
  w_->chkViewKey->SetOnChecked([this](bool on) {
    viewKey_ = on;
    scheduleRefresh();
  });
  w_->frameList = std::make_shared<gui::ListView>();
  w_->frameList->SetMaxVisibleItems(12);
  w_->frameList->SetOnValueChanged([this](const char*, bool) {
    const int row = w_->frameList->GetSelectedIndex();
    if (row >= 0 && row < int(frameRowIdx_.size())) {
      const int idx = frameRowIdx_[row];
      if (!selFrames_.erase(idx)) selFrames_.insert(idx);
    }
    panelDirty_ = true;
    scheduleRefresh();
  });
  w_->selCount = std::make_shared<gui::Label>("");
  w_->selAll = std::make_shared<gui::Button>("");
  w_->selAll->SetOnClicked([this] { selectFrames(false); });
  w_->invert = std::make_shared<gui::Button>("");
  w_->invert->SetOnClicked([this] { selectFrames(true); });
  w_->moveNew = std::make_shared<gui::Button>("");
  w_->moveNew->SetOnClicked([this] { doMoveFrames(false); });
  w_->copyNew = std::make_shared<gui::Button>("");
  w_->copyNew->SetOnClicked([this] { doMoveFrames(true); });
  w_->right->AddChild(w_->titleScans);
  w_->right->AddChild(w_->scanList);
  w_->right->AddChild(w_->chkVisible);
  auto scanBtns = std::make_shared<gui::VGrid>(2, em / 3);
  scanBtns->AddChild(w_->newScan);
  scanBtns->AddChild(w_->deleteScan);
  w_->right->AddChild(scanBtns);
  w_->right->AddFixed(em / 2);
  w_->right->AddChild(w_->chkViewKey);
  w_->right->AddFixed(em / 3);
  w_->right->AddChild(w_->titleFrames);
  w_->right->AddChild(w_->chkKeyOnly);
  w_->right->AddChild(w_->frameList);
  w_->right->AddChild(w_->selCount);
  auto selBtns = std::make_shared<gui::VGrid>(2, em / 3);
  selBtns->AddChild(w_->selAll);
  selBtns->AddChild(w_->invert);
  selBtns->AddChild(w_->moveNew);
  selBtns->AddChild(w_->copyNew);
  w_->right->AddChild(selBtns);
  w_->right->AddFixed(em / 2);
  w_->turntableState = std::make_shared<gui::Label>("");
  w_->deleteExcess = std::make_shared<gui::Button>("");
  w_->deleteExcess->SetOnClicked([this] { doDeleteExcess(); });
  w_->continueNoPlane = std::make_shared<gui::Button>("");
  w_->continueNoPlane->SetOnClicked([this] {
    engine_.continueWithoutTurntable();
    report(jm::log::Level::Info, "app.info.turntableSkipped");
  });
  w_->right->AddChild(w_->turntableState);
  auto ttBtns = std::make_shared<gui::VGrid>(2, em / 3);
  ttBtns->AddChild(w_->deleteExcess);
  ttBtns->AddChild(w_->continueNoPlane);
  w_->right->AddChild(ttBtns);
  w_->right->AddFixed(em / 2);
  w_->alignTitle = std::make_shared<gui::Label>("");
  w_->align = std::make_shared<gui::Button>("");
  w_->align->SetOnClicked([this] { doAlign(); });
  w_->undoAlign = std::make_shared<gui::Button>("");
  w_->undoAlign->SetOnClicked([this] { doUndoAlign(); });
  w_->alignManual = std::make_shared<gui::Button>("");
  w_->alignManual->SetOnClicked([this] { doManualAlign(); });
  w_->finishPick = std::make_shared<gui::Button>("");
  w_->finishPick->SetOnClicked([this] { finishPicking(); });
  w_->right->AddChild(w_->alignTitle);
  auto alBtns = std::make_shared<gui::VGrid>(2, em / 3);
  alBtns->AddChild(w_->align);
  alBtns->AddChild(w_->undoAlign);
  alBtns->AddChild(w_->alignManual);
  alBtns->AddChild(w_->finishPick);
  w_->right->AddChild(alBtns);
  w_->scene->SetOnPointsPicked([this](const std::map<std::string, std::vector<std::pair<size_t, Eigen::Vector3d>>>& m, int) {
    onPointsPicked(m);
  });

  AddChild(w_->left);
  AddChild(w_->right);
  AddChild(w_->msgPanel);
  AddChild(w_->scene);
  AddChild(w_->bar);
}

void ScanWindow::applyTexts() {
  w_->optTitle->SetText(tr("app.panel.scanOptions").c_str());
  w_->optBrightness->SetText(tr("app.opt.brightness").c_str());
  w_->optSensitivity->SetText(tr("app.opt.sensitivity").c_str());
  w_->optQuality->SetText(tr("app.opt.quality").c_str());
  w_->optSlam->SetText(tr("app.opt.slam").c_str());
  w_->titleA->SetText(tr("app.panel.cameraA").c_str());
  w_->titleB->SetText(tr("app.panel.cameraB").c_str());
  w_->titleMsg->SetText(tr("app.panel.messages").c_str());
  w_->stop->SetText(tr("app.btn.stop").c_str());
  w_->reset->SetText(tr("app.btn.reset").c_str());
  w_->exportBtn->SetText(tr("app.btn.export").c_str());
  w_->saveProj->SetText(tr("app.btn.saveProject").c_str());
  w_->saveProjAs->SetText(tr("app.btn.saveProjectAs").c_str());
  w_->openProj->SetText(tr("app.btn.openProject").c_str());
  w_->settings->SetText(tr("app.btn.settings").c_str());
  w_->resetView->SetText(tr("app.btn.resetView").c_str());
  w_->clearMsg->SetText(tr("app.btn.clearMessages").c_str());
  w_->cancel->SetText(tr("action.cancel").c_str());
  w_->titleScans->SetText(tr("app.panel.scans").c_str());
  w_->titleFrames->SetText(tr("app.panel.frames").c_str());
  w_->newScan->SetText(tr("app.btn.newScan").c_str());
  w_->deleteScan->SetText(tr("app.btn.deleteScan").c_str());
  w_->selAll->SetText(tr("app.btn.selectAll").c_str());
  w_->invert->SetText(tr("app.btn.invertSel").c_str());
  w_->moveNew->SetText(tr("app.btn.moveToNew").c_str());
  w_->copyNew->SetText(tr("app.btn.copyToNew").c_str());
  w_->deleteExcess->SetText(tr("app.btn.deleteExcess").c_str());
  w_->continueNoPlane->SetText(tr("app.btn.continueNoPlane").c_str());
  w_->alignTitle->SetText(tr("app.panel.align").c_str());
  w_->align->SetText(tr("app.btn.align").c_str());
  w_->undoAlign->SetText(tr("app.btn.undoAlign").c_str());
  w_->alignManual->SetText(tr("app.btn.alignManual").c_str());
  w_->finishPick->SetText(tr("app.btn.finishPick").c_str());
}

std::string ScanWindow::wrap(const std::string& text, size_t width) const {
  std::istringstream in(text);
  std::string word, line, out;
  while (in >> word) {
    if (!line.empty() && line.size() + 1 + word.size() > width) {
      out += line + "\n";
      line.clear();
    }
    line += (line.empty() ? "" : " ") + word;
  }
  return out + line;
}

void ScanWindow::Layout(const gui::LayoutContext& ctx) {
  const gui::Rect r = GetContentRect();
  const int em = ctx.theme.font_size;
  const int leftW = std::min(22 * em, r.width * 3 / 10);
  const int rightW = std::min(21 * em, r.width * 3 / 10);
  const int barH = 8 * em;
  const int msgH = 8 * em;
  w_->left->SetFrame(gui::Rect(r.x, r.y, leftW, r.height - barH - msgH));
  w_->scene->SetFrame(gui::Rect(r.x + leftW, r.y, r.width - leftW - rightW, r.height - barH - msgH));
  w_->right->SetFrame(gui::Rect(r.GetRight() - rightW, r.y, rightW, r.height - barH - msgH));
  w_->right->Layout(ctx);
  w_->msgPanel->SetFrame(gui::Rect(r.x, r.GetBottom() - barH - msgH, r.width, msgH));
  w_->bar->SetFrame(gui::Rect(r.x, r.GetBottom() - barH, r.width, barH));
  w_->left->Layout(ctx);
  w_->msgPanel->Layout(ctx);
  w_->bar->Layout(ctx);
}

// ---------------------------------------------------------------- state -> widgets

void ScanWindow::updateButtons() {
  const Phase p = session_.phase();
  const bool busy = runner_.busy();
  auto en = [](std::shared_ptr<gui::Button>& b, bool on) { b->SetEnabled(on); };
  w_->connect->SetText(tr(p == Phase::Disconnected || p == Phase::Connecting ? "app.btn.connect" : "app.btn.disconnect").c_str());
  en(w_->connect, session_.can(Action::Connect) || session_.can(Action::Disconnect));
  const bool resume = session_.can(Action::Resume);
  w_->start->SetText(tr(resume ? "app.btn.continue" : "app.btn.start").c_str());
  w_->start->SetEnabled(session_.can(Action::StartScan) || resume);
  w_->pause->SetText(tr("app.btn.pause").c_str());
  en(w_->pause, session_.can(Action::Pause));
  en(w_->stop, session_.can(Action::Stop));
  en(w_->reset, session_.can(Action::Reset));
  en(w_->exportBtn, session_.can(Action::Export));
  en(w_->saveProj, projectOpAllowed(false));
  en(w_->saveProjAs, projectOpAllowed(false));
  en(w_->openProj, projectOpAllowed(true));
  en(w_->settings, true);
  en(w_->cancel, busy);
  const bool optionsEditable = p != Phase::Scanning && p != Phase::Paused && p != Phase::Optimising;
  w_->sldBrightness->SetEnabled(optionsEditable);
  w_->sldSensitivity->SetEnabled(optionsEditable);
  w_->cmbQuality->SetEnabled(optionsEditable);
  w_->cmbSlam->SetEnabled(optionsEditable);
  w_->chkColor->SetEnabled(optionsEditable && p != Phase::Connecting && settings_.scan.slamMode == "geometry");  // texture: forced on
  const fox::app::EngineStatus st = engine_.status();
  const char* hint = "app.hint.disconnected";
  switch (p) {
    case Phase::Preview: hint = session_.hasData() ? "app.hint.hasData" : "app.hint.preview"; break;
    case Phase::Scanning: hint = st.tracking == fox::app::Tracking::Lost && st.fusedFrames > 0 ? "app.hint.lost" : "app.hint.scanning"; break;
    case Phase::Paused: hint = "app.hint.paused"; break;
    case Phase::Optimising: hint = "app.hint.optimising"; break;
    case Phase::Review: hint = st.sourceUp && opt_.replayDir.empty() ? "app.hint.reviewCamera" : "app.hint.review"; break;
    case Phase::Connecting: hint = "app.hint.connecting"; break;
    default: break;
  }
  w_->hint->SetText(wrap(tr(hint)).c_str());
  // The camera keeps streaming (preview, LED strobing) in every connected phase, also after Stop: say so.
  const bool camOn = st.sourceUp && p != Phase::Disconnected && p != Phase::Connecting;
  const bool replay = !opt_.replayDir.empty();
  const bool ledOff = camOn && !replay && !engine_.colorScanning();
  w_->cameraState->SetText(wrap(tr(ledOff ? "app.status.ledOff"
                                          : camOn ? (replay ? "app.status.cameraReplay" : "app.status.cameraActive") : "app.status.cameraOff")).c_str());
  w_->cameraState->SetTextColor(camOn && !replay ? gui::Color(1.f, 0.6f, 0.15f) : gui::Color(0.7f, 0.7f, 0.7f));
  if (st.fusedFrames > 0 || st.lostFrames > 0)
    w_->summary->SetText(wrap(tr("app.summary.scan", {std::to_string(st.fusedFrames), std::to_string(st.keyframes), std::to_string(st.lostFrames),
                                                        std::to_string(st.relocalisations)})).c_str());
  else
    w_->summary->SetText("");
  const bool edit = session_.can(Action::EditScans) && !busy;
  const bool selected = selScan_ >= 0;
  en(w_->newScan, session_.can(Action::NewScan) && !busy);
  en(w_->deleteScan, edit && selected);
  en(w_->moveNew, edit && !selFrames_.empty());
  en(w_->copyNew, edit && !selFrames_.empty());
  en(w_->selAll, edit && selected);
  en(w_->invert, edit && selected);
  w_->chkVisible->SetEnabled(selected && p != Phase::Optimising);
  const bool searching = st.turntable == fox::app::TurntableState::Searching || st.turntable == fox::app::TurntableState::Failed;
  en(w_->deleteExcess, edit && selected && st.turntable == fox::app::TurntableState::Active);
  en(w_->continueNoPlane, searching);
  std::string tt = tr(fox::app::turntableStateKey(st.turntable));
  if (st.turntable == fox::app::TurntableState::Failed && !st.turntableReason.empty())
    tt += ": " + tr(fox::app::turntableReasonKey(st.turntableReason).c_str());
  w_->turntableState->SetText(wrap(tt).c_str());
  int others = 0;  // visible scans besides the selected one
  if (listing_)
    for (const auto& si : listing_->scans) others += si.visible && si.id != selScan_ ? 1 : 0;
  const bool canAlign = edit && selected && others > 0 && !picking_;
  en(w_->align, canAlign);
  en(w_->alignManual, canAlign);
  en(w_->undoAlign, edit && engine_.canUndoAlign() && !picking_);
  en(w_->finishPick, picking_);
}

void ScanWindow::resetCamera() {
  auto scene = w_->scene->GetScene();
  open3d::geometry::AxisAlignedBoundingBox bb;
  const bool any = scene->HasGeometry("model") || scene->HasGeometry("frame") || !liveGeoms_.empty();
  if (any) bb = scene->GetBoundingBox();
  Eigen::Vector3d c = any ? Eigen::Vector3d(bb.GetCenter()) : Eigen::Vector3d(0, 0, 320);
  Eigen::Vector3d ext = any ? Eigen::Vector3d(bb.GetExtent()) : Eigen::Vector3d(200, 200, 150);
  if (!any) {
    bb = open3d::geometry::AxisAlignedBoundingBox(c - Eigen::Vector3d(100, 100, 80), c + Eigen::Vector3d(100, 100, 80));
    ext = bb.GetExtent();
  }
  const Eigen::Vector3f cf = c.cast<float>();
  w_->scene->SetupCamera(60.f, bb, cf);
  // View from behind the scanner: x right, y down, z into the scene (camera A frame of the first frame).
  const float d = float(std::max(60.0, ext.maxCoeff() * 1.8));
  w_->scene->GetScene()->GetCamera()->LookAt(cf, cf + Eigen::Vector3f(0, 0, -d),
                                                         fox::app::upInCameraFrame(orientation(), portraitRotation()).cast<float>());
  cameraPlaced_ = true;
  followHaveCur_ = false;
}

void ScanWindow::clearLiveGeometry() {
  auto scene = w_->scene->GetScene();
  if (scene->HasGeometry("model")) scene->RemoveGeometry("model");
  for (const auto& kv : liveGeoms_)
    if (scene->HasGeometry(kv.second.name)) scene->RemoveGeometry(kv.second.name);
  liveGeoms_.clear();
  baseShown_ = 0;
  seenModel_ = 0;
}

// Live view like the factory (re/notes/live_view.md): every recent tracked frame is its own point set; the newest one
// (while scanning) is bright green with a slightly larger point size, the older ones use their camera-B colour or
// uniform blue. Older frames are merged by the engine into the base batch (deviation: the factory keeps all frames
// separate), which is re-uploaded only when its version changes. No triangles are drawn live.
void ScanWindow::updateModelGeometry(const fox::app::ModelSnapshot& m, const rend::MaterialRecord& matOld) {
  auto scene = w_->scene->GetScene();
  const bool scanning = session_.phase() == Phase::Scanning;
  const bool colour = settings_.scan.liveColor;
  const float baseSize = matOld.point_size;
  const auto baseColor = [&](size_t i, const std::vector<cv::Vec3b>& cols) {
    if (!colour || i >= cols.size()) return Eigen::Vector3d(fox::app::kUniformFrameColor.r / 255.0, fox::app::kUniformFrameColor.g / 255.0,
                                                           fox::app::kUniformFrameColor.b / 255.0);
    return Eigen::Vector3d(cols[i][2] / 255.0, cols[i][1] / 255.0, cols[i][0] / 255.0);
  };
  // 1. merged batch
  const uint64_t ver = m.base ? m.base->version : 0;
  if (ver != baseShown_ || (!m.base && scene->HasGeometry("model"))) {
    if (scene->HasGeometry("model")) scene->RemoveGeometry("model");
    baseShown_ = ver;
    if (m.base && !m.base->points.empty()) {
      auto pc = std::make_shared<open3d::geometry::PointCloud>();
      pc->points_.reserve(m.base->points.size());
      pc->colors_.reserve(m.base->points.size());
      for (size_t i = 0; i < m.base->points.size(); ++i) {
        pc->points_.emplace_back(m.base->points[i].x(), m.base->points[i].y(), m.base->points[i].z());
        pc->colors_.push_back(baseColor(i, m.base->colors));
      }
      scene->AddGeometry("model", pc.get(), matOld);
    }
  }
  // 2. recent frames: remove the ones that were merged / replaced, add new ones, recolour the previous newest
  std::set<int> now;
  for (const auto& f : m.recent) now.insert(f->index);
  for (auto it = liveGeoms_.begin(); it != liveGeoms_.end();) {
    if (!now.count(it->first)) {
      if (scene->HasGeometry(it->second.name)) scene->RemoveGeometry(it->second.name);
      it = liveGeoms_.erase(it);
    } else {
      ++it;
    }
  }
  const int newest = scanning && !m.recent.empty() ? m.recent.back()->index : -1;
  const Eigen::Matrix4d T = m.recentTransform;
  const bool identity = T.isIdentity(1e-12);
  for (const auto& f : m.recent) {
    const bool isNewest = f->index == newest;
    auto it = liveGeoms_.find(f->index);
    if (it != liveGeoms_.end() && it->second.newest == isNewest) continue;
    if (it != liveGeoms_.end() && scene->HasGeometry(it->second.name)) scene->RemoveGeometry(it->second.name);
    auto pc = std::make_shared<open3d::geometry::PointCloud>();
    pc->points_.reserve(f->points.size());
    pc->colors_.reserve(f->points.size());
    const Eigen::Vector3d green(fox::app::kNewestFrameColor.r / 255.0, fox::app::kNewestFrameColor.g / 255.0, fox::app::kNewestFrameColor.b / 255.0);
    for (size_t i = 0; i < f->points.size(); ++i) {
      Eigen::Vector3d p(f->points[i].x(), f->points[i].y(), f->points[i].z());
      if (!identity) p = T.topLeftCorner<3, 3>() * p + T.topRightCorner<3, 1>();
      pc->points_.push_back(p);
      pc->colors_.push_back(isNewest ? green : baseColor(i, f->colors));
    }
    rend::MaterialRecord mat = matOld;
    if (isNewest) mat.point_size = baseSize * float(fox::app::kNewestFramePointSize / fox::app::kOldFramePointSize);
    const std::string name = "lf_" + std::to_string(f->index);
    if (scene->HasGeometry(name)) scene->RemoveGeometry(name);
    if (!pc->points_.empty()) {
      scene->AddGeometry(name, pc.get(), mat);
      // Filament draws higher priority values later; "always on top" (factory depth func ALWAYS) cannot be set through MaterialRecord.
      scene->GetScene()->SetGeometryPriority(name, isNewest ? 7 : 4);
    }
    liveGeoms_[f->index] = LiveGeom{name, isNewest};
  }
  const bool any = !m.recent.empty() || (m.base && !m.base->points.empty());
  if (any && (!session_.hasData() || m.frames <= 1)) resetCamera();
  updateFollowTarget(m);
}

void ScanWindow::updateScene(bool force) {
  const auto cloudOf = [](const std::vector<Eigen::Vector3f>& pts, const std::vector<cv::Vec3b>& cols) {
    auto pc = std::make_shared<open3d::geometry::PointCloud>();
    pc->points_.reserve(pts.size());
    pc->colors_.reserve(pts.size());
    for (size_t i = 0; i < pts.size(); ++i) {
      pc->points_.emplace_back(pts[i].x(), pts[i].y(), pts[i].z());
      const cv::Vec3b c = i < cols.size() ? cols[i] : cv::Vec3b(200, 200, 200);
      pc->colors_.emplace_back(c[2] / 255.0, c[1] / 255.0, c[0] / 255.0);
    }
    return pc;
  };
  rend::MaterialRecord mat;
  mat.shader = "defaultUnlit";
  mat.point_size = 4.f * GetScaling();
  auto scene = w_->scene->GetScene();
  const bool showFrame = !session_.hasData() && session_.phase() == Phase::Preview;
  if (auto pv = engine_.preview().getIfNewer(seenPreview_)) {
    const auto o = orientation();
    const auto rot = portraitRotation();
    // Portrait (hand scanning): both camera panels (A depth, B texture) are rotated and cropped the same way.
    if (!pv->gray.empty()) w_->imgA->UpdateImage(toImage(fox::app::thumbnailForDisplay(pv->gray, o, rot)));
    if (!pv->color.empty()) w_->imgB->UpdateImage(toImage(fox::app::thumbnailForDisplay(pv->color, o, rot)));
    if (showFrame) {
      if (scene->HasGeometry("frame")) scene->RemoveGeometry("frame");
      if (!pv->points.empty()) {
        auto pc = cloudOf(pv->points, pv->colors);
        scene->AddGeometry("frame", pc.get(), mat);
        if (!cameraPlaced_) resetCamera();
      }
    }
  }
  if (!showFrame && scene->HasGeometry("frame")) scene->RemoveGeometry("frame");
  if (auto m = engine_.model().getIfNewer(seenModel_)) {
    const auto t0 = std::chrono::steady_clock::now();
    updateModelGeometry(*m, mat);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    ++liveUpdates_;
    liveUpdateSumMs_ += ms;
    liveUpdateMaxMs_ = std::max(liveUpdateMaxMs_, ms);
    if (!m->recent.empty()) liveFrameUpdateMaxMs_ = std::max(liveFrameUpdateMaxMs_, ms);
  }
  (void)force;
}

fox::app::DisplayOrientation ScanWindow::orientation() const {
  return fox::app::selectOrientation(settings_.view.orientation, session_.mode() == fox::app::ScanMode::Hand);
}

fox::app::PortraitRotation ScanWindow::portraitRotation() const { return fox::app::parsePortraitRotation(settings_.view.portraitRotation); }

// Called when the scan mode or the view settings may have changed: re-renders both camera panels (A depth, B texture)
// and turns the 3D "up" vector (only while there is no data, so a model the user is inspecting stays put).
void ScanWindow::applyOrientation() {
  const auto o = orientation();
  const auto r = portraitRotation();
  if (o == shownOrientation_ && r == shownRotation_) return;
  shownOrientation_ = o;
  shownRotation_ = r;
  seenPreview_ = 0;  // re-render the thumbnails with the new orientation
  followHaveCur_ = false;
  if (!session_.hasData()) resetCamera();
  SetNeedsLayout();
}

// Follow camera (factory behaviour: the 3D view shows the part of the model that faces the scanner). The target is
// recomputed only when a NEW newest frame arrives while scanning, so a lost track leaves the view where it was.
void ScanWindow::updateFollowTarget(const fox::app::ModelSnapshot& m) {
  if (!follow_ || session_.phase() != Phase::Scanning || m.recent.empty()) return;
  const auto& f = m.recent.back();
  if (f->index == followFrame_ || f->points.empty()) return;
  followFrame_ = f->index;
  const Eigen::Matrix4d pose = m.recentTransform * f->pose;
  const Eigen::Vector3d c = fox::app::meanPoint(f->points);
  const Eigen::Vector3d centre = m.recentTransform.topLeftCorner<3, 3>() * c + m.recentTransform.topRightCorner<3, 1>();
  followTarget_ = fox::app::followTarget(pose, centre, settings_.view.followDistanceMm, orientation(), portraitRotation());
  followHaveTarget_ = true;
}

bool ScanWindow::followTick() {
  const auto now = std::chrono::steady_clock::now();
  const double dt = followLast_.time_since_epoch().count() == 0 ? 0.0 : std::chrono::duration<double>(now - followLast_).count();
  followLast_ = now;
  if (session_.phase() != Phase::Scanning) {
    followHaveTarget_ = followHaveCur_ = false;
    followFrame_ = -1;
    return false;
  }
  if (!follow_ || !followHaveTarget_) return false;
  auto cam = w_->scene->GetScene()->GetCamera();
  if (!followHaveCur_) {  // start from where the camera is now
    const Eigen::Vector3d eye = cam->GetPosition().cast<double>();
    followCur_.eye = eye;
    followCur_.center = eye + cam->GetForwardVector().cast<double>() * settings_.view.followDistanceMm;
    followCur_.up = cam->GetUpVector().cast<double>();
    followHaveCur_ = true;
  }
  constexpr double kTauSec = 0.35;  // smoothing time constant of the view motion
  const auto next = fox::app::smoothView(followCur_, followTarget_, std::min(dt, 0.25), kTauSec);
  const bool moved = (next.eye - followCur_.eye).norm() > 1e-3 || (next.up - followCur_.up).norm() > 1e-6;
  if (!moved) return false;
  followCur_ = next;
  cam->LookAt(next.center.cast<float>(), next.eye.cast<float>(), next.up.cast<float>());
  return true;
}

// Post-scan view (factory "Show key frames", ASSUMPTION): once the scan is finished only every 5th frame is shown, unless
// the user asks for all frames. While scanning, pausing or optimising the whole live data is shown.
void ScanWindow::applyViewMode() {
  const Phase p = session_.phase();
  const bool finished = p == Phase::Review || ((p == Phase::Preview || p == Phase::Disconnected) && session_.hasData());
  engine_.setKeyFrameView(viewKey_ && finished);
}

void ScanWindow::updateSlamLabel(const fox::app::EngineStatus& st) {
  const Phase p = session_.phase();
  const bool live = st.sourceUp && (p == Phase::Preview || p == Phase::Scanning || p == Phase::Paused);
  w_->slamLabel->SetText(live ? tr(fox::app::slamStateKey(st.slam)).c_str() : "");
  const fox::app::Rgb8 c = fox::app::slamStateColor(st.slam);
  w_->slamLabel->SetTextColor(gui::Color(c.r / 255.f, c.g / 255.f, c.b / 255.f));
}

void ScanWindow::refresh() {
  if (shutDown_) return;
  const fox::app::EngineStatus st = engine_.status();
  if (session_.phase() != Phase::Connecting && session_.phase() != Phase::Disconnected) session_.onLink(st.sourceUp);
  if (session_.phase() != Phase::Connecting) session_.onScans(st.fusedFrames, st.totalFrames);
  if (session_.autoStopDue()) {
    report(jm::log::Level::Info, "app.info.autoStop", {std::to_string(session_.frameLimit())});
    doStop(true);
  }
  applyOrientation();
  applyViewMode();
  updateScene(false);
  updateSlamLabel(st);
  updateWarnings(st);
  updateScanPanel();
  updateTitle();

  // Status bar text (three rows).
  char fps[32];
  std::snprintf(fps, sizeof fps, "%.1f", st.fps);
  std::string line1 = tr(fox::app::phaseKey(session_.phase()));
  if (st.recording)
    line1 = tr("app.status.rec", {std::to_string(st.recordWritten), std::to_string(st.recordDropped), std::to_string(st.recordErrors)}) + "  |  " + line1;
  line1 += "  |  " + tr(st.sourceUp ? (opt_.replayDir.empty() ? "app.status.connected" : "app.status.replay") : "app.status.notConnected");
  line1 += "  |  " + tr("app.status.fps", {fps});
  line1 += "  |  " + tr("app.status.tracking", {tr(fox::app::trackingKey(st.tracking))});
  std::string line2 = tr("app.status.frames", {std::to_string(st.fusedFrames), std::to_string(st.keyframes), std::to_string(st.lostFrames)});
  line2 += "  |  " + tr("app.status.drops", {std::to_string(st.queueDrops + st.source.droppedA + st.source.droppedB)});
  line2 += "  |  " + tr("app.status.scans", {std::to_string(st.scanCount), std::to_string(st.totalFrames)});
  if (st.sourceUp) line2 += "  |  " + tr("app.status.points", {std::to_string(st.lastValidPoints)});
  std::string line3;
  if (session_.phase() == Phase::Scanning && st.waitingFirstFrame)
    line3 = tr("app.status.firstFrame", {std::to_string(st.lastValidPoints), std::to_string(st.minFirstFramePoints)});
  else if (session_.phase() == Phase::Scanning && st.tracking == fox::app::Tracking::Lost && st.fusedFrames > 0)
    line3 = tr("app.hint.lost");
  if (line3 != w_->lastStatus3) {
    w_->lastStatus3 = line3;
    w_->status3->SetText(line3.c_str());
  }
  if (line1 != w_->lastStatus1) {
    w_->lastStatus1 = line1;
    w_->status1->SetText(line1.c_str());
  }
  if (line2 != w_->lastStatus2) {
    w_->lastStatus2 = line2;
    w_->status2->SetText(line2.c_str());
  }
  const fox::app::TaskInfo ti = runner_.info();
  if (ti.busy) {
    std::string t = tr(ti.nameKey.c_str());
    if (!ti.stageKey.empty()) t += ": " + tr(ti.stageKey.c_str());
    if (ti.cancelling) t += " (" + tr("app.status.cancelling") + ")";
    w_->taskText->SetText(t.c_str());
    w_->progress->SetValue(ti.fraction < 0 ? 0.f : float(ti.fraction));
  } else {
    w_->taskText->SetText(tr("app.status.idle").c_str());
    w_->progress->SetValue(0.f);
  }
  if (uint64_t v = board_.version(); v != seenMessages_) {
    seenMessages_ = v;
    std::vector<std::string> items;
    const auto msgs = board_.snapshot();
    for (auto it = msgs.rbegin(); it != msgs.rend(); ++it) {
      const char* tag = it->level == jm::log::Level::Error ? "[!] " : it->level == jm::log::Level::Warn ? "[w] " : "";
      items.push_back(tag + it->text);
    }
    w_->messages->SetItems(items);
  }
  updateButtons();
  SetNeedsLayout();
  PostRedraw();
}

void ScanWindow::updateWarnings(const fox::app::EngineStatus& st) {
  const bool scanning = session_.phase() == Phase::Scanning;
  // First frame rejected (factory minimum of low-res points): tell the user why nothing is tracked.
  if (scanning && st.waitingFirstFrame) {
    const auto now = std::chrono::steady_clock::now();
    if (!warnedFirst_ || now - lastFirstWarn_ > std::chrono::seconds(20)) {
      warnedFirst_ = true;
      lastFirstWarn_ = now;
      board_.report(jm::log::Level::Warn, "app.warn.firstFrame", {std::to_string(st.lastValidPoints), std::to_string(st.minFirstFramePoints)});
    }
  } else if (!st.waitingFirstFrame) {
    warnedFirst_ = false;
  }
  if (st.turntable != seenTurntable_ || st.turntableReason != seenTurntableReason_) {
    if (st.turntable == fox::app::TurntableState::Failed)
      board_.report(jm::log::Level::Warn, "app.warn.turntableFailed", {tr(fox::app::turntableReasonKey(st.turntableReason).c_str())});
    else if (st.turntable == fox::app::TurntableState::Active && seenTurntable_ != fox::app::TurntableState::Active)
      board_.report(jm::log::Level::Info, "app.info.turntableFound");
    seenTurntable_ = st.turntable;
    seenTurntableReason_ = st.turntableReason;
  }
  if (st.relocalisations > seenReloc_) board_.report(jm::log::Level::Info, "app.info.relocalised");
  seenReloc_ = st.relocalisations;
  if (st.restarts > seenRestarts_) board_.report(jm::log::Level::Info, "app.info.restarted");
  seenRestarts_ = st.restarts;
}

// Scan list panel: rebuilt only when the engine's listing or the selection changed.
void ScanWindow::updateScanPanel() {
  if (auto l = engine_.listing().getIfNewer(seenListing_)) {
    listing_ = l;
    panelDirty_ = true;
  }
  if (!panelDirty_ || !listing_) return;
  panelDirty_ = false;
  const auto& scans = listing_->scans;
  const fox::app::ScanInfo* cur = nullptr;
  for (const auto& si : scans)
    if (si.id == selScan_) cur = &si;
  if (!cur && !scans.empty()) {
    // Default: follow the open scan, else the last one.
    cur = &scans.back();
    for (const auto& si : scans)
      if (si.open) cur = &si;
    selScan_ = cur->id;
    selFrames_.clear();
  } else if (!cur) {
    selScan_ = -1;
    selFrames_.clear();
  }
  const auto nameOf = [this](const fox::app::ScanInfo& si) {
    return si.name.empty() ? tr("app.scan.name", {std::to_string(si.id)}) : si.name;
  };
  std::vector<std::string> rows;
  scanRowIds_.clear();
  int selRow = -1;
  for (const auto& si : scans) {
    std::string t = tr("app.scan.item", {nameOf(si), std::to_string(si.frames), std::to_string(si.keyframes)});
    if (si.open) t += " (" + tr("app.scan.open") + ")";
    if (!si.visible) t += " (" + tr("app.scan.hidden") + ")";
    if (si.id == selScan_) selRow = int(rows.size());
    scanRowIds_.push_back(si.id);
    rows.push_back(t);
  }
  if (rows != shownScanRows_) {
    shownScanRows_ = rows;
    w_->scanList->SetItems(rows);
  }
  if (selRow >= 0) w_->scanList->SetSelectedIndex(selRow);
  if (cur) w_->chkVisible->SetChecked(cur->visible);

  std::vector<std::string> frows;
  frameRowIdx_.clear();
  if (cur) {
    for (auto it = selFrames_.begin(); it != selFrames_.end();) it = *it >= cur->frames ? selFrames_.erase(it) : std::next(it);
    for (const auto& fi : cur->frameList) {
      if (keyOnly_ && !fi.keyframe) continue;
      std::string t = selFrames_.count(fi.index) ? "[x] " : "[ ] ";
      t += tr("app.frame.item", {std::to_string(fi.index), std::to_string(fi.pairId)});
      if (fi.keyframe) t += " " + tr("app.frame.key");
      frameRowIdx_.push_back(fi.index);
      frows.push_back(t);
    }
  }
  if (frows != shownFrameRows_) {
    shownFrameRows_ = frows;
    w_->frameList->SetItems(frows);
  }
  w_->selCount->SetText(tr("app.frames.selected", {std::to_string(selFrames_.size()), std::to_string(cur ? cur->frames : 0)}).c_str());
  updateButtons();
}

void ScanWindow::selectFrames(bool invert) {
  if (!listing_) return;
  for (const auto& si : listing_->scans) {
    if (si.id != selScan_) continue;
    std::set<int> next;
    for (const auto& fi : si.frameList) {
      if (keyOnly_ && !fi.keyframe) continue;
      const bool was = selFrames_.count(fi.index) > 0;
      if (!invert || !was) next.insert(fi.index);
    }
    if (invert) {
      // Frames hidden by the key-frame filter keep their state.
      for (int i : selFrames_) {
        bool shown = false;
        for (const auto& fi : si.frameList) shown |= fi.index == i && (!keyOnly_ || fi.keyframe);
        if (!shown) next.insert(i);
      }
    }
    selFrames_ = std::move(next);
  }
  panelDirty_ = true;
  scheduleRefresh();
}

void ScanWindow::showConfirm(const char* titleKey, const char* textKey, std::function<void()> onYes) {
  auto dlg = std::make_shared<gui::Dialog>(tr(titleKey).c_str());
  const int em = GetTheme().font_size;
  auto v = std::make_shared<gui::Vert>(0, gui::Margins(em));
  v->AddChild(std::make_shared<gui::Label>(tr(textKey).c_str()));
  v->AddFixed(em);
  auto h = std::make_shared<gui::Horiz>();
  auto yes = std::make_shared<gui::Button>(tr("app.btn.yes").c_str());
  auto no = std::make_shared<gui::Button>(tr("app.btn.no").c_str());
  yes->SetOnClicked([this, onYes = std::move(onYes)] {
    CloseDialog();
    onYes();
  });
  no->SetOnClicked([this] { CloseDialog(); });
  h->AddStretch();
  h->AddChild(yes);
  h->AddFixed(em);
  h->AddChild(no);
  v->AddChild(h);
  dlg->AddChild(v);
  ShowDialog(dlg);
}

void ScanWindow::doNewScan() {
  const auto o = session_.apply(Action::NewScan);
  if (!o) {
    report(jm::log::Level::Warn, o.errorKey);
    return;
  }
  const auto r = engine_.newScan();
  if (!r.ok) {
    report(jm::log::Level::Warn, r.errorKey);
    return;
  }
  engine_.setPhase(fox::app::EnginePhase::Preview);
  selScan_ = -1;
  selFrames_.clear();
  panelDirty_ = true;
  report(jm::log::Level::Info, "app.info.newScan");
  refresh();
}

void ScanWindow::doMoveFrames(bool copy) {
  if (!session_.can(Action::EditScans)) {
    report(jm::log::Level::Warn, "app.error.notNow");
    return;
  }
  const std::vector<int> idx(selFrames_.begin(), selFrames_.end());
  const auto r = engine_.moveFrames(selScan_, idx, copy);
  if (!r.ok) {
    report(jm::log::Level::Warn, r.errorKey);
    return;
  }
  report(jm::log::Level::Info, copy ? "app.info.copied" : "app.info.moved", {std::to_string(idx.size())});
  selScan_ = r.scanId;
  selFrames_.clear();
  panelDirty_ = true;
  refresh();
}

void ScanWindow::doDeleteScan() {
  if (selScan_ < 0 || !session_.can(Action::EditScans)) return;
  const int id = selScan_;
  showConfirm("app.delete.title", "app.delete.text", [this, id] {
    const auto r = engine_.deleteScan(id);
    if (!r.ok) {
      report(jm::log::Level::Warn, r.errorKey);
      return;
    }
    selScan_ = -1;
    selFrames_.clear();
    panelDirty_ = true;
    report(jm::log::Level::Info, "app.info.scanDeleted");
    refresh();
  });
}

void ScanWindow::doDeleteExcess() {
  if (selScan_ < 0 || !session_.can(Action::EditScans)) return;
  const int id = selScan_;
  showConfirm("app.excess.title", "app.excess.text", [this, id] {
    startTask("app.task.deleteExcess", [this, id](fox::app::TaskContext& ctx) { return engine_.deleteExcessData({id}, ctx); },
              [this](const TaskOutcome& o) {
                if (o.ok) report(jm::log::Level::Info, o.key, o.args);
                else reportOutcome(o);
                panelDirty_ = true;
              });
  });
}

// Table mode + turntable settings -> engine (hand mode clears the constraint, like the factory).
void ScanWindow::applyTurntableConfig() {
  if (!engineReady_) return;
  fox::fusion::TurntableParams tp;
  const auto& t = settings_.turntable;
  tp.enabled = t.enabled;
  tp.tolUpMm = t.tolUpMm;
  tp.tolDownMm = t.tolDownMm;
  tp.radiusMm = t.radiusMm;
  tp.baseTolMm = t.baseTolMm;
  engine_.setTurntableConfig(session_.mode() == fox::app::ScanMode::Table, tp);
}

// ---------------------------------------------------------------- alignment (task 14)

std::string ScanWindow::scanName(int id) const {
  if (listing_)
    for (const auto& si : listing_->scans)
      if (si.id == id) return si.name.empty() ? tr("app.scan.name", {std::to_string(id)}) : si.name;
  return tr("app.scan.name", {std::to_string(id)});
}

// Alignment works on closed scans. The open scan (stopped or paused) is closed with the New-scan mechanism first.
bool ScanWindow::closeOpenScanForAlign(int keepSelected) {
  bool open = false;
  if (listing_)
    for (const auto& si : listing_->scans) open |= si.open && si.frames > 0;
  if (!open) return true;
  if (!session_.can(Action::NewScan)) {
    report(jm::log::Level::Warn, "app.error.alignOpen");
    return false;
  }
  doNewScan();
  selScan_ = keepSelected;
  listing_ = engine_.listing().get();  // the closed state
  return true;
}

void ScanWindow::reportAlign(const fox::app::AlignReport& rep) {
  char ov[32], rm[32];
  for (const auto& it : rep.items) {
    if (it.aligned) {
      std::snprintf(ov, sizeof ov, "%.0f", it.overlap * 100.0);
      std::snprintf(rm, sizeof rm, "%.2f", it.rmse);
      report(jm::log::Level::Info, "app.info.alignScan", {scanName(it.scanId), scanName(it.parent >= 0 ? it.parent : rep.reference), ov, rm});
    } else {
      report(jm::log::Level::Warn, "app.warn.alignScanFailed", {scanName(it.scanId), tr(it.status.key.c_str(), it.status.args)});
    }
  }
  char all[32], vox[32];
  std::snprintf(all, sizeof all, "%.2f", rep.rmsAllEdges);
  std::snprintf(vox, sizeof vox, "%.1f", rep.voxel);
  report(jm::log::Level::Info, "app.info.alignDone",
         {std::to_string(rep.alignedCount()), std::to_string(rep.items.size()), scanName(rep.reference), vox, all});
}

void ScanWindow::doAlign() {
  if (selScan_ < 0 || !session_.can(Action::EditScans) || runner_.busy()) return;
  const int ref = selScan_;
  if (!closeOpenScanForAlign(ref)) return;
  auto rep = std::make_shared<fox::app::AlignReport>();
  startTask("app.task.align", [this, ref, rep](fox::app::TaskContext& ctx) { return engine_.alignToReference(ref, {}, rep.get(), ctx); },
            [this, rep](const TaskOutcome& o) {
              if (!o.ok) {
                reportOutcome(o);
                return;
              }
              reportAlign(*rep);
              panelDirty_ = true;
            });
}

void ScanWindow::doUndoAlign() {
  if (!session_.can(Action::EditScans)) return;
  const auto r = engine_.undoAlign();
  report(r.ok ? jm::log::Level::Info : jm::log::Level::Warn, r.ok ? "app.info.alignUndone" : r.errorKey);
  panelDirty_ = true;
}

void ScanWindow::doManualAlign() {
  if (selScan_ < 0 || !session_.can(Action::EditScans) || runner_.busy()) return;
  if (!closeOpenScanForAlign(selScan_)) return;
  manualPairs_.clear();
  pendingSrc_.clear();
  pendingRef_.clear();
  manualSrc_ = -1;
  showManualDialog();
}

void ScanWindow::showManualDialog() {
  auto dlg = std::make_shared<gui::Dialog>(tr("app.align.manual.title").c_str());
  const int em = GetTheme().font_size;
  auto v = std::make_shared<gui::Vert>(em / 3, gui::Margins(em));
  const int ref = selScan_;
  v->AddChild(std::make_shared<gui::Label>(wrap(tr("app.align.manual.help", {scanName(ref)}), 70).c_str()));
  v->AddChild(std::make_shared<gui::Label>(tr("app.align.manual.source").c_str()));
  w_->manSrc = std::make_shared<gui::Combobox>();
  std::vector<int> ids;
  if (listing_)
    for (const auto& si : listing_->scans)
      if (si.visible && si.id != ref) ids.push_back(si.id);
  int sel = 0;
  for (size_t i = 0; i < ids.size(); ++i) {
    w_->manSrc->AddItem(scanName(ids[i]).c_str());
    if (ids[i] == manualSrc_) sel = int(i);
  }
  if (ids.empty()) {
    report(jm::log::Level::Warn, "app.error.alignNeedTwo");
    return;
  }
  w_->manSrc->SetSelectedIndex(sel);
  manualSrc_ = ids[sel];
  w_->manSrc->SetOnValueChanged([this, ids](const char*, int idx) {
    if (idx >= 0 && idx < int(ids.size()) && ids[idx] != manualSrc_) {
      manualSrc_ = ids[idx];
      manualPairs_.clear();
      pendingSrc_.clear();
      pendingRef_.clear();
    }
  });
  v->AddChild(w_->manSrc);
  w_->manPairs = std::make_shared<gui::ListView>();
  w_->manPairs->SetMaxVisibleItems(6);
  std::vector<std::string> rows;
  const std::string text = fox::app::formatMarkerPairs(manualPairs_);
  std::istringstream is(text);
  for (std::string line; std::getline(is, line);) rows.push_back(line);
  w_->manPairs->SetItems(rows);
  v->AddChild(w_->manPairs);
  w_->manInfo = std::make_shared<gui::Label>(
      tr("app.align.manual.count", {std::to_string(manualPairs_.size()), std::to_string(pendingSrc_.size()), std::to_string(pendingRef_.size())}).c_str());
  v->AddChild(w_->manInfo);
  v->AddChild(std::make_shared<gui::Label>(tr("app.align.manual.typed").c_str()));
  w_->manLine = std::make_shared<gui::TextEdit>();
  w_->manLine->SetPlaceholderText("sx sy sz  dx dy dz");
  v->AddChild(w_->manLine);
  w_->manRefine = std::make_shared<gui::Checkbox>(tr("app.align.manual.refine").c_str());
  w_->manRefine->SetChecked(manualRefine_);
  v->AddChild(w_->manRefine);
  auto h = std::make_shared<gui::Horiz>(em / 2);
  auto add = std::make_shared<gui::Button>(tr("app.align.manual.add").c_str());
  auto pick = std::make_shared<gui::Button>(tr("app.align.manual.pick").c_str());
  auto clear = std::make_shared<gui::Button>(tr("app.align.manual.clear").c_str());
  auto go = std::make_shared<gui::Button>(tr("app.align.manual.run").c_str());
  auto close = std::make_shared<gui::Button>(tr("app.btn.close").c_str());
  add->SetOnClicked([this] {
    std::vector<fox::align::MarkerPair> typed;
    const auto st = fox::app::parseMarkerPairs(w_->manLine->GetText(), &typed);
    manualRefine_ = w_->manRefine->IsChecked();
    CloseDialog();
    if (!st.ok) report(jm::log::Level::Warn, st.key, st.args);
    else manualPairs_.insert(manualPairs_.end(), typed.begin(), typed.end());
    post([this] { showManualDialog(); });
  });
  pick->SetOnClicked([this] {
    manualRefine_ = w_->manRefine->IsChecked();
    CloseDialog();
    startPicking();
  });
  clear->SetOnClicked([this] {
    manualRefine_ = w_->manRefine->IsChecked();
    manualPairs_.clear();
    pendingSrc_.clear();
    pendingRef_.clear();
    clearPickLabels();
    CloseDialog();
    post([this] { showManualDialog(); });
  });
  go->SetOnClicked([this] {
    manualRefine_ = w_->manRefine->IsChecked();
    // A typed but not yet added line counts as well.
    std::vector<fox::align::MarkerPair> typed;
    const std::string line = w_->manLine->GetText();
    if (!line.empty()) {
      const auto st = fox::app::parseMarkerPairs(line, &typed);
      if (!st.ok) {
        report(jm::log::Level::Warn, st.key, st.args);
        return;
      }
      manualPairs_.insert(manualPairs_.end(), typed.begin(), typed.end());
    }
    CloseDialog();
    startManualAlign("");
  });
  close->SetOnClicked([this] {
    CloseDialog();
    clearPickLabels();
  });
  h->AddChild(add);
  h->AddChild(pick);
  h->AddChild(clear);
  h->AddStretch();
  h->AddChild(go);
  h->AddChild(close);
  v->AddChild(h);
  dlg->AddChild(v);
  ShowDialog(dlg);
}

void ScanWindow::startManualAlign(const std::string&) {
  const int src = manualSrc_, ref = selScan_;
  const auto pairs = manualPairs_;
  const bool refine = manualRefine_;
  auto rep = std::make_shared<fox::app::ManualAlignReport>();
  startTask("app.task.alignManual",
            [this, src, ref, pairs, refine, rep](fox::app::TaskContext& ctx) { return engine_.alignByMarkers(src, ref, pairs, refine, rep.get(), ctx); },
            [this, rep, src](const TaskOutcome& o) {
              if (!o.ok) {
                reportOutcome(o);
                return;
              }
              char a[32], b[32];
              std::snprintf(a, sizeof a, "%.2f", rep->pairRms);
              std::snprintf(b, sizeof b, "%.2f", rep->pairRmsAfterIcp);
              report(jm::log::Level::Info, rep->icpUsed ? "app.info.alignManualIcp" : "app.info.alignManualDone", {scanName(src), a, b});
              manualPairs_.clear();
              pendingSrc_.clear();
              pendingRef_.clear();
              clearPickLabels();
              panelDirty_ = true;
            });
}

// Pick mode: Ctrl+click in the 3D view picks points of the two scans (names "pickSrc" / "pickRef"); the k-th point of
// one scan pairs with the k-th point of the other.
void ScanWindow::startPicking() {
  fox::exp::PointSet a, b;
  if (!engine_.scanWorldPoints(manualSrc_, &a) || !engine_.scanWorldPoints(selScan_, &b)) {
    report(jm::log::Level::Warn, "app.error.noScan");
    return;
  }
  auto toCloud = [](const fox::exp::PointSet& ps, const Eigen::Vector3d& colour) {
    auto pc = std::make_shared<open3d::geometry::PointCloud>();
    pc->points_.reserve(ps.points.size());
    for (const auto& p : ps.points) pc->points_.emplace_back(p.x(), p.y(), p.z());
    pc->colors_.assign(pc->points_.size(), colour);
    return pc;
  };
  pickSrcCloud_ = toCloud(a, {1, 0.4, 0.4});
  pickRefCloud_ = toCloud(b, {0.4, 1, 0.4});
  w_->scene->SetPickableGeometry({{"pickSrc", pickSrcCloud_.get()}, {"pickRef", pickRefCloud_.get()}});
  w_->scene->SetPickablePointSize(int(8 * GetScaling()));
  w_->scene->SetViewControls(gui::SceneWidget::Controls::PICK_POINTS);
  picking_ = true;
  report(jm::log::Level::Info, "app.info.pickStart", {scanName(manualSrc_), scanName(selScan_)});
  refresh();
}

void ScanWindow::finishPicking() {
  if (!picking_) return;
  picking_ = false;
  w_->scene->SetViewControls(gui::SceneWidget::Controls::ROTATE_CAMERA);
  w_->scene->SetPickableGeometry({});
  pickSrcCloud_.reset();
  pickRefCloud_.reset();
  refresh();
  showManualDialog();
}

void ScanWindow::clearPickLabels() {
  for (auto& l : pickLabels_) w_->scene->RemoveLabel(l);
  pickLabels_.clear();
}

void ScanWindow::onPointsPicked(const std::map<std::string, std::vector<std::pair<size_t, Eigen::Vector3d>>>& picked) {
  if (!picking_) return;
  auto take = [&](const char* name, std::vector<Eigen::Vector3d>& dst, const char* prefix) {
    const auto it = picked.find(name);
    if (it == picked.end()) return;
    for (const auto& pr : it->second) {
      dst.push_back(pr.second);
      const std::string text = std::string(prefix) + std::to_string(manualPairs_.size() + dst.size());
      pickLabels_.push_back(w_->scene->AddLabel(pr.second.cast<float>(), text.c_str()));
    }
  };
  take("pickSrc", pendingSrc_, "S");
  take("pickRef", pendingRef_, "R");
  while (!pendingSrc_.empty() && !pendingRef_.empty()) {
    manualPairs_.push_back({pendingSrc_.front(), pendingRef_.front()});
    pendingSrc_.erase(pendingSrc_.begin());
    pendingRef_.erase(pendingRef_.begin());
  }
  report(jm::log::Level::Info, "app.info.pickAdded", {std::to_string(manualPairs_.size()), std::to_string(pendingSrc_.size()), std::to_string(pendingRef_.size())});
}

void ScanWindow::rememberCalibration() {
  // A calibration given with --calib that worked is written to the settings (the other values stay as in the file).
  if (opt_.calibOverride.empty()) return;
  std::error_code ec;
  const std::string abs = fs::absolute(opt_.calibOverride, ec).string();
  if (settings_.scan.calibrationFile == abs) return;
  jm::settings::Settings disk = jm::settings::load(opt_.settingsPath).settings;
  disk.scan.calibrationFile = abs;
  std::string err;
  if (!jm::settings::save(disk, opt_.settingsPath, &err)) {
    report(jm::log::Level::Warn, "error.settings.saveFailed", {err});
    return;
  }
  settings_.scan.calibrationFile = abs;
  report(jm::log::Level::Info, "app.info.calibRemembered", {abs});
}

// ---------------------------------------------------------------- tasks

void ScanWindow::startTask(const char* nameKey, fox::app::TaskRunner::Fn fn,
                           std::function<void(const TaskOutcome&)> done) {
  const bool ok = runner_.start(nameKey, std::move(fn), [this, done = std::move(done)](const std::string&, const TaskOutcome& o) {
    post([this, done, o] {
      done(o);
      refresh();
    });
  });
  if (!ok) report(jm::log::Level::Warn, "app.error.taskRunning");
  scheduleRefresh();
}

void ScanWindow::doConnect() {
  if (session_.can(Action::Disconnect)) {
    doDisconnect();
    return;
  }
  const auto o = session_.apply(Action::Connect);
  if (!o) {
    report(jm::log::Level::Warn, o.errorKey);
    return;
  }
  const jm::settings::Settings s = settings_;
  const Options opt = opt_;
  const bool ready = engineReady_;
  startTask("app.task.connect",
           [this, s, opt, ready](fox::app::TaskContext& ctx) -> TaskOutcome {
             ctx.progress(-1, "app.stage.connect");
             if (!ready) {
               std::string where;
               const std::string wanted = opt.calibOverride.empty() ? s.scan.calibrationFile : opt.calibOverride;
               const std::string file = fox::app::findCalibration(wanted, &where);
               if (file.empty()) return TaskOutcome::error(wanted.empty() ? "app.error.calibMissing" : "app.error.calibFileMissing", {where});
               fox::app::EngineConfig cfg;
               cfg.calibrationFile = file;
               cfg.decoder.smooth = s.scan.sensitivity;  // the Sensitivity slider is the decoder's smooth
               cfg.slamGeometry = s.scan.slamMode == "geometry";
               cfg.decoder.zMin = s.decoder.distanceMinMm;
               cfg.decoder.zMax = s.decoder.distanceMaxMm;
               cfg.minFirstFramePoints = opt.minFirstPoints >= 0 ? opt.minFirstPoints : s.fusion.minFirstFramePoints;
               cfg.postScanOptimisation = s.fusion.postScanOptimisation;
               cfg.offlineRefinement = s.fusion.offlineRefinement;
               cfg.reanchorWhenLost = s.fusion.reanchorWhenLost;
               cfg.reanchorLostFrames = s.fusion.reanchorLostFrames;
               cfg.reanchorMinSift = s.fusion.reanchorMinSift;
               cfg.minFirstFrameSift = s.fusion.minFirstFrameSift;
               cfg.keyframeCheckIcp = s.fusion.keyframeCheckIcp;
               cfg.offlineFastNN = s.fusion.offlineFastNN;
               cfg.loopFastMatch = s.fusion.loopFastMatch;
               cfg.loopMaxAngleDeg = s.fusion.loopMaxAngleDeg;
               cfg.loopMaxDistMm = s.fusion.loopMaxDistMm;
               cfg.loopMaxPairs = s.fusion.loopMaxPairs;
               fox::app::applyTrackSettings(cfg, s.fusion);
               cfg.liveVoxelMm = s.scan.liveVoxelMm;
               cfg.liveEvery = s.scan.liveUpdateEveryFrames;
               cfg.liveFrames = s.scan.liveFrames;
               cfg.liveMaxPoints = static_cast<size_t>(s.scan.liveMaxPoints);
               cfg.tableMode = session_.mode() == fox::app::ScanMode::Table;
               cfg.turntable.enabled = s.turntable.enabled;
               cfg.turntable.tolUpMm = s.turntable.tolUpMm;
               cfg.turntable.tolDownMm = s.turntable.tolDownMm;
               cfg.turntable.radiusMm = s.turntable.radiusMm;
               cfg.turntable.baseTolMm = s.turntable.baseTolMm;
               std::string err;
               if (!engine_.init(cfg, &err)) return TaskOutcome::error("app.error.calibInvalid", {err});
               jm::log::info("app", "calibration " + file);
             }
             if (ctx.cancelled()) return TaskOutcome::cancel();
             auto src = opt.replayDir.empty() ? fox::app::makeCaptureSource(s) : fox::app::makeReplaySource(opt.replayDir, opt.replayFps, opt.replayLoop);
             const auto r = engine_.start(std::move(src));
             if (!r.ok) return TaskOutcome::error("app.error.connectFailed", {r.error});
             return TaskOutcome::success();
           },
           [this](const TaskOutcome& o) {
             if (o.ok) {
               engineReady_ = true;
               rememberCalibration();
               applyTurntableConfig();  // the settings/mode may have changed while connecting
               engine_.setRawRecording(settings_.scan.recordRaw, settings_.scan.recordDir);
             }
             session_.onConnectResult(o.ok);
             if (o.ok) {
               engine_.setPhase(session_.hasData() ? fox::app::EnginePhase::Paused : fox::app::EnginePhase::Preview);
               report(jm::log::Level::Info, "app.info.connected");
             } else {
               reportOutcome(o);
             }
           });
}

void ScanWindow::doDisconnect() {
  const auto o = session_.apply(Action::Disconnect);
  if (!o) {
    report(jm::log::Level::Warn, o.errorKey);
    return;
  }
  engine_.stop();
  report(jm::log::Level::Info, "app.info.disconnected");
  refresh();
}

void ScanWindow::doStart() {
  Action a = session_.can(Action::Resume) ? Action::Resume : Action::StartScan;
  const auto o = session_.apply(a);
  if (!o) {
    report(jm::log::Level::Warn, o.errorKey);
    return;
  }
  engine_.setPhase(fox::app::EnginePhase::Scanning);
  refresh();
}

void ScanWindow::doPauseResume() {
  const auto o = session_.apply(Action::Pause);
  if (!o) {
    report(jm::log::Level::Warn, o.errorKey);
    return;
  }
  engine_.setPhase(fox::app::EnginePhase::Paused);
  refresh();
}

void ScanWindow::doStop(bool automatic) {
  (void)automatic;
  engine_.setPhase(fox::app::EnginePhase::Paused);
  const int frames = engine_.status().fusedFrames;
  session_.onFramesFused(frames);
  const auto o = session_.apply(Action::Stop);
  if (!o) {
    report(jm::log::Level::Warn, o.errorKey);
    return;
  }
  startTask("app.task.optimise", [this](fox::app::TaskContext& ctx) { return engine_.optimise(ctx); },
            [this, frames](const TaskOutcome& o) {
              session_.onOptimiseDone();
              if (o.ok) {
                report(jm::log::Level::Info, "app.info.optimiseDone", {std::to_string(frames)});
                const auto st = engine_.status();
                report(jm::log::Level::Info, "app.info.scanFinished",
                       {std::to_string(st.fusedFrames), std::to_string(st.keyframes), std::to_string(st.lostFrames), std::to_string(st.relocalisations)});
              }
              else reportOutcome(o);
              if (!o.ok && o.cancelled) report(jm::log::Level::Info, "app.info.optimiseCancelled");
              seenModel_ = 0;  // force a model refresh with the final poses
            });
}

void ScanWindow::doReset() {
  const auto o = session_.apply(Action::Reset, false);
  if (!o) {
    report(jm::log::Level::Warn, o.errorKey);
    return;
  }
  // Unsaved data: the save prompt replaces the plain confirmation (it already says that the data would be lost).
  if (projectModified()) askUnsaved([this] { performReset(); });
  else showConfirmReset();
}

void ScanWindow::performReset() {
  const auto o = session_.apply(Action::Reset, true);
  if (!o) {
    report(jm::log::Level::Warn, o.errorKey);
    return;
  }
  engine_.reset();
  engine_.setPhase(fox::app::EnginePhase::Preview);
  projectDir_.clear();
  selScan_ = -1;
  selFrames_.clear();
  panelDirty_ = true;
  seenModel_ = 0;
  auto scene = w_->scene->GetScene();
  clearLiveGeometry();
  report(jm::log::Level::Info, "app.info.reset");
  refresh();
}

void ScanWindow::showConfirmReset() {
  auto dlg = std::make_shared<gui::Dialog>(tr("app.reset.title").c_str());
  const int em = GetTheme().font_size;
  auto v = std::make_shared<gui::Vert>(0, gui::Margins(em));
  v->AddChild(std::make_shared<gui::Label>(tr("app.reset.text").c_str()));
  v->AddFixed(em);
  auto h = std::make_shared<gui::Horiz>();
  auto yes = std::make_shared<gui::Button>(tr("app.btn.yes").c_str());
  auto no = std::make_shared<gui::Button>(tr("app.btn.no").c_str());
  yes->SetOnClicked([this] {
    CloseDialog();
    performReset();
  });
  no->SetOnClicked([this] { CloseDialog(); });
  h->AddStretch();
  h->AddChild(yes);
  h->AddFixed(em);
  h->AddChild(no);
  v->AddChild(h);
  dlg->AddChild(v);
  ShowDialog(dlg);
}

// ---------------------------------------------------------------- project save / open (task 15)

namespace {
// Exact comparison of two scan lists (a save + load round trip must not change anything).
bool sameScans(const std::vector<fox::app::ScanData>& a, const std::vector<fox::app::ScanData>& b, std::string* why) {
  auto no = [&](const std::string& w) {
    if (why) *why = w;
    return false;
  };
  if (a.size() != b.size()) return no("scan count");
  for (size_t i = 0; i < a.size(); ++i) {
    const auto &x = a[i], &y = b[i];
    if (x.id != y.id || x.name != y.name || x.visible != y.visible) return no("scan header " + std::to_string(i));
    if (x.transform != y.transform) return no("transform of scan " + std::to_string(i));
    if (x.frames.size() != y.frames.size()) return no("frame count of scan " + std::to_string(i));
    for (size_t k = 0; k < x.frames.size(); ++k) {
      const auto &f = x.frames[k], &g = y.frames[k];
      if (f.pairId != g.pairId || f.keyframe != g.keyframe || f.pose != g.pose) return no("frame header " + std::to_string(k));
      if (f.points != g.points || f.normals != g.normals || f.colors != g.colors) return no("frame data " + std::to_string(k));
    }
  }
  return true;
}

TaskOutcome toOutcome(const fox::exp::Status& st) {
  if (st.ok) return TaskOutcome::success();
  if (st.cancelled) return TaskOutcome::cancel();
  return TaskOutcome::error(st.key, st.args);
}
}  // namespace

bool ScanWindow::projectModified() const {
  return session_.hasData() && engine_.revision() != savedRevision_;
}

bool ScanWindow::projectOpAllowed(bool open) const {
  if (runner_.busy() || session_.exporting()) return false;
  const Phase p = session_.phase();
  if (open) return p == Phase::Disconnected || p == Phase::Preview || p == Phase::Review;
  return session_.hasData() && (p == Phase::Disconnected || p == Phase::Preview || p == Phase::Review || p == Phase::Paused);
}

void ScanWindow::updateTitle() {
  std::string t = tr("app.title");
  if (!projectDir_.empty() || session_.hasData()) {
    const std::string name = projectDir_.empty() ? tr("app.project.untitled") : fs::path(projectDir_).stem().string();
    t += " - " + name + (projectModified() ? " *" : "");
  }
  if (t != shownTitle_) {
    shownTitle_ = t;
    SetTitle(t.c_str());
  }
}

void ScanWindow::chooseSaveFolder(std::function<void(const std::string&)> done) {
  auto fd = std::make_shared<gui::FileDialog>(gui::FileDialog::Mode::SAVE, tr("app.project.dialogSave").c_str(), GetTheme());
  fd->AddFilter(fox::project::kFolderExtension, tr("app.project.filter").c_str());
  const std::string start = !projectDir_.empty() ? fs::path(projectDir_).parent_path().string() : settings_.scan.exportDir;
  fd->SetPath(start.empty() ? homeDir().c_str() : start.c_str());
  fd->SetOnCancel([this] { CloseDialog(); });
  fd->SetOnDone([this, done = std::move(done)](const char* path) {
    CloseDialog();
    std::string dir = path ? path : "";
    if (dir.empty()) return;
    if (fs::path(dir).extension() != fox::project::kFolderExtension) dir += fox::project::kFolderExtension;
    done(dir);
  });
  ShowDialog(fd);
}

void ScanWindow::doSaveProject(bool saveAs) {
  if (!projectOpAllowed(false)) {
    report(jm::log::Level::Warn, session_.hasData() ? "app.error.notNow" : "app.project.noData");
    return;
  }
  if (!saveAs && !projectDir_.empty()) {
    saveProjectTo(projectDir_);
    return;
  }
  chooseSaveFolder([this](const std::string& dir) { saveProjectTo(dir); });
}

void ScanWindow::saveProjectTo(const std::string& dir, std::function<void()> afterOk) {
  if (!projectOpAllowed(false)) {
    report(jm::log::Level::Warn, "app.error.notNow");
    return;
  }
  const uint64_t rev = engine_.revision();  // read before the copy: a later change shows as modified
  const std::string mode = session_.mode() == fox::app::ScanMode::Hand ? "hand" : "table";
  const std::string calib = opt_.calibOverride.empty() ? settings_.scan.calibrationFile : opt_.calibOverride;
  startTask("app.task.saveProject",
            [this, dir, mode, calib](fox::app::TaskContext& ctx) -> TaskOutcome {
              ctx.progress(0.0, "project.stage.prepare");
              fox::project::Project p;
              p.name = fs::path(dir).stem().string();
              p.settings.scanMode = mode;
              p.settings.calibrationFile = calib;
              p.scans = engine_.snapshotScans(&p.nextScanId);
              return toOutcome(fox::project::save(dir, p, [&ctx](double f, const char* stage) {
                ctx.progress(f, stage);
                return !ctx.cancelled();
              }));
            },
            [this, dir, rev, afterOk = std::move(afterOk)](const TaskOutcome& o) {
              if (o.ok) {
                projectDir_ = dir;
                savedRevision_ = rev;
                ++projectSaves_;
                report(jm::log::Level::Info, "app.info.projectSaved", {dir});
                if (afterOk) afterOk();
              } else {
                ++projectFailures_;
                if (o.cancelled) report(jm::log::Level::Info, "app.info.projectCancelled");
                else reportOutcome(o);
              }
            });
}

void ScanWindow::doOpenProject() {
  if (!projectOpAllowed(true)) {
    report(jm::log::Level::Warn, "app.error.notNow");
    return;
  }
  auto choose = [this] {
    auto fd = std::make_shared<gui::FileDialog>(gui::FileDialog::Mode::OPEN_DIR, tr("app.project.dialogOpen").c_str(), GetTheme());
    const std::string start = !projectDir_.empty() ? fs::path(projectDir_).parent_path().string() : settings_.scan.exportDir;
    fd->SetPath(start.empty() ? homeDir().c_str() : start.c_str());
    fd->SetOnCancel([this] { CloseDialog(); });
    fd->SetOnDone([this](const char* path) {
      CloseDialog();
      if (path && *path) openProjectFrom(path);
    });
    ShowDialog(fd);
  };
  if (projectModified()) askUnsaved(choose);
  else choose();
}

void ScanWindow::openProjectFrom(const std::string& dir) {
  if (!projectOpAllowed(true)) {
    report(jm::log::Level::Warn, "app.error.notNow");
    return;
  }
  auto proj = std::make_shared<fox::project::Project>();
  startTask("app.task.openProject",
            [dir, proj](fox::app::TaskContext& ctx) -> TaskOutcome {
              ctx.progress(0.0, "project.stage.manifest");
              return toOutcome(fox::project::load(dir, *proj, [&ctx](double f, const char* stage) {
                ctx.progress(f, stage);
                return !ctx.cancelled();
              }));
            },
            [this, dir, proj](const TaskOutcome& o) {
              if (!o.ok) {
                ++projectFailures_;
                if (o.cancelled) report(jm::log::Level::Info, "app.info.projectCancelled");
                else reportOutcome(o);
                return;
              }
              applyLoadedProject(dir, std::move(*proj));
            });
}

void ScanWindow::applyLoadedProject(const std::string& dir, fox::project::Project&& p) {
  if (!projectOpAllowed(true)) {  // the state changed while loading
    ++projectFailures_;
    report(jm::log::Level::Warn, "app.error.notNow");
    return;
  }
  if (session_.can(Action::Reset)) session_.apply(Action::Reset, true);
  session_.setMode(p.settings.scanMode == "hand" ? fox::app::ScanMode::Hand : fox::app::ScanMode::Table);
  applyTurntableConfig();
  int frames = 0;
  for (const auto& s : p.scans) frames += static_cast<int>(s.frames.size());
  const size_t scans = p.scans.size();
  const auto r = engine_.loadScans(std::move(p.scans), p.nextScanId);
  if (!r.ok) {
    ++projectFailures_;
    report(jm::log::Level::Warn, r.errorKey);
    return;
  }
  engine_.setPhase(fox::app::EnginePhase::Preview);
  projectDir_ = dir;
  savedRevision_ = engine_.revision();
  ++projectOpens_;
  selScan_ = -1;
  selFrames_.clear();
  panelDirty_ = true;
  seenModel_ = 0;
  cameraPlaced_ = false;
  auto scene = w_->scene->GetScene();
  clearLiveGeometry();
  report(jm::log::Level::Info, "app.info.projectOpened", {p.name.empty() ? dir : p.name, std::to_string(scans), std::to_string(frames)});
  refresh();
}

void ScanWindow::askUnsaved(std::function<void()> proceed) {
  auto dlg = std::make_shared<gui::Dialog>(tr("app.project.unsavedTitle").c_str());
  const int em = GetTheme().font_size;
  auto v = std::make_shared<gui::Vert>(0, gui::Margins(em));
  v->AddChild(std::make_shared<gui::Label>(tr("app.project.unsavedText").c_str()));
  v->AddFixed(em);
  auto h = std::make_shared<gui::Horiz>();
  auto save = std::make_shared<gui::Button>(tr("action.save").c_str());
  auto discard = std::make_shared<gui::Button>(tr("app.btn.dontSave").c_str());
  auto cancel = std::make_shared<gui::Button>(tr("action.cancel").c_str());
  save->SetOnClicked([this, proceed] {
    CloseDialog();
    if (!projectDir_.empty()) saveProjectTo(projectDir_, proceed);
    else chooseSaveFolder([this, proceed](const std::string& dir) { saveProjectTo(dir, proceed); });
  });
  discard->SetOnClicked([this, proceed] {
    CloseDialog();
    proceed();
  });
  cancel->SetOnClicked([this] { CloseDialog(); });
  h->AddStretch();
  h->AddChild(save);
  h->AddFixed(em);
  h->AddChild(discard);
  h->AddFixed(em);
  h->AddChild(cancel);
  v->AddChild(h);
  dlg->AddChild(v);
  ShowDialog(dlg);
}

void ScanWindow::onScanOptionChanged() {
  const int brightness = std::clamp(w_->sldBrightness->GetIntValue(), 1, 9);
  const int sensitivity = std::clamp(w_->sldSensitivity->GetIntValue(), 1, 10);
  const std::string quality = w_->cmbQuality->GetSelectedIndex() == 1 ? "fine" : "normal";
  const std::string slam = w_->cmbSlam->GetSelectedIndex() == 1 ? "geometry" : "texture";
  const bool brightnessChanged = brightness != settings_.scan.brightness;
  const bool slamChanged = slam != settings_.scan.slamMode;
  if (slamChanged) settings_.scan.colorScanning = true;  // factory: every SLAM mode switch ticks Color Scanning again
  settings_.scan.brightness = brightness;
  settings_.scan.sensitivity = sensitivity;
  settings_.scan.quality = quality;
  settings_.scan.slamMode = slam;
  std::string serr;
  if (!jm::settings::save(settings_, opt_.settingsPath, &serr)) report(jm::log::Level::Warn, "error.settings.saveFailed", {serr});
  w_->chkColor->SetChecked(fox::app::effectiveColorScanning(settings_));
  if (engineReady_) engine_.setScanOptions(slam == "geometry", sensitivity);
  if (brightnessChanged) engine_.setBrightness(brightness);
  if (slamChanged && engine_.running() && !engine_.colorScanning()) restartCapture();  // A-only source -> colour again
}

void ScanWindow::onColorScanningToggled(bool on) {
  if (settings_.scan.slamMode != "geometry" || !session_.can(Action::Disconnect)) {  // texture: forced on; busy: refused
    w_->chkColor->SetChecked(fox::app::effectiveColorScanning(settings_));
    return;
  }
  settings_.scan.colorScanning = on;
  std::string serr;
  if (!jm::settings::save(settings_, opt_.settingsPath, &serr)) report(jm::log::Level::Warn, "error.settings.saveFailed", {serr});
  restartCapture();
}

// Factory: a Color Scanning change re-initialises the cameras (stop + start preview).
void ScanWindow::restartCapture() {
  if (!session_.can(Action::Disconnect)) return;  // not connected or busy: the value applies at the next connect
  report(jm::log::Level::Info, "app.info.colorScanningRestart",
         {tr(fox::app::effectiveColorScanning(settings_) ? "app.info.on" : "app.info.off")});
  doDisconnect();
  doConnect();
}

void ScanWindow::doExportDialog() {
  if (!session_.can(Action::Export)) {
    report(jm::log::Level::Warn, "app.error.notNow");
    return;
  }
  auto dlg = std::make_shared<gui::Dialog>(tr("app.export.title").c_str());
  const int em = GetTheme().font_size;
  auto v = std::make_shared<gui::Vert>(em / 2, gui::Margins(em));
  w_->expType = std::make_shared<gui::Combobox>();
  for (const char* k : {"app.export.meshPly", "app.export.meshStl", "app.export.meshObj", "app.export.cloudPly", "app.export.cloudAsc"})
    w_->expType->AddItem(tr(k).c_str());
  w_->expWatertight = std::make_shared<gui::Checkbox>(tr("app.export.watertight").c_str());
  w_->expWatertight->SetChecked(settings_.scan.exportWatertight);
  w_->expFactoryLevel = std::make_shared<gui::Checkbox>(tr("app.export.factoryLevel").c_str());
  w_->expFactoryLevel->SetChecked(settings_.scan.exportFactoryLevel);
  w_->expRes = std::make_shared<gui::NumberEdit>(gui::NumberEdit::DOUBLE);
  w_->expRes->SetLimits(0.05, 20.0);
  w_->expRes->SetValue(settings_.scan.exportResolutionMm);
  w_->expGap = std::make_shared<gui::NumberEdit>(gui::NumberEdit::DOUBLE);
  w_->expGap->SetLimits(0.0, 50.0);
  w_->expGap->SetValue(settings_.scan.exportMaxGapMm);
  w_->expGap->SetTooltip(tr("app.export.maxGap.tip").c_str());
  auto numberField = [&](double lo, double hi, double val, const char* tipKey) {
    auto e = std::make_shared<gui::NumberEdit>(gui::NumberEdit::DOUBLE);
    e->SetLimits(lo, hi);
    e->SetValue(val);
    e->SetTooltip(tr(tipKey).c_str());
    return e;
  };
  w_->expVoxel = numberField(0.0, 5.0, settings_.scan.exportVoxelMm, "app.export.voxel.tip");
  w_->expTrim = numberField(0.0, 5.0, settings_.scan.exportTrimBelowMedian, "app.export.trim.tip");
  w_->expIsland = numberField(0.0, 50.0, settings_.scan.exportIslandRatio * 100.0, "app.export.island.tip");
  w_->expFill = numberField(0.0, 100.0, settings_.scan.exportFillHolesMm, "app.export.fillHoles.tip");
  w_->expKeep = std::make_shared<gui::NumberEdit>(gui::NumberEdit::INT);
  w_->expKeep->SetLimits(0, 20);
  w_->expKeep->SetValue(settings_.scan.exportKeepComponents);
  w_->expKeep->SetTooltip(tr("app.export.keep.tip").c_str());
  w_->expPreset = std::make_shared<gui::Combobox>();
  for (const char* k : {"app.export.preset.factory", "app.export.preset.detailed", "app.export.preset.custom"}) w_->expPreset->AddItem(tr(k).c_str());
  w_->expPreset->SetTooltip(tr("app.export.preset.tip").c_str());
  {
    const std::string m = jm::settings::matchExportPreset(settings_.scan);
    w_->expPreset->SetSelectedIndex(m == "factory" ? 0 : m == "detailed" ? 1 : 2);
  }
  // Choosing a preset fills the fields (they stay editable; the stored preset is re-derived from the fields on accept).
  w_->expPreset->SetOnValueChanged([this](const char*, int idx) {
    if (idx > 1) return;
    jm::settings::ScanSettings sc;
    jm::settings::applyExportPreset(sc, idx == 1 ? "detailed" : "factory");
    w_->expVoxel->SetValue(sc.exportVoxelMm);
    w_->expTrim->SetValue(sc.exportTrimBelowMedian);
    w_->expRes->SetValue(sc.exportResolutionMm);
    w_->expFactoryLevel->SetChecked(sc.exportFactoryLevel);
    w_->expGap->SetValue(sc.exportMaxGapMm);
    w_->expIsland->SetValue(sc.exportIslandRatio * 100.0);
    w_->expFill->SetValue(sc.exportFillHolesMm);
    w_->expKeep->SetValue(sc.exportKeepComponents);
  });
  v->AddChild(std::make_shared<gui::Label>(tr("app.export.type").c_str()));
  v->AddChild(w_->expType);
  v->AddChild(w_->expWatertight);
  v->AddChild(std::make_shared<gui::Label>(tr("app.export.preset").c_str()));
  v->AddChild(w_->expPreset);
  v->AddChild(std::make_shared<gui::Label>(tr("app.export.voxel").c_str()));
  v->AddChild(w_->expVoxel);
  v->AddChild(std::make_shared<gui::Label>(tr("app.export.trim").c_str()));
  v->AddChild(w_->expTrim);
  v->AddChild(std::make_shared<gui::Label>(tr("app.export.resolution").c_str()));
  v->AddChild(w_->expRes);
  v->AddChild(w_->expFactoryLevel);
  v->AddChild(std::make_shared<gui::Label>(tr("app.export.maxGap").c_str()));
  v->AddChild(w_->expGap);
  v->AddChild(std::make_shared<gui::Label>(tr("app.export.island").c_str()));
  v->AddChild(w_->expIsland);
  v->AddChild(std::make_shared<gui::Label>(tr("app.export.keep").c_str()));
  v->AddChild(w_->expKeep);
  v->AddChild(std::make_shared<gui::Label>(tr("app.export.fillHoles").c_str()));
  v->AddChild(w_->expFill);
  auto h = std::make_shared<gui::Horiz>();
  auto choose = std::make_shared<gui::Button>(tr("app.btn.chooseFile").c_str());
  auto cancel = std::make_shared<gui::Button>(tr("action.cancel").c_str());
  choose->SetOnClicked([this] {
    const int type = std::max(0, w_->expType->GetSelectedIndex());
    jm::settings::ScanSettings chosen = settings_.scan;
    chosen.exportWatertight = w_->expWatertight->IsChecked();
    chosen.exportResolutionMm = w_->expRes->GetDoubleValue();
    chosen.exportFactoryLevel = w_->expFactoryLevel->IsChecked();
    chosen.exportMaxGapMm = w_->expGap->GetDoubleValue();
    chosen.exportVoxelMm = w_->expVoxel->GetDoubleValue();
    chosen.exportTrimBelowMedian = w_->expTrim->GetDoubleValue();
    chosen.exportIslandRatio = w_->expIsland->GetDoubleValue() / 100.0;
    chosen.exportFillHolesMm = w_->expFill->GetDoubleValue();
    chosen.exportKeepComponents = static_cast<int>(w_->expKeep->GetIntValue());
    CloseDialog();
    auto fd = std::make_shared<gui::FileDialog>(gui::FileDialog::Mode::SAVE, tr("app.export.title").c_str(), GetTheme());
    fd->AddFilter(kExportExt[type], tr("app.export.filter").c_str());
    fd->SetPath(settings_.scan.exportDir.empty() ? homeDir().c_str() : settings_.scan.exportDir.c_str());
    fd->SetOnCancel([this] { CloseDialog(); });
    fd->SetOnDone([this, type, chosen](const char* path) {
      CloseDialog();
      doExport(path, type, chosen);
    });
    ShowDialog(fd);
  });
  cancel->SetOnClicked([this] { CloseDialog(); });
  h->AddStretch();
  h->AddChild(choose);
  h->AddFixed(em);
  h->AddChild(cancel);
  v->AddChild(h);
  dlg->AddChild(v);
  ShowDialog(dlg);
}

void ScanWindow::doExport(const std::string& pathIn, int typeIndex, const jm::settings::ScanSettings& chosen) {
  std::string path = pathIn;
  const std::string ext = kExportExt[std::clamp(typeIndex, 0, 4)];
  if (fs::path(path).extension().string() != ext) path += ext;
  const auto o = session_.apply(Action::Export);
  if (!o) {
    report(jm::log::Level::Warn, o.errorKey);
    return;
  }
  settings_.scan.exportWatertight = chosen.exportWatertight;
  settings_.scan.exportResolutionMm = chosen.exportResolutionMm;
  settings_.scan.exportMaxGapMm = std::max(0.0, chosen.exportMaxGapMm);
  settings_.scan.exportFactoryLevel = chosen.exportFactoryLevel;
  settings_.scan.exportVoxelMm = std::max(0.0, chosen.exportVoxelMm);
  settings_.scan.exportTrimBelowMedian = std::max(0.0, chosen.exportTrimBelowMedian);
  settings_.scan.exportIslandRatio = std::clamp(chosen.exportIslandRatio, 0.0, 1.0);
  settings_.scan.exportFillHolesMm = std::max(0.0, chosen.exportFillHolesMm);
  settings_.scan.exportKeepComponents = std::max(0, chosen.exportKeepComponents);
  settings_.scan.exportPreset = jm::settings::matchExportPreset(settings_.scan);
  settings_.scan.exportDir = fs::path(path).parent_path().string();
  std::string serr;
  if (!jm::settings::save(settings_, opt_.settingsPath, &serr)) report(jm::log::Level::Warn, "error.settings.saveFailed", {serr});
  fox::app::ExportRequest req;
  req.path = path;
  req.kind = typeIndex >= 3 ? fox::app::ExportKind::PointCloud : fox::app::ExportKind::Mesh;
  fox::app::applyExportSettings(req, settings_.scan);
  req.handScan = session_.mode() == fox::app::ScanMode::Hand;
  startTask("app.task.export",
            [this, req](fox::app::TaskContext& ctx) {
              ctx.progress(0.02, "export.stage.prepare");
              const fox::exp::PointSet cloud = engine_.mergedCloud(req.voxelMm);  // factory: voxel_filter 1 mm
              return fox::app::runExport(cloud, req, ctx);
            },
            [this, path](const TaskOutcome& o) {
              session_.onExportFinished();
              if (o.ok) report(jm::log::Level::Info, "app.info.exported", {path});
              else reportOutcome(o);
            });
}

// ---------------------------------------------------------------- settings dialog

void ScanWindow::showSettings() {
  auto dlg = std::make_shared<gui::Dialog>(tr("app.settings.title").c_str());
  const int em = GetTheme().font_size;
  auto v = std::make_shared<gui::Vert>(em / 3, gui::Margins(em));
  auto label = [&](const char* key) { v->AddChild(std::make_shared<gui::Label>(tr(key).c_str())); };
  const auto& sc = settings_.scan;
  auto combo = [&](std::shared_ptr<gui::Combobox>& c, std::initializer_list<const char*> keys, int sel) {
    c = std::make_shared<gui::Combobox>();
    for (const char* k : keys) c->AddItem(tr(k).c_str());
    c->SetSelectedIndex(sel);
    v->AddChild(c);
  };
  label("settings.language");
  combo(w_->setLang, {"app.lang.en", "app.lang.hu"}, settings_.general.language == "hu" ? 1 : 0);
  label("app.settings.calibration");
  w_->setCalib = std::make_shared<gui::TextEdit>();
  w_->setCalib->SetText(sc.calibrationFile.c_str());
  w_->setCalib->SetPlaceholderText(tr("app.settings.calibrationAuto").c_str());
  v->AddChild(w_->setCalib);
  label("app.settings.exposure");
  combo(w_->setExposure, {"app.settings.exposure.factory", "app.settings.exposure.custom"}, sc.exposureMode == "custom" ? 1 : 0);
  label("app.settings.orientation");
  combo(w_->setOrient, {"app.settings.orientation.auto", "app.settings.orientation.landscape", "app.settings.orientation.portrait"},
        settings_.view.orientation == "landscape" ? 1 : settings_.view.orientation == "portrait" ? 2 : 0);
  label("app.settings.portraitRotation");
  combo(w_->setRot, {"app.settings.rotation.cw", "app.settings.rotation.ccw"}, settings_.view.portraitRotation == "ccw" ? 1 : 0);
  label("app.settings.scanMode");
  combo(w_->setMode, {"app.settings.mode.table", "app.settings.mode.hand"}, sc.scanMode == "hand" ? 1 : 0);
  label("app.settings.frameCount");
  w_->setFrames = std::make_shared<gui::NumberEdit>(gui::NumberEdit::INT);
  w_->setFrames->SetLimits(10, 100000);
  w_->setFrames->SetValue(sc.scanFrameCount);
  v->AddChild(w_->setFrames);
  label("app.settings.minFirstPoints");
  w_->setMinFirst = std::make_shared<gui::NumberEdit>(gui::NumberEdit::INT);
  w_->setMinFirst->SetLimits(1, 1000000);
  w_->setMinFirst->SetValue(opt_.minFirstPoints >= 0 ? opt_.minFirstPoints : settings_.fusion.minFirstFramePoints);
  v->AddChild(w_->setMinFirst);
  label("app.settings.turntable");
  w_->setTtEnable = std::make_shared<gui::Checkbox>(tr("app.settings.turntableEnable").c_str());
  w_->setTtEnable->SetChecked(settings_.turntable.enabled);
  v->AddChild(w_->setTtEnable);
  auto dbl = [&](std::shared_ptr<gui::NumberEdit>& e, const char* key, double lo, double hi, double val) {
    label(key);
    e = std::make_shared<gui::NumberEdit>(gui::NumberEdit::DOUBLE);
    e->SetLimits(lo, hi);
    e->SetValue(val);
    v->AddChild(e);
  };
  dbl(w_->setTtUp, "app.settings.tolUp", -1000, 1000, settings_.turntable.tolUpMm);
  dbl(w_->setTtDown, "app.settings.tolDown", -100000, 0, settings_.turntable.tolDownMm);
  dbl(w_->setTtRadius, "app.settings.radius", 1, 100000, settings_.turntable.radiusMm);
  label("app.settings.renderGpu");
  combo(w_->setGpu, {"app.settings.gpu.auto", "app.settings.gpu.integrated", "app.settings.gpu.discrete"},
        sc.renderGpu == "integrated" ? 1 : sc.renderGpu == "discrete" ? 2 : 0);
  label("app.settings.computeDevice");
  combo(w_->setDevice, {"app.settings.device.cpu", "app.settings.device.cuda"}, sc.computeDevice == "cuda" ? 1 : 0);
  w_->setRecRaw = std::make_shared<gui::Checkbox>(tr("app.settings.recordRaw").c_str());
  w_->setRecRaw->SetChecked(sc.recordRaw);
  v->AddChild(w_->setRecRaw);
  label("app.settings.recordDir");
  w_->setRecDir = std::make_shared<gui::TextEdit>();
  w_->setRecDir->SetText(sc.recordDir.c_str());
  w_->setRecDir->SetPlaceholderText((tr("app.settings.recordDirDefault") + ": " + fox::app::defaultRecordDir()).c_str());
  v->AddChild(w_->setRecDir);
  label("app.settings.note");
  auto h = std::make_shared<gui::Horiz>();
  auto save = std::make_shared<gui::Button>(tr("action.save").c_str());
  auto cancel = std::make_shared<gui::Button>(tr("action.cancel").c_str());
  save->SetOnClicked([this] {
    jm::settings::Settings n = settings_;
    n.general.language = w_->setLang->GetSelectedIndex() == 1 ? "hu" : "en";
    n.scan.calibrationFile = w_->setCalib->GetText();
    n.scan.exposureMode = w_->setExposure->GetSelectedIndex() == 1 ? "custom" : "factory";
    n.scan.scanMode = w_->setMode->GetSelectedIndex() == 1 ? "hand" : "table";
    n.view.orientation = w_->setOrient->GetSelectedIndex() == 1 ? "landscape" : w_->setOrient->GetSelectedIndex() == 2 ? "portrait" : "auto";
    n.view.portraitRotation = w_->setRot->GetSelectedIndex() == 1 ? "ccw" : "cw";
    n.scan.scanFrameCount = std::max(10, w_->setFrames->GetIntValue());
    n.fusion.minFirstFramePoints = std::max(1, w_->setMinFirst->GetIntValue());
    n.turntable.enabled = w_->setTtEnable->IsChecked();
    n.turntable.tolUpMm = w_->setTtUp->GetDoubleValue();
    n.turntable.tolDownMm = std::min(0.0, w_->setTtDown->GetDoubleValue());
    n.turntable.radiusMm = std::max(1.0, w_->setTtRadius->GetDoubleValue());
    const int g = w_->setGpu->GetSelectedIndex();
    n.scan.renderGpu = g == 1 ? "integrated" : g == 2 ? "discrete" : "auto";
    n.scan.computeDevice = w_->setDevice->GetSelectedIndex() == 1 ? "cuda" : "cpu";
    n.scan.recordRaw = w_->setRecRaw->IsChecked();
    n.scan.recordDir = w_->setRecDir->GetText();
    if (!n.scan.recordDir.empty() && n.scan.recordDir.front() != '/') {
      report(jm::log::Level::Error, "app.error.recordDirInvalid");
      return;  // the dialog stays open
    }
    CloseDialog();
    std::string err;
    if (!jm::settings::save(n, opt_.settingsPath, &err)) {
      report(jm::log::Level::Error, "error.settings.saveFailed", {err});
      return;
    }
    // A new calibration file is used at the next Connect when no scan data is held; otherwise after a restart.
    const bool calibChanged = n.scan.calibrationFile != settings_.scan.calibrationFile;
    if (calibChanged && session_.phase() == Phase::Disconnected && !session_.hasData()) {
      engineReady_ = false;
      opt_.calibOverride.clear();
    }
    const bool restart = n.general.language != settings_.general.language || n.scan.renderGpu != settings_.scan.renderGpu ||
                         (calibChanged && engineReady_);
    if (n.fusion.minFirstFramePoints != settings_.fusion.minFirstFramePoints ||
        (opt_.minFirstPoints >= 0 && opt_.minFirstPoints != n.fusion.minFirstFramePoints)) {
      opt_.minFirstPoints = -1;
      if (engineReady_) engine_.setMinFirstFramePoints(n.fusion.minFirstFramePoints);
    }
    const bool reconnect = n.scan.exposureMode != settings_.scan.exposureMode;
    // Scan mode and frame limit apply at once when the session allows it (the mode is locked while data exists).
    if (n.scan.scanMode != settings_.scan.scanMode) {
      const auto o = session_.setMode(n.scan.scanMode == "hand" ? fox::app::ScanMode::Hand : fox::app::ScanMode::Table);
      if (!o) {
        report(jm::log::Level::Warn, o.errorKey);
        n.scan.scanMode = settings_.scan.scanMode;
        jm::settings::save(n, opt_.settingsPath, &err);
      }
    }
    session_.setFrameLimit(n.scan.scanFrameCount);
    settings_ = n;
    applyTurntableConfig();
    engine_.setRawRecording(n.scan.recordRaw, n.scan.recordDir);
    report(jm::log::Level::Info, "app.info.settingsSaved");
    if (restart) report(jm::log::Level::Info, "app.info.restartNeeded");
    if (reconnect) report(jm::log::Level::Info, "app.info.reconnectNeeded");
    refresh();
  });
  cancel->SetOnClicked([this] { CloseDialog(); });
  h->AddStretch();
  h->AddChild(save);
  h->AddFixed(em);
  h->AddChild(cancel);
  v->AddChild(h);
  dlg->AddChild(v);
  ShowDialog(dlg);
}

// ---------------------------------------------------------------- smoke run (--smoke FILE)

void ScanWindow::smokeStep() {
  using namespace std::chrono;
  if (smokeStage_ == 8) return;
  auto fail = [&](const char* why) {
    std::fprintf(stderr, "smoke: %s\n", why);
    smokeResult_ = 1;
    if (opt_.smokeResultOut) *opt_.smokeResultOut = 1;
    smokeStage_ = 8;
    post([this] { Close(); });
  };
  if (steady_clock::now() - w_->smokeStart > seconds(180)) return fail("timeout");
  const auto st = engine_.status();
  switch (smokeStage_) {
    case 0:
      if (session_.phase() == Phase::Disconnected) doConnect();
      smokeStage_ = 1;
      break;
    case 1:
      if (session_.phase() == Phase::Disconnected && !runner_.busy()) {
        fail("connect failed");
      } else if (session_.phase() == Phase::Preview && st.decoded >= 2) {
        std::printf("smoke: preview ok (decoded %llu)\n", (unsigned long long)st.decoded);
        doStart();
        smokeStage_ = 2;
      }
      break;
    case 2:
      if (session_.phase() == Phase::Scanning && !st.sourceUp && st.received > 5) {
        std::printf("smoke: recording ended, fused %d frames, %d keyframes, lost %d, drops %llu\n", st.fusedFrames,
                    st.keyframes, st.lostFrames, (unsigned long long)st.queueDrops);
        doStop(false);
        smokeStage_ = 3;
      } else if (session_.phase() == Phase::Optimising) {
        smokeStage_ = 3;  // table-mode auto stop
      } else if (session_.phase() == Phase::Disconnected) {
        fail("connect failed");
      }
      break;
    case 3:
      if (session_.phase() == Phase::Review && !runner_.busy()) {
        fox::app::ExportRequest req;
        req.path = opt_.smokeOutput;
        req.kind = fox::app::ExportKind::Mesh;
        fox::app::applyExportSettings(req, settings_.scan);
        req.handScan = session_.mode() == fox::app::ScanMode::Hand;
        const auto o = session_.apply(Action::Export);
        if (!o) return fail("export not allowed");
        startTask("app.task.export",
                  [this, req](fox::app::TaskContext& ctx) { return fox::app::runExport(engine_.mergedCloud(req.voxelMm), req, ctx); },
                  [this](const TaskOutcome& oc) {
                    session_.onExportFinished();
                    if (!oc.ok) reportOutcome(oc);
                    smokeResult_ = oc.ok ? 0 : 1;
                    if (opt_.smokeResultOut) *opt_.smokeResultOut = smokeResult_;
                    smokeStage_ = 4;
                  });
        smokeStage_ = 4;
      }
      break;
    case 4:  // export finished: save the project, then open it again and compare
      if (!runner_.busy() && !session_.exporting()) {
        if (smokeResult_ != 0) {
          smokeStage_ = 7;
          break;
        }
        smokeRef_ = engine_.snapshotScans();
        if (smokeRef_.empty()) return fail("no scans to save");
        saveProjectTo(opt_.smokeOutput + fox::project::kFolderExtension);
        smokeStage_ = 5;
      }
      break;
    case 5:
      if (projectFailures_ > 0) return fail("project save failed");
      if (!runner_.busy() && projectSaves_ == 1) {
        if (projectModified()) return fail("project is flagged modified right after saving");
        openProjectFrom(opt_.smokeOutput + fox::project::kFolderExtension);
        smokeStage_ = 6;
      }
      break;
    case 6:
      if (projectFailures_ > 0) return fail("project open failed");
      if (!runner_.busy() && projectOpens_ == 1) {
        std::string why;
        if (!sameScans(smokeRef_, engine_.snapshotScans(), &why)) {
          std::fprintf(stderr, "smoke: project mismatch: %s\n", why.c_str());
          return fail("project round trip differs");
        }
        if (projectModified()) return fail("project is flagged modified right after opening");
        int frames = 0;
        for (const auto& sc : smokeRef_) frames += static_cast<int>(sc.frames.size());
        std::printf("smoke: project save + reload ok (%zu scans, %d frames, identical)\n", smokeRef_.size(), frames);
        std::error_code ec;
        fs::remove_all(opt_.smokeOutput + fox::project::kFolderExtension, ec);  // our own output
        smokeStage_ = 10;
      }
      break;
    case 10: {  // alignment: split the (static) recording into two scans, align one to the other, undo
      const auto listing = engine_.listing().get();
      if (!listing || listing->scans.empty()) return fail("no scans for the alignment check");
      const auto& si = listing->scans.front();
      if (si.frames < 4) return fail("too few frames for the alignment check");
      std::vector<int> firstHalf;
      for (int i = 0; i < si.frames / 2; ++i) firstHalf.push_back(i);
      const auto mv = engine_.moveFrames(si.id, firstHalf, false);
      if (!mv.ok) return fail("alignment check: split failed");
      listing_ = engine_.listing().get();
      selScan_ = mv.scanId;  // reference = the first half, the second half stays in the original scan
      smokeAlignOther_ = si.id;
      doAlign();
      smokeStage_ = 11;
      break;
    }
    case 11:
      if (!runner_.busy()) {
        if (!engine_.canUndoAlign()) return fail("alignment did not produce a transform");
        fox::app::ScanData d;
        if (!engine_.scanData(smokeAlignOther_, &d)) return fail("alignment check: scan missing");
        const double shift = d.transform.topRightCorner<3, 1>().norm();
        const double rot = Eigen::AngleAxisd(Eigen::Matrix3d(d.transform.topLeftCorner<3, 3>())).angle() * 180.0 / M_PI;
        std::printf("smoke: align ok (identical views: shift %.3f mm, rotation %.3f deg)\n", shift, rot);
        if (shift > 5.0 || rot > 3.0) return fail("alignment of identical views moved the scan");
        doUndoAlign();
        engine_.scanData(smokeAlignOther_, &d);
        if (engine_.canUndoAlign() || d.transform != Eigen::Matrix4d::Identity()) return fail("undo align did not restore the transform");
        smokeStage_ = 7;
      }
      break;
    case 7:
      if (!runner_.busy() && !session_.exporting()) {
        if (opt_.smokeHold > 0) {
          if (w_->smokeEnd == std::chrono::steady_clock::time_point{}) w_->smokeEnd = steady_clock::now();
          if (steady_clock::now() - w_->smokeEnd < duration<double>(opt_.smokeHold)) break;
        }
        std::printf("smoke: live view: %d model updates on the GUI thread, mean %.2f ms, max %.2f ms (max with separate frames %.2f ms), %zu separate frames shown, key view %s\n",
                    liveUpdates_, liveUpdates_ > 0 ? liveUpdateSumMs_ / liveUpdates_ : 0.0, liveUpdateMaxMs_, liveFrameUpdateMaxMs_,
                    liveGeoms_.size(), engine_.keyFrameView() ? "on" : "off");
        std::printf("smoke: export %s -> %s\n", smokeResult_ == 0 ? "ok" : "FAILED", opt_.smokeOutput.c_str());
        smokeStage_ = 8;
        post([this] { Close(); });
      }
      break;
    default: break;
  }
}

}  // namespace fox::scan
