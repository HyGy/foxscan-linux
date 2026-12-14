#include "main_window.h"

#include <QAction>
#include <QApplication>
#include <QCheckBox>
#include <QCloseEvent>
#include <QDateTime>
#include <QFile>
#include <QFileDialog>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QLabel>
#include <QMenuBar>
#include <QMessageBox>
#include <QProgressBar>
#include <QPushButton>
#include <QShortcut>
#include <QSlider>
#include <QStackedWidget>
#include <QStatusBar>
#include <QTabBar>
#include <QToolButton>
#include <QTreeWidget>
#include <QVBoxLayout>
#include <algorithm>
#include <cstdio>
#include <filesystem>

#include "app/depth_histogram.h"
#include "app/export_task.h"
#include "app/live_view.h"
#include "align_panel.h"
#include "overlays.h"
#include "theme.h"

namespace fs = std::filesystem;
using fox::app::Action;
using fox::app::Phase;
using fox::app::TaskOutcome;

namespace fox::studio {

namespace {
QImage toQImage(const cv::Mat& rgb) {
  if (rgb.empty() || rgb.type() != CV_8UC3) return {};
  return QImage(rgb.data, rgb.cols, rgb.rows, int(rgb.step), QImage::Format_RGB888).copy();
}

long readKb(const char* file, const char* key) {
  QFile f(file);
  if (!f.open(QIODevice::ReadOnly)) return -1;
  const QByteArray all = f.readAll();
  for (const auto& line : all.split('\n'))
    if (line.startsWith(key)) return line.mid(int(strlen(key))).trimmed().split(' ').value(0).toLong();
  return -1;
}

QPushButton* segButton(const QString& text, QWidget* parent) {
  auto* b = new QPushButton(text, parent);
  b->setObjectName("segment");
  b->setCheckable(true);
  b->setCursor(Qt::PointingHandCursor);
  return b;
}
}  // namespace

MainWindow::MainWindow(const Options& opt, jm::settings::Settings settings, const jm::i18n::Translator& ui, const jm::i18n::Translator& en,
                       fox::app::MessageBoard& board)
    : opt_(opt), settings_(std::move(settings)), ui_(ui), en_(en), board_(board) {
  session_.setMode(settings_.scan.scanMode == "hand" ? fox::app::ScanMode::Hand : fox::app::ScanMode::Table);
  session_.setFrameLimit(settings_.scan.scanFrameCount);
  follow_ = settings_.view.followCamera;
  viewKey_ = opt_.keyFrames;
  scene_.setPointStyle(static_cast<float>(settings_.view.pointScale), static_cast<float>(settings_.view.pointBrightness));
  setWindowTitle(tr("app.title"));
  resize(1500, 900);
  buildUi();
  applyTexts();
  viewport_->setPointBudget(opt_.pointBudget);
  viewport_->setPerfMeasure(opt_.perf);
  engine_.setUpdateCallback([this] { scheduleRefresh(); });
  connect(&timer_, &QTimer::timeout, this, [this] { tick(); });
  timer_.start(33);
  connect(&followTimer_, &QTimer::timeout, this, [this] { followTick(); });
  followTimer_.start(16);
  if (opt_.latencyTest) {
    probe_ = new LatencyProbe(this);
    probe_->setContext([this] {
      const auto ti = runner_.info();
      return std::string("phase ") + fox::app::phaseKey(session_.phase()) + ", task " + (ti.busy ? ti.nameKey + "/" + ti.stageKey : std::string("-"));
    });
    probe_->start();
  }
  if (!opt_.openProject.empty()) post([this] { openProject(opt_.openProject); });
  QTimer::singleShot(400, this, [this] { checkCalibrationAtStartup(); });
}

MainWindow::~MainWindow() {
  shutDown_ = true;
  if (regionFuture_.valid()) regionFuture_.wait();
  timer_.stop();
  followTimer_.stop();
  runner_.cancel();
  runner_.wait();
  engine_.stop();
}

void MainWindow::closeEvent(QCloseEvent* e) {
  if (!closeApproved_ && !automated() && projectModified() && !shutDown_) {
    e->ignore();
    askUnsaved([this] {
      closeApproved_ = true;
      close();
    });
    return;
  }
  if (runner_.busy() && !shutDown_) {
    // A task (post-scan optimisation, save, export) is running: ask it to stop and close as soon as it has, without freezing the window.
    runner_.cancel();
    closeWhenIdle_ = true;
    report(jm::log::Level::Info, "studio.info.closingAfterTask");
    e->ignore();
    return;
  }
  shutDown_ = true;
  if (regionFuture_.valid()) regionFuture_.wait();
  hide();
  runner_.cancel();
  runner_.wait();
  engine_.stop();
  e->accept();
}

void MainWindow::post(std::function<void()> f) { QMetaObject::invokeMethod(this, std::move(f), Qt::QueuedConnection); }

void MainWindow::report(jm::log::Level l, const std::string& key, const std::vector<std::string>& args) {
  board_.report(l, key, args);
  scheduleRefresh();
}

void MainWindow::reportOutcome(const TaskOutcome& o) {
  if (o.ok) return;
  report(o.cancelled ? jm::log::Level::Info : jm::log::Level::Error, o.key, o.args);
}

void MainWindow::saveSettings() {
  std::string err;
  if (!jm::settings::save(settings_, opt_.settingsPath, &err)) report(jm::log::Level::Warn, "error.settings.saveFailed", {err});
}

// ---------------------------------------------------------------- UI construction

void MainWindow::buildUi() {
  createActions();
  auto* root = new QWidget(this);
  root->setObjectName("root");
  setCentralWidget(root);
  auto* h = new QHBoxLayout(root);
  h->setContentsMargins(0, 0, 0, 0);
  h->setSpacing(0);
  h->addWidget(buildToolbar());

  auto* center = new QWidget(root);
  auto* cv = new QVBoxLayout(center);
  cv->setContentsMargins(0, 0, 0, 0);
  cv->setSpacing(0);
  auto* head = new QWidget(center);
  head->setFixedHeight(56);
  auto* hh = new QHBoxLayout(head);
  hh->setContentsMargins(12, 0, 12, 0);
  auto* link = new QToolButton(head);
  link->setIcon(glyphIcon(Glyph::Link, QColor(0xe0, 0xe0, 0xe0)));
  link->setIconSize(QSize(26, 26));
  link->setStyleSheet("QToolButton { background: #1b1b1b; border-radius: 8px; }");
  connect(link, &QToolButton::clicked, this, [this] { doConnect(); });
  tooltipKeys_.push_back({link, "studio.tool.connect"});
  hh->addWidget(link);
  hh->addStretch();
  modeTabs_ = new QTabBar(head);
  modeTabs_->setDrawBase(false);
  modeTabs_->setExpanding(false);
  modeTabs_->addTab("");
  modeTabs_->addTab("");
  modeTabs_->addTab("");
  modeTabs_->setCurrentIndex(settings_.scan.scanMode == "hand" ? 0 : 1);
  connect(modeTabs_, &QTabBar::currentChanged, this, [this](int i) { onTabChanged(i); });
  hh->addWidget(modeTabs_);
  hh->addStretch();
  for (QAction* a : {actUndo_, actRedo_}) {
    auto* b = new QToolButton(head);
    b->setDefaultAction(a);
    b->setToolButtonStyle(Qt::ToolButtonIconOnly);
    (a == actUndo_ ? btnUndo_ : btnRedo_) = b;
    hh->addWidget(b);
  }
  cv->addWidget(head);

  viewport_ = new Viewport(center);
  viewport_->setMinimumSize(500, 400);
  viewport_->installEventFilter(this);
  cv->addWidget(viewport_, 1);
  h->addWidget(center, 1);
  h->addWidget(buildRightPanel());
  buildOverlays();
  buildMenus();

  // status bar: time-stamped message (left), task progress, memory (right)
  statusMsg_ = new QLabel(this);
  statusBar()->addWidget(statusMsg_, 1);
  statusTask_ = new QLabel(this);
  progress_ = new QProgressBar(this);
  progress_->setRange(0, 1000);
  progress_->setFixedWidth(180);
  progress_->setTextVisible(false);
  cancelBtn_ = new QPushButton(this);
  cancelBtn_->setFixedHeight(22);
  connect(cancelBtn_, &QPushButton::clicked, this, [this] { runner_.cancel(); });
  statusMem_ = new QLabel(this);
  statusLed_ = new QLabel(this);
  statusLed_->setStyleSheet("color: #e8b04a; padding: 0 8px;");
  statusLed_->hide();
  statusBar()->addPermanentWidget(statusLed_);
  statusBar()->addPermanentWidget(statusTask_);
  statusBar()->addPermanentWidget(progress_);
  statusBar()->addPermanentWidget(cancelBtn_);
  statusBar()->addPermanentWidget(statusMem_);
  statusBar()->setSizeGripEnabled(false);
  progress_->hide();
  cancelBtn_->hide();
}

QWidget* MainWindow::buildToolbar() {
  auto* bar = new QWidget(this);
  bar->setObjectName("toolbar");
  bar->setFixedWidth(64);
  auto* v = new QVBoxLayout(bar);
  v->setContentsMargins(8, 12, 8, 12);
  v->setSpacing(10);
  struct T { Glyph g; const char* tip; bool enabled; int sepAfter; QAction* act; };
  const T tools[] = {{Glyph::Fit, "studio.tool.fit", true, 1, nullptr},          {Glyph::Select, "studio.tool.select", true, 0, actRect_},
                     {Glyph::Lasso, "studio.tool.lasso", true, 0, actLasso_},   {Glyph::Laptop, "studio.tool.table", true, 0, actPlane_},
                     {Glyph::Trash, "studio.tool.delete", true, 1, actDelSel_}, {Glyph::AddScan, "studio.tool.add", true, 0, actImport_},
                     {Glyph::Ruler, "studio.tool.measure", true, 0, actMeasure_},  {Glyph::Align, "studio.tool.align", true, 0, actAlign_},
                     {Glyph::Box, "studio.tool.box", false, 0, nullptr},
                     {Glyph::Checker, "studio.tool.checker", false, 0, nullptr}};
  for (const auto& t : tools) {
    auto* b = new QToolButton(bar);
    b->setIconSize(QSize(30, 30));
    b->setFixedSize(46, 46);
    if (t.act) {
      b->setDefaultAction(t.act);
      b->setToolButtonStyle(Qt::ToolButtonIconOnly);
      if (t.act == actRect_) toolSelect_ = b;
      if (t.act == actLasso_) toolLasso_ = b;
      if (t.act == actPlane_) toolPlane_ = b;
      if (t.act == actDelSel_) toolDelete_ = b;
      if (t.act == actMeasure_) toolMeasure_ = b;
      if (t.act == actAlign_) toolAlign_ = b;
    } else {
      b->setIcon(glyphIcon(t.g));
      b->setEnabled(t.enabled);
      tooltipKeys_.push_back({b, t.tip});
      if (t.g == Glyph::Fit) connect(b, &QToolButton::clicked, this, [this] { fitView(); });
    }
    v->addWidget(b);
    if (t.sepAfter) {
      auto* line = new QFrame(bar);
      line->setFrameShape(QFrame::HLine);
      line->setStyleSheet("color: #3a3a3a;");
      v->addWidget(line);
    }
  }
  v->addStretch();
  auto* mouse = new QToolButton(bar);
  mouse->setIcon(glyphIcon(Glyph::Mouse));
  mouse->setIconSize(QSize(30, 30));
  mouse->setFixedSize(46, 46);
  mouse->setCheckable(true);
  mouse->setChecked(true);
  connect(mouse, &QToolButton::toggled, this, [this](bool on) { hint_->setVisible(on); });
  tooltipKeys_.push_back({mouse, "studio.tool.hints"});
  v->addWidget(mouse);
  return bar;
}

QWidget* MainWindow::buildRightPanel() {
  auto* panel = new QWidget(this);
  panel->setObjectName("rightPanel");
  panel->setFixedWidth(380);
  auto* v = new QVBoxLayout(panel);
  v->setContentsMargins(0, 0, 0, 0);
  v->setSpacing(0);
  auto* head = new QWidget(panel);
  auto* hh = new QHBoxLayout(head);
  hh->setContentsMargins(12, 4, 12, 0);
  tabAdjust_ = new QPushButton(head);
  tabProcess_ = new QPushButton(head);
  for (auto* b : {tabAdjust_, tabProcess_}) {
    b->setObjectName("panelTab");
    b->setCheckable(true);
    b->setCursor(Qt::PointingHandCursor);
    hh->addWidget(b);
  }
  hh->addStretch();
  tabAdjust_->setChecked(true);
  v->addWidget(head);
  pages_ = new QStackedWidget(panel);
  pages_->addWidget(buildAdjustPage());
  pages_->addWidget(buildProcessPage());
  connect(tabAdjust_, &QPushButton::clicked, this, [this] {
    pages_->setCurrentIndex(0);
    tabAdjust_->setChecked(true);
    tabProcess_->setChecked(false);
  });
  connect(tabProcess_, &QPushButton::clicked, this, [this] {
    pages_->setCurrentIndex(1);
    tabAdjust_->setChecked(false);
    tabProcess_->setChecked(true);
  });
  v->addWidget(pages_, 3);

  auto* line = new QFrame(panel);
  line->setFrameShape(QFrame::HLine);
  line->setStyleSheet("color: #3a3a3a;");
  v->addWidget(line);
  auto* tools = new QWidget(panel);
  auto* th = new QHBoxLayout(tools);
  th->setContentsMargins(12, 8, 12, 4);
  for (QAction* a : {actImport_, actExport_, actCopyScan_, actDeleteScan_}) {
    auto* b = new QToolButton(tools);
    b->setDefaultAction(a);
    b->setToolButtonStyle(Qt::ToolButtonIconOnly);
    th->addWidget(b);
  }
  th->addStretch();
  auto* eye = new QToolButton(tools);
  eye->setDefaultAction(actToggleVis_);
  eye->setToolButtonStyle(Qt::ToolButtonIconOnly);
  th->addWidget(eye);
  v->addWidget(tools);

  list_ = new QTreeWidget(panel);
  list_->setColumnCount(3);
  list_->setHeaderHidden(true);
  list_->setRootIsDecorated(false);
  list_->setSelectionMode(QAbstractItemView::ExtendedSelection);
  list_->header()->setStretchLastSection(false);
  list_->header()->setSectionResizeMode(0, QHeaderView::Stretch);
  list_->header()->setSectionResizeMode(1, QHeaderView::Fixed);
  list_->header()->setSectionResizeMode(2, QHeaderView::ResizeToContents);
  list_->setColumnWidth(1, 32);
  list_->setIconSize(QSize(18, 18));
  list_->setEditTriggers(QAbstractItemView::DoubleClicked | QAbstractItemView::EditKeyPressed);
  list_->setContextMenuPolicy(Qt::ActionsContextMenu);
  for (QAction* a : {actFrames_, actCopyScan_, actExport_, actToggleVis_, actDeleteScan_}) list_->addAction(a);
  connect(list_, &QTreeWidget::itemClicked, this, [this](QTreeWidgetItem* it, int col) { onListClicked(it, col); });
  connect(list_, &QTreeWidget::itemChanged, this, [this](QTreeWidgetItem* it, int col) { onListItemChanged(it, col); });
  connect(list_, &QTreeWidget::itemSelectionChanged, this, [this] {
    if (listUpdating_) return;
    selectedScans_.clear();
    selectedMeshes_.clear();
    const std::set<int> oldMeasures = selectedMeasures_;
    selectedMeasures_.clear();
    for (auto* it : list_->selectedItems()) {
      const int kind = it->data(0, kRoleKind).toInt();
      const int id = kind ? it->data(0, kRoleObject).toInt() : it->data(0, Qt::UserRole).toInt();
      if (kind == kKindMesh) selectedMeshes_.insert(id);
      else if (kind == kKindMeasure) selectedMeasures_.insert(id);
      else if (id > 0) selectedScans_.insert(id);
    }
    if (oldMeasures != selectedMeasures_) syncMeasureOverlay(false);
    scheduleRefresh();
  });
  v->addWidget(list_, 2);
  return panel;
}

QWidget* MainWindow::buildAdjustPage() {
  auto* page = new QWidget(this);
  auto* v = new QVBoxLayout(page);
  v->setContentsMargins(20, 16, 20, 12);
  v->setSpacing(6);
  auto slider = [&](const char* titleKey, int lo, int hi, int val, QSlider*& s, QLabel*& value, const char* tipKey) {
    auto* t = new QLabel(page);
    t->setObjectName("sectionTitle");
    t->setProperty("key", titleKey);
    tooltipKeys_.push_back({t, tipKey});
    v->addWidget(t);
    auto* row = new QHBoxLayout();
    s = new QSlider(Qt::Horizontal, page);
    s->setRange(lo, hi);
    s->setValue(val);
    value = new QLabel(QString::number(val), page);
    value->setFixedWidth(26);
    value->setAlignment(Qt::AlignCenter);
    row->addWidget(s, 1);
    row->addWidget(value);
    v->addLayout(row);
    v->addSpacing(8);
    tooltipKeys_.push_back({s, tipKey});
    adjustControls_.push_back(s);
  };
  slider("app.opt.brightness", 1, 9, settings_.scan.brightness, sldBrightness_, valBrightness_, "app.opt.brightness.tip");
  slider("app.opt.sensitivity", 1, 10, settings_.scan.sensitivity, sldSensitivity_, valSensitivity_, "app.opt.sensitivity.tip");
  connect(sldBrightness_, &QSlider::valueChanged, this, [this](int val) {
    valBrightness_->setText(QString::number(val));
    onScanOptionChanged();
  });
  connect(sldSensitivity_, &QSlider::valueChanged, this, [this](int val) {
    valSensitivity_->setText(QString::number(val));
    onScanOptionChanged();
  });

  auto segment = [&](const char* titleKey, QPushButton*& a, QPushButton*& b, bool second, const char* tipKey) {
    auto* t = new QLabel(page);
    t->setObjectName("sectionTitle");
    t->setProperty("key", titleKey);
    tooltipKeys_.push_back({t, tipKey});
    v->addWidget(t);
    auto* row = new QHBoxLayout();
    row->setSpacing(0);
    a = segButton("", page);
    b = segButton("", page);
    (second ? b : a)->setChecked(true);
    row->addWidget(a);
    row->addWidget(b);
    v->addLayout(row);
    v->addSpacing(8);
    tooltipKeys_.push_back({a, tipKey});
    tooltipKeys_.push_back({b, tipKey});
    adjustControls_.push_back(a);
    adjustControls_.push_back(b);
    connect(a, &QPushButton::clicked, this, [this, a, b] {
      a->setChecked(true);
      b->setChecked(false);
      onScanOptionChanged();
    });
    connect(b, &QPushButton::clicked, this, [this, a, b] {
      a->setChecked(false);
      b->setChecked(true);
      onScanOptionChanged();
    });
  };
  segment("app.opt.quality", segNormal_, segFine_, settings_.scan.quality == "fine", "app.opt.quality.tip");
  // depth of field: fixed by the decoder range (read-only)
  auto* dt = new QLabel(page);
  dt->setObjectName("sectionTitle");
  dt->setProperty("key", "studio.opt.depth");
  tooltipKeys_.push_back({dt, "studio.opt.depth.tip"});
  v->addWidget(dt);
  auto* dv = new QLabel(QString("%1 - %2 mm").arg(int(settings_.decoder.distanceMinMm)).arg(int(settings_.decoder.distanceMaxMm)), page);
  v->addWidget(dv);
  v->addSpacing(8);
  segment("app.opt.slam", segTexture_, segGeometry_, settings_.scan.slamMode == "geometry", "app.opt.slam.tip");
  chkColor_ = new QCheckBox(page);
  chkColor_->setProperty("key", "app.opt.colorScanning");
  tooltipKeys_.push_back({chkColor_, "app.opt.colorScanning.tip"});
  v->addWidget(chkColor_);
  syncColorScanningControl();
  connect(chkColor_, &QCheckBox::clicked, this, [this](bool on) { onColorScanningToggled(on); });
  v->addStretch();
  return page;
}

void MainWindow::buildOverlays() {
  leftOverlay_ = new QWidget(viewport_);
  leftOverlay_->setAttribute(Qt::WA_TranslucentBackground);
  auto* v = new QVBoxLayout(leftOverlay_);
  v->setContentsMargins(0, 0, 0, 0);
  v->setSpacing(4);
  thumb_ = new ThumbnailWidget(leftOverlay_);
  v->addWidget(thumb_);
  slamLabel_ = new QLabel(leftOverlay_);
  slamLabel_->setObjectName("slamLabel");
  slamLabel_->setWordWrap(true);
  slamLabel_->setFixedWidth(210);
  v->addWidget(slamLabel_);
  histogram_ = new DepthHistogramWidget(leftOverlay_);
  v->addWidget(histogram_);
  auto stat = [&](QLabel*& l) {
    l = new QLabel(leftOverlay_);
    l->setObjectName("overlayStat");
    v->addWidget(l);
  };
  stat(fpsLabel_);
  stat(objectLabel_);
  stat(faceLabel_);
  stat(vertexLabel_);
  leftOverlay_->adjustSize();

  hint_ = new HintBox(viewport_);
  scanButton_ = new ScanButton(viewport_);
  connect(scanButton_, &ScanButton::clicked, this, [this] { onScanButton(); });
  gizmo_ = new AxisGizmo(viewport_);
  region_ = new RegionOverlay(viewport_);
  region_->raise();
  measureOverlay_ = new MeasureOverlay(viewport_, viewport_);
  alignOverlay_ = new AlignOverlay(viewport_, viewport_);
  escShortcut_ = new QShortcut(QKeySequence(Qt::Key_Escape), this);
  escShortcut_->setEnabled(false);
  connect(escShortcut_, &QShortcut::activated, this, [this] { cancelPending(); });
  connect(viewport_, &Viewport::clicked, this, [this](const QPointF& p) { onViewportClick(p); });
  connect(viewport_, &Viewport::hovered, this, [this](const QPointF& p) { measureOverlay_->setCursor(p); });
  connect(viewport_, &Viewport::escapePressed, this, [this] { cancelPending(); });
  connect(viewport_, &Viewport::hovered, this, [this](const QPointF& p) { alignOverlay_->setCursor(p); });
  connect(viewport_, &Viewport::viewChanged, this, [this] { measureOverlay_->update(); });
  connect(viewport_, &Viewport::viewChanged, this, [this] { alignOverlay_->update(); });
  connect(viewport_, &Viewport::regionChanged, this, [this](const QVector<QPointF>& p) { region_->setPolygon(QPolygonF(p)); });
  connect(viewport_, &Viewport::regionFinished, this, [this](const QVector<QPointF>& p, bool sub) { onRegion(p, sub); });
  connect(viewport_, &Viewport::viewChanged, this, [this] { gizmo_->setRotation(viewport_->viewRotation()); });
  connect(viewport_, &Viewport::userMoved, this, [this] { followHaveCur_ = false; });
  hint_->raise();
}

void MainWindow::layoutOverlays() {
  if (!viewport_) return;
  const int w = viewport_->width(), h = viewport_->height();
  leftOverlay_->adjustSize();
  // the left overlay may not be taller than the viewport: shrink the histogram first
  const int fixed = leftOverlay_->sizeHint().height() - histogram_->sizeHint().height();
  const int avail = std::max(120, h - 40 - fixed - 30);
  histogram_->setFixedHeight(std::min(histogram_->sizeHint().height(), avail));
  leftOverlay_->adjustSize();
  leftOverlay_->move(20, 16);
  hint_->move(w - hint_->width() - 20, 16);
  scanButton_->move((w - scanButton_->width()) / 2, h - scanButton_->height() - 24);
  gizmo_->move(w - gizmo_->width() - 20, h - gizmo_->height() - 20);
  region_->setGeometry(0, 0, w, h);
  measureOverlay_->setGeometry(0, 0, w, h);
  alignOverlay_->setGeometry(0, 0, w, h);
}

bool MainWindow::eventFilter(QObject* o, QEvent* e) {
  if (o == viewport_ && e->type() == QEvent::Resize) layoutOverlays();
  return QMainWindow::eventFilter(o, e);
}

void MainWindow::buildMenus() {
  auto add = [&](QMenu* m, const char* key, auto slot, bool enabled = true) {
    QAction* a = m->addAction(tr(key));
    a->setProperty("key", key);
    a->setEnabled(enabled);
    if (!enabled) a->setToolTip(tr("studio.soon"));
    connect(a, &QAction::triggered, this, slot);
    return a;
  };
  QMenu* file = menuBar()->addMenu("");
  file->setProperty("key", "studio.menu.file");
  file->addAction(actNew_);
  file->addAction(actOpen_);
  recentMenu_ = file->addMenu("");
  recentMenu_->setProperty("key", "studio.menu.recent");
  file->addAction(actSave_);
  file->addAction(actSaveAs_);
  file->addSeparator();
  file->addAction(actImport_);
  file->addAction(actExport_);
  file->addSeparator();
  file->addAction(actSettings_);
  file->addSeparator();
  add(file, "studio.act.exit", [this] { close(); });
  rebuildRecentMenu();

  QMenu* display = menuBar()->addMenu("");
  display->setProperty("key", "studio.menu.display");
  add(display, "studio.tool.fit", [this] { fitView(); });
  actFollow_ = add(display, "app.chk.follow", [this] {
    follow_ = actFollow_->isChecked();
    settings_.view.followCamera = follow_;
    followHaveCur_ = false;
    saveSettings();
  });
  actFollow_->setCheckable(true);
  actFollow_->setChecked(follow_);
  actKey_ = add(display, "app.chk.viewKey", [this] {
    viewKey_ = actKey_->isChecked();
    seenModel_ = 0;
    scheduleRefresh();
  });
  actKey_->setCheckable(true);
  actKey_->setChecked(viewKey_);
  display->addSeparator();
  display->addAction(actTexture_);
  display->addAction(actScanColour_);
  display->addSeparator();
  display->addAction(actMeshSolid_);
  display->addAction(actMeshWire_);
  display->addAction(actMeshSolidWire_);
  display->addAction(actMeshPoints_);
  display->addAction(actMeshCull_);
  display->addAction(actMeshBack_);
  display->addAction(actMeshBlue_);
  display->addAction(actMeshGrey_);
  display->addSeparator();
  display->addAction(actMeasure_);
  display->addAction(actClearMeasure_);
  display->addSeparator();
  display->addAction(actFull_);

  QMenu* edit = menuBar()->addMenu("");
  edit->setProperty("key", "studio.menu.edit");
  edit->addAction(actUndo_);
  edit->addAction(actRedo_);
  edit->addSeparator();
  edit->addAction(actLasso_);
  edit->addAction(actRect_);
  edit->addAction(actFront_);
  edit->addAction(actClearSel_);
  edit->addAction(actDelSel_);
  edit->addSeparator();
  edit->addAction(actPlane_);
  edit->addAction(actExcess_);
  actRemoveTable_ = add(edit, "studio.act.removeTable", [this] { doRemoveTable(); });
  actRemoveTable_->setToolTip(tr("studio.tip.removeTable"));
  edit->addSeparator();
  edit->addAction(actFrames_);
  edit->addAction(actCopyScan_);
  edit->addAction(actDeleteScan_);
  edit->addSeparator();
  edit->addAction(actAlign_);
  historyMenu_ = menuBar()->addMenu("");
  historyMenu_->setProperty("key", "studio.menu.history");
  connect(historyMenu_, &QMenu::aboutToShow, this, [this] { rebuildHistoryMenu(); });

  QMenu* device = menuBar()->addMenu("");
  device->setProperty("key", "studio.menu.device");
  actConnect_ = add(device, "app.btn.connect", [this] { doConnect(); });
  actPause_ = add(device, "app.btn.pause", [this] { doPauseResume(); });
  actPause_->setShortcut(Qt::Key_Space);
  actStop_ = add(device, "app.btn.stop", [this] { doStop(); });
  device->addSeparator();
  actReset_ = add(device, "app.btn.reset", [this] { doReset(); });
  device->addSeparator();
  add(device, "studio.act.calibration", [this] { openCalibrationDialog(); });
  device->addSeparator();
  actReinit_ = add(device, "studio.act.reinit", [this] { doTableReinit(); });
  actSkipPlane_ = add(device, "studio.act.skipPlane", [this] { doTableSkip(); });

  QMenu* help = menuBar()->addMenu("");
  help->setProperty("key", "studio.menu.help");
  add(help, "studio.act.about", [this] { QMessageBox::about(this, tr("app.title"), tr("studio.about")); });

  titleLabel_ = new QLabel(this);
  titleLabel_->setStyleSheet("padding: 0 24px; color: #bbb;");
  titleLabel_->setMinimumWidth(260);
  titleLabel_->setAlignment(Qt::AlignCenter);
  menuBar()->setCornerWidget(titleLabel_, Qt::TopRightCorner);
}

void MainWindow::applyTexts() {
  setWindowTitle(tr("app.title"));
  modeTabs_->setTabText(0, tr("studio.tab.easy"));
  modeTabs_->setTabText(1, tr("studio.tab.table"));
  modeTabs_->setTabText(2, tr("studio.tab.edit"));
  tabAdjust_->setText(tr("studio.panel.adjust"));
  tabProcess_->setText(tr("studio.panel.process"));
  segNormal_->setText(tr("app.opt.quality.normal"));
  segFine_->setText(tr("app.opt.quality.fine"));
  segTexture_->setText(tr("app.opt.slam.texture"));
  segGeometry_->setText(tr("app.opt.slam.geometry"));
  cancelBtn_->setText(tr("studio.btn.cancel"));
  for (QWidget* w : findChildren<QWidget*>()) {
    const QVariant k = w->property("key");
    if (!k.isValid()) continue;
    const QString text = tr(k.toString().toStdString().c_str());
    if (auto* l = qobject_cast<QLabel*>(w)) l->setText(text);
    else if (auto* c = qobject_cast<QCheckBox*>(w)) c->setText(text);
    else if (auto* b = qobject_cast<QPushButton*>(w)) b->setText(text);
  }
  for (QMenu* m : menuBar()->findChildren<QMenu*>(QString(), Qt::FindDirectChildrenOnly)) {
    const QVariant k = m->property("key");
    if (k.isValid()) m->menuAction()->setText(tr(k.toString().toStdString().c_str()));
  }
  for (QAction* a : findChildren<QAction*>()) {
    const QVariant k = a->property("key");
    if (k.isValid()) a->setText(tr(k.toString().toStdString().c_str()));
    const QVariant t = a->property("tip");
    if (t.isValid()) a->setToolTip(tr(t.toString().toStdString().c_str()));
    else if (k.isValid() && a->icon().isNull() == false) a->setToolTip(a->text());
  }
  for (auto& [w, key] : tooltipKeys_) w->setToolTip(tr(key));
  hint_->setTexts(tr("studio.hint.title.preview"), tr("app.hint.preview"));
}

// ---------------------------------------------------------------- orientation / view

fox::app::DisplayOrientation MainWindow::orientation() const {
  return fox::app::selectOrientation(settings_.view.orientation, session_.mode() == fox::app::ScanMode::Hand);
}

fox::app::PortraitRotation MainWindow::portraitRotation() const { return fox::app::parsePortraitRotation(settings_.view.portraitRotation); }

void MainWindow::applyOrientation() {
  const auto o = orientation();
  const auto r = portraitRotation();
  const Eigen::Vector3d up = fox::app::upInCameraFrame(o, r);
  viewport_->setUp(QVector3D(float(up.x()), float(up.y()), float(up.z())));
  thumb_->setPortrait(o == fox::app::DisplayOrientation::Portrait);
  if (o == shownOrientation_ && r == shownRotation_ && cameraPlaced_) return;
  shownOrientation_ = o;
  shownRotation_ = r;
  seenPreview_ = 0;
  followHaveCur_ = false;
  if (!session_.hasData()) fitView();
  layoutOverlays();
}

void MainWindow::fitView() {
  viewport_->fitView();
  cameraPlaced_ = true;
  followHaveCur_ = false;
}

void MainWindow::applyViewMode() {
  const Phase p = session_.phase();
  const bool finished = p == Phase::Review || ((p == Phase::Preview || p == Phase::Disconnected) && session_.hasData());
  engine_.setKeyFrameView(viewKey_ && finished);
}

void MainWindow::followTick() {
  if (shutDown_) return;
  const auto now = std::chrono::steady_clock::now();
  const double dt = followLast_.time_since_epoch().count() == 0 ? 0.0 : std::chrono::duration<double>(now - followLast_).count();
  followLast_ = now;
  if (session_.phase() != Phase::Scanning) {
    followHaveTarget_ = followHaveCur_ = false;
    followFrame_ = -1;
    return;
  }
  if (!follow_ || !followHaveTarget_ || viewport_->userInteracting()) return;
  if (!followHaveCur_) {
    const CameraView v = viewport_->view();
    followCur_.eye = Eigen::Vector3d(v.eye.x(), v.eye.y(), v.eye.z());
    const QVector3D f = (v.center - v.eye).normalized();
    const QVector3D c = v.eye + f * float(settings_.view.followDistanceMm);
    followCur_.center = Eigen::Vector3d(c.x(), c.y(), c.z());
    followCur_.up = Eigen::Vector3d(v.up.x(), v.up.y(), v.up.z());
    followHaveCur_ = true;
  }
  constexpr double kTauSec = 0.35;
  const auto next = fox::app::smoothView(followCur_, followTarget_, std::min(dt, 0.25), kTauSec);
  if ((next.eye - followCur_.eye).norm() < 1e-3 && (next.up - followCur_.up).norm() < 1e-6) return;
  followCur_ = next;
  CameraView v;
  v.eye = QVector3D(float(next.eye.x()), float(next.eye.y()), float(next.eye.z()));
  v.center = QVector3D(float(next.center.x()), float(next.center.y()), float(next.center.z()));
  v.up = QVector3D(float(next.up.x()), float(next.up.y()), float(next.up.z()));
  viewport_->setView(v);
}

// ---------------------------------------------------------------- refresh

bool MainWindow::automated() const {
  // --open alone is the interactive viewer; with --shot/--perf it is a headless check that exits by itself
  return !opt_.smokeOutput.empty() || !opt_.tableSmokeDir.empty() || editSmokeActive() || !opt_.meshSmokeDir.empty() || !opt_.processSmokeDir.empty() || !opt_.alignSmokeDir.empty() || !opt_.planeSmokeDir.empty() || !opt_.calibSmokeDir.empty() || (!opt_.openProject.empty() && (!opt_.shotPath.empty() || opt_.perf || opt_.resizeTest));
}

void MainWindow::tick() {
  if (shutDown_) return;
  pollRegion();
  static int slow = 0;
  const bool force = ++slow % 15 == 0;  // ~2 Hz even without engine events (memory, clock-driven status)
  if (!dirty_.exchange(false) && !force) {
    if (automated()) smokeStep();
    return;
  }
  refresh();
  if (automated()) smokeStep();
}

void MainWindow::refresh() {
  const fox::app::EngineStatus st = engine_.status();
  lastStatus_ = st;
  if (session_.phase() != Phase::Connecting && session_.phase() != Phase::Disconnected) session_.onLink(st.sourceUp);
  if (session_.phase() != Phase::Connecting) session_.onScans(st.fusedFrames, st.totalFrames);
  if (session_.autoStopDue()) {
    report(jm::log::Level::Info, "app.info.autoStop", {std::to_string(session_.frameLimit())});
    doStop();
  }
  updateTableFlow(st);
  applyOrientation();
  applyViewMode();
  updateScene();
  syncMeshes();
  updateOverlays(st);
  updateList();
  updateButtons();
  updateEditActions();
  updateAlignUi();
  updateStatusBar(st);
  updateTitle();
}

void MainWindow::updateScene() {
  const bool showFrame = !session_.hasData() && session_.phase() == Phase::Preview;
  if (auto pv = engine_.preview().getIfNewer(seenPreview_)) {
    thumb_->setImage(toQImage(fox::app::thumbnailForDisplay(pv->color, orientation(), portraitRotation())));
    const auto h = fox::app::depthHistogram(pv->points, settings_.decoder.distanceMinMm, settings_.decoder.distanceMaxMm, 30);
    const auto sl = lastStatus_.slam;
    histogram_->setHistogram(h, sl == fox::app::SlamState::TooFar || sl == fox::app::SlamState::TooClose);
    if (showFrame && !pv->points.empty()) {
      scene_.showPreviewFrame(*viewport_, *pv);
      if (!cameraPlaced_) fitView();
    }
  }
  if (!showFrame) scene_.removePreviewFrame(*viewport_);
  if (auto m = engine_.model().getIfNewer(seenModel_)) {
    pickBase_ = m->base;
    shownPoints_ = scene_.applyModel(*viewport_, *m, session_.phase() == Phase::Scanning, settings_.scan.liveColor, colorMode_);
    const bool any = !m->recent.empty() || (m->base && !m->base->points.empty());
    if (any && (m->frames <= 1 || !cameraPlaced_)) fitView();
    // follow target from the newest frame
    if (follow_ && session_.phase() == Phase::Scanning && !m->recent.empty()) {
      const auto& f = m->recent.back();
      if (f->index != followFrame_ && !f->points.empty()) {
        followFrame_ = f->index;
        const Eigen::Matrix4d pose = m->recentTransform * f->pose;
        const Eigen::Vector3d c = fox::app::meanPoint(f->points);
        const Eigen::Vector3d centre = m->recentTransform.topLeftCorner<3, 3>() * c + m->recentTransform.topRightCorner<3, 1>();
        followTarget_ = fox::app::followTarget(pose, centre, settings_.view.followDistanceMm, orientation(), portraitRotation());
        followHaveTarget_ = true;
      }
    }
  }
}

void MainWindow::updateOverlays(const fox::app::EngineStatus& st) {
  const Phase p = session_.phase();
  const bool live = st.sourceUp && (p == Phase::Preview || p == Phase::Scanning || p == Phase::Paused);
  slamLabel_->setText(live ? tr(fox::app::slamStateKey(st.slam)) : QString());
  const auto c = fox::app::slamStateColor(st.slam);
  const QString slamStyle = QString("color: rgb(%1,%2,%3);").arg(c.r).arg(c.g).arg(c.b);
  if (slamStyle != slamStyle_) {  // re-polishing and repainting the overlay repaints the whole GL viewport: only when it changed
    slamStyle_ = slamStyle;
    slamLabel_->setStyleSheet(slamStyle);
  }
  fpsLabel_->setText(tr("studio.stat.fps", {QString::number(st.fps, 'f', 1).toStdString()}));
  objectLabel_->setText(tr("studio.stat.object", {std::to_string(st.totalFrames)}));
  faceLabel_->setText(tr("studio.stat.face", {std::to_string(meshes_.visibleTriangles())}));
  vertexLabel_->setText(tr("studio.stat.vertex", {QLocale(QLocale::English).toString(qlonglong(shownPoints_)).replace(',', ' ').toStdString()}));
  const bool editMode = modeTabs_->currentIndex() == 2;
  // Edit Mode (factory): only the counters are shown, not the camera thumbnail, tracking label and depth histogram
  for (QWidget* w : {static_cast<QWidget*>(thumb_), static_cast<QWidget*>(slamLabel_), static_cast<QWidget*>(histogram_), static_cast<QWidget*>(fpsLabel_)})
    w->setVisible(!editMode);
  if (leftOverlay_->property("edit").toBool() != editMode) {
    leftOverlay_->setProperty("edit", editMode);
    layoutOverlays();
  }
  const char* title = "studio.hint.title.other";
  QString body = tr("app.hint.disconnected");
  switch (p) {
    case Phase::Disconnected: body = tr("app.hint.disconnected"); break;
    case Phase::Connecting: body = tr("app.hint.connecting"); break;
    case Phase::Preview: title = "studio.hint.title.preview"; body = tr(session_.hasData() ? "app.hint.hasData" : "app.hint.preview"); break;
    case Phase::Scanning: title = "studio.hint.title.scan"; body = tr("studio.hint.scan"); break;
    case Phase::Paused: body = tr("app.hint.paused"); break;
    case Phase::Optimising: body = tr("app.hint.optimising"); break;
    case Phase::Review: body = tr("app.hint.review"); break;
  }
  if (p == Phase::Scanning && st.waitingFirstFrame)
    body = tr("app.status.firstFrame", {std::to_string(st.lastValidPoints), std::to_string(st.minFirstFramePoints)});
  else if (p == Phase::Scanning && st.tracking == fox::app::Tracking::Lost && st.fusedFrames > 0)
    body = tr("app.hint.lost");
  if (const fox::app::TableFlow tf = tableFlowNow(); tf.step != fox::app::TableStep::Off && tf.step != fox::app::TableStep::Scanning && !editMode)
    tableHint(tf, st, &title, &body);
  if (measureMode_) {
    title = "studio.hint.title.measure";
    body = tr(measurePending_ ? "studio.hint.measure2" : "studio.hint.measure");
  } else if (editMode && shape_ == 1 && p != Phase::Scanning) {
    title = "studio.hint.title.lasso";
    body = tr("studio.hint.lasso");
  } else if (editMode && shape_ == 2 && p != Phase::Scanning) {
    title = "studio.hint.title.rect";
    body = tr("studio.hint.rect");
  }
  if (editMode && tableRemovePending_ && !measureMode_) body += "\n\n" + tr("studio.hint.table.remove");  // the learned plane is shown after a table scan
  if (const QString key = tr(title) + '\n' + body; key != hintKey_) {  // idem: every overlay update repaints the viewport
    hintKey_ = key;
    hint_->setTexts(tr(title), body);
    layoutOverlays();
  }
}

void MainWindow::updateButtons() {
  const Phase p = session_.phase();
  const bool editMode = modeTabs_->currentIndex() == 2;
  if (editMode) {
    const bool can = session_.can(Action::EditScans) && !runner_.busy() && processAnyTicked();
    scanButton_->setIdle(tr("studio.panel.process"), can);
    btnProcess_->setEnabled(can);
  } else if (tableButton(tableFlowNow())) {
    // Table Scan flow: Initial / Initialing / counter circle + Scan (main_window_table.cpp)
  } else {
    switch (p) {
      case Phase::Disconnected: scanButton_->setIdle(tr("app.btn.connect"), true); break;
      case Phase::Connecting: scanButton_->setBusy(tr("app.phase.connecting")); break;
      case Phase::Preview: scanButton_->setIdle(tr(session_.hasData() && session_.frames() > 0 ? "app.btn.continue" : "studio.btn.scan"), true); break;
      case Phase::Scanning:
        scanButton_->setScanning(lastStatus_.fusedFrames, tr("studio.unit.frames").toStdString().c_str(),
                                 session_.mode() == fox::app::ScanMode::Table ? session_.frameLimit() : 0);
        break;
      case Phase::Paused: scanButton_->setIdle(tr("app.btn.continue"), true); break;
      case Phase::Optimising: scanButton_->setBusy(tr("app.phase.optimising")); break;
      case Phase::Review: scanButton_->setIdle(tr("app.btn.newScan"), true); break;
    }
  }
  const bool adjustOk = p == Phase::Disconnected || p == Phase::Preview || p == Phase::Review;
  for (QWidget* w : adjustControls_) w->setEnabled(adjustOk);
  chkColor_->setEnabled(adjustOk && settings_.scan.slamMode == "geometry");  // texture mode: forced on
  const bool canDisconnect = session_.can(Action::Disconnect) || p == Phase::Optimising;
  actConnect_->setText(tr(canDisconnect ? "app.btn.disconnect" : "app.btn.connect"));
  actConnect_->setEnabled(session_.can(Action::Connect) || canDisconnect);
  actPause_->setText(tr(p == Phase::Paused ? "app.btn.continue" : "app.btn.pause"));
  actPause_->setEnabled(session_.can(Action::Pause) || session_.can(Action::Resume));
  actStop_->setEnabled(session_.can(Action::Stop));
  actReset_->setEnabled(session_.can(Action::Reset));
}

void MainWindow::updateList() {
  const auto listing = engine_.listing().getIfNewer(seenListing_);
  if (!listing) return;
  listing_ = listing;
  listUpdating_ = true;
  list_->clear();
  if (!listing->scans.empty()) {
    auto* group = new QTreeWidgetItem(list_);
    group->setText(0, tr("studio.list.group"));
    group->setData(0, Qt::UserRole, 0);
    long totalFrames = 0, totalPts = 0;
    bool anyVisible = false;
    for (const auto& s : listing->scans) {
      totalFrames += s.frames;
      anyVisible |= s.visible;
      for (const auto& f : s.frameList) totalPts += f.points;
    }
    group->setIcon(1, glyphIcon(anyVisible ? Glyph::Eye : Glyph::EyeOff, QColor(0xb4, 0xb4, 0xb4), 18));
    group->setText(2, QString("%1 / %2 F / %3 MB").arg(listing->scans.size()).arg(totalFrames).arg(totalPts * 27 / 1000000));
    for (const auto& s : listing->scans) {
      auto* it = new QTreeWidgetItem(group);
      QPixmap sw(18, 18);
      sw.fill(scanSwatch(s.id));
      it->setIcon(0, QIcon(sw));
      it->setText(0, QString::fromStdString(s.name.empty() ? ui_.tr("app.scan.name", {std::to_string(s.id)}) : s.name));
      it->setFlags(it->flags() | Qt::ItemIsEditable);
      it->setIcon(1, glyphIcon(s.visible ? Glyph::Eye : Glyph::EyeOff, QColor(0xb4, 0xb4, 0xb4), 18));
      long pts = 0;
      for (const auto& f : s.frameList) pts += f.points;
      it->setText(2, QString("%1 F / %2 MB").arg(s.frames).arg(pts * 27 / 1000000));
      it->setData(0, Qt::UserRole, s.id);
      it->setData(1, Qt::UserRole, s.visible);
      if (selectedScans_.count(s.id)) it->setSelected(true);
    }
  }
  // mesh objects: own rows with swatch, eye and triangle count / size (the scans stay as they are)
  for (const fox::app::MeshObject& o : meshes_.objects()) {
    auto* it = new QTreeWidgetItem(list_);
    QPixmap sw(18, 18);
    sw.fill(meshColor(o.colorIndex));
    it->setIcon(0, QIcon(sw));
    it->setText(0, QString::fromStdString(o.name));
    it->setFlags(it->flags() | Qt::ItemIsEditable);
    it->setIcon(1, glyphIcon(o.visible ? Glyph::Eye : Glyph::EyeOff, QColor(0xb4, 0xb4, 0xb4), 18));
    const size_t tris = o.mesh ? o.mesh->triangles.size() : 0, verts = o.mesh ? o.mesh->vertices.size() : 0;
    it->setText(2, tr("studio.list.meshSize", {std::to_string(tris), std::to_string((verts * 24 + tris * 12) / 1000000)}));
    it->setData(0, Qt::UserRole, 0);
    it->setData(0, kRoleKind, kKindMesh);
    it->setData(0, kRoleObject, o.id);
    it->setData(1, Qt::UserRole, o.visible);
    if (selectedMeshes_.count(o.id)) it->setSelected(true);
  }
  if (!measurements_.empty()) {
    auto* group = new QTreeWidgetItem(list_);
    group->setText(0, tr("studio.list.measurements"));
    group->setData(0, Qt::UserRole, 0);
    group->setData(0, kRoleKind, kKindMeasureGroup);
    for (const auto& m : measurements_) {
      auto* it = new QTreeWidgetItem(group);
      const Eigen::Vector3d d = m.delta();
      it->setText(0, tr("studio.list.measure", {std::to_string(m.id), QString::number(m.distanceMm(), 'f', 1).toStdString()}));
      it->setToolTip(0, tr("studio.measure.tooltip", {QString::number(d.x(), 'f', 1).toStdString(), QString::number(d.y(), 'f', 1).toStdString(),
                                                       QString::number(d.z(), 'f', 1).toStdString()}));
      it->setData(0, Qt::UserRole, 0);
      it->setData(0, kRoleKind, kKindMeasure);
      it->setData(0, kRoleObject, m.id);
      if (selectedMeasures_.count(m.id)) it->setSelected(true);
    }
  }
  list_->expandAll();
  // drop selections of scans that are gone
  for (auto it = selectedScans_.begin(); it != selectedScans_.end();) {
    bool found = false;
    for (const auto& s : listing->scans) found |= s.id == *it;
    it = found ? std::next(it) : selectedScans_.erase(it);
  }
  listUpdating_ = false;
}

void MainWindow::updateStatusBar(const fox::app::EngineStatus& st) {
  const bool ledOff = engine_.running() && st.sourceUp && !engine_.colorScanning();
  statusLed_->setVisible(ledOff);
  if (ledOff) statusLed_->setText(tr("app.status.ledOff"));
  if (uint64_t v = board_.version(); v != seenMessages_) {
    seenMessages_ = v;
    const auto msgs = board_.snapshot();
    if (!msgs.empty()) {
      const auto& m = msgs.back();
      const QDateTime t = QDateTime::fromSecsSinceEpoch(std::chrono::duration_cast<std::chrono::seconds>(m.time.time_since_epoch()).count());
      lastStatusMsg_ = t.toString("HH:mm:ss").toStdString() + " " + m.text;
      QString text = QString::fromStdString(lastStatusMsg_);
      text.replace('\n', ' ');
      statusMsg_->setText(text);
      statusMsg_->setStyleSheet(m.level == jm::log::Level::Error ? "color: #ff6a8a;" : m.level == jm::log::Level::Warn ? "color: #ffc060;" : "");
    }
  }
  const auto ti = runner_.info();
  if (ti.busy) {
    QString t = tr(ti.nameKey.c_str());
    if (!ti.stageKey.empty()) t += ": " + tr(ti.stageKey.c_str());
    if (ti.fraction >= 0) t += QString(" %1 %").arg(int(ti.fraction * 100));
    if (ti.cancelling) t += " (" + tr("app.status.cancelling") + ")";
    statusTask_->setText(t);
    progress_->setRange(0, ti.fraction < 0 ? 0 : 1000);
    progress_->setValue(ti.fraction < 0 ? 0 : int(ti.fraction * 1000));
    progress_->show();
    cancelBtn_->show();
  } else {
    statusTask_->clear();
    progress_->hide();
    cancelBtn_->hide();
  }
  if (const auto now = std::chrono::steady_clock::now(); now - memShown_ < std::chrono::seconds(2)) return;
  else memShown_ = now;
  const long rss = readKb("/proc/self/status", "VmRSS:");
  const long total = readKb("/proc/meminfo", "MemTotal:"), avail = readKb("/proc/meminfo", "MemAvailable:");
  QString mem = tr("studio.status.memory", {std::to_string(rss > 0 ? rss / 1024 : 0)});
  if (total > 0 && avail >= 0) mem = tr("studio.status.sysmem", {std::to_string(100 * (total - avail) / total)}) + " | " + mem;
  statusMem_->setText(mem);
}

void MainWindow::updateTitle() {
  const QString name = projectTitle();
  if (titleLabel_->text() != name) {
    titleLabel_->setText(name);
    setWindowTitle(tr("app.title") + " - " + name);
  }
}

// ---------------------------------------------------------------- actions

void MainWindow::startTask(const char* nameKey, fox::app::TaskRunner::Fn fn, std::function<void(const TaskOutcome&)> done) {
  const bool ok = runner_.start(nameKey, std::move(fn), [this, done = std::move(done)](const std::string&, const TaskOutcome& o) {
    post([this, done, o] {
      done(o);
      scheduleRefresh();
      if (closeWhenIdle_) afterTask([this] { close(); });
      else if (disconnectAfterTask_) {
        disconnectAfterTask_ = false;
        afterTask([this] { doDisconnect(); });
      }
    });
  });
  if (!ok) report(jm::log::Level::Warn, "app.error.taskRunning");
  scheduleRefresh();
}

// Runs `f` on the GUI thread as soon as the task runner is free (the finishing task flags itself idle a moment after its
// completion handler has been queued).
void MainWindow::afterTask(std::function<void()> f) {
  if (!runner_.busy()) {
    f();
    return;
  }
  QTimer::singleShot(10, this, [this, f = std::move(f)]() mutable { afterTask(std::move(f)); });
}

void MainWindow::onScanButton() {
  if (modeTabs_->currentIndex() == 2) {  // Edit Mode: the round button is "Process"
    runProcess();
    return;
  }
  if (const fox::app::TableFlow tf = tableFlowNow(); tf.step != fox::app::TableStep::Off) {
    switch (tf.step) {
      case fox::app::TableStep::NeedInit:
      case fox::app::TableStep::InitFailed: doTableInit(); return;
      case fox::app::TableStep::Initialising: doTableInitCancel(); return;
      case fox::app::TableStep::Ready:
        if (session_.phase() == Phase::Review) doNewScan();  // the finished scan stays; the table plane is kept
        doStart();
        return;
      default: break;  // Scanning: the normal stop below
    }
  }
  switch (session_.phase()) {
    case Phase::Disconnected: doConnect(); break;
    case Phase::Preview:
    case Phase::Paused: doStart(); break;
    case Phase::Scanning: doStop(); break;  // factory: click the counter to stop
    case Phase::Review: doNewScan(); break;
    default: break;
  }
}

void MainWindow::doConnect() {
  if (session_.can(Action::Disconnect) || session_.phase() == Phase::Optimising) {
    doDisconnect();
    return;
  }
  if (runner_.busy()) {  // e.g. the previous camera session is still closing
    report(jm::log::Level::Warn, "app.error.taskRunning");
    return;
  }
  // The calibration is chosen before the session changes state: an override (--calib / Settings) wins, else the valid file of
  // the detected scanner's serial number from the local store. Missing -> the Calibration dialog, not an error.
  std::string calibFile;
  if (!engineReady_) {
    std::string where;
    const std::string wanted = opt_.calibOverride.empty() ? settings_.scan.calibrationFile : opt_.calibOverride;
    calibFile = fox::app::findCalibration(wanted, &where, wanted.empty() ? wantedSn() : std::string());
    if (calibFile.empty()) {
      if (wanted.empty()) {
        report(jm::log::Level::Warn, "studio.calib.needed", {wantedSn().empty() ? std::string("?") : wantedSn()});
        openCalibrationDialog();
      } else {
        report(jm::log::Level::Error, "app.error.calibFileMissing", {where});
      }
      return;
    }
    calibFileInUse_ = calibFile;
  }
  const auto o = session_.apply(Action::Connect);
  if (!o) {
    report(jm::log::Level::Warn, o.errorKey);
    return;
  }
  const jm::settings::Settings s = settings_;
  const Options opt = opt_;
  const bool ready = engineReady_;
  const bool table = session_.mode() == fox::app::ScanMode::Table;
  startTask("app.task.connect",
            [this, s, opt, ready, table, file = calibFile](fox::app::TaskContext& ctx) -> TaskOutcome {
              ctx.progress(-1, "app.stage.connect");
              if (!ready) {
                fox::app::EngineConfig cfg;
                cfg.calibrationFile = file;
                cfg.decoder.smooth = s.scan.sensitivity;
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
                cfg.finishedVoxelMm = s.scan.finishedVoxelMm;
                cfg.liveEvery = s.scan.liveUpdateEveryFrames;
                cfg.liveFrames = s.scan.liveFrames;
                cfg.liveMaxPoints = static_cast<size_t>(s.scan.liveMaxPoints);
                cfg.tableMode = table;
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
              auto src = opt.replayDir.empty() ? fox::app::makeCaptureSource(s)
                                               : fox::app::makeReplaySource(opt.replayDir, opt.replayFps, opt.replayLoop);
              const auto r = engine_.start(std::move(src));
              if (!r.ok) return TaskOutcome::error("app.error.connectFailed", {r.error});
              return TaskOutcome::success();
            },
            [this](const TaskOutcome& o) {
              if (o.ok) {
                engineReady_ = true;
                fox::fusion::TurntableParams tp;
                const auto& t = settings_.turntable;
                tp.enabled = t.enabled;
                tp.tolUpMm = t.tolUpMm;
                tp.tolDownMm = t.tolDownMm;
                tp.radiusMm = t.radiusMm;
                tp.baseTolMm = t.baseTolMm;
                engine_.setTurntableConfig(session_.mode() == fox::app::ScanMode::Table, tp);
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

void MainWindow::doDisconnect() {
  if (session_.phase() == Phase::Optimising) {  // cancel the optimisation (the tracking poses stay), then disconnect
    disconnectAfterTask_ = true;
    runner_.cancel();
    report(jm::log::Level::Info, "studio.info.disconnectAfterCancel");
    return;
  }
  if (runner_.busy()) {
    report(jm::log::Level::Warn, "app.error.taskRunning");
    return;
  }
  const auto o = session_.apply(Action::Disconnect);
  if (!o) {
    report(jm::log::Level::Warn, o.errorKey);
    return;
  }
  // Closing the camera and joining the worker takes a moment: it runs as a task, the window stays responsive.
  startTask("app.task.disconnect",
            [this](fox::app::TaskContext& ctx) {
              ctx.progress(-1, "app.stage.disconnect");
              engine_.stop();
              return TaskOutcome::success();
            },
            [this](const TaskOutcome&) {
              report(jm::log::Level::Info, "app.info.disconnected");
              if (reconnectAfterDisconnect_) {
                reconnectAfterDisconnect_ = false;
                afterTask([this] { doConnect(); });
              }
            });
}

void MainWindow::doStart() {
  if (!tableGuardScan()) return;
  const Action a = session_.can(Action::Resume) ? Action::Resume : Action::StartScan;
  const auto o = session_.apply(a);
  if (!o) {
    report(jm::log::Level::Warn, o.errorKey);
    return;
  }
  engine_.setPhase(fox::app::EnginePhase::Scanning);
  scheduleRefresh();
}

void MainWindow::doPauseResume() {
  if (session_.can(Action::Pause)) {
    session_.apply(Action::Pause);
    engine_.setPhase(fox::app::EnginePhase::Paused);
  } else if (session_.can(Action::Resume)) {
    doStart();
  }
  scheduleRefresh();
}

void MainWindow::doStop() {
  if (runner_.busy()) {
    report(jm::log::Level::Warn, "app.error.taskRunning");
    return;
  }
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
              } else {
                reportOutcome(o);
                if (o.cancelled) report(jm::log::Level::Info, "app.info.optimiseCancelled");
              }
              seenModel_ = 0;
              cameraPlaced_ = false;  // fit the finished model once
              if (o.ok) modeTabs_->setCurrentIndex(2);  // the factory switches to Edit Mode when a scan has finished
            });
}

void MainWindow::doNewScan() {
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
  report(jm::log::Level::Info, "app.info.newScan");
}

void MainWindow::doReset() {
  const auto o = session_.apply(Action::Reset, false);
  if (!o) {
    report(jm::log::Level::Warn, o.errorKey);
    return;
  }
  if (QMessageBox::question(this, tr("app.reset.title"), tr("app.reset.text")) != QMessageBox::Yes) return;
  session_.apply(Action::Reset, true);
  engine_.reset();
  engine_.setPhase(fox::app::EnginePhase::Preview);
  scene_.reset(*viewport_);
  seenModel_ = 0;
  shownPoints_ = 0;
  projectName_.clear();
  projectDir_.clear();
  savedRevision_ = engine_.revision();
  clearSelection(true);
  closePlane();
  meshes_.clear();
  savedMeshRev_ = meshes_.revision();
  selectedMeshes_.clear();
  clearMeasurements();
  report(jm::log::Level::Info, "app.info.reset");
}

void MainWindow::onTabChanged(int index) {
  if (index == 2) {  // Edit Mode: Process panel (steps are wired in phase A3); the lasso picker is the default tool
    if (shape_ == 0 && session_.hasData()) setSelectShape(1);
    pages_->setCurrentIndex(1);
    tabAdjust_->setChecked(false);
    tabProcess_->setChecked(true);
    scheduleRefresh();
    return;
  }
  pages_->setCurrentIndex(0);
  tabAdjust_->setChecked(true);
  tabProcess_->setChecked(false);
  const auto want = index == 0 ? fox::app::ScanMode::Hand : fox::app::ScanMode::Table;
  if (want != session_.mode()) {
    const auto o = session_.setMode(want);
    if (!o) {
      report(jm::log::Level::Warn, o.errorKey);
      QSignalBlocker b(modeTabs_);
      modeTabs_->setCurrentIndex(session_.mode() == fox::app::ScanMode::Hand ? 0 : 1);
      return;
    }
    settings_.scan.scanMode = index == 0 ? "hand" : "table";
    saveSettings();
    if (engineReady_) {
      fox::fusion::TurntableParams tp;
      const auto& t = settings_.turntable;
      tp.enabled = t.enabled;
      tp.tolUpMm = t.tolUpMm;
      tp.tolDownMm = t.tolDownMm;
      tp.radiusMm = t.radiusMm;
      tp.baseTolMm = t.baseTolMm;
      engine_.setTurntableConfig(want == fox::app::ScanMode::Table, tp);
    }
  }
  scheduleRefresh();
}

void MainWindow::onScanOptionChanged() {
  const int brightness = sldBrightness_->value();
  const int sensitivity = sldSensitivity_->value();
  const std::string quality = segFine_->isChecked() ? "fine" : "normal";
  const std::string slam = segGeometry_->isChecked() ? "geometry" : "texture";
  const bool brightnessChanged = brightness != settings_.scan.brightness;
  const bool slamChanged = slam != settings_.scan.slamMode;
  // Factory: every SLAM mode switch ticks Color Scanning again (FUN_140103e60).
  if (slamChanged) settings_.scan.colorScanning = true;
  settings_.scan.brightness = brightness;
  settings_.scan.sensitivity = sensitivity;
  settings_.scan.quality = quality;
  settings_.scan.slamMode = slam;
  saveSettings();
  syncColorScanningControl();
  if (engineReady_) engine_.setScanOptions(slam == "geometry", sensitivity);
  if (brightnessChanged) engine_.setBrightness(brightness);
  if (slamChanged && engine_.running() && !engine_.colorScanning()) restartCapture();  // A-only source -> colour again
}

void MainWindow::syncColorScanningControl() {
  QSignalBlocker b(chkColor_);
  chkColor_->setChecked(fox::app::effectiveColorScanning(settings_));
}

void MainWindow::onColorScanningToggled(bool on) {
  if (settings_.scan.slamMode != "geometry" || !session_.can(Action::Disconnect)) {  // texture: forced on; scanning etc.: refused
    syncColorScanningControl();
    return;
  }
  settings_.scan.colorScanning = on;
  saveSettings();
  restartCapture();
}

void MainWindow::restartCapture() {
  if (!session_.can(Action::Disconnect)) return;  // not connected, or busy: the new value applies at the next connect
  report(jm::log::Level::Info, "app.info.colorScanningRestart",
         {ui_.tr(fox::app::effectiveColorScanning(settings_) ? "app.info.on" : "app.info.off")});
  reconnectAfterDisconnect_ = true;
  doDisconnect();
}

// ---------------------------------------------------------------- smoke / screenshots / performance

void MainWindow::finishRun(int rc) {
  if (finished_) return;
  finished_ = true;
  if (opt_.resultOut) *opt_.resultOut = rc;
  post([this] { close(); });
}

void MainWindow::saveShot() {
  if (opt_.shotPath.empty()) return;
  const QPixmap pm = grab();
  if (!pm.save(QString::fromStdString(opt_.shotPath))) std::fprintf(stderr, "shot: could not write %s\n", opt_.shotPath.c_str());
  else std::printf("shot: %s (%dx%d)\n", opt_.shotPath.c_str(), pm.width(), pm.height());
}

void MainWindow::perfRun() {
  if (opt_.perfRaw) {  // stress test: every stored point of every frame as one layer, bypassing the engine's display model
    std::vector<GlVertex> v;
    for (const auto& sc : engine_.snapshotScans()) {
      for (const auto& f : sc.frames) {
        const Eigen::Matrix4d T = sc.transform * f.pose;
        for (size_t i = 0; i < f.points.size(); ++i) {
          const Eigen::Vector3d p = T.topLeftCorner<3, 3>() * f.points[i].cast<double>() + T.topRightCorner<3, 1>();
          GlVertex g{float(p.x()), float(p.y()), float(p.z()), 150, 150, 150, 255};
          if (i < f.colors.size()) g = GlVertex{g.x, g.y, g.z, f.colors[i][2], f.colors[i][1], f.colors[i][0], 255};
          v.push_back(g);
        }
      }
    }
    const size_t n = v.size();
    scene_.reset(*viewport_);
    viewport_->setLayer("raw", std::move(v), 2.f);
    viewport_->grabFramebuffer();
    viewport_->fitView();
    viewport_->grabFramebuffer();
    std::printf("perf-raw: %zu points in one layer (%.1f MB)\n", n, n * sizeof(GlVertex) / 1e6);
  }
  // Orbit the loaded model for a number of frames and report the GL upload and frame times (the load itself was uploaded in
  // the first paint). Software GL (llvmpipe) numbers are NOT GPU numbers.
  const int n = 40;
  for (int i = 0; i < n; ++i) {
    CameraView v = viewport_->view();
    const QVector3D d = v.eye - v.center;
    QMatrix4x4 r;
    r.rotate(3.f, v.up);
    v.eye = v.center + r.map(d);
    viewport_->setView(v);
    viewport_->grabFramebuffer();
  }
  const auto p = viewport_->perf();
  std::printf("perf: points drawn %zu (shown from model %zu), layers %d, GL uploads %d (mean %.1f ms, max %.1f ms), frames %d (mean %.1f ms, max %.1f ms)\n",
              p.points, shownPoints_, int(viewport_->layerKeys().size()), p.uploads, p.uploads ? p.uploadMsSum / p.uploads : 0.0, p.uploadMsMax,
              p.frames, p.frames ? p.frameMsSum / p.frames : 0.0, p.frameMsMax);
}

// Resizes the window several times (and toggles full screen) and times what the user would feel: the resize event handling
// plus the next repaint of the GL viewport (grabFramebuffer forces a paintGL), and the GL calls inside paintGL.
void MainWindow::resizeRun() {
  using namespace std::chrono;
  auto ms = [](steady_clock::time_point t) { return duration<double, std::milli>(steady_clock::now() - t).count(); };
  viewport_->setPerfMeasure(true);
  viewport_->grabFramebuffer();
  const QSize sizes[] = {{1500, 900}, {1920, 1080}, {1100, 700}, {1920, 1080}, {1500, 900}, {2400, 1300}, {1500, 900}};
  int i = 0;
  for (const QSize& s : sizes) {
    const auto t0 = steady_clock::now();
    resize(s);
    QApplication::processEvents();
    const double tEvents = ms(t0);
    viewport_->grabFramebuffer();
    std::printf("resize-test %d: %dx%d events %.1f ms, +repaint %.1f ms (viewport %dx%d)\n", ++i, s.width(), s.height(), tEvents, ms(t0), viewport_->width(),
                viewport_->height());
  }
  for (int k = 0; k < 3; ++k) {
    const auto t0 = steady_clock::now();
    toggleFullScreen();
    QApplication::processEvents();
    viewport_->grabFramebuffer();
    std::printf("resize-test fullscreen toggle %d -> %s: %.1f ms (viewport %dx%d)\n", k + 1, isFullScreen() ? "full" : "normal", ms(t0), viewport_->width(),
                viewport_->height());
  }
  const auto p = viewport_->perf();
  std::printf("resize-test: GL uploads %d (max %.1f ms), paintGL frames %d (mean %.1f ms, max %.1f ms)\n", p.uploads, p.uploadMsMax, p.frames,
              p.frames ? p.frameMsSum / p.frames : 0.0, p.frameMsMax);
}

// Responsiveness test: acts on the optimisation (Cancel / Disconnect after a few seconds) and, at the end of the run,
// disconnects and reports the event-loop latency. Returns true when the run may finish.
void MainWindow::latencyStep() {
  using namespace std::chrono;
  if (!probe_ || latencyActionDone_) return;
  if (session_.phase() != Phase::Optimising) return;
  if (optStart_.time_since_epoch().count() == 0) optStart_ = steady_clock::now();
  if (steady_clock::now() - optStart_ < seconds(6)) return;
  latencyActionDone_ = true;
  if (opt_.latencyScenario == "cancel") {
    std::printf("latency: pressing Cancel during the optimisation\n");
    runner_.cancel();
  } else if (opt_.latencyScenario == "disconnect") {
    std::printf("latency: pressing Disconnect during the optimisation\n");
    doDisconnect();
  }
}

bool MainWindow::latencyFinish() {
  using namespace std::chrono;
  if (latencyStage_ == 0) {
    if (session_.can(Action::Disconnect)) {
      std::printf("latency: disconnecting\n");
      doDisconnect();
    }
    latencyStage_ = 1;
    latencyT_ = steady_clock::now();
    return false;
  }
  if (steady_clock::now() - latencyT_ < milliseconds(500)) return false;
  probe_->stop();
  const LatencyProbe::Stats ls = probe_->stats();
  std::printf("latency: %zu ticks, p50 %.1f ms, p99 %.1f ms, max %.1f ms (at %.1f s), limit %.0f ms -> %s\n", ls.n, ls.p50Ms, ls.p99Ms,
              ls.maxMs, ls.maxAtSec, opt_.latencyMaxMs, ls.maxMs > opt_.latencyMaxMs ? "FAIL" : "ok");
  for (const auto& sl : probe_->slowTicks()) std::printf("latency:   slow tick at %.1f s: %.0f ms (%s)\n", sl.atSec, sl.lateMs, sl.what.c_str());
  if (ls.maxMs > opt_.latencyMaxMs) {
    finishRun(1);
    return false;
  }
  return true;
}

void MainWindow::smokeStep() {
  using namespace std::chrono;
  if (finished_) return;
  auto fail = [&](const char* why) {
    std::fprintf(stderr, "smoke: %s\n", why);
    finishRun(1);
  };
  if (steady_clock::now() - started_ > seconds(opt_.latencyTest ? 1500 : 240)) return fail("timeout");
  const auto st = engine_.status();
  latencyStep();
  if (!opt_.tableSmokeDir.empty()) return tableSmokeStep();
  if (probe_ && opt_.latencyScenario == "disconnect" && latencyActionDone_ && session_.phase() == Phase::Disconnected && !runner_.busy()) {
    if (latencyFinish()) finishRun(0);  // the run ends here: there is no review / export after a disconnect
    return;
  }
  if (!opt_.openProject.empty()) {  // viewer mode: wait for the load, show it, optionally measure
    if (projectFailures_ > 0) return fail("project open failed");
    if (projectLoads_ == 0 || runner_.busy()) return;
    if (holdStart_.time_since_epoch().count() == 0) {
      holdStart_ = steady_clock::now();
      std::printf("open: project loaded in %.0f ms\n", projectLoadMs_);
    }
    if (shownPoints_ == 0 || !viewport_->hasLayer("base")) return;
    if (steady_clock::now() - holdStart_ < duration<double>(std::max(0.5, opt_.hold))) return;
    if (!opt_.smokeOutput.empty() && viewerExport_ < 2) {  // --open + --smoke OUT: export the loaded project through the app path
      if (viewerExport_ == 3) return fail("export failed");
      if (viewerExport_ == 0 && session_.can(Action::Export) && !runner_.busy()) {
        if (!opt_.exportPreset.empty()) jm::settings::applyExportPreset(settings_.scan, opt_.exportPreset);
        fox::app::ExportRequest req;
        req.path = opt_.smokeOutput;
        req.kind = fox::app::kindFromExtension(fs::path(req.path).extension().string(), fox::app::ExportKind::Mesh);
        fox::app::applyExportSettings(req, settings_.scan);
        req.handScan = session_.mode() == fox::app::ScanMode::Hand;
        if (!session_.apply(Action::Export)) return fail("export not allowed");
        viewerExport_ = 1;
        const auto t0 = steady_clock::now();
        startTask("app.task.export", [this, req](fox::app::TaskContext& ctx) { return fox::app::runExport(engine_.mergedCloud(req.voxelMm), req, ctx); },
                  [this, t0](const TaskOutcome& oc) {
                    session_.onExportFinished();
                    if (!oc.ok) reportOutcome(oc);
                    else std::printf("open+export: %.1f s -> %s\n", std::chrono::duration<double>(steady_clock::now() - t0).count(), opt_.smokeOutput.c_str());
                    viewerExport_ = oc.ok ? 2 : 3;
                  });
      }
      return;
    }
    if (!opt_.calibSmokeDir.empty() && !calibSmokeDone_) {
      if (!calibSmokeRunning_) calibSmokeRun();
      return;
    }
    if (!opt_.planeSmokeDir.empty() && !planeSmokeDone_) {
      if (!planeSmokeRunning_) planeSmokeRun();
      return;
    }
    if (!opt_.alignSmokeDir.empty() && !alignSmokeDone_) {
      if (!alignSmokeRunning_) alignSmokeRun();
      return;
    }
    if (!opt_.processSmokeDir.empty() && !processSmokeDone_) {
      if (!processSmokeRunning_) processSmokeRun();
      return;
    }
    if (!opt_.meshSmokeDir.empty() && !meshSmokeDone_) {
      if (!meshSmokeRunning_) meshSmokeRun();
      return;
    }
    if (editSmokeActive() && !editSmokeDone_) {
      editSmokeStep();
      return;
    }
    if (opt_.resizeTest) resizeRun();
    if (opt_.perf) perfRun();
    saveShot();
    return finishRun(0);
  }
  switch (smokeStage_) {
    case 0:
      if (session_.phase() == Phase::Disconnected) doConnect();
      smokeStage_ = 1;
      break;
    case 1:
      if (session_.phase() == Phase::Disconnected && !runner_.busy()) return fail("connect failed");
      if (session_.phase() == Phase::Preview && st.decoded >= 2) {
        std::printf("smoke: preview ok (decoded %llu)\n", (unsigned long long)st.decoded);
        if (!opt_.shotPath.empty()) {  // preview screenshot
          const std::string& p = opt_.shotPath;
          const auto dot = p.rfind('.');
          const QPixmap pm = grab();
          pm.save(QString::fromStdString((dot == std::string::npos ? p : p.substr(0, dot)) + "_preview.png"));
        }
        doStart();
        smokeStage_ = 2;
      }
      break;
    case 2:
      if (session_.phase() == Phase::Scanning && st.fusedFrames >= 8 && opt_.hold > 0 && holdStart_.time_since_epoch().count() == 0) {
        holdStart_ = steady_clock::now();
      }
      if (session_.phase() == Phase::Scanning && holdStart_.time_since_epoch().count() != 0 && !opt_.shotPath.empty() && smokeStage_ == 2 &&
          steady_clock::now() - holdStart_ > duration<double>(opt_.hold)) {
        std::string p = opt_.shotPath;
        const auto dot = p.rfind('.');
        const std::string scanShot = (dot == std::string::npos ? p : p.substr(0, dot)) + "_scanning.png";
        const QPixmap pm = grab();
        pm.save(QString::fromStdString(scanShot));
        std::printf("shot: %s\n", scanShot.c_str());
        holdStart_ = steady_clock::time_point{};
        smokeStage_ = 20;  // continue below
      }
      if (session_.phase() == Phase::Scanning && !st.sourceUp && st.received > 5) {
        std::printf("smoke: recording ended, fused %d frames, %d keyframes, lost %d, drops %llu\n", st.fusedFrames, st.keyframes, st.lostFrames,
                    (unsigned long long)st.queueDrops);
        doStop();
        smokeStage_ = 3;
      } else if (session_.phase() == Phase::Optimising) {
        smokeStage_ = 3;
      } else if (session_.phase() == Phase::Disconnected) {
        return fail("connect failed");
      }
      break;
    case 20:  // after the scanning screenshot: same wait for the end of the recording
      if (session_.phase() == Phase::Scanning && !st.sourceUp && st.received > 5) {
        std::printf("smoke: recording ended, fused %d frames, %d keyframes, lost %d, drops %llu\n", st.fusedFrames, st.keyframes, st.lostFrames,
                    (unsigned long long)st.queueDrops);
        doStop();
        smokeStage_ = 3;
      } else if (session_.phase() == Phase::Optimising) {
        smokeStage_ = 3;
      } else if (session_.phase() == Phase::Disconnected) {
        return fail("connect failed");
      }
      break;
    case 3:
      if (session_.phase() == Phase::Review && !runner_.busy()) {
        fox::app::ExportRequest req;
        req.path = opt_.smokeOutput;
        req.kind = fox::app::ExportKind::Mesh;
        fox::app::applyExportSettings(req, settings_.scan);
        req.handScan = session_.mode() == fox::app::ScanMode::Hand;
        if (!session_.apply(Action::Export)) return fail("export not allowed");
        startTask("app.task.export", [this, req](fox::app::TaskContext& ctx) { return fox::app::runExport(engine_.mergedCloud(req.voxelMm), req, ctx); },
                  [this](const TaskOutcome& oc) {
                    session_.onExportFinished();
                    if (!oc.ok) reportOutcome(oc);
                    smokeStage_ = oc.ok ? 5 : 6;
                  });
        smokeStage_ = 4;
      }
      break;
    case 5:
      std::printf("smoke: export ok -> %s\n", opt_.smokeOutput.c_str());
      holdStart_ = steady_clock::now();
      smokeStage_ = editSmokeActive() ? 8 : 7;
      break;
    case 8:  // save / reopen / lasso delete + undo / base plane (--edit-smoke)
      if (editSmokeStep() || finished_) {
        holdStart_ = steady_clock::now();
        smokeStage_ = 7;
      }
      break;
    case 7:
      if (steady_clock::now() - holdStart_ < milliseconds(800)) break;  // let the final model render
      if (probe_ && !latencyFinish()) break;
      if (finished_) return;
      std::printf("smoke: viewport %zu layers, %zu points shown\n", size_t(viewport_->layerKeys().size()), shownPoints_);
      saveShot();
      return finishRun(0);
    case 6: return fail("export failed");
    default: break;
  }
}

}  // namespace fox::studio
