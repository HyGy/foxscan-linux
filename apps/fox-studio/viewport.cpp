#include "viewport.h"

#include <QElapsedTimer>
#include <QColor>
#include <QKeyEvent>
#include <QMouseEvent>
#include <QQuaternion>
#include <QWheelEvent>
#include <algorithm>
#include <cmath>

namespace fox::studio {

namespace {
constexpr float kPointSizeScale = 1.6f;
const char* kVert = R"(#version 330 core
layout(location = 0) in vec3 pos;
layout(location = 1) in vec4 col;
uniform mat4 mvp;
uniform float pointSize;
out vec4 vcol;
void main() {
  gl_Position = mvp * vec4(pos, 1.0);
  gl_PointSize = pointSize;
  vcol = col;
}
)";
const char* kFrag = R"(#version 330 core
in vec4 vcol;
out vec4 frag;
uniform float alphaScale;
void main() { frag = vec4(vcol.rgb, vcol.a * alphaScale); }
)";
const char* kMeshVert = R"(#version 330 core
layout(location = 0) in vec3 pos;
layout(location = 1) in vec3 nrm;
uniform mat4 mvp;
uniform mat3 nmat;   // model-view rotation (normals into camera space)
uniform float pointSize;
out vec3 vn;
void main() {
  gl_Position = mvp * vec4(pos, 1.0);
  gl_PointSize = pointSize;
  vn = nmat * nrm;
}
)";
// Headlight (light from the viewer) Lambert + ambient, two-sided: the normal is flipped towards the viewer. Mode 0 = lit, 1 = flat
// colour (wire lines / points).
const char* kMeshFrag = R"(#version 330 core
in vec3 vn;
out vec4 frag;
uniform vec4 color;
uniform int flatMode;
uniform int highlightBack;
void main() {
  if (flatMode == 1) { frag = color; return; }
  vec3 n = normalize(vn);
  if (n.z < 0.0) n = -n;
  float lambert = n.z;
  vec3 c = color.rgb * (0.25 + 0.75 * lambert);
  if (highlightBack == 1 && !gl_FrontFacing) c = vec3(0.85, 0.45, 0.1) * (0.25 + 0.75 * lambert);
  frag = vec4(c, color.a);
}
)";
}  // namespace

Viewport::Viewport(QWidget* parent) : QOpenGLWidget(parent) {
  setMouseTracking(false);
  setFocusPolicy(Qt::ClickFocus);
}

Viewport::~Viewport() {
  makeCurrent();
  for (auto& kv : layers_) freeLayer(kv.second);
  layers_.clear();
  for (auto& kv : meshes_) freeMesh(kv.second);
  meshes_.clear();
  prog_.reset();
  meshProg_.reset();
  doneCurrent();
}

void Viewport::freeLayer(Layer& l) {
  if (!glReady_) return;
  if (l.vbo) glDeleteBuffers(1, &l.vbo);
  if (l.vao) glDeleteVertexArrays(1, &l.vao);
  l.vbo = l.vao = 0;
}

void Viewport::freeMesh(Mesh& m) {
  if (!glReady_) return;
  if (m.vbo) glDeleteBuffers(1, &m.vbo);
  if (m.ebo) glDeleteBuffers(1, &m.ebo);
  if (m.vao) glDeleteVertexArrays(1, &m.vao);
  m.vbo = m.ebo = m.vao = 0;
}

void Viewport::initializeGL() {
  initializeOpenGLFunctions();
  glReady_ = true;
  prog_ = std::make_unique<QOpenGLShaderProgram>();
  prog_->addShaderFromSourceCode(QOpenGLShader::Vertex, kVert);
  prog_->addShaderFromSourceCode(QOpenGLShader::Fragment, kFrag);
  if (!prog_->link()) qWarning("viewport shader: %s", qPrintable(prog_->log()));
  meshProg_ = std::make_unique<QOpenGLShaderProgram>();
  meshProg_->addShaderFromSourceCode(QOpenGLShader::Vertex, kMeshVert);
  meshProg_->addShaderFromSourceCode(QOpenGLShader::Fragment, kMeshFrag);
  if (!meshProg_->link()) qWarning("mesh shader: %s", qPrintable(meshProg_->log()));
  glEnable(GL_PROGRAM_POINT_SIZE);
  glEnable(GL_DEPTH_TEST);
}

void Viewport::setMesh(const QString& key, std::vector<MeshVertex>&& verts, std::vector<uint32_t>&& indices, const QColor& rgb, bool visible) {
  Mesh& m = meshes_[key];
  m.color = rgb;
  m.visible = visible;
  m.vertexCount = static_cast<int>(verts.size());
  m.indexCount = static_cast<int>(indices.size());
  QVector3D lo(1e30f, 1e30f, 1e30f), hi(-1e30f, -1e30f, -1e30f);
  for (const auto& v : verts) {
    lo = QVector3D(std::min(lo.x(), v.x), std::min(lo.y(), v.y), std::min(lo.z(), v.z));
    hi = QVector3D(std::max(hi.x(), v.x), std::max(hi.y(), v.y), std::max(hi.z(), v.z));
  }
  m.bmin = lo;
  m.bmax = hi;
  m.cpuV = std::move(verts);
  m.cpuI = std::move(indices);
  m.dirty = true;
  update();
}

void Viewport::setMeshVisible(const QString& key, bool visible) {
  auto it = meshes_.find(key);
  if (it == meshes_.end() || it->second.visible == visible) return;
  it->second.visible = visible;
  update();
}

void Viewport::setMeshColor(const QString& key, const QColor& rgb) {
  auto it = meshes_.find(key);
  if (it == meshes_.end()) return;
  it->second.color = rgb;
  update();
}

void Viewport::removeMesh(const QString& key) {
  auto it = meshes_.find(key);
  if (it == meshes_.end()) return;
  makeCurrent();
  freeMesh(it->second);
  doneCurrent();
  meshes_.erase(it);
  update();
}

size_t Viewport::visibleMeshTriangles() const {
  size_t n = 0;
  for (const auto& kv : meshes_)
    if (kv.second.visible) n += static_cast<size_t>(kv.second.indexCount) / 3;
  return n;
}

void Viewport::setMeshDisplay(MeshDisplay m) {
  meshDisplay_ = m;
  update();
}
void Viewport::setMeshCullBack(bool on) {
  cullBack_ = on;
  update();
}
void Viewport::setMeshHighlightBack(bool on) {
  highlightBack_ = on;
  update();
}
void Viewport::setPickMode(bool on) {
  pickMode_ = on;
  setMouseTracking(on);
}

void Viewport::resizeGL(int, int) {}

void Viewport::setLayer(const QString& key, std::vector<GlVertex>&& points, float pointSize, const QMatrix4x4& model, bool onTop) {
  if (budget_ && points.size() > budget_) {  // display decimation: even stride, the engine data is untouched
    const size_t stride = (points.size() + budget_ - 1) / budget_;
    size_t o = 0;
    for (size_t i = 0; i < points.size(); i += stride) points[o++] = points[i];
    points.resize(o);
  }
  Layer& l = layers_[key];
  l.size = pointSize;
  l.onTop = onTop;
  l.model = model;
  l.count = static_cast<int>(points.size());
  l.bmin = QVector3D(1e30f, 1e30f, 1e30f);
  l.bmax = QVector3D(-1e30f, -1e30f, -1e30f);
  for (const auto& p : points) {
    l.bmin = QVector3D(std::min(l.bmin.x(), p.x), std::min(l.bmin.y(), p.y), std::min(l.bmin.z(), p.z));
    l.bmax = QVector3D(std::max(l.bmax.x(), p.x), std::max(l.bmax.y(), p.y), std::max(l.bmax.z(), p.z));
  }
  l.cpu = std::move(points);
  l.dirty = true;
  update();
}

void Viewport::setTriangles(const QString& key, std::vector<GlVertex>&& verts, const QMatrix4x4& model) {
  Layer& l = layers_[key];
  l.triangles = true;
  l.size = 1.f;
  l.onTop = false;
  l.model = model;
  l.count = static_cast<int>(verts.size());
  l.cpu = std::move(verts);
  l.dirty = true;
  update();
}

void Viewport::removeLayer(const QString& key) {
  auto it = layers_.find(key);
  if (it == layers_.end()) return;
  makeCurrent();
  freeLayer(it->second);
  doneCurrent();
  layers_.erase(it);
  update();
}

void Viewport::clearLayers() {
  makeCurrent();
  for (auto& kv : layers_) freeLayer(kv.second);
  doneCurrent();
  layers_.clear();
  update();
}

QStringList Viewport::layerKeys() const {
  QStringList k;
  for (const auto& kv : layers_) k << kv.first;
  return k;
}

size_t Viewport::totalPoints() const {
  size_t n = 0;
  for (const auto& kv : layers_) n += static_cast<size_t>(kv.second.count);
  return n;
}

void Viewport::uploadDirty() {
  for (auto& kv : layers_) {
    Layer& l = kv.second;
    if (!l.dirty) continue;
    QElapsedTimer t;
    t.start();
    if (!l.vao) {
      glGenVertexArrays(1, &l.vao);
      glGenBuffers(1, &l.vbo);
      glBindVertexArray(l.vao);
      glBindBuffer(GL_ARRAY_BUFFER, l.vbo);
      glEnableVertexAttribArray(0);
      glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(GlVertex), nullptr);
      glEnableVertexAttribArray(1);
      glVertexAttribPointer(1, 4, GL_UNSIGNED_BYTE, GL_TRUE, sizeof(GlVertex), reinterpret_cast<void*>(12));
    }
    glBindBuffer(GL_ARRAY_BUFFER, l.vbo);
    const size_t bytes = l.cpu.size() * sizeof(GlVertex);
    if (bytes > l.bufferCapacity || bytes * 2 < l.bufferCapacity) {  // (re)allocate only when the size changed a lot
      glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(bytes), l.cpu.data(), GL_DYNAMIC_DRAW);
      l.bufferCapacity = bytes;
    } else if (bytes) {
      glBufferSubData(GL_ARRAY_BUFFER, 0, static_cast<GLsizeiptr>(bytes), l.cpu.data());
    }
    l.dirty = false;
    std::vector<GlVertex>().swap(l.cpu);  // release the CPU copy
    if (perf_) {
      glFinish();
      const double ms = t.nsecsElapsed() / 1e6;
      ++perfData_.uploads;
      perfData_.uploadMsSum += ms;
      perfData_.uploadMsMax = std::max(perfData_.uploadMsMax, ms);
    }
  }
}

void Viewport::drawMeshes(const QMatrix4x4& proj, const QMatrix4x4& vw) {
  if (!meshProg_ || !meshProg_->isLinked()) return;
  // upload
  for (auto& kv : meshes_) {
    Mesh& m = kv.second;
    if (!m.dirty) continue;
    QElapsedTimer t;
    t.start();
    if (!m.vao) {
      glGenVertexArrays(1, &m.vao);
      glGenBuffers(1, &m.vbo);
      glGenBuffers(1, &m.ebo);
    }
    glBindVertexArray(m.vao);
    glBindBuffer(GL_ARRAY_BUFFER, m.vbo);
    glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(m.cpuV.size() * sizeof(MeshVertex)), m.cpuV.data(), GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(MeshVertex), nullptr);
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, sizeof(MeshVertex), reinterpret_cast<void*>(12));
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, m.ebo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, static_cast<GLsizeiptr>(m.cpuI.size() * sizeof(uint32_t)), m.cpuI.data(), GL_STATIC_DRAW);
    glBindVertexArray(0);
    m.dirty = false;
    std::vector<MeshVertex>().swap(m.cpuV);
    std::vector<uint32_t>().swap(m.cpuI);
    glFinish();
    const double ms = t.nsecsElapsed() / 1e6;
    ++perfData_.meshUploads;
    perfData_.meshUploadMsSum += ms;
    perfData_.meshUploadMsMax = std::max(perfData_.meshUploadMsMax, ms);
  }
  bool any = false;
  for (const auto& kv : meshes_) any |= kv.second.visible && kv.second.indexCount > 0;
  if (!any) return;
  const float dpr = float(devicePixelRatioF());
  meshProg_->bind();
  meshProg_->setUniformValue("mvp", proj * vw);
  meshProg_->setUniformValue("nmat", vw.normalMatrix());
  meshProg_->setUniformValue("highlightBack", highlightBack_ ? 1 : 0);
  glEnable(GL_DEPTH_TEST);
  glDepthFunc(GL_LEQUAL);
  if (cullBack_) {
    glEnable(GL_CULL_FACE);
    glCullFace(GL_BACK);
  }
  const bool fill = meshDisplay_ == MeshDisplay::Solid || meshDisplay_ == MeshDisplay::SolidWire;
  const bool wire = meshDisplay_ == MeshDisplay::Wire || meshDisplay_ == MeshDisplay::SolidWire;
  size_t tris = 0;
  for (auto& kv : meshes_) {
    Mesh& m = kv.second;
    if (!m.visible || !m.vao || m.indexCount == 0) continue;
    glBindVertexArray(m.vao);
    const QColor c = m.color;
    if (fill) {  // the fill is pushed back a little so the wire / the scan points on the surface stay visible
      glEnable(GL_POLYGON_OFFSET_FILL);
      glPolygonOffset(1.f, 1.f);
      meshProg_->setUniformValue("flatMode", 0);
      meshProg_->setUniformValue("color", QVector4D(c.redF(), c.greenF(), c.blueF(), 1.f));
      glDrawElements(GL_TRIANGLES, m.indexCount, GL_UNSIGNED_INT, nullptr);
      glDisable(GL_POLYGON_OFFSET_FILL);
      tris += size_t(m.indexCount) / 3;
    }
    if (wire) {
      glPolygonMode(GL_FRONT_AND_BACK, GL_LINE);
      meshProg_->setUniformValue("flatMode", 1);
      const float k = fill ? 0.35f : 1.f;  // dark lines on the solid, the mesh colour alone
      meshProg_->setUniformValue("color", QVector4D(c.redF() * k, c.greenF() * k, c.blueF() * k, 1.f));
      glDrawElements(GL_TRIANGLES, m.indexCount, GL_UNSIGNED_INT, nullptr);
      glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
      if (!fill) tris += size_t(m.indexCount) / 3;
    }
    if (meshDisplay_ == MeshDisplay::Points) {
      meshProg_->setUniformValue("flatMode", 1);
      meshProg_->setUniformValue("pointSize", 2.f * kPointSizeScale * dpr);
      meshProg_->setUniformValue("color", QVector4D(c.redF(), c.greenF(), c.blueF(), 1.f));
      glDrawArrays(GL_POINTS, 0, m.vertexCount);
    }
  }
  perfData_.triangles = tris;
  glDisable(GL_CULL_FACE);
  glDepthFunc(GL_LESS);
  glBindVertexArray(0);
  meshProg_->release();
}

void Viewport::normaliseUp() {
  QVector3D f = (view_.center - view_.eye).normalized();
  QVector3D u = view_.up;
  u -= f * QVector3D::dotProduct(u, f);
  if (u.lengthSquared() < 1e-12f) u = QVector3D::crossProduct(QVector3D::crossProduct(f, QVector3D(0, 1, 0)), f);
  view_.up = u.normalized();
}

void Viewport::setView(const CameraView& v) {
  view_ = v;
  normaliseUp();
  update();
  emit viewChanged();
}

QMatrix4x4 Viewport::viewRotation() const {
  QMatrix4x4 m;
  m.lookAt(QVector3D(0, 0, 0), view_.center - view_.eye, view_.up);
  return m;
}

void Viewport::bounds(QVector3D* mn, QVector3D* mx) const {
  *mn = QVector3D(1e30f, 1e30f, 1e30f);
  *mx = QVector3D(-1e30f, -1e30f, -1e30f);
  for (const auto& kv : layers_) {
    const Layer& l = kv.second;
    if (l.count == 0 || l.triangles) continue;
    for (int i = 0; i < 8; ++i) {
      const QVector3D c((i & 1) ? l.bmax.x() : l.bmin.x(), (i & 2) ? l.bmax.y() : l.bmin.y(), (i & 4) ? l.bmax.z() : l.bmin.z());
      const QVector3D w = l.model.map(c);
      *mn = QVector3D(std::min(mn->x(), w.x()), std::min(mn->y(), w.y()), std::min(mn->z(), w.z()));
      *mx = QVector3D(std::max(mx->x(), w.x()), std::max(mx->y(), w.y()), std::max(mx->z(), w.z()));
    }
  }
  for (const auto& kv : meshes_) {
    const Mesh& m = kv.second;
    if (!m.visible || m.vertexCount == 0) continue;
    *mn = QVector3D(std::min(mn->x(), m.bmin.x()), std::min(mn->y(), m.bmin.y()), std::min(mn->z(), m.bmin.z()));
    *mx = QVector3D(std::max(mx->x(), m.bmax.x()), std::max(mx->y(), m.bmax.y()), std::max(mx->z(), m.bmax.z()));
  }
}

void Viewport::fitView() {
  QVector3D mn, mx;
  bounds(&mn, &mx);
  CameraView v;
  v.up = upHint_;
  if (mn.x() > mx.x()) {  // nothing to show: the scanner's working range
    v.center = QVector3D(0, 0, 325);
    v.eye = QVector3D(0, 0, 325 - 450);
  } else {
    v.center = (mn + mx) * 0.5f;
    const float radius = std::max(10.f, (mx - mn).length() * 0.5f);
    const float dist = radius / std::sin(qDegreesToRadians(fovY_ * 0.5f)) * 1.05f;
    v.eye = v.center - QVector3D(0, 0, 1) * dist;
  }
  setView(v);
}

QMatrix4x4 Viewport::projectionMatrix() const {
  QVector3D mn, mx;
  bounds(&mn, &mx);
  const float dist = (view_.center - view_.eye).length();
  float far = std::max(2000.f, dist * 4.f);
  if (mn.x() <= mx.x()) far = std::max(far, (view_.eye - mn).length() + (mx - mn).length() + 100.f);
  QMatrix4x4 proj;
  const float aspect = height() > 0 ? float(width()) / float(height()) : 1.f;
  proj.perspective(fovY_, aspect, std::max(1.f, dist * 0.02f), far);
  return proj;
}

QMatrix4x4 Viewport::viewProjection() const {
  QMatrix4x4 vw;
  vw.lookAt(view_.eye, view_.center, view_.up);
  return projectionMatrix() * vw;
}

void Viewport::paintGL() {
  QElapsedTimer t;
  t.start();
  glClearColor(0.37f, 0.37f, 0.37f, 1.f);
  glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
  if (!prog_ || !prog_->isLinked()) return;
  uploadDirty();
  perfData_.triangles = 0;

  const QMatrix4x4 proj = projectionMatrix();
  QMatrix4x4 vw;
  vw.lookAt(view_.eye, view_.center, view_.up);
  const float dpr = float(devicePixelRatioF());
  prog_->bind();
  size_t drawn = 0;
  auto drawLayer = [&](Layer& l) {
    if (!l.vao || l.count == 0) return;
    prog_->setUniformValue("mvp", proj * vw * l.model);
    prog_->setUniformValue("pointSize", l.size * dpr);
    prog_->setUniformValue("alphaScale", 1.f);
    glBindVertexArray(l.vao);
    const int n = l.count;
    glDrawArrays(l.triangles ? GL_TRIANGLES : GL_POINTS, 0, n);
    if (!l.triangles) drawn += size_t(n);
  };
  glEnable(GL_DEPTH_TEST);
  glDepthFunc(GL_LESS);
  for (auto& kv : layers_)
    if (!kv.second.onTop && !kv.second.triangles) drawLayer(kv.second);
  prog_->release();
  drawMeshes(proj, vw);
  prog_->bind();
  glDepthFunc(GL_ALWAYS);
  for (auto& kv : layers_)
    if (kv.second.onTop && !kv.second.triangles) drawLayer(kv.second);
  glDepthFunc(GL_LESS);
  glEnable(GL_BLEND);
  glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
  glDepthMask(GL_FALSE);
  for (auto& kv : layers_)
    if (kv.second.triangles) drawLayer(kv.second);
  glDepthMask(GL_TRUE);
  glDisable(GL_BLEND);
  glBindVertexArray(0);
  prog_->release();
  perfData_.points = drawn;
  if (perf_) {
    glFinish();
    const double ms = t.nsecsElapsed() / 1e6;
    ++perfData_.frames;
    perfData_.frameMsSum += ms;
    perfData_.frameMsMax = std::max(perfData_.frameMsMax, ms);
  }
}

QVector<QPointF> Viewport::regionPolygon() const {
  if (shape_ == SelectShape::Rect && !region_.isEmpty()) {
    const QPointF a = regionStart_, b = region_.last();
    return {a, QPointF(b.x(), a.y()), b, QPointF(a.x(), b.y())};
  }
  return region_;
}

void Viewport::mousePressEvent(QMouseEvent* e) {
  last_ = e->pos();
  buttons_ = e->buttons();
  dragging_ = true;
  setFocus();
  pressedForPick_ = pickMode_ && e->button() == Qt::LeftButton && !(e->modifiers() & (Qt::ControlModifier | Qt::AltModifier | Qt::ShiftModifier));
  pressPos_ = e->pos();
  pickMoved_ = false;
  const Qt::KeyboardModifiers m = e->modifiers();
  if (shape_ != SelectShape::None && e->button() == Qt::LeftButton && (m & (Qt::ControlModifier | Qt::AltModifier | Qt::ShiftModifier))) {
    selecting_ = true;
    subtract_ = (m & (Qt::AltModifier | Qt::ShiftModifier)) && !(m & Qt::ControlModifier);
    regionStart_ = e->position();
    region_ = {e->position()};
    emit regionChanged(regionPolygon());
  }
}

void Viewport::mouseReleaseEvent(QMouseEvent* e) {
  if (selecting_ && e->button() == Qt::LeftButton) {
    selecting_ = false;
    const QVector<QPointF> poly = regionPolygon();
    region_.clear();
    emit regionChanged({});
    if (poly.size() >= 3) emit regionFinished(poly, subtract_);
    else emit regionCancelled();
  }
  if (pressedForPick_ && e->button() == Qt::LeftButton) {
    pressedForPick_ = false;
    if (!pickMoved_) emit clicked(e->position());
  }
  buttons_ = e->buttons();
  dragging_ = buttons_ != Qt::NoButton;
}

void Viewport::keyPressEvent(QKeyEvent* e) {
  if (e->key() == Qt::Key_Escape && pickMode_) emit escapePressed();
  if (e->key() == Qt::Key_Escape && selecting_) {
    selecting_ = false;
    region_.clear();
    emit regionChanged({});
    emit regionCancelled();
    return;
  }
  QOpenGLWidget::keyPressEvent(e);
}

void Viewport::mouseMoveEvent(QMouseEvent* e) {
  if (selecting_) {
    if (shape_ == SelectShape::Rect) {
      region_ = {regionStart_, e->position()};
    } else {
      const QPointF d = e->position() - region_.last();
      if (d.x() * d.x() + d.y() * d.y() >= 4.0) region_.push_back(e->position());
    }
    last_ = e->pos();
    emit regionChanged(regionPolygon());
    return;
  }
  if (pressedForPick_ && (e->pos() - pressPos_).manhattanLength() > 4) pickMoved_ = true;
  if (pickMode_ && e->buttons() == Qt::NoButton) emit hovered(e->position());
  const QPoint d = e->pos() - last_;
  last_ = e->pos();
  if (d.isNull()) return;
  const QVector3D f = (view_.center - view_.eye).normalized();
  const QVector3D right = QVector3D::crossProduct(f, view_.up).normalized();
  const float dist = (view_.center - view_.eye).length();
  if (buttons_ & Qt::LeftButton) {  // orbit (trackball about the centre)
    const QQuaternion qy = QQuaternion::fromAxisAndAngle(view_.up, -d.x() * 0.4f);
    const QQuaternion qx = QQuaternion::fromAxisAndAngle(right, -d.y() * 0.4f);
    const QQuaternion q = qy * qx;
    view_.eye = view_.center + q.rotatedVector(view_.eye - view_.center);
    view_.up = q.rotatedVector(view_.up);
  } else if (buttons_ & (Qt::RightButton | Qt::MiddleButton)) {  // pan
    const float k = 2.f * dist * std::tan(qDegreesToRadians(fovY_ * 0.5f)) / std::max(1, height());
    const QVector3D t = (-right * float(d.x()) + view_.up * float(d.y())) * k;
    view_.eye += t;
    view_.center += t;
  } else {
    return;
  }
  normaliseUp();
  update();
  emit viewChanged();
  emit userMoved();
}

void Viewport::wheelEvent(QWheelEvent* e) {
  const float steps = float(e->angleDelta().y()) / 120.f;
  const QVector3D dir = view_.center - view_.eye;
  float dist = dir.length();
  dist = std::clamp(dist * std::pow(0.9f, steps), 20.f, 20000.f);
  view_.eye = view_.center - dir.normalized() * dist;
  update();
  emit viewChanged();
  emit userMoved();
  e->accept();
}

void Viewport::mouseDoubleClickEvent(QMouseEvent*) {
  fitView();
  emit userMoved();
}

}  // namespace fox::studio
