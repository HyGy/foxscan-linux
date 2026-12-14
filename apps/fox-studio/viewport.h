// 3D viewport of fox-studio: QOpenGLWidget with a small GL 3.3 core point renderer (per-point colour, per-layer point
// size and model matrix), orbit / pan / zoom with the mouse and a programmable camera (follow mode). GL buffers are
// uploaded only for layers whose data changed.
#pragma once
#include <QMatrix4x4>
#include <QOpenGLFunctions_3_3_Core>
#include <QOpenGLShaderProgram>
#include <QOpenGLWidget>
#include <QPointF>
#include <QVector>
#include <QVector3D>
#include <map>
#include <memory>
#include <vector>

namespace fox::studio {

struct GlVertex {
  float x, y, z;
  unsigned char r, g, b, a;
};
static_assert(sizeof(GlVertex) == 16);

// Mesh vertex: position and unit normal (24 bytes); triangles are 32-bit indices.
struct MeshVertex {
  float x, y, z, nx, ny, nz;
};
static_assert(sizeof(MeshVertex) == 24);

enum class MeshDisplay { Solid, Wire, SolidWire, Points };

struct CameraView {
  QVector3D eye{0, 0, -450}, center{0, 0, 0}, up{0, -1, 0};
};

struct ViewportPerf {
  int uploads = 0;
  double uploadMsSum = 0, uploadMsMax = 0;  // GL buffer upload time in paintGL
  int frames = 0;
  double frameMsSum = 0, frameMsMax = 0;    // paintGL including glFinish (when perf measuring is on)
  size_t points = 0;                        // points drawn in the last frame
  size_t triangles = 0;                     // mesh triangles drawn in the last frame
  int meshUploads = 0;
  double meshUploadMsSum = 0, meshUploadMsMax = 0;  // GL upload of mesh buffers (vertex + index)
};

// Shape of the region drawn with Ctrl (add) / Alt or Shift (clear) + left drag. None = no selection (plain orbit only).
enum class SelectShape { None, Lasso, Rect };

class Viewport : public QOpenGLWidget, protected QOpenGLFunctions_3_3_Core {
  Q_OBJECT
 public:
  explicit Viewport(QWidget* parent = nullptr);
  ~Viewport() override;

  // Replaces (or creates) a layer. `model` maps the layer's points into the world. `onTop`: drawn last with the depth test
  // off (the factory draws the newest frame always on top). The vector is moved; its memory is released after the upload.
  void setLayer(const QString& key, std::vector<GlVertex>&& points, float pointSize, const QMatrix4x4& model = QMatrix4x4(), bool onTop = false);
  // A translucent triangle layer (list of 3 vertices per triangle, alpha used): drawn after the points without depth writes.
  void setTriangles(const QString& key, std::vector<GlVertex>&& verts, const QMatrix4x4& model = QMatrix4x4());
  // Triangle mesh (lit, per-vertex normals); `rgb` is the base colour. The vectors are moved; memory is released after the upload.
  void setMesh(const QString& key, std::vector<MeshVertex>&& verts, std::vector<uint32_t>&& indices, const QColor& rgb, bool visible = true);
  void setMeshVisible(const QString& key, bool visible);
  void setMeshColor(const QString& key, const QColor& rgb);
  void removeMesh(const QString& key);
  bool hasMesh(const QString& key) const { return meshes_.count(key) > 0; }
  size_t visibleMeshTriangles() const;
  void setMeshDisplay(MeshDisplay m);
  MeshDisplay meshDisplay() const { return meshDisplay_; }
  void setMeshCullBack(bool on);
  void setMeshHighlightBack(bool on);
  // Pick mode (measure tool): a left click without drag emits clicked(), the cursor position hovered().
  void setPickMode(bool on);
  void removeLayer(const QString& key);
  void clearLayers();
  bool hasLayer(const QString& key) const { return layers_.count(key) > 0; }
  QStringList layerKeys() const;
  size_t totalPoints() const;

  // Camera. up is the viewer's up in world axes (portrait / landscape set by the window).
  CameraView view() const { return view_; }
  void setView(const CameraView& v);
  void setUp(const QVector3D& up) { upHint_ = up; }
  void fitView();                          // looks along +z at the bounds of all layers (the scanner's viewing direction)
  QMatrix4x4 viewRotation() const;         // world -> camera rotation (for the axis gizmo)
  void setFollowActive(bool on) { follow_ = on; }
  bool userInteracting() const { return dragging_; }
  QMatrix4x4 viewProjection() const;       // projection * view, as used by paintGL (for the screen-space selection)
  void setSelectShape(SelectShape s) { shape_ = s; }
  SelectShape selectShape() const { return shape_; }

  void setPerfMeasure(bool on) { perf_ = on; }
  ViewportPerf perf() const { return perfData_; }
  // Display decimation: layers set with more than `maxPoints` points keep an even stride of them (0 = off). Display only.
  void setPointBudget(size_t maxPoints) { budget_ = maxPoints; }
  size_t pointBudget() const { return budget_; }

 signals:
  void regionChanged(const QVector<QPointF>& polygon);                   // while drawing (pixels, widget coordinates)
  void regionFinished(const QVector<QPointF>& polygon, bool subtract);   // mouse released
  void regionCancelled();
  void viewChanged();
  void clicked(const QPointF& pos);        // pick mode: left click without drag (widget pixels)
  void hovered(const QPointF& pos);        // pick mode: cursor moved without a button
  void escapePressed();
  void userMoved();                        // the user changed the view with the mouse (follow mode may pause)

 protected:
  void initializeGL() override;
  void resizeGL(int w, int h) override;
  void paintGL() override;
  void mousePressEvent(QMouseEvent*) override;
  void mouseMoveEvent(QMouseEvent*) override;
  void mouseReleaseEvent(QMouseEvent*) override;
  void wheelEvent(QWheelEvent*) override;
  void mouseDoubleClickEvent(QMouseEvent*) override;
  void keyPressEvent(QKeyEvent*) override;

 private:
  struct Layer {
    std::vector<GlVertex> cpu;  // pending upload (emptied after)
    bool dirty = false;
    unsigned vao = 0, vbo = 0;
    int count = 0, drawn = 0;
    size_t bufferCapacity = 0;
    float size = 2.f;
    bool onTop = false;
    bool triangles = false;     // drawn as translucent triangles
    QMatrix4x4 model;
    QVector3D bmin{1e30f, 1e30f, 1e30f}, bmax{-1e30f, -1e30f, -1e30f};  // bounds in layer space
  };
  struct Mesh {
    std::vector<MeshVertex> cpuV;
    std::vector<uint32_t> cpuI;
    bool dirty = false, visible = true;
    unsigned vao = 0, vbo = 0, ebo = 0;
    int vertexCount = 0, indexCount = 0;
    QColor color{10, 127, 192};
    QVector3D bmin, bmax;
  };
  void uploadDirty();
  void drawMeshes(const QMatrix4x4& proj, const QMatrix4x4& vw);
  void freeMesh(Mesh& m);
  void freeLayer(Layer& l);
  void bounds(QVector3D* mn, QVector3D* mx) const;
  void normaliseUp();
  QMatrix4x4 projectionMatrix() const;
  QVector<QPointF> regionPolygon() const;

  std::map<QString, Layer> layers_;
  std::map<QString, Mesh> meshes_;
  std::unique_ptr<QOpenGLShaderProgram> meshProg_;
  MeshDisplay meshDisplay_ = MeshDisplay::Solid;
  bool cullBack_ = false, highlightBack_ = false, pickMode_ = false;
  QPoint pressPos_;
  bool pressedForPick_ = false, pickMoved_ = false;
  std::unique_ptr<QOpenGLShaderProgram> prog_;
  CameraView view_;
  QVector3D upHint_{0, -1, 0};
  QPoint last_;
  Qt::MouseButtons buttons_;
  bool dragging_ = false, follow_ = false, glReady_ = false, perf_ = false;
  float fovY_ = 40.f;
  ViewportPerf perfData_;
  size_t budget_ = 0;
  SelectShape shape_ = SelectShape::None;
  bool selecting_ = false, subtract_ = false;
  QVector<QPointF> region_;
  QPointF regionStart_;
};

}  // namespace fox::studio
