#include "capture/v4l2_camera.h"

#include <fcntl.h>
#include <linux/videodev2.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstring>

#include "capture/jpeg.h"

namespace fox::capture {
namespace {
int xioctl(int fd, unsigned long req, void* arg) {
  int r;
  do {
    r = ioctl(fd, req, arg);
  } while (r == -1 && errno == EINTR);
  return r;
}
std::string errnoStr(const char* what) { return std::string(what) + ": " + std::strerror(errno); }
}  // namespace

V4l2Camera::V4l2Camera(CameraConfig cfg, LogFn log) : cfg_(std::move(cfg)), log_(std::move(log)) {}
V4l2Camera::~V4l2Camera() { stop(); }

bool V4l2Camera::setCtrl(uint32_t id, int value, const char* what, std::string* err, bool remember) {
  v4l2_queryctrl q{};
  q.id = id;
  if (xioctl(fd_, VIDIOC_QUERYCTRL, &q) != 0 || (q.flags & V4L2_CTRL_FLAG_DISABLED)) {
    if (err) *err = std::string(what) + ": control not available";
    return false;
  }
  const int v = std::clamp(value, q.minimum, q.maximum);  // never leave the advertised range
  v4l2_control before{id, 0};
  const bool haveBefore = xioctl(fd_, VIDIOC_G_CTRL, &before) == 0;
  v4l2_control c{id, v};
  if (xioctl(fd_, VIDIOC_S_CTRL, &c) != 0) {
    if (err) *err = errnoStr(what);
    return false;
  }
  if (haveBefore && remember) savedCtrls_.emplace_back(id, before.value);
  v4l2_control g{id, 0};
  if (xioctl(fd_, VIDIOC_G_CTRL, &g) == 0)
    applied_ += std::string(what) + "=" + std::to_string(g.value) + " ";
  return true;
}

Result V4l2Camera::start(FrameFn onFrame, DisconnectFn onDisconnect) {
  if (th_.joinable() || fd_ >= 0) return Result::fail("already started");
  onFrame_ = std::move(onFrame);
  onDisconnect_ = std::move(onDisconnect);
  stopFlag_ = false;
  disconnected_ = false;
  applied_.clear();
  savedCtrls_.clear();
  good_ = blank_ = 0;

  fd_ = ::open(cfg_.devnode.c_str(), O_RDWR | O_NONBLOCK | O_CLOEXEC);
  if (fd_ < 0) return Result::fail(errnoStr(("open " + cfg_.devnode).c_str()));
  auto fail = [&](const std::string& m) {
    closeDevice();
    return Result::fail(cfg_.name + ": " + m);
  };

  v4l2_capability cap{};
  if (xioctl(fd_, VIDIOC_QUERYCAP, &cap) != 0) return fail(errnoStr("VIDIOC_QUERYCAP"));
  const uint32_t caps = (cap.capabilities & V4L2_CAP_DEVICE_CAPS) ? cap.device_caps : cap.capabilities;
  if (!(caps & V4L2_CAP_VIDEO_CAPTURE) || !(caps & V4L2_CAP_STREAMING)) return fail("not a streaming capture node");

  v4l2_format fmt{};
  fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
  fmt.fmt.pix.width = cfg_.width;
  fmt.fmt.pix.height = cfg_.height;
  fmt.fmt.pix.pixelformat = V4L2_PIX_FMT_MJPEG;
  fmt.fmt.pix.field = V4L2_FIELD_NONE;
  if (xioctl(fd_, VIDIOC_S_FMT, &fmt) != 0) return fail(errnoStr("VIDIOC_S_FMT"));
  if (fmt.fmt.pix.pixelformat != V4L2_PIX_FMT_MJPEG || static_cast<int>(fmt.fmt.pix.width) != cfg_.width ||
      static_cast<int>(fmt.fmt.pix.height) != cfg_.height)
    return fail("driver did not accept MJPEG " + std::to_string(cfg_.width) + "x" + std::to_string(cfg_.height));

  v4l2_streamparm parm{};
  parm.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
  parm.parm.capture.timeperframe = {1, static_cast<uint32_t>(cfg_.fps)};
  if (xioctl(fd_, VIDIOC_S_PARM, &parm) != 0) log(LogLevel::Warn, errnoStr("VIDIOC_S_PARM"));

  // Manual exposure first (V4L2_EXPOSURE_MANUAL = 1), then values.
  std::string err;
  if (cfg_.exposureUnits >= 0) {
    if (!setCtrl(V4L2_CID_EXPOSURE_AUTO, V4L2_EXPOSURE_MANUAL, "auto_exposure", &err)) log(LogLevel::Warn, err);
    if (!setCtrl(V4L2_CID_EXPOSURE_ABSOLUTE, cfg_.exposureUnits, "exposure_time_absolute", &err))
      log(LogLevel::Warn, err);
  }
  if (cfg_.gain >= 0 && !setCtrl(V4L2_CID_GAIN, cfg_.gain, "gain", &err)) log(LogLevel::Warn, err);

  v4l2_requestbuffers rb{};
  rb.count = 4;
  rb.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
  rb.memory = V4L2_MEMORY_MMAP;
  if (xioctl(fd_, VIDIOC_REQBUFS, &rb) != 0 || rb.count < 2) return fail(errnoStr("VIDIOC_REQBUFS"));
  for (uint32_t i = 0; i < rb.count; ++i) {
    v4l2_buffer b{};
    b.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    b.memory = V4L2_MEMORY_MMAP;
    b.index = i;
    if (xioctl(fd_, VIDIOC_QUERYBUF, &b) != 0) return fail(errnoStr("VIDIOC_QUERYBUF"));
    void* p = mmap(nullptr, b.length, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, b.m.offset);
    if (p == MAP_FAILED) return fail(errnoStr("mmap"));
    bufs_.push_back({p, b.length});
    if (xioctl(fd_, VIDIOC_QBUF, &b) != 0) return fail(errnoStr("VIDIOC_QBUF"));
  }
  int type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
  if (xioctl(fd_, VIDIOC_STREAMON, &type) != 0) return fail(errnoStr("VIDIOC_STREAMON"));

  running_ = true;
  th_ = std::thread([this] { grabLoop(); });
  log(LogLevel::Info, "streaming " + cfg_.devnode + " MJPEG " + std::to_string(cfg_.width) + "x" +
                          std::to_string(cfg_.height) + "@" + std::to_string(cfg_.fps) + " " + applied_);
  return Result::success();
}

void V4l2Camera::grabLoop() {
  uint32_t loopIndex = 0;
  int blankRun = 0;
  auto blank = [&](const std::string& why) {
    ++blank_;
    ++blankRun;
    log(LogLevel::Warn, "blank frame (" + why + ")");
    return blankRun >= cfg_.maxBlankReads;
  };
  auto lost = [&](const std::string& why) {
    disconnected_ = true;
    log(LogLevel::Error, "camera lost: " + why);
    if (onDisconnect_) {
      try {
        onDisconnect_(why);
      } catch (...) {
      }
    }
  };
  while (!stopFlag_) {
    ++loopIndex;
    pollfd pfd{fd_, POLLIN, 0};
    const int pr = poll(&pfd, 1, cfg_.readTimeoutMs);
    if (stopFlag_) break;
    if (pr < 0) {
      if (errno == EINTR) continue;
      lost(errnoStr("poll"));
      break;
    }
    if (pr == 0) {
      if (blank("timeout")) {
        lost(std::to_string(blankRun) + " consecutive empty reads");
        break;
      }
      continue;
    }
    if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) {
      lost("device error/hangup");
      break;
    }
    v4l2_buffer b{};
    b.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    b.memory = V4L2_MEMORY_MMAP;
    if (xioctl(fd_, VIDIOC_DQBUF, &b) != 0) {
      if (errno == EAGAIN) continue;
      if (errno == ENODEV || errno == EIO || errno == ENOENT) {
        lost(errnoStr("VIDIOC_DQBUF"));
        break;
      }
      if (blank(errnoStr("VIDIOC_DQBUF"))) {
        lost("consecutive read errors");
        break;
      }
      continue;
    }
    // Host stamps right after dequeue (factory: right after read() returns).
    const auto wall = std::chrono::system_clock::now();
    const auto mono = std::chrono::steady_clock::now();
    auto f = std::make_shared<CamFrame>();
    f->host_ms = std::chrono::duration_cast<std::chrono::milliseconds>(wall.time_since_epoch()).count();
    f->host_mono_us = std::chrono::duration_cast<std::chrono::microseconds>(mono.time_since_epoch()).count();
    f->v4l2_ts_us = static_cast<int64_t>(b.timestamp.tv_sec) * 1000000 + b.timestamp.tv_usec;
    f->v4l2_ts_monotonic = (b.flags & V4L2_BUF_FLAG_TIMESTAMP_MASK) == V4L2_BUF_FLAG_TIMESTAMP_MONOTONIC;
    f->sequence = b.sequence;
    f->frame_index = loopIndex;
    std::string derr;
    const bool okFlag = !(b.flags & V4L2_BUF_FLAG_ERROR) && b.bytesused > 0;
    const bool decoded = okFlag && decodeJpeg(static_cast<const uint8_t*>(bufs_[b.index].p), b.bytesused,
                                              cfg_.gray, cfg_.rotate180, f->image, &derr);
    xioctl(fd_, VIDIOC_QBUF, &b);  // hand the buffer back; the image is already a copy
    if (!decoded) {
      if (blank(okFlag ? derr : "driver flagged error/empty buffer")) {
        lost("consecutive undecodable frames");
        break;
      }
      continue;
    }
    blankRun = 0;
    ++good_;
    if (onFrame_) {
      try {
        onFrame_(std::move(f));
      } catch (const std::exception& e) {
        log(LogLevel::Error, std::string("frame callback threw: ") + e.what());
      } catch (...) {
        log(LogLevel::Error, "frame callback threw");
      }
    }
  }
  running_ = false;
}

bool V4l2Camera::updateControls(int exposureUnits, int gain, std::string* error) {
  std::lock_guard<std::mutex> lk(ctlMu_);
  if (fd_ < 0 || !running_.load()) {
    if (error) *error = "camera not running";
    return false;
  }
  bool ok = true;
  std::string err;
  if (exposureUnits >= 0 && !setCtrl(V4L2_CID_EXPOSURE_ABSOLUTE, exposureUnits, "exposure_time_absolute", &err, false)) ok = false;
  std::string err2;
  if (gain >= 0 && !setCtrl(V4L2_CID_GAIN, gain, "gain", &err2, false)) ok = false;
  if (!ok && error) *error = err.empty() ? err2 : err;
  return ok;
}

void V4l2Camera::restoreControls() {
  // Undo our control changes in reverse order (gain, exposure value, then the auto-exposure mode). Best effort:
  // the device may already be gone.
  for (auto it = savedCtrls_.rbegin(); it != savedCtrls_.rend(); ++it) {
    v4l2_control c{it->first, it->second};
    if (fd_ >= 0 && xioctl(fd_, VIDIOC_S_CTRL, &c) != 0) log(LogLevel::Debug, errnoStr("restore control"));
  }
  savedCtrls_.clear();
}

void V4l2Camera::closeDevice() {
  std::lock_guard<std::mutex> lk(ctlMu_);
  restoreControls();
  if (fd_ >= 0) {
    int type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    xioctl(fd_, VIDIOC_STREAMOFF, &type);
  }
  for (auto& b : bufs_)
    if (b.p) munmap(b.p, b.len);
  bufs_.clear();
  if (fd_ >= 0) ::close(fd_);
  fd_ = -1;
}

void V4l2Camera::stop() {
  stopFlag_ = true;
  if (th_.joinable()) th_.join();
  closeDevice();
  running_ = false;
}

}  // namespace fox::capture
