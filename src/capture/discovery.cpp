#include "capture/discovery.h"

#include <algorithm>
#include <climits>
#include <cstdlib>
#include <filesystem>
#include <fstream>

namespace fox::capture {
namespace fs = std::filesystem;
namespace {
std::string readLine(const fs::path& p) {
  std::ifstream f(p);
  std::string s;
  std::getline(f, s);
  while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
  return s;
}
}  // namespace

std::vector<UsbCamera> listFoxCameras(const std::string& sysRoot) {
  std::vector<UsbCamera> out;
  std::error_code ec;
  for (const auto& e : fs::directory_iterator(sysRoot, ec)) {
    const std::string name = e.path().filename().string();
    if (name.rfind("video", 0) != 0) continue;
    if (readLine(e.path() / "index") != "0") continue;  // index1 is the metadata node
    // device -> USB interface; its parent is the USB device with idVendor/idProduct/serial.
    const fs::path usbDev = fs::weakly_canonical(e.path() / "device", ec).parent_path();
    const std::string vid = readLine(usbDev / "idVendor"), pid = readLine(usbDev / "idProduct");
    if (vid != "0c45" || (pid != "636a" && pid != "636b")) continue;
    UsbCamera c;
    c.devnode = "/dev/" + name;
    c.serial = readLine(usbDev / "serial");
    c.isA = pid == "636a";
    c.vid = 0x0c45;
    c.pid = c.isA ? 0x636a : 0x636b;
    out.push_back(std::move(c));
  }
  std::sort(out.begin(), out.end(), [](const UsbCamera& x, const UsbCamera& y) { return x.devnode < y.devnode; });
  return out;
}

bool pickFoxPair(const std::vector<UsbCamera>& cams, UsbCamera* a, UsbCamera* b) {
  const UsbCamera* fa = nullptr;
  for (const auto& c : cams)
    if (c.isA) {
      fa = &c;
      break;
    }
  if (!fa) return false;
  const UsbCamera* fb = nullptr;
  for (const auto& c : cams) {
    if (c.isA) continue;
    if (c.serial == fa->serial) {
      fb = &c;
      break;
    }
    if (!fb) fb = &c;
  }
  if (!fb) return false;
  if (a) *a = *fa;
  if (b) *b = *fb;
  return true;
}

}  // namespace fox::capture
