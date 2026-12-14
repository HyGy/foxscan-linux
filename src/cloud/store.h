// Local calibration store: <dir>/calib_<SN>.txt. Validation uses fox_calib; writes are atomic (temp + rename).
#pragma once
#include <string>
#include <vector>

#include "cloud/request.h"

namespace jm::cloud {

// $XDG_DATA_HOME/foxscan-linux/calib, else $HOME/.local/share/foxscan-linux/calib (the legacy jmstudio-linux
// folder when only that exists, jm::paths::appSubdir).
std::string defaultCalibDir();

// <dir>/calib_<SN>.txt (SN must be valid, see isValidSn).
std::string calibPath(const std::string& dir, const std::string& sn);

// True when the cached file exists and parses as a calibration. Never throws.
bool hasValidCached(const std::string& dir, const std::string& sn);

// Validates `text` with the calibration parser and writes it atomically to calibPath(dir, sn).
Error storeCalibration(const std::string& dir, const std::string& sn, const std::string& text);

struct ImportResult {
  Error error;
  std::string sn;    // the SN the file was stored under
  std::string path;  // destination
};
// Manual import: reads `srcPath`, validates it, and stores a copy under calib_<SN>.txt in `dir`. The SN is
// `expectedSn` when given (the file's footer DevID, if present, must then match), else the footer DevID.
// An existing destination is replaced only when `overwrite` is true.
ImportResult importCalibrationFile(const std::string& srcPath, const std::string& dir,
                                   const std::string& expectedSn = {}, bool overwrite = false);

// ---- Import from any place a calibration can come from -------------------------------------------------------------
// Accepted `path`: a calibration text file (calib_<SN>.txt, a project's calib.txt), an original JMStudio `.scanproj`
// (its folder's calib.txt; DevSN from the XML), or a folder: an original JMStudio project folder (calib.txt +
// <name>.scanproj), our `.foxproj` folder (calib.txt), or a folder holding calib_<SN>.txt files (exactly one).
// The SN is the footer DevID, else the .scanproj DevSN; when both exist they must agree. `expectedSn` (the connected
// scanner, may be empty) must match. Everything is validated with the calibration parser.
struct CalibSource {
  Error error;
  std::string text;       // the calibration file content, byte-exact
  std::string sn;
  std::string calibDate;  // footer CalibrateDate
  std::string file;       // the calibration file that was read
};
CalibSource readCalibrationSource(const std::string& path, const std::string& expectedSn = {});

// readCalibrationSource + store as calib_<SN>.txt in `dir`. An existing VALID file with other content or the same SN
// is replaced only with `overwrite`; an identical one is left alone (success); a corrupt one is always replaced.
ImportResult importCalibrationSource(const std::string& path, const std::string& dir, const std::string& expectedSn = {},
                                     bool overwrite = false);

// Stores a calibration text that came with a project (its calib.txt) when the store has no valid file for that SN.
// Returns the path; `stored` tells whether it was written. Never replaces a valid file.
struct EnsureResult {
  Error error;
  std::string path;
  bool stored = false;
};
EnsureResult ensureStoredFromText(const std::string& dir, const std::string& text, const std::string& sn = {});

// Status of the stored calibration of one SN.
enum class CalibState { Valid, Missing, Corrupt };
struct CalibStatus {
  std::string sn;
  CalibState state = CalibState::Missing;
  std::string path;       // calibPath(dir, sn)
  std::string calibDate;  // footer CalibrateDate (Valid only)
};
CalibStatus calibrationStatus(const std::string& dir, const std::string& sn);
// Every calib_<SN>.txt in `dir` (valid or corrupt), sorted by SN.
std::vector<CalibStatus> listStoredCalibrations(const std::string& dir);

// The calibration to use for `sn` (the connected scanner). Empty `sn`: the first valid stored file (by SN), else none.
std::string selectStoredCalibration(const std::string& dir, const std::string& sn);

}  // namespace jm::cloud
