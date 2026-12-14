// Cloud module tests. No network: the downloader runs against a fake transport; the key is a FAKE test key.
#include <gtest/gtest.h>

#include <unistd.h>

#include <filesystem>
#include <fstream>
#include <sstream>

#include "cloud/downloader.h"
#include "cloud/md5.h"
#include "cloud/request.h"
#include "cloud/store.h"
#include "settings/settings.h"

namespace fs = std::filesystem;
using namespace jm::cloud;

namespace {

const std::string kFakeKey = "FAKE-TEST-KEY";

// Expected values computed with tools/fetch_calib.py sign() against a temp config/local.json holding the fake key.
const char* kPySignTestSn1 = "b0a4065770bce7e85b852d9bab4a6cf7";
const char* kPySignOne = "82dd14cb4153b00ab68252fa05b45b3d";

std::string synthetic(const std::string& devId = "TEST1") {
  std::ostringstream o;
  o << "1280 720\n9.8 5.2\n8 6\n1 0\n";
  o << "2700 2700 640 360 -0.5 0.4 0 0 -0.8 0 0 0 0 0 0\n";
  o << "2700 2700 640 360 -0.5 0.4 0 0 0.1 0 0 0 30 0 0\n";
  o << "2000 2500 740 300 -0.1 1.4 0 0 -7.9 0 -0.2 0 56 0 -4\n";
  o << "2\n3 0.01 13.0\n4 0.01 18.0\n";
  o << "6\n";
  const int cyc[6] = {2, 1, 3, 2, 4, 1};
  for (int c = 0; c < 6; ++c)
    for (int r = 0; r < 6; ++r) o << cyc[(r + c) % 6] << (r < 5 ? " " : "\n");
  o << "\n***DevID:" << devId << "***CalibrateDate:2026-01-01_00-00-00***Type:Factory-11***SoftVersion:1\n";
  return o.str();
}

struct TmpDir {
  std::string path;
  TmpDir() {
    path = (fs::temp_directory_path() / ("jm_cloud_test_" + std::to_string(::getpid()) + "_" +
                                          std::to_string(counter()++)))
               .string();
    fs::create_directories(path);
  }
  ~TmpDir() {
    std::error_code ec;
    fs::remove_all(path, ec);
  }
  static int& counter() {
    static int c = 0;
    return c;
  }
};

class FakeTransport : public IHttpTransport {
 public:
  std::vector<HttpResponse> script;  // consumed in order; the last one repeats
  std::vector<HttpRequest> seen;
  std::function<void()> onCall;
  HttpResponse perform(const HttpRequest& req, const TransferControl&) override {
    seen.push_back(req);
    if (onCall) onCall();
    size_t i = std::min(seen.size() - 1, script.size() - 1);
    return script[i];
  }
};

HttpResponse ok(std::string body) {
  HttpResponse r;
  r.status = 200;
  r.body = std::move(body);
  return r;
}
HttpResponse status(int s) {
  HttpResponse r;
  r.status = s;
  return r;
}
HttpResponse netFail() {
  HttpResponse r;
  r.transportError = "timeout";
  return r;
}
const char* kFindOk = R"({"code":"200","msg":"ok","data":{"sn":"TEST1","uploadUrl":"https://files.example.com/x.txt"}})";

DownloadOptions opts(const std::string& dir) {
  DownloadOptions o;
  o.sn = "TEST1";
  o.key = kFakeKey;
  o.cacheDir = dir;
  o.sleep = [](std::chrono::milliseconds) {};
  return o;
}

}  // namespace

TEST(Md5, Rfc1321Vectors) {
  EXPECT_EQ(md5Hex(""), "d41d8cd98f00b204e9800998ecf8427e");
  EXPECT_EQ(md5Hex("a"), "0cc175b9c0f1b6a831c399e269772661");
  EXPECT_EQ(md5Hex("abc"), "900150983cd24fb0d6963f7d28e17f72");
  EXPECT_EQ(md5Hex("message digest"), "f96b697d7cb7938d525a2f31aaf161d0");
  EXPECT_EQ(md5Hex("abcdefghijklmnopqrstuvwxyz"), "c3fcd3d76192e4007dfb496cca67e13b");
  EXPECT_EQ(md5Hex("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"),
            "d174ab98d277d9f5a5611c2c9f419d9f");
  EXPECT_EQ(md5Hex("12345678901234567890123456789012345678901234567890123456789012345678901234567890"),
            "57edf4a22be3c955ac49da2e2107b67a");
}

TEST(Md5, PaddingBoundaries) {
  // 55/56/63/64/65 bytes exercise the one-/two-block padding paths; references from Python hashlib.
  EXPECT_EQ(md5Hex(std::string(55, 'x')), "04364420e25c512fd958a70738aa8f72");
  EXPECT_EQ(md5Hex(std::string(56, 'x')), "668a72d5ba17f08e62dabcafad6db14b");
  EXPECT_EQ(md5Hex(std::string(64, 'x')), "c1bb4f81d892b2d57947682aeb252456");
}

TEST(Sign, MatchesPythonReferenceWithFakeKey) {
  EXPECT_EQ(computeSign("TESTSN1", kFakeKey), kPySignTestSn1);
  EXPECT_EQ(computeSign("1", kFakeKey), kPySignOne);
}

TEST(Sign, KeyReadFromLocalConfig) {
  TmpDir t;
  std::ofstream(t.path + "/local.json") << R"({"vendor":{"calibSignKey":"FAKE-TEST-KEY"}})";
  auto s = jm::settings::loadSecrets(t.path + "/local.json");
  ASSERT_TRUE(s.secrets.hasCalibSignKey());
  EXPECT_EQ(computeSign("TESTSN1", s.secrets.calibSignKey), kPySignTestSn1);
}

TEST(Request, FindRequestShape) {
  auto r = buildFindRequest("TESTSN1", kFakeKey, "https://sw.3dyunzhan.com/");
  EXPECT_EQ(r.method, "POST");
  EXPECT_EQ(r.url, "https://sw.3dyunzhan.com/v2/swift/calibration/find");  // single slash even with trailing '/'
  EXPECT_EQ(r.body, "{\n    \"sn\": \"TESTSN1\"\n}\n");
  ASSERT_EQ(r.headers.size(), 3u);
  EXPECT_EQ(r.headers[0], (std::pair<std::string, std::string>{"Content-Type", "application/json"}));
  EXPECT_EQ(r.headers[1], (std::pair<std::string, std::string>{"sn", "TESTSN1"}));
  EXPECT_EQ(r.headers[2], (std::pair<std::string, std::string>{"sign", kPySignTestSn1}));
  EXPECT_EQ(buildFindRequest("A", kFakeKey, kChineseBaseUrl).url,
            "https://swcn.3dyunzhan.com/v2/swift/calibration/find");
}

TEST(Request, DownloadRequestUsesSnOne) {
  auto r = buildDownloadRequest("https://files.example.com/x.txt", kFakeKey);
  EXPECT_EQ(r.method, "GET");
  EXPECT_EQ(r.url, "https://files.example.com/x.txt");
  EXPECT_EQ(r.headers[1].second, "1");
  EXPECT_EQ(r.headers[2].second, kPySignOne);
  EXPECT_TRUE(r.body.empty());
}

TEST(Request, DescriptionMasksSignAndKey) {
  auto d = describeRequest(buildFindRequest("TESTSN1", kFakeKey, kDefaultBaseUrl));
  EXPECT_EQ(d.find(kPySignTestSn1), std::string::npos);
  EXPECT_EQ(d.find(kFakeKey), std::string::npos);
  EXPECT_NE(d.find("sign: ***"), std::string::npos);
  EXPECT_NE(d.find("TESTSN1"), std::string::npos);
}

TEST(Request, SnValidation) {
  EXPECT_TRUE(isValidSn("JMM0000000"));
  EXPECT_FALSE(isValidSn(""));
  EXPECT_FALSE(isValidSn("../etc"));
  EXPECT_FALSE(isValidSn("a b"));
  EXPECT_FALSE(isValidSn(std::string(33, 'A')));
}

TEST(Response, ParsesSuccess) {
  auto r = parseFindResponse(200, kFindOk);
  EXPECT_FALSE(r.error);
  EXPECT_EQ(r.uploadUrl, "https://files.example.com/x.txt");
  EXPECT_FALSE(parseFindResponse(200, R"({"code":200,"data":{"uploadUrl":"https://h/f"}})").error);
}

TEST(Response, ErrorCases) {
  EXPECT_EQ(parseFindResponse(404, "{}").error.key, "error.cloud.http");
  EXPECT_EQ(parseFindResponse(200, "not json").error.key, "error.cloud.badResponse");
  EXPECT_EQ(parseFindResponse(200, "[1]").error.key, "error.cloud.badResponse");
  auto e = parseFindResponse(200, R"({"code":"500","msg":"boom"})").error;
  EXPECT_EQ(e.key, "error.cloud.serverCode");
  EXPECT_EQ(e.args, (std::vector<std::string>{"500", "boom"}));
  EXPECT_EQ(parseFindResponse(200, R"({"code":"200","data":null})").error.key, "error.cloud.notFound");
  EXPECT_EQ(parseFindResponse(200, R"({"code":"200","data":{"uploadUrl":""}})").error.key, "error.cloud.notFound");
  EXPECT_EQ(parseFindResponse(200, R"({"code":"200","data":{"uploadUrl":"http://h/f"}})").error.key,
            "error.cloud.badResponse");
}

TEST(Downloader, DownloadsValidatesAndStores) {
  TmpDir t;
  FakeTransport ft;
  ft.script = {ok(kFindOk), ok(synthetic())};
  auto o = opts(t.path);
  std::vector<Stage> stages;
  o.progress = [&](Stage s, double) { stages.push_back(s); };
  auto r = ensureCalibration(o, ft);
  ASSERT_TRUE(r.ok()) << r.error.key;
  EXPECT_FALSE(r.fromCache);
  EXPECT_EQ(r.path, t.path + "/calib_TEST1.txt");
  EXPECT_TRUE(hasValidCached(t.path, "TEST1"));
  ASSERT_EQ(ft.seen.size(), 2u);  // exactly one request per step
  EXPECT_EQ(ft.seen[0].method, "POST");
  EXPECT_EQ(ft.seen[1].url, "https://files.example.com/x.txt");
  EXPECT_EQ(stages.back(), Stage::Done);
  EXPECT_FALSE(fs::exists(t.path + "/calib_TEST1.txt.tmp"));
}

TEST(Downloader, CacheHitSendsNothing) {
  TmpDir t;
  ASSERT_FALSE(storeCalibration(t.path, "TEST1", synthetic()));
  FakeTransport ft;
  ft.script = {status(500)};
  auto r = ensureCalibration(opts(t.path), ft);
  ASSERT_TRUE(r.ok());
  EXPECT_TRUE(r.fromCache);
  EXPECT_TRUE(ft.seen.empty());
}

TEST(Downloader, InvalidCacheIsRedownloaded) {
  TmpDir t;
  std::ofstream(t.path + "/calib_TEST1.txt") << "garbage";
  FakeTransport ft;
  ft.script = {ok(kFindOk), ok(synthetic())};
  auto r = ensureCalibration(opts(t.path), ft);
  ASSERT_TRUE(r.ok());
  EXPECT_FALSE(r.fromCache);
  EXPECT_TRUE(hasValidCached(t.path, "TEST1"));
}

TEST(Downloader, ValidationFailureStoresNothing) {
  TmpDir t;
  FakeTransport ft;
  ft.script = {ok(kFindOk), ok("this is not a calibration")};
  auto r = ensureCalibration(opts(t.path), ft);
  EXPECT_EQ(r.error.key, "error.cloud.invalidCalib");
  EXPECT_FALSE(fs::exists(t.path + "/calib_TEST1.txt"));
}

TEST(Downloader, RetriesTransientAtMostTwice) {
  TmpDir t;
  FakeTransport ft;
  ft.script = {netFail()};
  auto o = opts(t.path);
  std::vector<long> waits;
  o.sleep = [&](std::chrono::milliseconds d) { waits.push_back(d.count()); };
  auto r = ensureCalibration(o, ft);
  EXPECT_EQ(r.error.key, "error.cloud.network");
  EXPECT_EQ(ft.seen.size(), 3u);  // 1 + 2 retries
  EXPECT_EQ(waits, (std::vector<long>{1000, 2000}));
}

TEST(Downloader, RecoversAfterTransientFailure) {
  TmpDir t;
  FakeTransport ft;
  ft.script = {status(503), ok(kFindOk), ok(synthetic())};
  auto r = ensureCalibration(opts(t.path), ft);
  ASSERT_TRUE(r.ok());
  EXPECT_EQ(ft.seen.size(), 3u);
}

TEST(Downloader, ClientErrorIsNotRetried) {
  TmpDir t;
  FakeTransport ft;
  ft.script = {status(404)};
  auto r = ensureCalibration(opts(t.path), ft);
  EXPECT_EQ(r.error.key, "error.cloud.http");
  EXPECT_EQ(ft.seen.size(), 1u);
}

TEST(Downloader, ServerRefusalIsReported) {
  TmpDir t;
  FakeTransport ft;
  ft.script = {ok(R"({"code":"404","msg":"no calibration"})")};
  auto r = ensureCalibration(opts(t.path), ft);
  EXPECT_EQ(r.error.key, "error.cloud.serverCode");
  EXPECT_EQ(ft.seen.size(), 1u);
}

TEST(Downloader, CancelBeforeStart) {
  TmpDir t;
  FakeTransport ft;
  ft.script = {ok(kFindOk)};
  auto o = opts(t.path);
  o.cancelled = [] { return true; };
  auto r = ensureCalibration(o, ft);
  EXPECT_TRUE(r.cancelled);
  EXPECT_TRUE(ft.seen.empty());
}

TEST(Downloader, CancelBetweenSteps) {
  TmpDir t;
  FakeTransport ft;
  ft.script = {ok(kFindOk), ok(synthetic())};
  bool cancel = false;
  ft.onCall = [&] { cancel = true; };  // user cancels while step 1 is running
  auto o = opts(t.path);
  o.cancelled = [&] { return cancel; };
  auto r = ensureCalibration(o, ft);
  EXPECT_TRUE(r.cancelled);
  EXPECT_EQ(ft.seen.size(), 1u);
  EXPECT_FALSE(fs::exists(t.path + "/calib_TEST1.txt"));
}

TEST(Downloader, MissingKeyAndBadSn) {
  TmpDir t;
  FakeTransport ft;
  ft.script = {ok(kFindOk)};
  auto o = opts(t.path);
  o.key.clear();
  EXPECT_EQ(ensureCalibration(o, ft).error.key, "error.cloud.noKey");
  o = opts(t.path);
  o.sn = "../x";
  EXPECT_EQ(ensureCalibration(o, ft).error.key, "error.cloud.badSn");
  EXPECT_TRUE(ft.seen.empty());
}

TEST(Import, CopiesAndValidates) {
  TmpDir t;
  std::ofstream(t.path + "/src.txt") << synthetic("TEST9");
  auto r = importCalibrationFile(t.path + "/src.txt", t.path + "/store");
  ASSERT_FALSE(r.error) << r.error.key;
  EXPECT_EQ(r.sn, "TEST9");
  EXPECT_TRUE(hasValidCached(t.path + "/store", "TEST9"));
  EXPECT_EQ(importCalibrationFile(t.path + "/src.txt", t.path + "/store").error.key, "error.cloud.exists");
  EXPECT_FALSE(importCalibrationFile(t.path + "/src.txt", t.path + "/store", "TEST9", true).error);
  EXPECT_EQ(importCalibrationFile(t.path + "/src.txt", t.path + "/store", "OTHER").error.key,
            "error.cloud.snMismatch");
}

TEST(Import, RejectsInvalidAndMissing) {
  TmpDir t;
  std::ofstream(t.path + "/bad.txt") << "nope";
  EXPECT_EQ(importCalibrationFile(t.path + "/bad.txt", t.path).error.key, "error.cloud.invalidCalib");
  EXPECT_EQ(importCalibrationFile(t.path + "/none.txt", t.path).error.key, "error.cloud.readFailed");
}

TEST(Store, DefaultDirHonoursXdg) {
  setenv("XDG_DATA_HOME", "/tmp/xdg-test", 1);
  EXPECT_EQ(defaultCalibDir(), "/tmp/xdg-test/foxscan-linux/calib");
}

// ---------------------------------------------------------------- import from files / folders / .scanproj, status

namespace {
void writeScanproj(const std::string& path, const std::string& devSn) {
  std::ofstream(path) << "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"no\"?>\n<RulerProject Name=\"x\" DevSN=\"" << devSn
                      << "\" Version=\"1.1\">\n</RulerProject>\n";
}
}  // namespace

TEST(ImportSource, FactoryProjectFolderScanprojAndCalibTxt) {
  TmpDir t;
  fs::create_directories(t.path + "/proj");
  std::ofstream(t.path + "/proj/calib.txt", std::ios::binary) << synthetic("SYN100");
  writeScanproj(t.path + "/proj/p.scanproj", "SYN100");
  for (const std::string src : {t.path + "/proj", t.path + "/proj/p.scanproj", t.path + "/proj/calib.txt"}) {
    const std::string store = t.path + "/store_" + std::to_string(std::hash<std::string>{}(src));
    const auto r = importCalibrationSource(src, store);
    ASSERT_FALSE(r.error) << src << " " << r.error.key;
    EXPECT_EQ(r.sn, "SYN100");
    EXPECT_EQ(calibrationStatus(store, "SYN100").state, CalibState::Valid);
    EXPECT_EQ(calibrationStatus(store, "SYN100").calibDate, "2026-01-01_00-00-00");
  }
}

TEST(ImportSource, SnRules) {
  TmpDir t;
  fs::create_directories(t.path + "/proj");
  std::ofstream(t.path + "/proj/calib.txt", std::ios::binary) << synthetic("SYN100");
  writeScanproj(t.path + "/proj/p.scanproj", "OTHER");
  // footer vs DevSN disagree
  EXPECT_EQ(readCalibrationSource(t.path + "/proj").error.key, "error.cloud.snMismatch");
  // connected device differs
  writeScanproj(t.path + "/proj/p.scanproj", "SYN100");
  EXPECT_EQ(readCalibrationSource(t.path + "/proj", "DEV2").error.key, "error.cloud.snMismatch");
  EXPECT_FALSE(readCalibrationSource(t.path + "/proj", "SYN100").error);
  // footer without DevID: DevSN supplies it; with neither: refused
  std::string noId = synthetic("X");
  noId = noId.substr(0, noId.find("***DevID"));
  std::ofstream(t.path + "/proj/calib.txt", std::ios::binary) << noId;
  const auto viaProj = readCalibrationSource(t.path + "/proj");
  ASSERT_FALSE(viaProj.error) << viaProj.error.key;
  EXPECT_EQ(viaProj.sn, "SYN100");
  fs::remove(t.path + "/proj/p.scanproj");
  EXPECT_EQ(readCalibrationSource(t.path + "/proj").error.key, "error.cloud.badSn");
}

TEST(ImportSource, FoldersWithNamedFilesAndErrors) {
  TmpDir t;
  fs::create_directories(t.path + "/one");
  fs::create_directories(t.path + "/two");
  fs::create_directories(t.path + "/empty");
  std::ofstream(t.path + "/one/calib_A1.txt", std::ios::binary) << synthetic("A1");
  std::ofstream(t.path + "/two/calib_A1.txt", std::ios::binary) << synthetic("A1");
  std::ofstream(t.path + "/two/calib_B2.txt", std::ios::binary) << synthetic("B2");
  EXPECT_EQ(readCalibrationSource(t.path + "/one").sn, "A1");
  EXPECT_EQ(readCalibrationSource(t.path + "/two").error.key, "error.cloud.noCalibSource");  // ambiguous
  EXPECT_EQ(readCalibrationSource(t.path + "/empty").error.key, "error.cloud.noCalibSource");
  EXPECT_EQ(readCalibrationSource(t.path + "/nothing.txt").error.key, "error.cloud.readFailed");
  std::ofstream(t.path + "/bad.txt") << "garbage";
  EXPECT_EQ(readCalibrationSource(t.path + "/bad.txt").error.key, "error.cloud.invalidCalib");
}

TEST(ImportSource, ExistingValidCorruptAndEnsureFromText) {
  TmpDir t;
  const std::string store = t.path + "/store";
  std::ofstream(t.path + "/a.txt", std::ios::binary) << synthetic("S1");
  ASSERT_FALSE(importCalibrationSource(t.path + "/a.txt", store).error);
  EXPECT_FALSE(importCalibrationSource(t.path + "/a.txt", store).error);  // identical: no-op success
  std::string other = synthetic("S1");
  other += "\n";  // different bytes, still valid
  std::ofstream(t.path + "/b.txt", std::ios::binary) << other;
  EXPECT_EQ(importCalibrationSource(t.path + "/b.txt", store).error.key, "error.cloud.exists");
  EXPECT_FALSE(importCalibrationSource(t.path + "/b.txt", store, {}, true).error);
  // corrupt stored file is replaced without overwrite
  std::ofstream(calibPath(store, "S1"), std::ios::trunc) << "broken";
  EXPECT_EQ(calibrationStatus(store, "S1").state, CalibState::Corrupt);
  EXPECT_EQ(selectStoredCalibration(store, "S1"), "");
  ASSERT_FALSE(importCalibrationSource(t.path + "/a.txt", store).error);
  EXPECT_EQ(calibrationStatus(store, "S1").state, CalibState::Valid);
  EXPECT_EQ(calibrationStatus(store, "NOPE").state, CalibState::Missing);
  // ensureStoredFromText: stores only when missing, never replaces a valid file
  const auto e1 = ensureStoredFromText(store, synthetic("S2"));
  EXPECT_TRUE(e1.stored);
  EXPECT_FALSE(ensureStoredFromText(store, synthetic("S2")).stored);
  EXPECT_EQ(ensureStoredFromText(store, "junk", "S3").error.key, "error.cloud.invalidCalib");
  const auto all = listStoredCalibrations(store);
  ASSERT_EQ(all.size(), 2u);
  EXPECT_EQ(all[0].sn, "S1");
  EXPECT_EQ(selectStoredCalibration(store, "S2"), calibPath(store, "S2"));
  EXPECT_EQ(selectStoredCalibration(store, ""), calibPath(store, "S1"));
}

TEST(ImportSource, OriginalJmStudioProjects) {
  const fs::path root = JM_ORIG_DATA_DIR;
  std::error_code ec;
  if (!fs::is_directory(root, ec)) GTEST_SKIP() << "docs/origjmstudio_data absent";
  int n = 0;
  for (const auto& e : fs::directory_iterator(root, ec)) {
    if (!e.is_directory() || !fs::exists(e.path() / "calib.txt")) continue;
    TmpDir t;
    const auto r = importCalibrationSource(e.path().string(), t.path + "/store");
    ASSERT_FALSE(r.error) << e.path() << " " << r.error.key;
    EXPECT_EQ(r.sn, "JMM0000000");
    EXPECT_EQ(calibrationStatus(t.path + "/store", r.sn).state, CalibState::Valid);
    std::ifstream a(e.path() / "calib.txt", std::ios::binary), b(r.path, std::ios::binary);
    std::stringstream sa, sb;
    sa << a.rdbuf();
    sb << b.rdbuf();
    EXPECT_EQ(sa.str(), sb.str());  // byte-exact copy
    // the .scanproj file alone, and a mismatching connected SN is refused
    for (const auto& f : fs::directory_iterator(e.path(), ec))
      if (f.path().extension() == ".scanproj") {
        EXPECT_EQ(readCalibrationSource(f.path().string()).sn, "JMM0000000");
        EXPECT_EQ(readCalibrationSource(f.path().string(), "JMM1").error.key, "error.cloud.snMismatch");
      }
    ++n;
  }
  EXPECT_GE(n, 1);
}
