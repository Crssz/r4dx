#include "video.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#include "nlohmann/json.hpp"

namespace r4dx::vision {
namespace {

int64_t RoundHalfEven(double v) { return static_cast<int64_t>(std::nearbyint(v)); }  // FE_TONEAREST: Python round()

std::string EnvOr(const char* name, const char* dflt) {
  const char* e = std::getenv(name);
  return e != nullptr && *e != '\0' ? std::string(e) : std::string(dflt);
}

#ifdef _WIN32
std::wstring Widen(const std::string& s) {
  if (s.empty()) return {};
  const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
  std::wstring w(static_cast<size_t>(n), L'\0');
  MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), n);
  return w;
}

// Runs `exe args` (no shell: the select expression is longer than cmd.exe's 8191-character line) and returns its stdout.
// stderr goes to a temp file and is quoted in the error when the exit code is not 0.
std::vector<uint8_t> RunCapture(const std::string& exe, const std::vector<std::string>& args, const std::filesystem::path& err_file) {
  std::wstring cmd = L"\"" + Widen(exe) + L"\"";
  for (const std::string& a : args) {
    const bool quote = a.find_first_of(" \t\"") != std::string::npos || a.empty();
    std::wstring w = Widen(a);
    if (quote) {
      std::wstring q = L"\"";
      for (wchar_t c : w) {
        if (c == L'"') q += L'\\';
        q += c;
      }
      w = q + L"\"";
    }
    cmd += L" " + w;
  }
  SECURITY_ATTRIBUTES sa{sizeof(sa), nullptr, TRUE};
  HANDLE rd = nullptr, wr = nullptr;
  if (!CreatePipe(&rd, &wr, &sa, 0)) throw std::runtime_error("video: CreatePipe failed");
  SetHandleInformation(rd, HANDLE_FLAG_INHERIT, 0);
  HANDLE err = CreateFileW(err_file.wstring().c_str(), GENERIC_WRITE, FILE_SHARE_READ, &sa, CREATE_ALWAYS,
                           FILE_ATTRIBUTE_TEMPORARY, nullptr);
  STARTUPINFOW si{};
  si.cb = sizeof(si);
  si.dwFlags = STARTF_USESTDHANDLES;
  si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
  si.hStdOutput = wr;
  si.hStdError = err != INVALID_HANDLE_VALUE ? err : nullptr;
  PROCESS_INFORMATION pi{};
  std::vector<wchar_t> line(cmd.begin(), cmd.end());
  line.push_back(L'\0');
  const BOOL ok = CreateProcessW(nullptr, line.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi);
  CloseHandle(wr);
  if (err != INVALID_HANDLE_VALUE) CloseHandle(err);
  if (!ok) {
    CloseHandle(rd);
    throw std::runtime_error("video: cannot start " + exe + " (install ffmpeg or set R4DX_FFMPEG / R4DX_FFPROBE)");
  }
  std::vector<uint8_t> out;
  std::vector<uint8_t> buf(size_t{1} << 20);
  for (;;) {
    DWORD got = 0;
    if (!ReadFile(rd, buf.data(), static_cast<DWORD>(buf.size()), &got, nullptr) || got == 0) break;
    out.insert(out.end(), buf.begin(), buf.begin() + got);
  }
  CloseHandle(rd);
  WaitForSingleObject(pi.hProcess, INFINITE);
  DWORD code = 1;
  GetExitCodeProcess(pi.hProcess, &code);
  CloseHandle(pi.hProcess);
  CloseHandle(pi.hThread);
  if (code != 0) {
    std::ifstream f(err_file, std::ios::binary);
    std::string msg((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (msg.size() > 600) msg = msg.substr(0, 600);
    throw std::runtime_error(exe + " failed (exit " + std::to_string(code) + "): " + msg);
  }
  return out;
}
#else
std::vector<uint8_t> RunCapture(const std::string& exe, const std::vector<std::string>& args,
                                const std::filesystem::path& err_file) {
  int pipefd[2] = {-1, -1};
  if (::pipe(pipefd) != 0) throw std::runtime_error("video: pipe failed");
  (void)::fcntl(pipefd[0], F_SETFD, FD_CLOEXEC);
  const int err_fd = ::open(err_file.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
  const pid_t pid = ::fork();
  if (pid < 0) {
    ::close(pipefd[0]);
    ::close(pipefd[1]);
    if (err_fd >= 0) ::close(err_fd);
    throw std::runtime_error("video: fork failed");
  }
  if (pid == 0) {
    ::dup2(pipefd[1], STDOUT_FILENO);
    if (err_fd >= 0) ::dup2(err_fd, STDERR_FILENO);
    ::close(pipefd[0]);
    ::close(pipefd[1]);
    if (err_fd >= 0) ::close(err_fd);
    std::vector<char*> argv;
    argv.reserve(args.size() + 2);
    argv.push_back(const_cast<char*>(exe.c_str()));
    for (const std::string& a : args) argv.push_back(const_cast<char*>(a.c_str()));
    argv.push_back(nullptr);
    ::execvp(exe.c_str(), argv.data());
    ::_exit(127);
  }
  ::close(pipefd[1]);
  if (err_fd >= 0) ::close(err_fd);
  std::vector<uint8_t> out;
  std::vector<uint8_t> buf(size_t{1} << 20);
  for (;;) {
    const ssize_t got = ::read(pipefd[0], buf.data(), buf.size());
    if (got > 0) {
      out.insert(out.end(), buf.begin(), buf.begin() + got);
    } else if (got == 0) {
      break;
    } else if (errno != EINTR) {
      break;
    }
  }
  ::close(pipefd[0]);
  int status = 0;
  while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {
  }
  const int code = WIFEXITED(status) ? WEXITSTATUS(status) : 1;
  if (code != 0) {
    std::ifstream f(err_file, std::ios::binary);
    std::string msg((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (msg.size() > 600) msg = msg.substr(0, 600);
    if (code == 127 && msg.empty()) {
      throw std::runtime_error("video: cannot start " + exe + " (install ffmpeg or set R4DX_FFMPEG / R4DX_FFPROBE)");
    }
    throw std::runtime_error(exe + " failed (exit " + std::to_string(code) + "): " + msg);
  }
  return out;
}
#endif

double ParseRate(const std::string& r) {
  const size_t slash = r.find('/');
  if (slash == std::string::npos) return std::atof(r.c_str());
  const double num = std::atof(r.substr(0, slash).c_str());
  const double den = std::atof(r.substr(slash + 1).c_str());
  return den > 0 ? num / den : 0.0;
}

struct TempFiles {
  std::vector<std::filesystem::path> paths;
  ~TempFiles() {
    std::error_code ec;
    for (const auto& p : paths) std::filesystem::remove(p, ec);
  }
};

}  // namespace

std::vector<int64_t> SampleVideoFrameIndices(int64_t total_frames, double video_fps, const VideoProcessorConfig& cfg) {
  if (total_frames <= 0) throw std::runtime_error("video has no frames");
  if (video_fps <= 0) video_fps = 24.0;  // HF's fallback when the metadata has no rate
  int64_t num = static_cast<int64_t>(static_cast<double>(total_frames) / video_fps * cfg.fps);  // Python int(): toward zero
  num = std::min(std::max(num, cfg.min_frames), std::min(cfg.max_frames, total_frames));
  std::vector<int64_t> idx(static_cast<size_t>(num));
  // np.linspace(0, total - 1, num): start + i * step, the last one exactly stop; then .round() (half to even)
  const double stop = static_cast<double>(total_frames - 1);
  if (num == 1) {
    idx[0] = 0;
    return idx;
  }
  const double step = stop / static_cast<double>(num - 1);
  for (int64_t i = 0; i < num; ++i) {
    const double v = i == num - 1 ? stop : static_cast<double>(i) * step;
    idx[static_cast<size_t>(i)] = RoundHalfEven(v);
  }
  return idx;
}

void VideoSmartResize(int64_t num_frames, int64_t height, int64_t width, const VideoProcessorConfig& vcfg, int64_t factor,
                      int64_t* out_height, int64_t* out_width) {
  if (height <= 0 || width <= 0) throw std::runtime_error("video frame has a zero side");
  int64_t max_pixels = vcfg.max_pixels;
  if (vcfg.cap_pixels_per_frame) {
    const int64_t frame_cap = vcfg.max_video_tokens * factor * factor;
    const int64_t ppf = std::max(std::min(frame_cap, vcfg.max_pixels / num_frames),
                                 static_cast<int64_t>(static_cast<double>(vcfg.min_pixels) * 1.05));
    max_pixels = ppf * num_frames;
  }
  double h = static_cast<double>(height), w = static_cast<double>(width);
  if (height < factor || width < factor) {
    const double scale = std::max(static_cast<double>(factor) / h, static_cast<double>(factor) / w);
    h = static_cast<double>(static_cast<int64_t>(h * scale));
    w = static_cast<double>(static_cast<int64_t>(w * scale));
  }
  if (std::max(h, w) / std::min(h, w) > 200.0) throw std::runtime_error("video: absolute aspect ratio must be smaller than 200");
  const double f = static_cast<double>(factor);
  int64_t h_bar = RoundHalfEven(h / f) * factor;
  int64_t w_bar = RoundHalfEven(w / f) * factor;
  const int64_t t_bar = (num_frames + 1) / 2 * 2;  // ceil(num / temporal 2) * 2
  if (t_bar * h_bar * w_bar > max_pixels) {
    const double beta = std::sqrt(static_cast<double>(t_bar) * h * w / static_cast<double>(max_pixels));
    h_bar = std::max(factor, static_cast<int64_t>(std::floor(h / beta / f)) * factor);
    w_bar = std::max(factor, static_cast<int64_t>(std::floor(w / beta / f)) * factor);
  } else if (t_bar * h_bar * w_bar < vcfg.min_pixels) {
    const double beta = std::sqrt(static_cast<double>(vcfg.min_pixels) / (static_cast<double>(t_bar) * h * w));
    h_bar = static_cast<int64_t>(std::ceil(h * beta / f)) * factor;
    w_bar = static_cast<int64_t>(std::ceil(w * beta / f)) * factor;
  }
  *out_height = h_bar;
  *out_width = w_bar;
}

std::string VideoTimestampText(double seconds) {
  char buf[64];
  std::snprintf(buf, sizeof(buf), "<%.1f seconds>", seconds);
  return buf;
}

PreprocessedVideo PreprocessVideoFrames(const std::vector<DecodedImage>& frames, const std::vector<int64_t>& indices,
                                        double video_fps, const VideoProcessorConfig& vcfg, const ImageProcessorConfig& icfg) {
  if (frames.empty() || frames.size() != indices.size()) throw std::runtime_error("PreprocessVideoFrames: frames / indices mismatch");
  if (icfg.temporal_patch_size != 2) throw std::runtime_error("PreprocessVideoFrames: temporal_patch_size must be 2");
  for (const DecodedImage& fr : frames) {
    if (fr.width != frames[0].width || fr.height != frames[0].height || fr.rgb.size() != fr.PixelCount() * 3) {
      throw std::runtime_error("PreprocessVideoFrames: frames differ in size");
    }
  }
  PreprocessedVideo out;
  out.video_fps = video_fps > 0 ? video_fps : 24.0;
  out.frame_indices = indices;
  out.patch_dim = icfg.PatchDim();
  const int64_t n = static_cast<int64_t>(frames.size());
  int64_t rh = 0, rw = 0;
  VideoSmartResize(n, frames[0].height, frames[0].width, vcfg, icfg.Factor(), &rh, &rw);
  std::vector<DecodedImage> resized;
  resized.reserve(static_cast<size_t>(n + 1));
  for (const DecodedImage& fr : frames) resized.push_back(ResizeU8(fr, static_cast<int>(rw), static_cast<int>(rh)));
  std::vector<int64_t> ts_idx = indices;
  if (n % 2 != 0) {  // patchify pads with the last frame; the timestamps with the last index
    resized.push_back(resized.back());
    ts_idx.push_back(ts_idx.back());
  }
  out.pairs = static_cast<int64_t>(resized.size()) / 2;
  out.pair_grid.t = 1;
  out.pair_grid.h = rh / icfg.patch_size;
  out.pair_grid.w = rw / icfg.patch_size;
  out.pixel_values.reserve(static_cast<size_t>(out.pairs * out.pair_grid.PatchCount() * out.patch_dim));
  for (int64_t p = 0; p < out.pairs; ++p) {
    PatchifyPairInto(resized[static_cast<size_t>(2 * p)], resized[static_cast<size_t>(2 * p + 1)], icfg, out.pair_grid,
                     &out.pixel_values);
    const double t0 = static_cast<double>(ts_idx[static_cast<size_t>(2 * p)]) / out.video_fps;
    const double t1 = static_cast<double>(ts_idx[static_cast<size_t>(2 * p + 1)]) / out.video_fps;
    out.timestamps.push_back((t0 + t1) / 2);
  }
  return out;
}

PreprocessedVideo DecodeAndPreprocessVideo(const uint8_t* data, size_t size, const VideoProcessorConfig& vcfg,
                                           const ImageProcessorConfig& icfg) {
  if (data == nullptr || size == 0) throw std::runtime_error("video data is empty");
  TempFiles tmp;
  std::random_device rd;
#ifdef _WIN32
  const unsigned long pid = static_cast<unsigned long>(GetCurrentProcessId());
#else
  const unsigned long pid = static_cast<unsigned long>(::getpid());
#endif
  const std::string tag = std::to_string(pid) + "_" + std::to_string(rd()) + std::to_string(rd());
  const std::filesystem::path dir = std::filesystem::temp_directory_path();
  const std::filesystem::path in = dir / ("r4dx_video_" + tag + ".bin");
  const std::filesystem::path err = dir / ("r4dx_video_" + tag + ".err");
  tmp.paths = {in, err};
  {
    std::ofstream f(in, std::ios::binary);
    f.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(size));
    if (!f) throw std::runtime_error("video: cannot write a temp file");
  }
  const std::string ffprobe = EnvOr("R4DX_FFPROBE", "ffprobe");
  const std::string ffmpeg = EnvOr("R4DX_FFMPEG", "ffmpeg");
  const std::vector<uint8_t> probe_raw =
      RunCapture(ffprobe, {"-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                           "stream=width,height,avg_frame_rate,r_frame_rate,nb_read_packets,nb_frames", "-of", "json",
                           in.string()},
                 err);
  const nlohmann::json pj = nlohmann::json::parse(std::string(probe_raw.begin(), probe_raw.end()));
  if (!pj.contains("streams") || pj.at("streams").empty()) throw std::runtime_error("video: no video stream");
  const nlohmann::json& st = pj.at("streams").at(0);
  const int width = st.value("width", 0), height = st.value("height", 0);
  if (width <= 0 || height <= 0) throw std::runtime_error("video: the stream has no size");
  double fps = ParseRate(st.value("avg_frame_rate", std::string("0/0")));
  if (!(fps > 0)) fps = ParseRate(st.value("r_frame_rate", std::string("0/0")));
  int64_t total = 0;
  if (st.contains("nb_read_packets")) total = std::atoll(st.at("nb_read_packets").get<std::string>().c_str());
  if (total <= 0 && st.contains("nb_frames")) total = std::atoll(st.at("nb_frames").get<std::string>().c_str());
  if (total <= 0) throw std::runtime_error("video: cannot count the frames");

  const std::vector<int64_t> idx = SampleVideoFrameIndices(total, fps, vcfg);
  // the distinct sampled frames, by decode order number n
  std::string sel = "select=";
  std::vector<int64_t> uniq;
  for (int64_t i : idx) {
    if (!uniq.empty() && uniq.back() == i) continue;
    if (!uniq.empty()) sel += "+";
    sel += "eq(n\\," + std::to_string(i) + ")";
    uniq.push_back(i);
  }
  const std::vector<uint8_t> raw =
      RunCapture(ffmpeg, {"-v", "error", "-noautorotate", "-i", in.string(), "-vf", sel, "-fps_mode", "passthrough", "-f",
                          "rawvideo", "-pix_fmt", "rgb24", "-"},
                 err);
  const size_t frame_bytes = static_cast<size_t>(width) * static_cast<size_t>(height) * 3;
  const size_t got = raw.size() / frame_bytes;
  if (got == 0) throw std::runtime_error("video: ffmpeg returned no frames");
  std::vector<DecodedImage> frames;
  frames.reserve(idx.size());
  size_t u = 0;
  for (size_t k = 0; k < idx.size(); ++k) {
    if (k > 0 && idx[k] != idx[k - 1]) ++u;
    const size_t src = std::min(u, got - 1);  // a short count (the packet count overshot): hold the last frame
    DecodedImage fr;
    fr.width = width;
    fr.height = height;
    fr.rgb.assign(raw.begin() + static_cast<std::ptrdiff_t>(src * frame_bytes),
                  raw.begin() + static_cast<std::ptrdiff_t>((src + 1) * frame_bytes));
    frames.push_back(std::move(fr));
  }
  PreprocessedVideo out = PreprocessVideoFrames(frames, idx, fps, vcfg, icfg);
  out.total_frames = total;
  return out;
}

}  // namespace r4dx::vision
