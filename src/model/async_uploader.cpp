#include "async_uploader.h"

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>

#include "r4dx/core/error.hpp"
#include "r4dx_convert/safetensors_reader.hpp"

namespace r4dx::model {

namespace {

std::string ReadEnv(const char* name) {
  char* v = nullptr;
  size_t len = 0;
  std::string out;
  if (_dupenv_s(&v, &len, name) == 0 && v != nullptr) out = v;
  std::free(v);
  return out;
}

class DeviceGuard {
 public:
  explicit DeviceGuard(int target) {
    if (hipGetDevice(&prev_) == hipSuccess && prev_ != target) {
      if (hipSetDevice(target) == hipSuccess) restored_ = true;
    }
  }
  ~DeviceGuard() {
    if (restored_) static_cast<void>(hipSetDevice(prev_));
  }
  DeviceGuard(const DeviceGuard&) = delete;
  DeviceGuard& operator=(const DeviceGuard&) = delete;

 private:
  int prev_ = 0;
  bool restored_ = false;
};

}  // namespace

bool FastLoadEnabled() {
  const std::string v = ReadEnv("R4DX_FAST_LOAD");
  return v != "0" && v != "off" && v != "false";
}

bool LoadProfileEnabled() {
  const std::string v = ReadEnv("R4DX_LOAD_PROFILE");
  return !v.empty() && v != "0";
}

bool TpSharedReadEnabled() {
  if (!FastLoadEnabled()) return false;
  const std::string v = ReadEnv("R4DX_TP_SHARED_READ");
  return v != "0" && v != "off" && v != "false";
}

int LoadThreadCount(int default_n) {
  const std::string v = ReadEnv("R4DX_LOAD_THREADS");
  if (v.empty()) return default_n;
  try {
    const int n = std::stoi(v);
    return std::max(1, std::min(16, n));
  } catch (...) {
    return default_n;
  }
}

void ParallelReadFile(const std::wstring& path, uint64_t file_offset, uint64_t bytes, void* dst, int num_threads) {
  if (bytes == 0) return;
  const int nt = std::max(1, std::min(16, num_threads));
  if (nt == 1 || bytes < (4ull << 20)) {
    HANDLE h = r4dx_convert::SafetensorsReader::OpenSequentialHandle(path);
    try {
      r4dx_convert::SafetensorsReader::ReadAt(h, file_offset, bytes, dst);
      CloseHandle(h);
    } catch (...) {
      CloseHandle(h);
      throw;
    }
    return;
  }
  const int64_t n_parts = std::min<int64_t>(nt, static_cast<int64_t>((bytes + (1ull << 20) - 1) >> 20));
  uint8_t* out = static_cast<uint8_t*>(dst);
  std::mutex err_mu;
  std::exception_ptr first_err;
  std::vector<std::thread> threads;
  threads.reserve(static_cast<size_t>(n_parts - 1));
  const auto run_part = [&](int64_t p) {
    HANDLE h = INVALID_HANDLE_VALUE;
    try {
      const uint64_t b0 = (bytes * static_cast<uint64_t>(p)) / static_cast<uint64_t>(n_parts);
      const uint64_t b1 = (bytes * static_cast<uint64_t>(p + 1)) / static_cast<uint64_t>(n_parts);
      if (b1 > b0) {
        h = r4dx_convert::SafetensorsReader::OpenSequentialHandle(path);
        r4dx_convert::SafetensorsReader::ReadAt(h, file_offset + b0, b1 - b0, out + b0);
        CloseHandle(h);
        h = INVALID_HANDLE_VALUE;
      }
    } catch (...) {
      if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
      std::lock_guard<std::mutex> lk(err_mu);
      if (!first_err) first_err = std::current_exception();
    }
  };
  for (int64_t p = 1; p < n_parts; ++p) threads.emplace_back(run_part, p);
  run_part(0);
  for (auto& t : threads) t.join();
  if (first_err) std::rethrow_exception(first_err);
}

struct AsyncUploader::Impl {
  struct Slot {
    uint8_t* ptr = nullptr;
    hipEvent_t done = nullptr;
    bool recorded = false;
  };
  struct Worker {
    std::vector<uint8_t> scratch;
    std::unordered_map<std::wstring, HANDLE> handles;
    ~Worker() {
      for (auto& kv : handles) {
        if (kv.second != INVALID_HANDLE_VALUE) CloseHandle(kv.second);
      }
    }
    HANDLE HandleFor(const std::wstring& path) {
      auto it = handles.find(path);
      if (it != handles.end()) return it->second;
      HANDLE h = r4dx_convert::SafetensorsReader::OpenSequentialHandle(path);
      handles.emplace(path, h);
      return h;
    }
  };

  Slot slots[kSlots];
  size_t cur_slot = 0;
  size_t cur_off = 0;
  bool cur_dirty = false;

  std::vector<Worker> workers;
  Worker main_worker;  // used when count <= 1 or small synchronous reads on the owner thread

  // Thread pool state
  std::vector<std::thread> threads;
  std::mutex pool_mu;
  std::condition_variable pool_cv;
  std::condition_variable done_cv;
  bool stop = false;
  uint64_t job_epoch = 0;
  int64_t job_count = 0;
  std::atomic<int64_t> next_item{0};
  int active_workers = 0;
  const std::function<void(int, int64_t)>* job_fn = nullptr;
  std::mutex err_mu;
  std::exception_ptr job_err;

  void WorkerLoop(int wid) {
    uint64_t seen_epoch = 0;
    for (;;) {
      int64_t count = 0;
      const std::function<void(int, int64_t)>* fn = nullptr;
      {
        std::unique_lock<std::mutex> lk(pool_mu);
        pool_cv.wait(lk, [&] { return stop || job_epoch > seen_epoch; });
        if (stop) return;
        seen_epoch = job_epoch;
        count = job_count;
        fn = job_fn;
      }
      try {
        for (;;) {
          const int64_t idx = next_item.fetch_add(1, std::memory_order_relaxed);
          if (idx >= count) break;
          (*fn)(wid, idx);
        }
      } catch (...) {
        std::lock_guard<std::mutex> elk(err_mu);
        if (!job_err) job_err = std::current_exception();
      }
      {
        std::lock_guard<std::mutex> lk(pool_mu);
        if (--active_workers == 0) done_cv.notify_one();
      }
    }
  }
};

AsyncUploader::AsyncUploader(int num_threads) : impl_(std::make_unique<Impl>()) {
  R4DX_HIP_CHECK(hipGetDevice(&device_));
  R4DX_HIP_CHECK(hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking));
  for (size_t i = 0; i < kSlots; ++i) {
    void* p = nullptr;
    R4DX_HIP_CHECK(hipHostMalloc(&p, kSlotBytes, hipHostMallocDefault));
    impl_->slots[i].ptr = static_cast<uint8_t*>(p);
    R4DX_HIP_CHECK(hipEventCreateWithFlags(&impl_->slots[i].done, hipEventDisableTiming));
  }
  num_workers_ = std::max(1, std::min(16, num_threads));
  impl_->workers = std::vector<Impl::Worker>(static_cast<size_t>(num_workers_));
  impl_->threads.reserve(static_cast<size_t>(num_workers_));
  for (int w = 0; w < num_workers_; ++w) {
    impl_->threads.emplace_back([this, w] { impl_->WorkerLoop(w); });
  }
}

AsyncUploader::~AsyncUploader() {
  {
    std::lock_guard<std::mutex> lk(impl_->pool_mu);
    impl_->stop = true;
  }
  impl_->pool_cv.notify_all();
  for (auto& t : impl_->threads) {
    if (t.joinable()) t.join();
  }
  DeviceGuard dev(device_);
  if (stream_ != nullptr) static_cast<void>(hipStreamSynchronize(stream_));
  for (size_t i = 0; i < kSlots; ++i) {
    if (impl_->slots[i].done != nullptr) static_cast<void>(hipEventDestroy(impl_->slots[i].done));
    if (impl_->slots[i].ptr != nullptr) static_cast<void>(hipHostFree(impl_->slots[i].ptr));
  }
  if (stream_ != nullptr) static_cast<void>(hipStreamDestroy(stream_));
}

std::vector<uint8_t>& AsyncUploader::WorkerScratch(int worker_id) {
  return impl_->workers[static_cast<size_t>(worker_id)].scratch;
}

void AsyncUploader::ReadFileWorker(int worker_id, const std::wstring& path, uint64_t file_offset, uint64_t bytes,
                                   void* dst) {
  if (bytes == 0) return;
  HANDLE h = impl_->workers[static_cast<size_t>(worker_id)].HandleFor(path);
  r4dx_convert::SafetensorsReader::ReadAt(h, file_offset, bytes, dst);
}

void AsyncUploader::ParallelFor(int64_t count, const std::function<void(int worker_id, int64_t index)>& fn) {
  if (count <= 0) return;
  if (count == 1 || num_workers_ <= 1) {
    for (int64_t i = 0; i < count; ++i) fn(0, i);
    return;
  }
  impl_->next_item.store(0, std::memory_order_relaxed);
  impl_->job_err = nullptr;
  {
    std::lock_guard<std::mutex> lk(impl_->pool_mu);
    impl_->job_count = count;
    impl_->job_fn = &fn;
    impl_->active_workers = num_workers_;
    ++impl_->job_epoch;
  }
  impl_->pool_cv.notify_all();
  {
    std::unique_lock<std::mutex> lk(impl_->pool_mu);
    impl_->done_cv.wait(lk, [&] { return impl_->active_workers == 0; });
  }
  if (impl_->job_err) std::rethrow_exception(impl_->job_err);
}

uint8_t* AsyncUploader::ReserveBump(size_t bytes) {
  size_t aligned = (impl_->cur_off + 255) & ~size_t{255};
  if (aligned + bytes > kSlotBytes) {
    Impl::Slot& cur = impl_->slots[impl_->cur_slot];
    if (impl_->cur_dirty) {
      R4DX_HIP_CHECK(hipEventRecord(cur.done, stream_));
      cur.recorded = true;
      impl_->cur_dirty = false;
    }
    impl_->cur_slot = (impl_->cur_slot + 1) % kSlots;
    Impl::Slot& nxt = impl_->slots[impl_->cur_slot];
    if (nxt.recorded) {
      R4DX_HIP_CHECK(hipEventSynchronize(nxt.done));
      nxt.recorded = false;
    }
    aligned = 0;
  }
  uint8_t* ptr = impl_->slots[impl_->cur_slot].ptr + aligned;
  impl_->cur_off = aligned + bytes;
  impl_->cur_dirty = true;
  return ptr;
}

int AsyncUploader::AcquireFullSlot(uint8_t** ptr_out, size_t* cap_out) {
  Impl::Slot& cur = impl_->slots[impl_->cur_slot];
  if (impl_->cur_dirty) {
    R4DX_HIP_CHECK(hipEventRecord(cur.done, stream_));
    cur.recorded = true;
    impl_->cur_dirty = false;
  }
  impl_->cur_slot = (impl_->cur_slot + 1) % kSlots;
  Impl::Slot& nxt = impl_->slots[impl_->cur_slot];
  if (nxt.recorded) {
    R4DX_HIP_CHECK(hipEventSynchronize(nxt.done));
    nxt.recorded = false;
  }
  impl_->cur_off = 0;
  *ptr_out = nxt.ptr;
  *cap_out = kSlotBytes;
  return static_cast<int>(impl_->cur_slot);
}

void AsyncUploader::CommitFullSlot(int slot) {
  Impl::Slot& s = impl_->slots[static_cast<size_t>(slot)];
  R4DX_HIP_CHECK(hipEventRecord(s.done, stream_));
  s.recorded = true;
  impl_->cur_dirty = false;
  impl_->cur_off = kSlotBytes;
}

void AsyncUploader::UploadFromFile(const std::wstring& path, uint64_t file_offset, uint64_t bytes, void* dst_dev) {
  if (bytes == 0) return;
  if (bytes <= kSlotBytes) {
    uint8_t* host = ReserveBump(static_cast<size_t>(bytes));
    if (bytes >= (4ull << 20) && num_workers_ > 1) {
      const int64_t n_chunks = std::min<int64_t>(num_workers_, static_cast<int64_t>((bytes + (1ull << 20) - 1) >> 20));
      ParallelFor(n_chunks, [&](int wid, int64_t c) {
        const uint64_t b0 = (bytes * static_cast<uint64_t>(c)) / static_cast<uint64_t>(n_chunks);
        const uint64_t b1 = (bytes * static_cast<uint64_t>(c + 1)) / static_cast<uint64_t>(n_chunks);
        ReadFileWorker(wid, path, file_offset + b0, b1 - b0, host + b0);
      });
    } else {
      HANDLE h = impl_->main_worker.HandleFor(path);
      r4dx_convert::SafetensorsReader::ReadAt(h, file_offset, bytes, host);
    }
    R4DX_HIP_CHECK(hipMemcpyAsync(dst_dev, host, static_cast<size_t>(bytes), hipMemcpyHostToDevice, stream_));
    return;
  }
  uint64_t done = 0;
  while (done < bytes) {
    const uint64_t chunk = std::min<uint64_t>(kSlotBytes, bytes - done);
    uint8_t* slot_ptr = nullptr;
    size_t cap = 0;
    const int slot = AcquireFullSlot(&slot_ptr, &cap);
    const int64_t n_parts = std::min<int64_t>(num_workers_, static_cast<int64_t>((chunk + (1ull << 20) - 1) >> 20));
    ParallelFor(n_parts, [&](int wid, int64_t p) {
      const uint64_t b0 = (chunk * static_cast<uint64_t>(p)) / static_cast<uint64_t>(n_parts);
      const uint64_t b1 = (chunk * static_cast<uint64_t>(p + 1)) / static_cast<uint64_t>(n_parts);
      ReadFileWorker(wid, path, file_offset + done + b0, b1 - b0, slot_ptr + b0);
    });
    R4DX_HIP_CHECK(hipMemcpyAsync(static_cast<char*>(dst_dev) + done, slot_ptr, static_cast<size_t>(chunk),
                                  hipMemcpyHostToDevice, stream_));
    CommitFullSlot(slot);
    done += chunk;
  }
}

void AsyncUploader::UploadFromHost(const void* src_host, uint64_t bytes, void* dst_dev) {
  if (bytes == 0) return;
  const uint8_t* src = static_cast<const uint8_t*>(src_host);
  if (bytes <= kSlotBytes) {
    uint8_t* host = ReserveBump(static_cast<size_t>(bytes));
    std::memcpy(host, src, static_cast<size_t>(bytes));
    R4DX_HIP_CHECK(hipMemcpyAsync(dst_dev, host, static_cast<size_t>(bytes), hipMemcpyHostToDevice, stream_));
    return;
  }
  uint64_t done = 0;
  while (done < bytes) {
    const uint64_t chunk = std::min<uint64_t>(kSlotBytes, bytes - done);
    uint8_t* slot_ptr = nullptr;
    size_t cap = 0;
    const int slot = AcquireFullSlot(&slot_ptr, &cap);
    std::memcpy(slot_ptr, src + done, static_cast<size_t>(chunk));
    R4DX_HIP_CHECK(hipMemcpyAsync(static_cast<char*>(dst_dev) + done, slot_ptr, static_cast<size_t>(chunk),
                                  hipMemcpyHostToDevice, stream_));
    CommitFullSlot(slot);
    done += chunk;
  }
}

void AsyncUploader::Sync() {
  if (stream_ != nullptr) R4DX_HIP_CHECK(hipStreamSynchronize(stream_));
  impl_->cur_off = 0;
  impl_->cur_dirty = false;
  for (size_t i = 0; i < kSlots; ++i) impl_->slots[i].recorded = false;
}

namespace {
thread_local std::unique_ptr<AsyncUploader> t_uploader;
}  // namespace

AsyncUploadScope::AsyncUploadScope(int num_threads) {
  if (t_uploader || !FastLoadEnabled()) return;
  const int nt = num_threads > 0 ? LoadThreadCount(num_threads) : LoadThreadCount(6);
  t_uploader = std::make_unique<AsyncUploader>(nt);
  owner_ = true;
}

AsyncUploadScope::~AsyncUploadScope() {
  if (!owner_) return;
  try {
    t_uploader->Sync();
  } catch (...) {
  }
  t_uploader.reset();
}

AsyncUploader* AsyncUploadScope::Current() { return t_uploader.get(); }

struct TpExpertBatchShare::Impl {
  std::vector<uint8_t> buf[2];
  std::mutex mu;
  std::condition_variable cv;
  uint64_t published = 0;
  uint64_t consumed = 0;
  bool failed = false;
};

TpExpertBatchShare::TpExpertBatchShare() : impl_(std::make_unique<Impl>()) {}
TpExpertBatchShare::~TpExpertBatchShare() = default;

void TpExpertBatchShare::Fail() noexcept {
  {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->failed = true;
  }
  impl_->cv.notify_all();
}

const uint8_t* TpExpertBatchShare::LeaderReadAndPublish(uint64_t seq, AsyncUploader& uploader,
                                                        const std::wstring& path, uint64_t file_offset,
                                                        uint64_t bytes) {
  {
    std::unique_lock<std::mutex> lk(impl_->mu);
    impl_->cv.wait(lk, [&] { return impl_->failed || seq <= 2 || impl_->consumed >= seq - 2; });
    if (impl_->failed) throw std::runtime_error("TpExpertBatchShare: peer rank failed during load");
  }
  std::vector<uint8_t>& dst = impl_->buf[seq & 1];
  if (dst.size() < bytes) dst.resize(static_cast<size_t>(bytes));
  try {
    if (bytes >= (4ull << 20) && uploader.NumWorkers() > 1) {
      const int64_t n_parts =
          std::min<int64_t>(uploader.NumWorkers(), static_cast<int64_t>((bytes + (1ull << 20) - 1) >> 20));
      uploader.ParallelFor(n_parts, [&](int wid, int64_t p) {
        const uint64_t b0 = (bytes * static_cast<uint64_t>(p)) / static_cast<uint64_t>(n_parts);
        const uint64_t b1 = (bytes * static_cast<uint64_t>(p + 1)) / static_cast<uint64_t>(n_parts);
        uploader.ReadFileWorker(wid, path, file_offset + b0, b1 - b0, dst.data() + b0);
      });
    } else {
      uploader.ParallelFor(1, [&](int wid, int64_t) {
        uploader.ReadFileWorker(wid, path, file_offset, bytes, dst.data());
      });
    }
  } catch (...) {
    Fail();
    throw;
  }
  {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->published = std::max(impl_->published, seq);
  }
  impl_->cv.notify_all();
  return dst.data();
}

const uint8_t* TpExpertBatchShare::FollowerWait(uint64_t seq) {
  std::unique_lock<std::mutex> lk(impl_->mu);
  impl_->cv.wait(lk, [&] { return impl_->failed || impl_->published >= seq; });
  if (impl_->failed) throw std::runtime_error("TpExpertBatchShare: leader rank failed during load");
  return impl_->buf[seq & 1].data();
}

void TpExpertBatchShare::FollowerConsumed(uint64_t seq) {
  {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->consumed = std::max(impl_->consumed, seq);
  }
  impl_->cv.notify_all();
}

}  // namespace r4dx::model
