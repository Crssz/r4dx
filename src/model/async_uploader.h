// AsyncUploader / AsyncUploadScope: parallel sequential-file reads into a ring of pinned host
// buffers, overlapped with asynchronous hipMemcpyAsync onto the current HIP device.
#pragma once

#include <hip/hip_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace r4dx::model {

bool FastLoadEnabled();
bool LoadProfileEnabled();
bool TpSharedReadEnabled();
int LoadThreadCount(int default_n = 6);

// Parallel sequential-scan ReadFile straight into a host destination buffer (e.g. PinnedBuffer for embeddings).
void ParallelReadFile(const std::wstring& path, uint64_t file_offset, uint64_t bytes, void* dst, int num_threads = 8);

class AsyncUploader;

// Shares raw contiguous expert batches between TP=2 ranks so the file is read ONCE from disk instead of twice.
// Rank 0 (leader) reads into ping-pong host buffers; rank 1 (follower) waits, gathers its slice, and signals consumed.
class TpExpertBatchShare {
 public:
  TpExpertBatchShare();
  ~TpExpertBatchShare();
  TpExpertBatchShare(const TpExpertBatchShare&) = delete;
  TpExpertBatchShare& operator=(const TpExpertBatchShare&) = delete;

  const uint8_t* LeaderReadAndPublish(uint64_t seq, AsyncUploader& uploader, const std::wstring& path,
                                      uint64_t file_offset, uint64_t bytes);
  const uint8_t* FollowerWait(uint64_t seq);
  void FollowerConsumed(uint64_t seq);
  void Fail() noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

class AsyncUploader {
 public:
  static constexpr size_t kSlots = 4;
  static constexpr size_t kSlotBytes = 32ull << 20;  // 32 MiB pinned staging per ring slot

  explicit AsyncUploader(int num_threads = 6);
  ~AsyncUploader();
  AsyncUploader(const AsyncUploader&) = delete;
  AsyncUploader& operator=(const AsyncUploader&) = delete;

  int Device() const { return device_; }
  hipStream_t Stream() const { return stream_; }
  int NumWorkers() const { return num_workers_; }

  // Worker-private scratch buffer and cached sequential file read (only call from inside ParallelFor).
  std::vector<uint8_t>& WorkerScratch(int worker_id);
  void ReadFileWorker(int worker_id, const std::wstring& path, uint64_t file_offset, uint64_t bytes, void* dst);

  // Executes fn(worker_id, i) for i in [0, count) across the worker pool; rethrows first exception.
  void ParallelFor(int64_t count, const std::function<void(int worker_id, int64_t index)>& fn);

  // Streams bytes from file[file_offset, file_offset + bytes) -> pinned ring -> hipMemcpyAsync(dst_dev).
  void UploadFromFile(const std::wstring& path, uint64_t file_offset, uint64_t bytes, void* dst_dev);
  // Streams bytes from host memory -> pinned ring -> hipMemcpyAsync(dst_dev).
  void UploadFromHost(const void* src_host, uint64_t bytes, void* dst_dev);

  // Full-slot ring API for batched expert streaming.
  int AcquireFullSlot(uint8_t** ptr_out, size_t* cap_out);
  void CommitFullSlot(int slot);

  // Synchronizes stream_ and resets ring slot state.
  void Sync();

 private:
  uint8_t* ReserveBump(size_t bytes);

  struct Impl;
  std::unique_ptr<Impl> impl_;
  int device_ = 0;
  hipStream_t stream_ = nullptr;
  int num_workers_ = 1;
};

// Thread-local RAII scope owning an AsyncUploader for the calling thread's current HIP device.
// Nested scopes on the same thread are no-ops. Disabled when R4DX_FAST_LOAD=0.
class AsyncUploadScope {
 public:
  explicit AsyncUploadScope(int num_threads = 0);
  ~AsyncUploadScope();
  AsyncUploadScope(const AsyncUploadScope&) = delete;
  AsyncUploadScope& operator=(const AsyncUploadScope&) = delete;

  static AsyncUploader* Current();

 private:
  bool owner_ = false;
};

}  // namespace r4dx::model
