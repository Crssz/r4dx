// NgramReader: overlapped unbuffered sector reads of the n-gram sidecar. See ngram_reader.h.
#include "r4dx/model/qwen4moe/ngram_reader.h"

#ifdef _WIN32
#include <windows.h>
#else
#include <cerrno>
#include <cstdlib>
#include <fcntl.h>
#include <unistd.h>
#ifdef R4DX_HAS_IO_URING
#include <liburing.h>
#include <sys/eventfd.h>
#endif
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <unordered_map>
#include <vector>

namespace r4dx::model::qwen4moe {

namespace {

constexpr uint64_t kSector = 4096;
#ifdef _WIN32
constexpr ULONG_PTR kKeyPump = 1;
constexpr ULONG_PTR kKeyShutdown = 2;
#endif
constexpr size_t kMaxQueueDepth = 4096;

using Clock = std::chrono::steady_clock;

#ifdef _WIN32
std::string WinError(DWORD err) {
  return "Windows error " + std::to_string(static_cast<unsigned long>(err)) + " (" +
         std::system_category().message(static_cast<int>(err)) + ")";
}
#else
std::string PosixError(int err) {
  return "errno " + std::to_string(err) + " (" + std::strerror(err) + ")";
}
#endif

}  // namespace

struct NgramReader::Impl {
  // One copy of `len` bytes: sector bytes [src_off, src_off + len) -> row `row` bytes [dst_off, dst_off + len).
  struct Piece {
    uint32_t row;
    uint16_t src_off;
    uint16_t len;
    uint16_t dst_off;
  };
  // One 4 KiB sector read and the pieces it serves (indices into Batch::pieces).
  struct Unit {
    uint64_t sector;
    uint32_t piece_begin;
    uint32_t piece_end;
    uint32_t need;  // bytes of the sector the pieces use (the last sector of a file is only partly present)
  };
  struct Batch {
    Handle id = 0;
    uint8_t* dst = nullptr;
    size_t rows = 0;
    std::vector<Piece> pieces;
    std::vector<Unit> units;
    // guarded by Impl::mu
    size_t next = 0;  // next unit to issue
    size_t outstanding = 0;
    bool failed = false;
    bool done = false;
    std::string error;
    Clock::time_point start, end;
    std::atomic<int64_t> copy_ns{0};
  };
#ifdef _WIN32
  struct Slot {
    OVERLAPPED ov;  // first member: the completion port hands back &ov
    uint8_t* buf = nullptr;
    std::shared_ptr<Batch> batch;
    size_t unit = 0;
  };
#elif defined(R4DX_HAS_IO_URING)
  struct Slot {
    uint8_t* buf = nullptr;
    std::shared_ptr<Batch> batch;
    size_t unit = 0;
    size_t read_offset = 0;
  };
#endif

  Impl(const NgramSidecar& sc, const Options& opt) : path(sc.path()), header(sc.header()), file_bytes(sc.file_bytes()), options(opt) {
    if (options.queue_depth == 0 || options.queue_depth > kMaxQueueDepth)
      throw std::runtime_error("ngram reader: queue_depth " + std::to_string(options.queue_depth) + " is outside [1, " +
                               std::to_string(kMaxQueueDepth) + "]");
    if (options.completion_threads == 0 || options.completion_threads > 64)
      throw std::runtime_error("ngram reader: completion_threads " + std::to_string(options.completion_threads) + " is outside [1, 64]");
    OpenFile();
    try {
#ifdef _WIN32
      port = CreateIoCompletionPort(file, nullptr, 0, 0);
      if (!port) throw std::runtime_error("ngram reader: CreateIoCompletionPort failed for " + path.string() + ": " + WinError(GetLastError()));
      slot_mem = static_cast<uint8_t*>(VirtualAlloc(nullptr, options.queue_depth * kSector, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
      if (!slot_mem) throw std::runtime_error("ngram reader: VirtualAlloc of the bounce buffers failed: " + WinError(GetLastError()));
      slots.resize(options.queue_depth);
      for (size_t i = 0; i < slots.size(); ++i) {
        std::memset(&slots[i].ov, 0, sizeof(OVERLAPPED));
        slots[i].buf = slot_mem + i * kSector;
        free_slots.push_back(&slots[i]);
      }
      for (size_t i = 0; i < options.completion_threads; ++i) workers.emplace_back([this] { WorkerLoop(); });
#elif defined(R4DX_HAS_IO_URING)
      wake_fd = ::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
      if (wake_fd < 0) throw std::runtime_error("ngram reader: eventfd failed: " + PosixError(errno));
      unsigned entries = 16;
      const size_t min_entries = options.queue_depth * 2 + 8;
      while (entries < min_entries) entries *= 2;
      const int rc = ::io_uring_queue_init(entries, &ring, 0);
      if (rc < 0) throw std::runtime_error("ngram reader: io_uring_queue_init failed: " + PosixError(-rc));
      ring_init = true;
      void* mem = nullptr;
      if (::posix_memalign(&mem, kSector, options.queue_depth * kSector) != 0 || !mem) {
        throw std::runtime_error("ngram reader: posix_memalign of the bounce buffers failed");
      }
      slot_mem = static_cast<uint8_t*>(mem);
      slots.resize(options.queue_depth);
      for (size_t i = 0; i < slots.size(); ++i) {
        slots[i].buf = slot_mem + i * kSector;
        free_slots.push_back(&slots[i]);
      }
      workers.emplace_back([this] { IoUringLoop(); });
#else
      void* mem = nullptr;
      const size_t n_bufs = std::min<size_t>(std::max<size_t>(options.queue_depth, options.completion_threads), 64);
      if (::posix_memalign(&mem, kSector, n_bufs * kSector) != 0 || !mem) {
        throw std::runtime_error("ngram reader: posix_memalign of the bounce buffers failed");
      }
      slot_mem = static_cast<uint8_t*>(mem);
      for (size_t i = 0; i < n_bufs; ++i) {
        workers.emplace_back([this, buf = slot_mem + i * kSector] { WorkerLoop(buf); });
      }
#endif
    } catch (...) {
      Shutdown();
      throw;
    }
  }

  ~Impl() { Shutdown(); }

  void OpenFile() {
#ifdef _WIN32
    const DWORD base = FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS;
    if (options.unbuffered) {
      file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, base | FILE_FLAG_NO_BUFFERING, nullptr);
      if (file != INVALID_HANDLE_VALUE) {
        is_unbuffered = true;
        return;
      }
      const DWORD err = GetLastError();
      std::fprintf(stderr,
                   "[r4dx::model::qwen4moe::NgramReader] WARNING: unbuffered open of %s failed (%s); falling back to buffered "
                   "reads through the OS file cache\n",
                   path.string().c_str(), WinError(err).c_str());
    }
    file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, base, nullptr);
    if (file == INVALID_HANDLE_VALUE)
      throw std::runtime_error("ngram reader: cannot open " + path.string() + ": " + WinError(GetLastError()));
    is_unbuffered = false;
#else
    if (options.unbuffered) {
      fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
      if (fd >= 0) {
        is_unbuffered = true;
        return;
      }
      const int err = errno;
      std::fprintf(stderr,
                   "[r4dx::model::qwen4moe::NgramReader] WARNING: unbuffered open of %s failed (%s); falling back to buffered "
                   "reads through the OS file cache\n",
                   path.c_str(), PosixError(err).c_str());
    }
    fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0)
      throw std::runtime_error("ngram reader: cannot open " + path.string() + ": " + PosixError(errno));
    is_unbuffered = false;
#endif
  }

  // Aborts the unfinished batches, waits for the reads in flight, stops the threads, releases everything.
  void Shutdown() {
    {
      std::unique_lock<std::mutex> lk(mu);
      shutting_down = true;
      for (auto& b : active) {
        b->next = b->units.size();
        if (!b->failed) {
          b->failed = true;
          b->error = "ngram reader destroyed with the batch unfinished";
        }
      }
      active.clear();
      cv.wait(lk, [&] { return in_flight == 0; });
    }
#ifdef _WIN32
    for (size_t i = 0; i < workers.size(); ++i) PostQueuedCompletionStatus(port, 0, kKeyShutdown, nullptr);
    for (auto& t : workers)
      if (t.joinable()) t.join();
    workers.clear();
    if (slot_mem) VirtualFree(slot_mem, 0, MEM_RELEASE);
    slot_mem = nullptr;
    if (port) CloseHandle(port);
    port = nullptr;
    if (file != INVALID_HANDLE_VALUE) CloseHandle(file);
    file = INVALID_HANDLE_VALUE;
#elif defined(R4DX_HAS_IO_URING)
    if (wake_fd >= 0) {
      const uint64_t one = 1;
      const ssize_t wr = ::write(wake_fd, &one, sizeof(one));
      (void)wr;
    }
    for (auto& t : workers)
      if (t.joinable()) t.join();
    workers.clear();
    if (ring_init) {
      ::io_uring_queue_exit(&ring);
      ring_init = false;
    }
    if (wake_fd >= 0) {
      ::close(wake_fd);
      wake_fd = -1;
    }
    std::free(slot_mem);
    slot_mem = nullptr;
    if (fd >= 0) {
      ::close(fd);
      fd = -1;
    }
#else
    work_cv.notify_all();
    for (auto& t : workers)
      if (t.joinable()) t.join();
    workers.clear();
    std::free(slot_mem);
    slot_mem = nullptr;
    if (fd >= 0) ::close(fd);
    fd = -1;
#endif
  }

#ifdef _WIN32
  // ---- slot accounting (mu held) ------------------------------------------------------------------------
  void FinishUnitLocked(Slot* s, const std::string* error) {
    Batch& b = *s->batch;
    if (error) {
      if (!b.failed) {
        b.failed = true;
        b.error = *error;
      }
      b.next = b.units.size();  // nothing further is issued for a failed batch
    }
    --b.outstanding;
    --in_flight;
    bool finished_now = false;
    if (b.outstanding == 0 && b.next >= b.units.size() && !b.done) {
      b.done = true;
      b.end = Clock::now();
      finished_now = true;
    }
    s->batch.reset();
    free_slots.push_back(s);
    // Waiters care about a finished batch, Shutdown about the last read in flight.
    if (finished_now || (shutting_down && in_flight == 0)) cv.notify_all();
  }

  // Issues reads while there is a free slot and an unissued sector (mu held).
  void PumpLocked() {
    while (!free_slots.empty() && !active.empty()) {
      std::shared_ptr<Batch> b = active.front();
      if (b->next >= b->units.size()) {
        active.pop_front();
        continue;
      }
      Slot* s = free_slots.back();
      free_slots.pop_back();
      const size_t unit = b->next++;
      s->batch = b;
      s->unit = unit;
      ++b->outstanding;
      ++in_flight;
      const uint64_t offset = b->units[unit].sector * kSector;
      std::memset(&s->ov, 0, sizeof(OVERLAPPED));
      s->ov.Offset = static_cast<DWORD>(offset & 0xFFFFFFFFu);
      s->ov.OffsetHigh = static_cast<DWORD>(offset >> 32);
      if (!ReadFile(file, s->buf, static_cast<DWORD>(kSector), nullptr, &s->ov)) {
        const DWORD err = GetLastError();
        if (err != ERROR_IO_PENDING) {
          // Refused at submission: no completion packet will follow.
          const std::string msg = ReadError(offset, err, 0, 0);
          FinishUnitLocked(s, &msg);
        }
      }
    }
  }

  std::string ReadError(uint64_t offset, DWORD err, DWORD got, uint32_t need) const {
    const std::string where = "ngram sidecar " + path.string() + ": read at file offset " + std::to_string(offset);
    if (err == ERROR_HANDLE_EOF)
      return where + " is at/after the end of the file (" + std::to_string(file_bytes) + " bytes): short read";
    if (err != 0) return where + " failed: " + WinError(err);
    return where + ": short read, got " + std::to_string(got) + " bytes, need " + std::to_string(need) + " (file is " +
           std::to_string(file_bytes) + " bytes)";
  }

  void WorkerLoop() {
    for (;;) {
      DWORD bytes = 0;
      ULONG_PTR key = 0;
      OVERLAPPED* pov = nullptr;
      const BOOL ok = GetQueuedCompletionStatus(port, &bytes, &key, &pov, INFINITE);
      if (!pov) {
        if (!ok || key == kKeyShutdown) return;
        if (key == kKeyPump) {
          std::lock_guard<std::mutex> lk(mu);
          PumpLocked();
        }
        continue;
      }
      const DWORD err = ok ? 0 : GetLastError();
      Slot* s = reinterpret_cast<Slot*>(pov);
      Batch& b = *s->batch;
      const Unit& u = b.units[s->unit];
      std::string error;
      if (err != 0 || bytes < u.need) error = ReadError(u.sector * kSector, err, bytes, u.need);
      if (error.empty()) {
        const auto t0 = Clock::now();
        for (uint32_t i = u.piece_begin; i < u.piece_end; ++i) {
          const Piece& p = b.pieces[i];
          std::memcpy(b.dst + static_cast<size_t>(p.row) * header.row_bytes + p.dst_off, s->buf + p.src_off, p.len);
        }
        b.copy_ns.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t0).count(), std::memory_order_relaxed);
      }
      std::lock_guard<std::mutex> lk(mu);
      FinishUnitLocked(s, error.empty() ? nullptr : &error);
      PumpLocked();
    }
  }
#elif defined(R4DX_HAS_IO_URING)
  std::string PosixReadError(uint64_t offset, int err, size_t got, uint32_t need) const {
    const std::string where = "ngram sidecar " + path.string() + ": read at file offset " + std::to_string(offset);
    if (err != 0) return where + " failed: " + PosixError(err);
    return where + ": short read, got " + std::to_string(got) + " bytes, need " + std::to_string(need) + " (file is " +
           std::to_string(file_bytes) + " bytes)";
  }

  void FinishUnitLocked(Slot* s, const std::string* error) {
    Batch& b = *s->batch;
    if (error) {
      if (!b.failed) {
        b.failed = true;
        b.error = *error;
      }
      b.next = b.units.size();
    }
    --b.outstanding;
    --in_flight;
    bool finished_now = false;
    if (b.outstanding == 0 && b.next >= b.units.size() && !b.done) {
      b.done = true;
      b.end = Clock::now();
      finished_now = true;
    }
    s->batch.reset();
    free_slots.push_back(s);
    if (finished_now || (shutting_down && in_flight == 0)) cv.notify_all();
  }

  void SubmitSlotSqe(Slot* s, uint64_t offset, size_t read_off) {
    struct io_uring_sqe* sqe = ::io_uring_get_sqe(&ring);
    if (!sqe) {
      ::io_uring_submit(&ring);
      sqe = ::io_uring_get_sqe(&ring);
    }
    ::io_uring_prep_read(sqe, fd, s->buf + read_off, static_cast<unsigned>(kSector - read_off),
                         static_cast<uint64_t>(offset + read_off));
    ::io_uring_sqe_set_data(sqe, s);
  }

  void IoUringLoop() {
    bool wake_armed = false;
    std::vector<Slot*> requeues;
    for (;;) {
      bool should_exit = false;
      bool need_submit = false;
      for (Slot* s : requeues) {
        const uint64_t offset = s->batch->units[s->unit].sector * kSector;
        SubmitSlotSqe(s, offset, s->read_offset);
        need_submit = true;
      }
      requeues.clear();
      {
        std::lock_guard<std::mutex> lk(mu);
        while (!free_slots.empty() && !active.empty()) {
          std::shared_ptr<Batch> b = active.front();
          if (b->next >= b->units.size()) {
            active.pop_front();
            continue;
          }
          Slot* s = free_slots.back();
          free_slots.pop_back();
          const size_t unit = b->next++;
          s->batch = b;
          s->unit = unit;
          s->read_offset = 0;
          ++b->outstanding;
          ++in_flight;
          const uint64_t offset = b->units[unit].sector * kSector;
          SubmitSlotSqe(s, offset, 0);
          need_submit = true;
        }
        should_exit = shutting_down && in_flight == 0;
      }
      if (should_exit) {
        if (need_submit) ::io_uring_submit(&ring);
        return;
      }
      if (!wake_armed) {
        struct io_uring_sqe* sqe = ::io_uring_get_sqe(&ring);
        if (!sqe) {
          ::io_uring_submit(&ring);
          sqe = ::io_uring_get_sqe(&ring);
        }
        ::io_uring_prep_read(sqe, wake_fd, &wake_buf, sizeof(wake_buf), 0);
        ::io_uring_sqe_set_data(sqe, &wake_buf);
        wake_armed = true;
        need_submit = true;
      }
      if (need_submit) ::io_uring_submit(&ring);

      struct io_uring_cqe* cqe = nullptr;
      const int wrc = ::io_uring_wait_cqe(&ring, &cqe);
      if (wrc == -EINTR) continue;
      if (wrc < 0) {
        std::lock_guard<std::mutex> lk(mu);
        const std::string err = "ngram reader: io_uring_wait_cqe failed: " + PosixError(-wrc);
        for (auto& kv : batches) {
          if (!kv.second->done) {
            kv.second->failed = true;
            kv.second->error = err;
            kv.second->done = true;
            kv.second->end = Clock::now();
          }
        }
        cv.notify_all();
        return;
      }

      unsigned head = 0;
      unsigned count = 0;
      io_uring_for_each_cqe(&ring, head, cqe) {
        ++count;
        void* const data = ::io_uring_cqe_get_data(cqe);
        if (data == &wake_buf) {
          wake_armed = false;
          continue;
        }
        Slot* s = static_cast<Slot*>(data);
        Batch& b = *s->batch;
        const Unit& u = b.units[s->unit];
        const int res = cqe->res;
        if (res == -EAGAIN || res == -EINTR) {
          requeues.push_back(s);
          continue;
        }
        if (res > 0) s->read_offset += static_cast<size_t>(res);
        if (res > 0 && s->read_offset < u.need) {
          requeues.push_back(s);
          continue;
        }
        std::string error;
        if (res < 0 || s->read_offset < u.need) {
          error = PosixReadError(u.sector * kSector, res < 0 ? -res : 0, s->read_offset, u.need);
        } else {
          const auto t0 = Clock::now();
          for (uint32_t i = u.piece_begin; i < u.piece_end; ++i) {
            const Piece& p = b.pieces[i];
            std::memcpy(b.dst + static_cast<size_t>(p.row) * header.row_bytes + p.dst_off, s->buf + p.src_off, p.len);
          }
          b.copy_ns.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t0).count(),
                              std::memory_order_relaxed);
        }
        std::lock_guard<std::mutex> lk(mu);
        FinishUnitLocked(s, error.empty() ? nullptr : &error);
      }
      ::io_uring_cq_advance(&ring, count);
    }
  }
#else
  std::string PosixReadError(uint64_t offset, int err, size_t got, uint32_t need) const {
    const std::string where = "ngram sidecar " + path.string() + ": read at file offset " + std::to_string(offset);
    if (err != 0) return where + " failed: " + PosixError(err);
    return where + ": short read, got " + std::to_string(got) + " bytes, need " + std::to_string(need) + " (file is " +
           std::to_string(file_bytes) + " bytes)";
  }

  void WorkerLoop(uint8_t* buf) {
    for (;;) {
      std::shared_ptr<Batch> b;
      size_t unit = 0;
      {
        std::unique_lock<std::mutex> lk(mu);
        for (;;) {
          while (!active.empty() && active.front()->next >= active.front()->units.size()) {
            active.pop_front();
          }
          if (shutting_down) return;
          if (!active.empty()) {
            b = active.front();
            unit = b->next++;
            ++b->outstanding;
            ++in_flight;
            if (b->next >= b->units.size()) active.pop_front();
            break;
          }
          work_cv.wait(lk);
        }
      }

      const Unit& u = b->units[unit];
      const uint64_t offset = u.sector * kSector;
      size_t got_total = 0;
      int read_err = 0;
      while (got_total < u.need) {
        const ssize_t n = ::pread(fd, buf + got_total, kSector - got_total, static_cast<off_t>(offset + got_total));
        if (n < 0) {
          if (errno == EINTR) continue;
          read_err = errno;
          break;
        }
        if (n == 0) break;
        got_total += static_cast<size_t>(n);
      }

      std::string error;
      if (read_err != 0 || got_total < u.need) {
        error = PosixReadError(offset, read_err, got_total, u.need);
      } else {
        const auto t0 = Clock::now();
        for (uint32_t i = u.piece_begin; i < u.piece_end; ++i) {
          const Piece& p = b->pieces[i];
          std::memcpy(b->dst + static_cast<size_t>(p.row) * header.row_bytes + p.dst_off, buf + p.src_off, p.len);
        }
        b->copy_ns.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t0).count(),
                             std::memory_order_relaxed);
      }

      {
        std::lock_guard<std::mutex> lk(mu);
        if (!error.empty()) {
          if (!b->failed) {
            b->failed = true;
            b->error = error;
          }
          b->next = b->units.size();
        }
        --b->outstanding;
        --in_flight;
        bool finished_now = false;
        if (b->outstanding == 0 && b->next >= b->units.size() && !b->done) {
          b->done = true;
          b->end = Clock::now();
          finished_now = true;
        }
        if (finished_now || (shutting_down && in_flight == 0)) cv.notify_all();
      }
    }
  }
#endif

  Handle Submit(const int64_t* row_ids, size_t n_rows, void* dst) {
    if (n_rows > UINT32_MAX) throw std::runtime_error("ngram reader: batch of " + std::to_string(n_rows) + " rows is too large");
    if (n_rows != 0 && (!row_ids || !dst)) throw std::runtime_error("ngram reader: null row id or destination pointer");
    const uint64_t kRow = header.row_bytes;

    struct Tagged {
      uint64_t sector;
      Piece piece;
    };
    std::vector<Tagged> tagged;
    tagged.reserve(n_rows * 2);
    for (size_t i = 0; i < n_rows; ++i) {
      const int64_t id = row_ids[i];
      if (id < 0 || static_cast<uint64_t>(id) >= header.rows)
        throw std::runtime_error("ngram reader: row id " + std::to_string(id) + " (batch row " + std::to_string(i) + ") is outside [0, " +
                                 std::to_string(header.rows) + ")");
      const uint64_t off = header.RowOffsetFor(static_cast<uint64_t>(id));
      const uint64_t sector = off / kSector;
      const uint64_t so = off % kSector;
      const uint32_t row = static_cast<uint32_t>(i);
      if (so + kRow <= kSector) {
        tagged.push_back({sector, {row, static_cast<uint16_t>(so), static_cast<uint16_t>(kRow), 0}});
      } else {
        const uint64_t first = kSector - so;
        tagged.push_back({sector, {row, static_cast<uint16_t>(so), static_cast<uint16_t>(first), 0}});
        tagged.push_back({sector + 1, {row, 0, static_cast<uint16_t>(kRow - first), static_cast<uint16_t>(first)}});
      }
    }
    std::sort(tagged.begin(), tagged.end(), [](const Tagged& a, const Tagged& b) { return a.sector < b.sector; });

    auto batch = std::make_shared<Batch>();
    batch->dst = static_cast<uint8_t*>(dst);
    batch->rows = n_rows;
    batch->pieces.reserve(tagged.size());
    for (size_t i = 0; i < tagged.size(); ++i) {
      if (batch->units.empty() || batch->units.back().sector != tagged[i].sector)
        batch->units.push_back({tagged[i].sector, static_cast<uint32_t>(i), static_cast<uint32_t>(i), 0});
      Unit& u = batch->units.back();
      u.piece_end = static_cast<uint32_t>(i + 1);
      u.need = std::max<uint32_t>(u.need, tagged[i].piece.src_off + tagged[i].piece.len);
      batch->pieces.push_back(tagged[i].piece);
    }
    batch->start = Clock::now();

    {
      std::lock_guard<std::mutex> lk(mu);
      if (shutting_down) throw std::runtime_error("ngram reader: Submit during shutdown");
      batch->id = ++next_handle;
      if (batch->units.empty()) {
        batch->done = true;
        batch->end = batch->start;
      } else {
        active.push_back(batch);
      }
      batches.emplace(batch->id, batch);
    }
#ifdef _WIN32
    if (!batch->units.empty() && !PostQueuedCompletionStatus(port, 0, kKeyPump, nullptr))
      throw std::runtime_error("ngram reader: PostQueuedCompletionStatus failed: " + WinError(GetLastError()));
#elif defined(R4DX_HAS_IO_URING)
    if (!batch->units.empty()) {
      const uint64_t one = 1;
      const ssize_t wr = ::write(wake_fd, &one, sizeof(one));
      (void)wr;
    }
#else
    if (!batch->units.empty()) work_cv.notify_all();
#endif
    return batch->id;
  }

  Result Wait(Handle handle) {
    std::shared_ptr<Batch> b;
    {
      std::unique_lock<std::mutex> lk(mu);
      auto it = batches.find(handle);
      if (it == batches.end()) throw std::runtime_error("ngram reader: Wait on an unknown or already consumed handle " + std::to_string(handle));
      b = it->second;
      cv.wait(lk, [&] { return b->done; });
      batches.erase(it);
    }
    if (b->failed) throw std::runtime_error(b->error);
    Result r;
    r.rows = b->rows;
    r.sectors_read = b->units.size();
    r.elapsed_seconds = std::chrono::duration<double>(b->end - b->start).count();
    r.copy_seconds = static_cast<double>(b->copy_ns.load(std::memory_order_relaxed)) * 1e-9;
    return r;
  }

  std::filesystem::path path;
  NgramSidecarHeader header;
  uint64_t file_bytes;
  Options options;
  bool is_unbuffered = false;

#ifdef _WIN32
  HANDLE file = INVALID_HANDLE_VALUE;
  HANDLE port = nullptr;
  std::vector<Slot> slots;
  std::vector<Slot*> free_slots;
#elif defined(R4DX_HAS_IO_URING)
  int fd = -1;
  int wake_fd = -1;
  uint64_t wake_buf = 0;
  struct io_uring ring{};
  bool ring_init = false;
  std::vector<Slot> slots;
  std::vector<Slot*> free_slots;
#else
  int fd = -1;
  std::condition_variable work_cv;
#endif
  uint8_t* slot_mem = nullptr;
  std::vector<std::thread> workers;

  std::mutex mu;
  std::condition_variable cv;
  std::deque<std::shared_ptr<Batch>> active;  // batches with unissued sectors
  std::unordered_map<Handle, std::shared_ptr<Batch>> batches;
  size_t in_flight = 0;
  bool shutting_down = false;
  Handle next_handle = 0;
};

NgramReader::NgramReader(const NgramSidecar& sidecar, const Options& options) : impl_(std::make_unique<Impl>(sidecar, options)) {}
NgramReader::~NgramReader() = default;

NgramReader::Handle NgramReader::Submit(const int64_t* row_ids, size_t n_rows, void* dst) { return impl_->Submit(row_ids, n_rows, dst); }
NgramReader::Result NgramReader::Wait(Handle handle) { return impl_->Wait(handle); }
bool NgramReader::unbuffered() const { return impl_->is_unbuffered; }
const NgramReader::Options& NgramReader::options() const { return impl_->options; }

}  // namespace r4dx::model::qwen4moe
