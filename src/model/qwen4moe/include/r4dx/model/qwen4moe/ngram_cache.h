// r4dx::model::qwen4moe::NgramCachedReader -- a bounded host-RAM row cache in front of NgramReader.
//
// Same Submit / Wait contract as NgramReader (dst[i * row_bytes] gets row ids[i]; dst must stay valid and untouched until Wait).
// Submit copies the rows already cached into dst at once and sends only the misses to the disk reader (into a private
// bounce buffer); Wait waits for them, scatters them into dst and inserts them into the cache. The cache is direct-mapped
// (slot = hash(id) % capacity, a tag per slot), so it never allocates after construction and an insert evicts at most one
// row. A cache hit returns exactly the bytes the disk would: the rows are immutable.
//
// Thread-safety: Submit / Wait / stats from one thread at a time (the model's host thread; under TP only the leader rank).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#include "r4dx/model/qwen4moe/ngram_reader.h"

namespace r4dx::model::qwen4moe {

class NgramCachedReader {
 public:
  using Handle = uint64_t;

  // cache_bytes == 0: a pass-through (every row is a miss, nothing is stored).
  NgramCachedReader(const NgramSidecar& sidecar, const NgramReader::Options& options, size_t cache_bytes)
      : reader_(sidecar, options), row_bytes_(sidecar.header().row_bytes) {
    capacity_ = row_bytes_ == 0 ? 0 : cache_bytes / (row_bytes_ + sizeof(int64_t));
    if (capacity_ > 0) {
      tags_.assign(capacity_, -1);
      data_.reset(new uint8_t[capacity_ * row_bytes_]());  // zeroed up front: first-touch page faults would otherwise land in the first prefill
    }
  }

  Handle Submit(const int64_t* row_ids, size_t n_rows, void* dst) {
    Pending p;
    p.dst = static_cast<uint8_t*>(dst);
    p.n = n_rows;
    std::vector<int64_t> miss_ids;
    for (size_t i = 0; i < n_rows; ++i) {
      const int64_t id = row_ids[i];
      uint8_t* out = p.dst + i * row_bytes_;
      if (capacity_ > 0 && id >= 0) {
        const size_t slot = SlotOf(id);
        if (tags_[slot] == id) {
          std::memcpy(out, data_.get() + slot * row_bytes_, row_bytes_);
          ++hits_;
          continue;
        }
      }
      ++misses_;
      p.miss_index.push_back(i);
      miss_ids.push_back(id);
    }
    if (!miss_ids.empty()) {
      p.bounce = TakeBounce(miss_ids.size() * row_bytes_, &p.bounce_cap);
      p.has_reader = true;
      p.reader_handle = reader_.Submit(miss_ids.data(), miss_ids.size(), p.bounce.get());  // throws on a bad id
      p.miss_ids = std::move(miss_ids);
    }
    const Handle h = ++next_;
    pending_.emplace(h, std::move(p));
    return h;
  }

  // Consumes the handle (also when it throws).
  NgramReader::Result Wait(Handle h) {
    auto it = pending_.find(h);
    if (it == pending_.end()) throw std::invalid_argument("NgramCachedReader::Wait: unknown handle");
    Pending p = std::move(it->second);
    pending_.erase(it);
    NgramReader::Result r;
    if (p.has_reader) {
      r = reader_.Wait(p.reader_handle);
      for (size_t m = 0; m < p.miss_index.size(); ++m) {
        const uint8_t* row = p.bounce.get() + m * row_bytes_;
        std::memcpy(p.dst + p.miss_index[m] * row_bytes_, row, row_bytes_);
        if (capacity_ > 0) {
          const int64_t id = p.miss_ids[m];
          const size_t slot = SlotOf(id);
          std::memcpy(data_.get() + slot * row_bytes_, row, row_bytes_);
          tags_[slot] = id;
        }
      }
    }
    if (p.bounce) free_.push_back({std::move(p.bounce), p.bounce_cap});
    r.rows = p.n;
    return r;
  }

  uint64_t hits() const { return hits_; }
  uint64_t misses() const { return misses_; }
  size_t capacity_rows() const { return capacity_; }
  void ResetStats() { hits_ = misses_ = 0; }
  bool unbuffered() const { return reader_.unbuffered(); }

 private:
  struct Pending {
    uint8_t* dst = nullptr;
    size_t n = 0;
    bool has_reader = false;
    NgramReader::Handle reader_handle = 0;
    std::vector<size_t> miss_index;
    std::vector<int64_t> miss_ids;
    std::unique_ptr<uint8_t[]> bounce;
    size_t bounce_cap = 0;
  };

  std::unique_ptr<uint8_t[]> TakeBounce(size_t bytes, size_t* cap) {
    for (size_t i = 0; i < free_.size(); ++i) {
      if (free_[i].second >= bytes) {
        auto b = std::move(free_[i].first);
        *cap = free_[i].second;
        free_.erase(free_.begin() + static_cast<std::ptrdiff_t>(i));
        return b;
      }
    }
    *cap = bytes;
    return std::unique_ptr<uint8_t[]>(new uint8_t[bytes]);
  }

  size_t SlotOf(int64_t id) const {
    uint64_t x = static_cast<uint64_t>(id) * 0x9E3779B97F4A7C15ull;
    x ^= x >> 29;
    return static_cast<size_t>(x % capacity_);
  }

  NgramReader reader_;
  size_t row_bytes_ = 0;
  size_t capacity_ = 0;
  std::vector<int64_t> tags_;
  std::unique_ptr<uint8_t[]> data_;
  std::unordered_map<Handle, Pending> pending_;
  std::vector<std::pair<std::unique_ptr<uint8_t[]>, size_t>> free_;  // bounce buffers to reuse
  Handle next_ = 0;
  uint64_t hits_ = 0, misses_ = 0;
};

}  // namespace r4dx::model::qwen4moe
