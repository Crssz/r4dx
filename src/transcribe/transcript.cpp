#include "transcript.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <sstream>

#include "nlohmann/json.hpp"

namespace r4dx::transcribe {
namespace {

std::string TrimWhitespace(const std::string& s) {
  size_t a = 0;
  while (a < s.size() &&
         (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) {
    ++a;
  }
  size_t b = s.size();
  while (b > a &&
         (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) {
    --b;
  }
  return s.substr(a, b - a);
}

bool TryParseTimestamp(const std::string& s, double& out_sec) {
  if (s.empty()) return false;
  for (char ch : s) {
    if (!std::isdigit(static_cast<unsigned char>(ch)) && ch != '.' && ch != ':') {
      return false;
    }
  }
  // Must contain at least one digit.
  bool has_digit = false;
  for (char ch : s) {
    if (std::isdigit(static_cast<unsigned char>(ch))) has_digit = true;
  }
  if (!has_digit) return false;

  std::vector<std::string> parts;
  size_t start = 0;
  while (start <= s.size()) {
    size_t pos = s.find(':', start);
    if (pos == std::string::npos) {
      parts.push_back(s.substr(start));
      break;
    }
    parts.push_back(s.substr(start, pos - start));
    start = pos + 1;
  }
  if (parts.empty() || parts.size() > 3) return false;

  try {
    double total = 0.0;
    for (const std::string& p : parts) {
      if (p.empty()) return false;
      size_t idx = 0;
      double val = std::stod(p, &idx);
      if (idx != p.size() || !std::isfinite(val) || val < 0.0) return false;
      total = total * 60.0 + val;
    }
    out_sec = total;
    return true;
  } catch (...) {
    return false;
  }
}

bool IsSpeakerTag(const std::string& s) {
  if (s.size() < 2 || s[0] != 'S') return false;
  for (size_t i = 1; i < s.size(); ++i) {
    if (!std::isdigit(static_cast<unsigned char>(s[i]))) return false;
  }
  return true;
}

struct BracketToken {
  size_t open_pos = 0;
  size_t close_pos = 0;  // inclusive index of ']'
  std::string content;
  enum Kind { kTimestamp, kSpeaker } kind = kTimestamp;
  double time_sec = 0.0;
};

std::string FormatSrtTime(double sec) {
  if (sec < 0.0) sec = 0.0;
  const int64_t total_ms = static_cast<int64_t>(std::llround(sec * 1000.0));
  const int64_t ms = total_ms % 1000;
  const int64_t total_s = total_ms / 1000;
  const int64_t s = total_s % 60;
  const int64_t m = (total_s / 60) % 60;
  const int64_t h = total_s / 3600;
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%02lld:%02lld:%02lld,%03lld",
                static_cast<long long>(h), static_cast<long long>(m),
                static_cast<long long>(s), static_cast<long long>(ms));
  return buf;
}

std::string FormatVttTime(double sec) {
  if (sec < 0.0) sec = 0.0;
  const int64_t total_ms = static_cast<int64_t>(std::llround(sec * 1000.0));
  const int64_t ms = total_ms % 1000;
  const int64_t total_s = total_ms / 1000;
  const int64_t s = total_s % 60;
  const int64_t m = (total_s / 60) % 60;
  const int64_t h = total_s / 3600;
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%02lld:%02lld:%02lld.%03lld",
                static_cast<long long>(h), static_cast<long long>(m),
                static_cast<long long>(s), static_cast<long long>(ms));
  return buf;
}

std::string FormatPlainSec(double sec) {
  if (sec < 0.0) sec = 0.0;
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%.2f", sec);
  return buf;
}

}  // namespace

std::string NormalizeMossBrackets(const std::string& raw) {
  std::string out;
  out.reserve(raw.size());
  for (size_t i = 0; i < raw.size();) {
    if (raw[i] == '[' && i + 1 < raw.size() && raw[i + 1] == '[') {
      size_t j = i;
      while (j < raw.size() && raw[j] == '[') ++j;
      size_t close = raw.find(']', j);
      if (close != std::string::npos) {
        const std::string inner = raw.substr(j, close - j);
        double ts = 0.0;
        if (IsSpeakerTag(inner) || TryParseTimestamp(inner, ts)) {
          out.push_back('[');
          out.append(inner);
          out.push_back(']');
          i = close + 1;
          while (i < raw.size() && raw[i] == ']') ++i;
          continue;
        }
      }
    }
    out.push_back(raw[i]);
    ++i;
  }
  return out;
}

std::vector<Segment> ParseMossSegments(const std::string& raw, double chunk_duration_sec) {
  const std::string norm = NormalizeMossBrackets(raw);
  std::vector<BracketToken> tags;

  for (size_t i = 0; i < norm.size(); ++i) {
    if (norm[i] != '[') continue;
    const size_t close = norm.find(']', i + 1);
    if (close == std::string::npos) break;
    // Do not cross another '[' before ']'.
    const size_t nested = norm.find('[', i + 1);
    if (nested != std::string::npos && nested < close) continue;

    const std::string inner = norm.substr(i + 1, close - i - 1);
    double ts = 0.0;
    if (IsSpeakerTag(inner)) {
      tags.push_back(BracketToken{i, close, inner, BracketToken::kSpeaker, 0.0});
    } else if (TryParseTimestamp(inner, ts)) {
      tags.push_back(BracketToken{i, close, inner, BracketToken::kTimestamp, ts});
    }
  }

  std::vector<Segment> segs;
  for (size_t idx = 0; idx < tags.size(); ++idx) {
    if (tags[idx].kind == BracketToken::kSpeaker) {
      // Find associated start timestamp right before speaker tag (optional).
      double start_sec = 0.0;
      if (idx > 0 && tags[idx - 1].kind == BracketToken::kTimestamp) {
        const std::string gap = TrimWhitespace(
            norm.substr(tags[idx - 1].close_pos + 1, tags[idx].open_pos - (tags[idx - 1].close_pos + 1)));
        if (gap.empty()) {
          start_sec = tags[idx - 1].time_sec;
        } else if (!segs.empty()) {
          start_sec = segs.back().end_sec;
        }
      } else if (!segs.empty()) {
        start_sec = segs.back().end_sec;
      }

      const size_t text_start = tags[idx].close_pos + 1;
      size_t text_end = norm.size();
      double end_sec = -1.0;

      if (idx + 1 < tags.size()) {
        if (tags[idx + 1].kind == BracketToken::kTimestamp) {
          // Check if tags[idx + 1] is the start of the NEXT speaker segment (`[next_start][S02]`)
          // or the explicit `[end]` of THIS segment.
          bool next_is_following_start = false;
          if (idx + 2 < tags.size() && tags[idx + 2].kind == BracketToken::kSpeaker) {
            const std::string between = TrimWhitespace(norm.substr(
                tags[idx + 1].close_pos + 1, tags[idx + 2].open_pos - (tags[idx + 1].close_pos + 1)));
            // If `between` is empty, could be `[end][S02]` (if previous was `[end]`) or `[start][S02]`.
            // Wait: canonical MOSS format is `[start][S01]text[end][start2][S02]...` OR `[start][S01]text[start2][S02]`.
            // Look ahead: if idx + 2 is timestamp then speaker, idx + 1 is end_sec!
            // If idx + 2 is speaker directly (no timestamp between idx+1 and idx+2), idx+1 is start of next AND acts as boundary!
            if (between.empty()) {
              next_is_following_start = true;
            }
          }
          text_end = tags[idx + 1].open_pos;
          end_sec = tags[idx + 1].time_sec;
          if (!next_is_following_start) {
            ++idx;  // Consume explicit `[end]` timestamp tag.
          }
        } else {
          // Next tag is another speaker directly without timestamp.
          text_end = tags[idx + 1].open_pos;
        }
      }

      std::string text = TrimWhitespace(norm.substr(text_start, text_end - text_start));
      if (text.empty()) continue;

      if (chunk_duration_sec > 0.0) {
        start_sec = std::clamp(start_sec, 0.0, chunk_duration_sec);
      } else {
        start_sec = std::max(0.0, start_sec);
      }

      if (end_sec < 0.0) {
        end_sec = (chunk_duration_sec > start_sec) ? chunk_duration_sec : (start_sec + 1.0);
      } else if (chunk_duration_sec > 0.0) {
        end_sec = std::clamp(end_sec, start_sec, chunk_duration_sec);
      } else {
        end_sec = std::max(end_sec, start_sec);
      }

      segs.push_back(Segment{start_sec, end_sec, tags[idx].kind == BracketToken::kSpeaker ? tags[idx].content : tags[idx - 1].content, text});
    }
  }

  // Fallback: if model produced plain text with no [S01] tags at all, preserve as one segment.
  if (segs.empty()) {
    const std::string trimmed = TrimWhitespace(norm);
    if (!trimmed.empty()) {
      segs.push_back(Segment{0.0, std::max(0.0, chunk_duration_sec), "S01", trimmed});
    }
  }
  return segs;
}

std::vector<Segment> StitchChunkSegments(const std::vector<ChunkTranscript>& chunks) {
  std::vector<Segment> out;
  double prev_end = 0.0;
  for (const auto& ch : chunks) {
    for (const auto& s : ch.segments) {
      Segment g = s;
      g.start_sec = std::max(prev_end, ch.chunk_start_sec + s.start_sec);
      g.end_sec = std::max(g.start_sec, ch.chunk_start_sec + s.end_sec);
      prev_end = g.end_sec;
      out.push_back(std::move(g));
    }
  }
  return out;
}

bool DetectTokenLoop(const std::vector<int32_t>& token_ids, int min_repeats, int max_ngram) {
  const int n = static_cast<int>(token_ids.size());
  if (n < min_repeats) return false;
  for (int k = 1; k <= max_ngram; ++k) {
    const int need = k * min_repeats;
    if (n < need) break;
    bool match = true;
    const int base = n - need;
    for (int i = 0; i < need; ++i) {
      if (token_ids[base + i] != token_ids[base + (i % k)]) {
        match = false;
        break;
      }
    }
    if (match) return true;
  }
  return false;
}

bool DetectTextLoop(const std::string& text) {
  if (text.size() < 96) return false;
  // Check trailing substring repeats (in bytes, safe because exact loop repeats identical UTF-8 bytes).
  const int n = static_cast<int>(text.size());
  for (int len = 4; len <= 128; ++len) {
    const int repeats = (len <= 12) ? 8 : 5;
    const int need = len * repeats;
    if (n < need) break;
    const int base = n - need;
    bool match = true;
    for (int i = 0; i < need; ++i) {
      if (text[base + i] != text[base + (i % len)]) {
        match = false;
        break;
      }
    }
    if (match) return true;
  }
  return false;
}

std::string FormatTxt(const std::vector<Segment>& segs) {
  std::ostringstream oss;
  for (const auto& s : segs) {
    oss << "[" << FormatPlainSec(s.start_sec) << "]";
    if (!s.speaker.empty()) oss << "[" << s.speaker << "]";
    oss << s.text << "[" << FormatPlainSec(s.end_sec) << "]\n";
  }
  return oss.str();
}

std::string FormatSrt(const std::vector<Segment>& segs, bool include_speaker) {
  std::ostringstream oss;
  for (size_t i = 0; i < segs.size(); ++i) {
    const auto& s = segs[i];
    const double end_sec = (s.end_sec > s.start_sec) ? s.end_sec : (s.start_sec + 0.1);
    oss << (i + 1) << "\n"
        << FormatSrtTime(s.start_sec) << " --> " << FormatSrtTime(end_sec) << "\n";
    if (include_speaker && !s.speaker.empty()) {
      oss << "[" << s.speaker << "] ";
    }
    oss << s.text << "\n\n";
  }
  return oss.str();
}

std::string FormatVtt(const std::vector<Segment>& segs, bool include_speaker) {
  std::ostringstream oss;
  oss << "WEBVTT\n\n";
  for (const auto& s : segs) {
    const double end_sec = (s.end_sec > s.start_sec) ? s.end_sec : (s.start_sec + 0.1);
    oss << FormatVttTime(s.start_sec) << " --> " << FormatVttTime(end_sec) << "\n";
    if (include_speaker && !s.speaker.empty()) {
      oss << "<v " << s.speaker << ">";
    }
    oss << s.text << "\n\n";
  }
  return oss.str();
}

std::string FormatJson(const std::string& input_file, const std::string& model_dir,
                       double duration_sec, const std::vector<ChunkTranscript>& chunks,
                       const std::vector<Segment>& segs) {
  nlohmann::json j;
  j["input_file"] = input_file;
  j["model"] = model_dir;
  j["duration_sec"] = duration_sec;

  nlohmann::json j_segs = nlohmann::json::array();
  for (const auto& s : segs) {
    j_segs.push_back({
        {"start", s.start_sec},
        {"end", s.end_sec},
        {"speaker", s.speaker},
        {"text", s.text},
    });
  }
  j["segments"] = std::move(j_segs);

  nlohmann::json j_chunks = nlohmann::json::array();
  for (const auto& c : chunks) {
    j_chunks.push_back({
        {"start", c.chunk_start_sec},
        {"end", c.chunk_end_sec},
        {"raw_text", c.raw_text},
        {"loop_detected", c.loop_detected},
        {"retried_with_freq_penalty", c.retried_with_freq_penalty},
        {"bisected_depth", c.bisected_depth},
        {"prompt_tokens", c.prompt_tokens},
        {"generated_tokens", c.generated_tokens},
    });
  }
  j["chunks"] = std::move(j_chunks);
  return j.dump(2) + "\n";
}

}  // namespace r4dx::transcribe
