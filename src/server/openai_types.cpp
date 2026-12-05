#include "openai_types.h"
#include "video.h"  // src/vision: DecodeAndPreprocessVideo

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <random>

#include "image_decode.h"  // src/vision: DecodeImageBytes (docs/vision.md)
#include "audio_wav.h"     // src/audio: DecodeWav (docs/gemma4-audio.md)
#include "inkling2_stream_parser.h"  // Inkling2RequestEffort (numeric reasoning_effort dialects)

namespace r4dx::server {

namespace {

// ---- base64 (docs/vision.md, "data:image/...;base64,..." content parts) -----------------------
// cpp-httplib (third_party/httplib/httplib.h) only ships base64_ENCODE (used for Basic-auth
// headers); decoding an inbound image attachment needs the other direction, which nothing in this
// tree provides yet, so it lives here next to the one caller that needs it.
// Decodes RFC 4648 base64 (standard alphabet, optional '=' padding at the very end; embedded
// whitespace tolerated and skipped, matching how some clients wrap the payload -- everything else
// non-alphabet is a clean 400 rather than a silently-truncated decode). `context` names the field
// in the thrown ApiError, mirroring every other Parse* helper in this file.
int8_t Base64Value(unsigned char c) {
  if (c >= 'A' && c <= 'Z') return static_cast<int8_t>(c - 'A');
  if (c >= 'a' && c <= 'z') return static_cast<int8_t>(c - 'a' + 26);
  if (c >= '0' && c <= '9') return static_cast<int8_t>(c - '0' + 52);
  if (c == '+') return 62;
  if (c == '/') return 63;
  return -1;
}

std::vector<uint8_t> Base64Decode(const std::string& in, const char* context) {
  std::vector<uint8_t> out;
  out.reserve(in.size() / 4 * 3 + 3);
  uint32_t acc = 0;
  int bits = 0;
  bool seen_padding = false;
  for (unsigned char c : in) {
    if (c == '=' ) { seen_padding = true; continue; }
    if (std::isspace(c)) continue;
    if (seen_padding) {
      throw ApiError{400, "invalid_request_error",
                      std::string(context) + ": malformed base64 (data after '=' padding)"};
    }
    const int8_t v = Base64Value(c);
    if (v < 0) {
      throw ApiError{400, "invalid_request_error",
                      std::string(context) + ": malformed base64 (invalid character)"};
    }
    acc = (acc << 6) | static_cast<uint32_t>(v);
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out.push_back(static_cast<uint8_t>((acc >> bits) & 0xFF));
    }
  }
  return out;
}

// FNV-1a 64-bit -- a stable, dependency-free content fingerprint for PrefixState::ImageKey
// (docs/vision.md "Prefix reuse across a turn that contained an image"): only ever compared for
// EQUALITY within one server process, never persisted or compared cross-process, so cryptographic
// strength is not the property being bought here, just "two different pictures hash differently in
// practice" -- collisions would only ever cost a spurious cache-reuse-denied (a correctness bug in
// the other direction -- treating two DIFFERENT pictures as the same -- is what actually matters,
// and FNV-1a's 64 bits make that astronomically unlikely for the handful of images one request
// carries).
uint64_t Fnv1a64(const std::vector<uint8_t>& bytes) {
  uint64_t h = 1469598103934665603ULL;
  for (uint8_t b : bytes) {
    h ^= b;
    h *= 1099511628211ULL;
  }
  return h;
}

const nlohmann::json& RequireField(const nlohmann::json& obj, const char* key,
                                    const char* context) {
  if (!obj.contains(key) || obj.at(key).is_null()) {
    throw ApiError{400, "invalid_request_error", std::string(context) + ": missing '" + key + "'"};
  }
  return obj.at(key);
}

std::string RequireString(const nlohmann::json& obj, const char* key, const char* context) {
  const nlohmann::json& v = RequireField(obj, key, context);
  if (!v.is_string()) {
    throw ApiError{400, "invalid_request_error", std::string(context) + ": '" + key + "' must be a string"};
  }
  return v.get<std::string>();
}

// Parses a message's `content` field, which OpenAI allows as either a plain string or an array of
// typed parts (`[{"type":"text","text":"..."}, ...]`). Any non-"text" part (image_url, input_
// audio, ...) is rejected outright -- vision/audio input isn't implemented yet (task point 1's
// "image parts rejected with a clear 400 until vision lands").
// Extracts the `data:...;base64,...` URI out of the several shapes real clients send an image in
// (docs/server.md's "Images", derived from Stage 1's Unsloth Studio investigation plus the two
// alternate shapes the task also names): the confirmed
// `{"type":"image_url","image_url":{"url":"data:..."}}`, `image_url` as a bare string in place of
// the object, and the Responses-API-style `{"type":"input_image","image_url":"data:..."}` (also
// tolerating `"image"` as the field name there). Returns the raw url string; every shape check
// beyond "which field holds it" (data: vs http(s), mime type, size) happens in the one shared
// decode path below so it is identical regardless of which shape a client used.
std::string ExtractImageUrl(const nlohmann::json& part, const std::string& type) {
  const char* candidates[] = {"image_url", "image"};
  for (const char* key : candidates) {
    if (!part.contains(key) || part.at(key).is_null()) continue;
    const nlohmann::json& v = part.at(key);
    if (v.is_string()) return v.get<std::string>();
    if (v.is_object() && v.contains("url") && v.at("url").is_string()) {
      return v.at("url").get<std::string>();
    }
    throw ApiError{400, "invalid_request_error",
                    "messages[].content: '" + std::string(key) + "' must be a string or an "
                    "object with a string 'url'"};
  }
  throw ApiError{400, "invalid_request_error",
                  "messages[].content: '" + type + "' part is missing its image data "
                  "('image_url' or 'image')"};
}

// Decodes and preprocesses one image content part's `data:` URI into an ImagePart (docs/vision.md,
// docs/server.md's "Images"). Every clean-400 case this stage's deliverables name lives here:
// a remote http(s) URL (never fetched -- a local single-user server should not make outbound
// requests on a client's behalf), a non-`data:` URL of any other shape, an unsupported/unrecognized
// image MIME type (webp included -- stb_image, and therefore r4dx::vision::DecodeImageBytes, does
// not decode it), oversize base64, and corrupt/undecodable image bytes of a claimed-supported
// format.
ImagePart DecodeImageUrl(const std::string& url, const vision::ImageProcessorConfig& image_cfg) {
  if (url.rfind("http://", 0) == 0 || url.rfind("https://", 0) == 0) {
    throw ApiError{400, "invalid_request_error",
                    "messages[].content: remote image URLs are not fetched by this server (a "
                    "local single-user server should not make outbound requests on a client's "
                    "behalf) -- send the image as a data: URI instead"};
  }
  if (url.rfind("data:", 0) != 0) {
    throw ApiError{400, "invalid_request_error",
                    "messages[].content: image_url must be a data: URI (e.g. "
                    "\"data:image/png;base64,...\") -- got a URL of an unsupported shape"};
  }
  const size_t comma = url.find(',');
  const size_t semicolon = url.find(';');
  if (comma == std::string::npos || semicolon == std::string::npos || semicolon > comma ||
      url.compare(semicolon + 1, 7, "base64,") != 0) {
    throw ApiError{400, "invalid_request_error",
                    "messages[].content: image_url must be a \"data:<mime>;base64,<payload>\" URI"};
  }
  const std::string mime = url.substr(5, semicolon - 5);  // "image/png" etc, after "data:"
  static const std::vector<std::string> kSupportedMimes = {
      "image/png", "image/jpeg", "image/jpg", "image/gif", "image/bmp"};
  if (std::find(kSupportedMimes.begin(), kSupportedMimes.end(), mime) == kSupportedMimes.end()) {
    throw ApiError{400, "invalid_request_error",
                    "messages[].content: unsupported image format '" + mime +
                        "' (supported: image/png, image/jpeg, image/gif, image/bmp)"};
  }
  const std::string payload = url.substr(comma + 1);
  if (payload.size() > kMaxImageBase64Chars) {
    throw ApiError{400, "invalid_request_error",
                    "messages[].content: image data too large (" + std::to_string(payload.size()) +
                        " base64 chars, max " + std::to_string(kMaxImageBase64Chars) + ")"};
  }
  const std::vector<uint8_t> raw = Base64Decode(payload, "messages[].content.image_url");
  if (raw.empty()) {
    throw ApiError{400, "invalid_request_error", "messages[].content: image data decoded to zero bytes"};
  }

  vision::DecodedImage decoded;
  try {
    decoded = vision::DecodeImageBytes(raw.data(), raw.size());
  } catch (const std::exception& e) {
    throw ApiError{400, "invalid_request_error",
                    std::string("messages[].content: corrupt or unsupported image data: ") + e.what()};
  }

  ImagePart out;
  out.content_hash = Fnv1a64(raw);
  try {
    const vision::PreprocessedImages pre = vision::PreprocessImages({decoded}, image_cfg);
    out.grid = pre.grid_thw.at(0);
    out.pixel_values = pre.pixel_values;
    out.patch_dim = pre.patch_dim;
  } catch (const std::exception& e) {
    // smart_resize's own ">200 aspect ratio" rejection (preprocess.h) surfaces here as a
    // std::runtime_error -- a genuine caller-shape problem (an absurdly thin/wide image), not a
    // server fault.
    throw ApiError{400, "invalid_request_error",
                    std::string("messages[].content: could not preprocess image: ") + e.what()};
  }
  return out;
}

// Decodes one video content part (docs/qwen4moe-vision.md): a `data:video/<any>;base64,<payload>` URI under `video_url`
// (object with `url`, or a bare string) or `video`. ffmpeg decodes it (src/vision/video.h); the sampled frames become
// image-shaped pairs the engine feeds after their timestamp text.
VideoPart DecodeVideoPart(const nlohmann::json& part, const vision::ImageProcessorConfig& image_cfg) {
  std::string url;
  for (const char* key : {"video_url", "video"}) {
    if (!part.contains(key) || part.at(key).is_null()) continue;
    const nlohmann::json& v = part.at(key);
    if (v.is_string()) url = v.get<std::string>();
    else if (v.is_object() && v.contains("url") && v.at("url").is_string()) url = v.at("url").get<std::string>();
    else throw ApiError{400, "invalid_request_error", std::string("messages[].content: '") + key + "' must be a string or an object with a string 'url'"};
    break;
  }
  if (url.empty()) throw ApiError{400, "invalid_request_error", "messages[].content: video part is missing its data ('video_url' or 'video')"};
  if (url.rfind("data:", 0) != 0) {
    throw ApiError{400, "invalid_request_error",
                    "messages[].content: video_url must be a data: URI (\"data:video/mp4;base64,...\"); remote URLs are not fetched"};
  }
  const size_t comma = url.find(',');
  const size_t semicolon = url.find(';');
  if (comma == std::string::npos || semicolon == std::string::npos || semicolon > comma ||
      url.compare(semicolon + 1, 7, "base64,") != 0 || url.compare(5, 6, "video/") != 0) {
    throw ApiError{400, "invalid_request_error", "messages[].content: video_url must be a \"data:video/<type>;base64,<payload>\" URI"};
  }
  const std::string payload = url.substr(comma + 1);
  if (payload.size() > kMaxVideoBase64Chars) {
    throw ApiError{400, "invalid_request_error", "messages[].content: video data too large (" + std::to_string(payload.size()) +
                                                      " base64 chars, max " + std::to_string(kMaxVideoBase64Chars) + ")"};
  }
  const std::vector<uint8_t> raw = Base64Decode(payload, "messages[].content.video_url");
  if (raw.empty()) throw ApiError{400, "invalid_request_error", "messages[].content: video data decoded to zero bytes"};
  vision::PreprocessedVideo pv;
  try {
    pv = vision::DecodeAndPreprocessVideo(raw.data(), raw.size(), vision::VideoProcessorConfig{}, image_cfg);
  } catch (const std::exception& e) {
    throw ApiError{400, "invalid_request_error", std::string("messages[].content: could not decode video: ") + e.what()};
  }
  VideoPart out;
  out.content_hash = Fnv1a64(raw);
  const int64_t rows = pv.pair_grid.PatchCount();
  for (int64_t p = 0; p < pv.pairs; ++p) {
    ImagePart ip;
    ip.grid = pv.pair_grid;
    ip.patch_dim = pv.patch_dim;
    ip.pixel_values.assign(pv.pixel_values.begin() + static_cast<std::ptrdiff_t>(p * rows * pv.patch_dim),
                           pv.pixel_values.begin() + static_cast<std::ptrdiff_t>((p + 1) * rows * pv.patch_dim));
    ip.content_hash = (out.content_hash ^ (0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(p + 1))) * 1099511628211ULL;
    out.pairs.push_back(std::move(ip));
    out.stamps.push_back(vision::VideoTimestampText(pv.timestamps[static_cast<size_t>(p)]));
  }
  return out;
}

// Decodes one `input_audio` content part (docs/gemma4-audio.md): `{"type":"input_audio","input_audio":
// {"data":"<base64>","format":"wav"}}` (OpenAI's shape; `data` may also carry a "data:audio/wav;base64," prefix).
// WAV only (PCM 8/16/24/32 or float, any channel count -> mono mean). The model hears exactly 16 kHz, so any
// other sample rate is REFUSED with a clear 400 instead of being resampled behind the client's back; so is a
// clip longer than 30 s (750 tokens, the processor's audio_seq_length) or an undecodable one.
AudioPart DecodeInputAudio(const nlohmann::json& part) {
  const char* ctx = "messages[].content (input_audio)";
  if (!part.contains("input_audio") || !part.at("input_audio").is_object()) {
    throw ApiError{400, "invalid_request_error",
                    std::string(ctx) + ": 'input_audio' must be an object {\"data\": <base64 wav>, \"format\": \"wav\"}"};
  }
  const nlohmann::json& ia = part.at("input_audio");
  std::string data = RequireString(ia, "data", ctx);
  if (ia.contains("format") && !ia.at("format").is_null()) {
    if (!ia.at("format").is_string()) {
      throw ApiError{400, "invalid_request_error", std::string(ctx) + ": 'format' must be a string"};
    }
    const std::string fmt = ia.at("format").get<std::string>();
    if (fmt != "wav" && fmt != "wave" && fmt != "x-wav") {
      throw ApiError{400, "invalid_request_error",
                      std::string(ctx) + ": unsupported audio format '" + fmt +
                          "' (only \"wav\" -- 16 kHz PCM or float WAV -- is supported; mp3/ogg/flac are not decoded)"};
    }
  }
  if (data.rfind("data:", 0) == 0) {
    const size_t comma = data.find(',');
    if (comma == std::string::npos || data.compare(0, comma, "data:audio/wav;base64") != 0) {
      throw ApiError{400, "invalid_request_error",
                      std::string(ctx) + ": a data: URI must be \"data:audio/wav;base64,<payload>\""};
    }
    data = data.substr(comma + 1);
  }
  if (data.size() > kMaxAudioBase64Chars) {
    throw ApiError{400, "invalid_request_error",
                    std::string(ctx) + ": audio data too large (" + std::to_string(data.size()) +
                        " base64 chars, max " + std::to_string(kMaxAudioBase64Chars) + ")"};
  }
  const std::vector<uint8_t> raw = Base64Decode(data, "messages[].content.input_audio.data");
  if (raw.empty()) {
    throw ApiError{400, "invalid_request_error", std::string(ctx) + ": audio data decoded to zero bytes"};
  }
  audio::WavAudio wav;
  try {
    wav = audio::DecodeWav(raw.data(), raw.size());
  } catch (const std::exception& e) {
    throw ApiError{400, "invalid_request_error", std::string(ctx) + ": " + e.what()};
  }
  if (wav.sample_rate != audio::kSampleRate) {
    throw ApiError{400, "invalid_request_error",
                    std::string(ctx) + ": the audio is " + std::to_string(wav.sample_rate) +
                        " Hz; this model takes exactly 16000 Hz mono audio and the server does not resample -- "
                        "convert it first (e.g. ffmpeg -i in.wav -ar 16000 -ac 1 out.wav)"};
  }
  if (static_cast<int64_t>(wav.samples.size()) > audio::kMaxAudioSamples) {
    throw ApiError{400, "invalid_request_error",
                    std::string(ctx) + ": the audio is " +
                        std::to_string(static_cast<double>(wav.samples.size()) / audio::kSampleRate) +
                        " s; the maximum is 30 s (" + std::to_string(audio::kMaxAudioTokens) + " audio tokens)"};
  }
  AudioPart out;
  out.frames = audio::FrameWaveform(wav.samples, &out.tokens);
  uint64_t h = 1469598103934665603ULL;  // FNV-1a over the decoded samples (see Fnv1a64)
  for (float s : wav.samples) {
    uint32_t u;
    std::memcpy(&u, &s, 4);
    for (int i = 0; i < 4; ++i) {
      h ^= (u >> (8 * i)) & 0xFF;
      h *= 1099511628211ULL;
    }
  }
  out.content_hash = h;
  return out;
}
// Parses a message's `content` field, which OpenAI allows as either a plain string or an array of
// typed parts. `text_out` receives the concatenation of every text part (unchanged meaning from
// before image parts existed); `parts_out` receives the ordered part list but is left EMPTY unless
// at least one image part was present -- see ChatMessage::content_parts' own doc comment for why.
// `image_count` is threaded through (rather than computed from `parts_out->size()` by the caller)
// so the request-wide image cap (kMaxImagesPerRequest) can be enforced across every message, not
// just within one.
void ParseMessageContent(const nlohmann::json& content, const std::string& role,
                          const vision::ImageProcessorConfig& image_cfg, size_t* image_count,
                          size_t* audio_count, std::string* text_out, std::vector<ContentPart>* parts_out) {
  if (content.is_string()) {
    *text_out = content.get<std::string>();
    return;
  }
  if (content.is_array()) {
    std::string out;
    std::vector<ContentPart> parts;
    bool has_image = false, has_audio = false;
    for (const auto& part : content) {
      if (!part.is_object() || !part.contains("type") || !part.at("type").is_string()) {
        throw ApiError{400, "invalid_request_error",
                        "messages[].content: each part must be an object with a string 'type'"};
      }
      const std::string type = part.at("type").get<std::string>();
      if (type == "text") {
        if (!part.contains("text") || !part.at("text").is_string()) {
          throw ApiError{400, "invalid_request_error", "messages[].content: text part missing 'text'"};
        }
        const std::string t = part.at("text").get<std::string>();
        out += t;
        ContentPart cp;
        cp.is_image = false;
        cp.text = t;
        parts.push_back(std::move(cp));
      } else if (type == "image_url" || type == "input_image") {
        if (++*image_count > kMaxImagesPerRequest) {
          throw ApiError{400, "invalid_request_error",
                          "too many images in this request (max " +
                              std::to_string(kMaxImagesPerRequest) + ")"};
        }
        const std::string url = ExtractImageUrl(part, type);
        ContentPart cp;
        cp.is_image = true;
        cp.image = DecodeImageUrl(url, image_cfg);
        parts.push_back(std::move(cp));
        has_image = true;
      } else if (type == "video_url" || type == "input_video" || type == "video") {
        if (++*image_count > kMaxImagesPerRequest) {  // a video counts as one visual part of the request-wide cap
          throw ApiError{400, "invalid_request_error",
                          "too many images / videos in this request (max " + std::to_string(kMaxImagesPerRequest) + ")"};
        }
        ContentPart cp;
        cp.is_video = true;
        cp.video = DecodeVideoPart(part, image_cfg);
        parts.push_back(std::move(cp));
        has_image = true;  // a visual part: render the message from its parts
      } else if (type == "input_audio") {
        if (++*audio_count > kMaxAudioPerRequest) {
          throw ApiError{400, "invalid_request_error",
                          "too many audio clips in this request (max " +
                              std::to_string(kMaxAudioPerRequest) + ")"};
        }
        ContentPart cp;
        cp.is_audio = true;
        cp.audio = DecodeInputAudio(part);
        parts.push_back(std::move(cp));
        has_audio = true;
      } else {
        throw ApiError{400, "invalid_request_error",
                        "messages[].content: part type '" + type + "' is not supported "
                        "(supported: 'text', 'image_url', 'input_image', 'video_url', 'input_audio')"};
      }
    }
    *text_out = out;
    if (has_image || has_audio) *parts_out = std::move(parts);
    return;
  }
  throw ApiError{400, "invalid_request_error",
                  "messages[" + role + "].content must be a string or an array of content parts"};
}

// Parses an assistant message's `tool_calls` array (the request-side replay of an earlier turn's
// tool call, for a multi-turn tool round trip -- docs/server.md's "Tool calls"). Each entry must
// be `{"id":..., "type":"function", "function":{"name":..., "arguments": "<json string>"}}`;
// `arguments` MUST decode to a JSON *object* (not a scalar/array) because the chat template
// iterates it with Jinja's `|items` filter (chat_template.jinja) -- a caller sending a
// non-object-decoding `arguments` string gets a clear 400 here rather than a confusing template
// render failure deep inside ChatTemplate::render().
std::vector<ToolCallOut> ParseToolCallsField(const nlohmann::json& arr) {
  std::vector<ToolCallOut> out;
  out.reserve(arr.size());
  for (const auto& entry : arr) {
    if (!entry.is_object()) {
      throw ApiError{400, "invalid_request_error", "messages[].tool_calls[] entries must be objects"};
    }
    if (entry.contains("type") && !entry.at("type").is_null() && entry.at("type") != "function") {
      throw ApiError{400, "invalid_request_error",
                      "messages[].tool_calls[].type must be \"function\" (the only kind this "
                      "checkpoint's template supports)"};
    }
    const nlohmann::json& fn = RequireField(entry, "function", "messages[].tool_calls[]");
    if (!fn.is_object()) {
      throw ApiError{400, "invalid_request_error", "messages[].tool_calls[].function must be an object"};
    }
    ToolCallOut tc;
    tc.id = entry.contains("id") && entry.at("id").is_string() ? entry.at("id").get<std::string>()
                                                                 : GenerateRequestId("call_");
    tc.name = RequireString(fn, "name", "messages[].tool_calls[].function");
    const std::string args_str =
        fn.contains("arguments") && !fn.at("arguments").is_null()
            ? RequireString(fn, "arguments", "messages[].tool_calls[].function")
            : "{}";
    nlohmann::json parsed_args;
    try {
      parsed_args = nlohmann::json::parse(args_str);
    } catch (const nlohmann::json::parse_error&) {
      throw ApiError{400, "invalid_request_error",
                      "messages[].tool_calls[].function.arguments must be a JSON-encoded string "
                      "(it is a STRING field whose contents are JSON, not a JSON object itself)"};
    }
    if (!parsed_args.is_object()) {
      throw ApiError{400, "invalid_request_error",
                      "messages[].tool_calls[].function.arguments must decode to a JSON object"};
    }
    tc.arguments_json = args_str;
    out.push_back(std::move(tc));
  }
  return out;
}

// tool_choice (task item 5): "none" clears `tools` outright (rendered), a named choice filters
// `tools` down to that one entry, "auto"/"required" leave `tools` untouched. Any other shape is a
// clear 400 rather than a silently-ignored field (task's own "silently ignoring tool_choice is
// worse than a clean error").
ToolChoice ParseToolChoice(const nlohmann::json& body, nlohmann::json& tools) {
  ToolChoice choice;
  if (!body.contains("tool_choice") || body.at("tool_choice").is_null()) return choice;
  const nlohmann::json& tc = body.at("tool_choice");

  if (tc.is_string()) {
    const std::string s = tc.get<std::string>();
    if (s == "none") {
      choice.kind = ToolChoiceKind::kNone;
      tools = nlohmann::json::array();
    } else if (s == "auto") {
      choice.kind = ToolChoiceKind::kAuto;
    } else if (s == "required") {
      if (tools.empty()) {
        throw ApiError{400, "invalid_request_error", "'tool_choice: required' needs a non-empty 'tools'"};
      }
      choice.kind = ToolChoiceKind::kRequired;
    } else {
      throw ApiError{400, "invalid_request_error",
                      "'tool_choice' string must be one of \"none\", \"auto\", \"required\""};
    }
    return choice;
  }

  if (tc.is_object()) {
    if (!tc.contains("type") || tc.at("type") != "function" || !tc.contains("function") ||
        !tc.at("function").is_object() || !tc.at("function").contains("name") ||
        !tc.at("function").at("name").is_string()) {
      throw ApiError{400, "invalid_request_error",
                      "'tool_choice' object must be {\"type\":\"function\",\"function\":"
                      "{\"name\":...}}"};
    }
    const std::string name = tc.at("function").at("name").get<std::string>();
    if (tools.empty()) {
      throw ApiError{400, "invalid_request_error", "'tool_choice' names a function but 'tools' is empty"};
    }
    nlohmann::json filtered = nlohmann::json::array();
    for (const auto& t : tools) {
      if (t.is_object() && t.contains("function") && t.at("function").is_object() &&
          t.at("function").contains("name") && t.at("function").at("name") == name) {
        filtered.push_back(t);
      }
    }
    if (filtered.empty()) {
      throw ApiError{400, "invalid_request_error",
                      "'tool_choice' names a function ('" + name + "') not present in 'tools'"};
    }
    choice.kind = ToolChoiceKind::kNamed;
    choice.name = name;
    tools = filtered;
    return choice;
  }

  throw ApiError{400, "invalid_request_error", "'tool_choice' must be a string or an object"};
}

SamplingParams ParseSampling(const nlohmann::json& body, const SamplingParams& defaults) {
  SamplingParams sp = defaults;
  if (body.contains("temperature") && !body.at("temperature").is_null()) {
    if (!body.at("temperature").is_number()) {
      throw ApiError{400, "invalid_request_error", "'temperature' must be a number"};
    }
    sp.temperature = body.at("temperature").get<float>();
    // Unlike top_p/top_k/min_p above, a negative temperature was previously accepted and silently
    // became greedy (r4dx::kernels::Sample treats <=0 as Argmax) -- reject it explicitly instead
    // (review finding, 2026-09-19), matching this function's own validate-every-sampling-field
    // pattern.
    if (sp.temperature < 0.0f) {
      throw ApiError{400, "invalid_request_error", "'temperature' must be >= 0"};
    }
  }
  if (body.contains("top_p") && !body.at("top_p").is_null()) {
    if (!body.at("top_p").is_number()) throw ApiError{400, "invalid_request_error", "'top_p' must be a number"};
    sp.top_p = body.at("top_p").get<float>();
    if (sp.top_p < 0.0f || sp.top_p > 1.0f) {
      throw ApiError{400, "invalid_request_error", "'top_p' must be in [0, 1]"};
    }
  }
  if (body.contains("top_k") && !body.at("top_k").is_null()) {
    if (!body.at("top_k").is_number_integer()) {
      throw ApiError{400, "invalid_request_error", "'top_k' must be an integer"};
    }
    sp.top_k = body.at("top_k").get<int>();
    if (sp.top_k < 0) throw ApiError{400, "invalid_request_error", "'top_k' must be >= 0"};
  }
  if (body.contains("min_p") && !body.at("min_p").is_null()) {
    if (!body.at("min_p").is_number()) throw ApiError{400, "invalid_request_error", "'min_p' must be a number"};
    sp.min_p = body.at("min_p").get<float>();
    if (sp.min_p < 0.0f || sp.min_p > 1.0f) {
      throw ApiError{400, "invalid_request_error", "'min_p' must be in [0, 1]"};
    }
  }
  if (body.contains("repetition_penalty") && !body.at("repetition_penalty").is_null()) {
    if (!body.at("repetition_penalty").is_number()) {
      throw ApiError{400, "invalid_request_error", "'repetition_penalty' must be a number"};
    }
    sp.repetition_penalty = body.at("repetition_penalty").get<float>();
    // HF requires a strictly positive value; 0 would divide the positive logits by zero. A huge value is
    // just a very strong penalty, but inf/nan (not representable in JSON anyway) are refused too.
    if (!(sp.repetition_penalty > 0.0f) || !std::isfinite(sp.repetition_penalty)) {
      throw ApiError{400, "invalid_request_error", "'repetition_penalty' must be a finite number > 0"};
    }
  }
  if (body.contains("seed") && !body.at("seed").is_null()) {
    if (!body.at("seed").is_number_integer()) {
      throw ApiError{400, "invalid_request_error", "'seed' must be an integer"};
    }
    sp.has_seed = true;
    sp.seed = static_cast<uint64_t>(body.at("seed").get<int64_t>());
  }
  return sp;
}

std::optional<int64_t> ParseMaxTokens(const nlohmann::json& body) {
  // OpenAI has deprecated "max_tokens" in favor of "max_completion_tokens"; accept either, the
  // newer name taking precedence if both are present.
  for (const char* key : {"max_completion_tokens", "max_tokens"}) {
    if (body.contains(key) && !body.at(key).is_null()) {
      if (!body.at(key).is_number_integer()) {
        throw ApiError{400, "invalid_request_error", std::string("'") + key + "' must be an integer"};
      }
      const int64_t v = body.at(key).get<int64_t>();
      if (v < 0) throw ApiError{400, "invalid_request_error", std::string("'") + key + "' must be >= 0"};
      return v;
    }
  }
  return std::nullopt;
}

std::vector<std::string> ParseStop(const nlohmann::json& body) {
  std::vector<std::string> out;
  if (!body.contains("stop") || body.at("stop").is_null()) return out;
  const auto& s = body.at("stop");
  if (s.is_string()) {
    out.push_back(s.get<std::string>());
  } else if (s.is_array()) {
    for (const auto& e : s) {
      if (!e.is_string()) throw ApiError{400, "invalid_request_error", "'stop' array entries must be strings"};
      out.push_back(e.get<std::string>());
    }
  } else {
    throw ApiError{400, "invalid_request_error", "'stop' must be a string or an array of strings"};
  }
  return out;
}

// Trimmed, lower-cased copy of an effort string -- clients spell these "High"/" high "/"HIGH".
std::string NormalizeEffort(const std::string& raw) {
  size_t b = 0, e = raw.size();
  while (b < e && std::isspace(static_cast<unsigned char>(raw[b]))) ++b;
  while (e > b && std::isspace(static_cast<unsigned char>(raw[e - 1]))) --e;
  std::string out = raw.substr(b, e - b);
  std::transform(out.begin(), out.end(), out.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return out;
}

// A numeric effort (only for a dialect with numeric_reasoning_effort) reduced to the string key the on/off logic below reads:
// 0 is "none" (thinking off), any other number (an out-of-range one included: the dialect's resolver rejects it) is a level of its
// own that TemplateEffortFor maps to nothing.
std::string NumericEffortKey(const nlohmann::json& v) { return v.get<double>() == 0.0 ? "none" : "numeric"; }

// Maps the de-facto OpenAI/OpenRouter effort scale onto the THREE levels
// C:\AI\models\Qwen3.8-27B\chat_template.jinja itself accepts -- its own
// `{%- if resolved_reasoning_effort not in ('xhigh', 'medium', 'low') %}{{- raise_exception(...) }}`
// branch means passing anything else through would turn a perfectly ordinary request into a
// template render failure (a 400, engine.cpp). "none" never reaches here (it means thinking off,
// handled by the caller); an unrecognized effort returns nullopt, i.e. "thinking on, template
// default effort", rather than an error -- a client inventing a level should get an answer, not a
// rejection.
std::optional<std::string> TemplateEffortFor(const std::string& effort) {
  if (effort == "minimal" || effort == "low") return std::string("low");
  if (effort == "medium") return std::string("medium");
  if (effort == "high" || effort == "xhigh" || effort == "max") return std::string("xhigh");
  return std::nullopt;
}

// Shared validator for the two "a token budget this server has nothing to spend" fields
// (`reasoning.max_tokens`, `thinking.budget_tokens`): validated so a malformed body is still a
// clean 400, then ignored -- neither is listed in `supported_parameters`.
void ValidateOptionalTokenBudget(const nlohmann::json& obj, const char* key, const char* context) {
  if (!obj.contains(key) || obj.at(key).is_null()) return;
  if (!obj.at(key).is_number_integer() || obj.at(key).get<int64_t>() < 0) {
    throw ApiError{400, "invalid_request_error",
                    std::string("'") + context + "." + key + "' must be an integer >= 0"};
  }
}

bool ParseStream(const nlohmann::json& body) {
  if (!body.contains("stream") || body.at("stream").is_null()) return false;
  if (!body.at("stream").is_boolean()) throw ApiError{400, "invalid_request_error", "'stream' must be a boolean"};
  return body.at("stream").get<bool>();
}

// `stream_options: {"include_usage": bool}` -- parsed and validated unconditionally (independent
// of `stream`): a non-streaming request carrying this field is accepted and the result simply goes
// unused (see ChatCompletionRequest::stream_options_include_usage's own doc comment for why
// tolerating it is the friendlier choice over OpenAI's own stricter rejection).
bool ParseStreamOptions(const nlohmann::json& body) {
  if (!body.contains("stream_options") || body.at("stream_options").is_null()) return false;
  const nlohmann::json& so = body.at("stream_options");
  if (!so.is_object()) {
    throw ApiError{400, "invalid_request_error", "'stream_options' must be an object"};
  }
  bool include_usage = false;
  if (so.contains("include_usage") && !so.at("include_usage").is_null()) {
    if (!so.at("include_usage").is_boolean()) {
      throw ApiError{400, "invalid_request_error", "'stream_options.include_usage' must be a boolean"};
    }
    include_usage = so.at("include_usage").get<bool>();
  }
  return include_usage;
}

}  // namespace

nlohmann::json ErrorBody(const ApiError& err) {
  return {{"error", {{"message", err.message}, {"type", err.type}, {"param", nullptr}, {"code", nullptr}}}};
}

bool ResolveEnableThinking(const nlohmann::json& chat_template_kwargs, bool default_thinking) {
  if (!chat_template_kwargs.contains("enable_thinking") ||
      chat_template_kwargs.at("enable_thinking").is_null()) {
    return default_thinking;
  }
  const nlohmann::json& v = chat_template_kwargs.at("enable_thinking");
  return v.is_boolean() ? v.get<bool>() : default_thinking;
}

bool ResolveEnableThinking(const ThinkingControls& thinking, bool default_thinking) {
  return thinking.enabled.value_or(default_thinking);
}

ThinkingControls ParseThinkingControls(const nlohmann::json& body, bool allow_numeric_effort) {
  ThinkingControls out;
  if (!body.is_object()) return out;
  // A dialect that takes a numeric effort (ModelDialect::numeric_reasoning_effort) also wants the raw value (any JSON type, the
  // dialect's own resolver validates it); `template_effort` stays unset for it.
  if (allow_numeric_effort) out.request_effort = Inkling2RequestEffort(body);

  // Everything is validated up front, whatever the precedence below ends up reading: a caller that
  // sends a malformed `thinking` object alongside a well-formed `reasoning` one still gets the 400
  // its malformed field earned, rather than silent acceptance because a higher-precedence field
  // happened to answer the question first.

  // 1. chat_template_kwargs.enable_thinking -- deliberately NOT validated (a non-boolean is
  //    tolerated and falls through to the next source, exactly as ResolveEnableThinking(json, bool)
  //    has always tolerated it: chat_template_kwargs is an opaque passthrough to the template).
  std::optional<bool> ctk_enabled;
  if (body.contains("chat_template_kwargs") && body.at("chat_template_kwargs").is_object()) {
    const nlohmann::json& ctk = body.at("chat_template_kwargs");
    if (ctk.contains("enable_thinking") && ctk.at("enable_thinking").is_boolean()) {
      ctk_enabled = ctk.at("enable_thinking").get<bool>();
    }
  }

  // 2. reasoning: {"enabled", "effort", "exclude", "max_tokens"} (OpenRouter's unified field).
  std::optional<bool> reasoning_enabled;
  std::optional<std::string> reasoning_effort_in_object;
  if (body.contains("reasoning") && !body.at("reasoning").is_null()) {
    const nlohmann::json& r = body.at("reasoning");
    if (!r.is_object()) {
      throw ApiError{400, "invalid_request_error", "'reasoning' must be an object"};
    }
    if (r.contains("enabled") && !r.at("enabled").is_null()) {
      if (!r.at("enabled").is_boolean()) {
        throw ApiError{400, "invalid_request_error", "'reasoning.enabled' must be a boolean"};
      }
      reasoning_enabled = r.at("enabled").get<bool>();
    }
    if (allow_numeric_effort && r.contains("effort") && r.at("effort").is_number()) {
      reasoning_effort_in_object = NumericEffortKey(r.at("effort"));
    } else if (r.contains("effort") && !r.at("effort").is_null()) {
      if (!r.at("effort").is_string()) {
        throw ApiError{400, "invalid_request_error", "'reasoning.effort' must be a string"};
      }
      reasoning_effort_in_object = NormalizeEffort(r.at("effort").get<std::string>());
      if (reasoning_effort_in_object->empty()) {
        throw ApiError{400, "invalid_request_error", "'reasoning.effort' must be a non-empty string"};
      }
    }
    if (r.contains("exclude") && !r.at("exclude").is_null()) {
      if (!r.at("exclude").is_boolean()) {
        throw ApiError{400, "invalid_request_error", "'reasoning.exclude' must be a boolean"};
      }
      if (r.at("exclude").get<bool>()) out.include_reasoning = false;
    }
    ValidateOptionalTokenBudget(r, "max_tokens", "reasoning");
  }

  // 3. thinking: {"type": "enabled"|"disabled"} (Anthropic's own shape, which several
  //    OpenAI-compatible gateways mirror verbatim).
  std::optional<bool> thinking_type_enabled;
  if (body.contains("thinking") && !body.at("thinking").is_null()) {
    const nlohmann::json& t = body.at("thinking");
    if (!t.is_object()) {
      throw ApiError{400, "invalid_request_error", "'thinking' must be an object"};
    }
    if (t.contains("type") && !t.at("type").is_null()) {
      if (!t.at("type").is_string()) {
        throw ApiError{400, "invalid_request_error", "'thinking.type' must be a string"};
      }
      const std::string type = t.at("type").get<std::string>();
      if (type == "enabled") {
        thinking_type_enabled = true;
      } else if (type == "disabled") {
        thinking_type_enabled = false;
      } else {
        throw ApiError{400, "invalid_request_error",
                        "'thinking.type' must be \"enabled\" or \"disabled\""};
      }
    }
    ValidateOptionalTokenBudget(t, "budget_tokens", "thinking");
  }

  // 4. enable_thinking (top level) -- vLLM/SGLang and several local servers accept this directly.
  std::optional<bool> top_enable_thinking;
  if (body.contains("enable_thinking") && !body.at("enable_thinking").is_null()) {
    if (!body.at("enable_thinking").is_boolean()) {
      throw ApiError{400, "invalid_request_error", "'enable_thinking' must be a boolean"};
    }
    top_enable_thinking = body.at("enable_thinking").get<bool>();
  }

  // 5. reasoning_effort (top level) -- OpenAI's own field name.
  std::optional<std::string> top_effort;
  if (allow_numeric_effort && body.contains("reasoning_effort") && body.at("reasoning_effort").is_number()) {
    top_effort = NumericEffortKey(body.at("reasoning_effort"));
  } else if (body.contains("reasoning_effort") && !body.at("reasoning_effort").is_null()) {
    if (!body.at("reasoning_effort").is_string()) {
      throw ApiError{400, "invalid_request_error", "'reasoning_effort' must be a string"};
    }
    top_effort = NormalizeEffort(body.at("reasoning_effort").get<std::string>());
    if (top_effort->empty()) {
      throw ApiError{400, "invalid_request_error", "'reasoning_effort' must be a non-empty string"};
    }
  }

  // include_reasoning: OpenRouter's legacy boolean spelling of `reasoning.exclude`, inverted.
  // Orthogonal to the on/off question -- it only decides whether the TEXT comes back.
  if (body.contains("include_reasoning") && !body.at("include_reasoning").is_null()) {
    if (!body.at("include_reasoning").is_boolean()) {
      throw ApiError{400, "invalid_request_error", "'include_reasoning' must be a boolean"};
    }
    if (!body.at("include_reasoning").get<bool>()) out.include_reasoning = false;
  }

  // Precedence (see ParseThinkingControls's own doc comment for why this order).
  if (ctk_enabled) {
    out.enabled = ctk_enabled;
  } else if (reasoning_enabled) {
    out.enabled = reasoning_enabled;
  } else if (reasoning_effort_in_object) {
    out.enabled = *reasoning_effort_in_object != "none";
  } else if (thinking_type_enabled) {
    out.enabled = thinking_type_enabled;
  } else if (top_enable_thinking) {
    out.enabled = top_enable_thinking;
  } else if (top_effort) {
    out.enabled = *top_effort != "none";
  }

  // The effort level itself is independent of which field answered the on/off question: the
  // object's own `effort` wins over the top-level one, and "none" is an off-switch, not a level.
  const std::optional<std::string>& effort =
      reasoning_effort_in_object ? reasoning_effort_in_object : top_effort;
  if (effort && *effort != "none") out.template_effort = TemplateEffortFor(*effort);

  return out;
}

ChatCompletionRequest ParseChatCompletionRequest(const nlohmann::json& body,
                                                  const SamplingParams& sampling_defaults,
                                                  const vision::ImageProcessorConfig& image_cfg,
                                                  bool numeric_reasoning_effort) {
  if (!body.is_object()) throw ApiError{400, "invalid_request_error", "request body must be a JSON object"};

  ChatCompletionRequest req;
  if (body.contains("model") && !body.at("model").is_null()) {
    req.model = RequireString(body, "model", "chat completion request");
  }

  const nlohmann::json& messages = RequireField(body, "messages", "chat completion request");
  if (!messages.is_array() || messages.empty()) {
    throw ApiError{400, "invalid_request_error", "'messages' must be a non-empty array"};
  }
  // Counts every image content part across the WHOLE request (every message), not per-message --
  // kMaxImagesPerRequest is a request-wide cap (docs/server.md's "Images").
  size_t image_count = 0, audio_count = 0;
  for (const auto& m : messages) {
    if (!m.is_object()) throw ApiError{400, "invalid_request_error", "messages[] entries must be objects"};
    const std::string role = RequireString(m, "role", "messages[]");
    if (role != "system" && role != "user" && role != "assistant" && role != "tool" && role != "function") {
      throw ApiError{400, "invalid_request_error",
                      "messages[].role '" + role + "' is not supported (must be one of "
                      "system/user/assistant/tool/function)"};
    }

    ChatMessage cm;
    cm.role = role;

    std::vector<ToolCallOut> tool_calls;
    if (role == "assistant" && m.contains("tool_calls") && !m.at("tool_calls").is_null()) {
      if (!m.at("tool_calls").is_array()) {
        throw ApiError{400, "invalid_request_error", "messages[].tool_calls must be an array"};
      }
      tool_calls = ParseToolCallsField(m.at("tool_calls"));
    }

    // content: required for every role except an assistant message that is a pure tool call
    // (tool_calls non-empty, content omitted/null -- OpenAI's own shape for that turn).
    const bool content_optional = role == "assistant" && !tool_calls.empty();
    if (!m.contains("content") || m.at("content").is_null()) {
      if (!content_optional) {
        throw ApiError{400, "invalid_request_error", "messages[]: missing 'content'"};
      }
      cm.content = std::nullopt;
    } else {
      std::string text;
      std::vector<ContentPart> parts;
      ParseMessageContent(m.at("content"), role, image_cfg, &image_count, &audio_count, &text, &parts);
      cm.content = std::move(text);
      cm.content_parts = std::move(parts);
    }
    cm.tool_calls = std::move(tool_calls);

    // Multi-turn reasoning_content replay (task item 5e): accepted on any role (the chat template
    // only ever reads it on an assistant turn, chat_template.jinja's own `elif message.role ==
    // "assistant"` branch -- attaching it to another role's message is harmless, just never read),
    // validated as a string when present so a caller sending e.g. an object gets a clear 400 rather
    // than a confusing template render failure.
    if (m.contains("reasoning_content") && !m.at("reasoning_content").is_null()) {
      cm.reasoning_content = RequireString(m, "reasoning_content", "messages[]");
    }

    if (role == "tool") {
      cm.tool_call_id = RequireString(m, "tool_call_id", "messages[] (role \"tool\")");
    } else if (role == "function") {
      // Legacy pre-"tools" OpenAI function-calling shape: identifies the call by function name
      // rather than an id (there was no tool_call_id concept yet). Accepted for API completeness.
      // CORRECTION (review finding, 2026-09-20): chat_template.jinja has NO "function" branch at
      // all -- only system/user/assistant/tool -- so this role is remapped to "tool" by
      // Engine::RunRequest (engine.cpp) before rendering, rather than being passed through as-is
      // (the previous claim here, that the template "looks at `content` for either `tool`/
      // `function` role", was never true: an unmapped "function" role hit the template's own
      // `raise_exception('Unexpected message role.')` and 500'd). `name` still carries no template
      // effect either way -- kept purely so a caller round-tripping the legacy shape doesn't 400.
      cm.name = RequireString(m, "name", "messages[] (role \"function\")");
    }

    req.messages.push_back(std::move(cm));
  }

  req.sampling = ParseSampling(body, sampling_defaults);
  req.max_tokens = ParseMaxTokens(body);
  req.stop = ParseStop(body);
  req.stream = ParseStream(body);
  req.stream_options_include_usage = ParseStreamOptions(body);

  if (body.contains("chat_template_kwargs") && !body.at("chat_template_kwargs").is_null()) {
    if (!body.at("chat_template_kwargs").is_object()) {
      throw ApiError{400, "invalid_request_error", "'chat_template_kwargs' must be an object"};
    }
    req.chat_template_kwargs = body.at("chat_template_kwargs");
  }
  if (body.contains("tools") && !body.at("tools").is_null()) {
    if (!body.at("tools").is_array()) throw ApiError{400, "invalid_request_error", "'tools' must be an array"};
    // Shape-validate each entry (review finding, 2026-09-20): previously only `is_array()` was
    // checked, unlike tool_choice's own strict validation below. Consequences of leaving a
    // malformed entry unvalidated: (a) it would reach chat_template.jinja's tool-rendering loop
    // and raise there, surfacing as an uninformative 500 instead of a clear 400; (b) worse, it
    // still sets Engine::RunRequest's tool_mode (any non-empty `tools`), while `known_names`
    // (built from `t.at("function").at("name")`, engine.cpp) silently comes out empty for entries
    // missing that shape -- and DropUnknownToolCalls (tool_call_parser.cpp) treats an empty
    // known_names list as "no filter configured" and returns early, passing through ANY
    // model-emitted call name unfiltered, the exact opposite of the intended "drop calls to
    // undefined tools" behavior.
    for (const auto& t : body.at("tools")) {
      if (!t.is_object() || !t.contains("type") || t.at("type") != "function" ||
          !t.contains("function") || !t.at("function").is_object() ||
          !t.at("function").contains("name") || !t.at("function").at("name").is_string()) {
        throw ApiError{400, "invalid_request_error",
                        "each 'tools[]' entry must be {\"type\":\"function\",\"function\":"
                        "{\"name\":...}}"};
      }
    }
    req.tools = body.at("tools");
  }
  req.tool_choice = ParseToolChoice(body, req.tools);
  // Parsed AFTER chat_template_kwargs above, since its highest-precedence source lives inside it.
  req.thinking = ParseThinkingControls(body, numeric_reasoning_effort);

  return req;
}

CompletionRequest ParseCompletionRequest(const nlohmann::json& body,
                                          const SamplingParams& sampling_defaults) {
  if (!body.is_object()) throw ApiError{400, "invalid_request_error", "request body must be a JSON object"};

  CompletionRequest req;
  if (body.contains("model") && !body.at("model").is_null()) {
    req.model = RequireString(body, "model", "completion request");
  }
  req.prompt = RequireString(body, "prompt", "completion request");

  req.sampling = ParseSampling(body, sampling_defaults);
  req.max_tokens = ParseMaxTokens(body);
  req.stop = ParseStop(body);
  req.stream = ParseStream(body);
  req.stream_options_include_usage = ParseStreamOptions(body);
  return req;
}

std::string GenerateRequestId(const char* prefix) {
  static std::mutex rng_mu;
  static std::mt19937_64 rng(std::random_device{}());
  uint64_t r;
  {
    std::lock_guard<std::mutex> lock(rng_mu);
    r = rng();
  }
  char buf[24];
  std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(r));
  return std::string(prefix) + buf;
}

namespace {

// `usage.completion_tokens_details.reasoning_tokens` -- added iff `usage.reasoning_tokens` is set,
// so every builder below shares this exact "omit when not applicable" rule instead of repeating it
// (task item 5f: a thinking-off response's usage object stays byte-identical to before this field
// existed).
nlohmann::json BuildUsageJson(const UsageStats& usage) {
  nlohmann::json out = {{"prompt_tokens", usage.prompt_tokens},
                        {"completion_tokens", usage.completion_tokens},
                        {"total_tokens", usage.TotalTokens()}};
  if (usage.reasoning_tokens) {
    out["completion_tokens_details"] = {{"reasoning_tokens", *usage.reasoning_tokens}};
  }
  return out;
}

}  // namespace

// Model metadata (docs/server.md's "Model metadata" section, task item 1): every field beyond
// {id, object, created, owned_by} is an r4dx extension -- different clients read different ones, so
// this emits the common set several inference servers already use:
//   context_length / max_model_len / max_completion_tokens -- this server's own `--max-ctx`
//     (`max_ctx`), under three different names because different client libraries look for
//     different ones (vLLM's OpenAI-compatible server uses `max_model_len`; some clients probe
//     `context_length`; `max_completion_tokens` mirrors the request-side field name).
//   meta.n_ctx / meta.n_ctx_train -- llama.cpp `/v1/models` shape: `n_ctx` is this server's
//     configured `--max-ctx`, `n_ctx_train` is the checkpoint's own native limit
//     (kModelNativeContextLength -- see that constant's own doc comment for why it is not read
//     from the loaded container).
//   capabilities -- what this server actually does: plain completion, chat (the chat template),
//     tool_use (`tools`/`tool_choice`, docs/server.md's "Tool calls"), reasoning
//     (`chat_template_kwargs.enable_thinking`, docs/server.md's "reasoning_content"), and -- only
//     when the loaded container's vision tower is resident (`has_vision`) -- image.
//   supported_parameters -- exactly the request fields ParseChatCompletionRequest/ParseSampling/
//     etc. actually parse (openai_types.cpp): sampling (`temperature`/`top_p`/`top_k`/`min_p`/
//     `seed`), generation length (`max_tokens`/`max_completion_tokens`), `stop`, `stream`/
//     `stream_options`, tool calling (`tools`/`tool_choice`), and `chat_template_kwargs`. Anything
//     NOT in this list (e.g. `logprobs`, `presence_penalty`) is silently ignored by this server
//     today, so it is deliberately left out rather than falsely advertised.
//   architecture -- what goes in and what comes out: text out always, text in always, plus image
//     in when `has_vision` (ModelInputModalities, below -- the one writer of that list).
//   top_provider / reasoning -- the OpenRouter-shaped capability block, the one machine-readable
//     form several clients (and Unsloth Studio's own openrouter_model_capabilities mapper) already
//     know how to read: context/output limits and whether thinking is supported, default-on
//     (`--think`) and optional. See docs/server.md's "Client compatibility: Unsloth Studio".
nlohmann::json ModelInputModalities(bool has_vision, bool has_audio) {
  nlohmann::json out = nlohmann::json::array({"text"});
  if (has_vision) out.push_back("image");
  if (has_audio) out.push_back("audio");
  return out;
}

nlohmann::json ModelSupportedReasoningEfforts() {
  // The full de-facto scale, because ParseThinkingControls accepts every one of these: "none"
  // turns thinking off and each other level maps onto one of chat_template.jinja's own three
  // (TemplateEffortFor, above). Advertising a level this server silently ignored would be the
  // same false advertising `supported_parameters` exists to avoid.
  return nlohmann::json::array({"none", "minimal", "low", "medium", "high", "xhigh", "max"});
}

nlohmann::json BuildModelEntryJson(const std::string& model_id, int64_t created_unix,
                                    int64_t max_ctx, bool default_thinking, bool has_vision,
                                    bool has_audio, int64_t n_ctx_train) {
  nlohmann::json capabilities =
      nlohmann::json::array({"completion", "chat", "tool_use", "reasoning"});
  if (has_vision) capabilities.push_back("image");
  if (has_audio) capabilities.push_back("audio");
  return {{"id", model_id},
          {"object", "model"},
          {"created", created_unix},
          {"owned_by", "r4dx"},
          {"context_length", max_ctx},
          {"max_model_len", max_ctx},
          {"max_completion_tokens", max_ctx},
          {"meta", {{"n_ctx", max_ctx}, {"n_ctx_train", n_ctx_train}}},
          {"capabilities", capabilities},
          // `modalities` -- a second, plainer spelling of the same "image" answer several clients
          // probe instead of (or in addition to) `architecture.input_modalities` (docs/vision.md).
          {"modalities", ModelInputModalities(has_vision, has_audio)},
          {"supported_parameters",
           nlohmann::json::array({"temperature", "top_p", "top_k", "min_p", "repetition_penalty", "seed", "max_tokens",
                                  "max_completion_tokens", "stop", "stream", "stream_options",
                                  "tools", "tool_choice", "chat_template_kwargs", "reasoning",
                                  "reasoning_effort", "include_reasoning", "enable_thinking",
                                  "thinking"})},
          // `is_moderated: false` -- nothing in this process filters or classifies a generation.
          {"top_provider",
           {{"context_length", max_ctx}, {"max_completion_tokens", max_ctx}, {"is_moderated", false}}},
          {"reasoning",
           {{"supported_efforts", ModelSupportedReasoningEfforts()},
            {"default_enabled", default_thinking},
            {"mandatory", false}}},
          {"architecture", {{"input_modalities", ModelInputModalities(has_vision, has_audio)},
                            {"output_modalities", nlohmann::json::array({"text"})}}}};
}

nlohmann::json BuildModelsResponse(const std::string& model_id, int64_t created_unix, int64_t max_ctx,
                                    bool default_thinking, bool has_vision, bool has_audio,
                                    int64_t n_ctx_train) {
  return {{"object", "list"},
          {"data", nlohmann::json::array({BuildModelEntryJson(model_id, created_unix, max_ctx, default_thinking,
                                                               has_vision, has_audio, n_ctx_train)})}};
}

nlohmann::json BuildTimingsJson(const TimingStats& timings) {
  const double prompt_per_second =
      timings.prompt_ms > 0.0 ? timings.prompt_n / (timings.prompt_ms / 1000.0) : 0.0;
  const double predicted_per_second =
      timings.predicted_ms > 0.0 ? timings.predicted_n / (timings.predicted_ms / 1000.0) : 0.0;
  nlohmann::json out = {{"prompt_n", timings.prompt_n},
                        {"prompt_ms", timings.prompt_ms},
                        {"prompt_per_second", prompt_per_second},
                        {"predicted_n", timings.predicted_n},
                        {"predicted_ms", timings.predicted_ms},
                        {"predicted_per_second", predicted_per_second}};
  if (timings.draft_n) {
    out["draft_n"] = *timings.draft_n;
    out["draft_n_accepted"] = timings.draft_n_accepted.value_or(0);
  }
  if (timings.image_n) {
    out["image_n"] = *timings.image_n;
    out["image_ms"] = timings.image_ms.value_or(0.0);
  }
  return out;
}

nlohmann::json BuildChatCompletionResponse(const std::string& id, const std::string& model_id,
                                            int64_t created_unix, const std::string& content,
                                            const std::string& finish_reason,
                                            const UsageStats& usage, const TimingStats& timings,
                                            const std::optional<std::string>& reasoning_content) {
  nlohmann::json message = {{"role", "assistant"}, {"content", content}};
  if (reasoning_content) message["reasoning_content"] = *reasoning_content;
  return {{"id", id},
          {"object", "chat.completion"},
          {"created", created_unix},
          {"model", model_id},
          {"choices", nlohmann::json::array({{{"index", 0},
                                               {"message", message},
                                               {"finish_reason", finish_reason}}})},
          {"usage", BuildUsageJson(usage)},
          {"timings", BuildTimingsJson(timings)}};
}

nlohmann::json BuildToolCallsJson(const std::vector<ToolCallOut>& tool_calls) {
  nlohmann::json arr = nlohmann::json::array();
  for (size_t i = 0; i < tool_calls.size(); ++i) {
    arr.push_back({{"index", static_cast<int64_t>(i)},
                    {"id", tool_calls[i].id},
                    {"type", "function"},
                    {"function", {{"name", tool_calls[i].name}, {"arguments", tool_calls[i].arguments_json}}}});
  }
  return arr;
}

nlohmann::json BuildChatCompletionResponse(const std::string& id, const std::string& model_id,
                                            int64_t created_unix,
                                            const std::optional<std::string>& content,
                                            const std::vector<ToolCallOut>& tool_calls,
                                            const std::string& finish_reason,
                                            const UsageStats& usage, const TimingStats& timings,
                                            const std::optional<std::string>& reasoning_content) {
  nlohmann::json message = {{"role", "assistant"}, {"content", content ? nlohmann::json(*content) : nlohmann::json(nullptr)}};
  if (!tool_calls.empty()) message["tool_calls"] = BuildToolCallsJson(tool_calls);
  if (reasoning_content) message["reasoning_content"] = *reasoning_content;
  return {{"id", id},
          {"object", "chat.completion"},
          {"created", created_unix},
          {"model", model_id},
          {"choices", nlohmann::json::array({{{"index", 0},
                                               {"message", message},
                                               {"finish_reason", finish_reason}}})},
          {"usage", BuildUsageJson(usage)},
          {"timings", BuildTimingsJson(timings)}};
}

nlohmann::json BuildChatCompletionChunk(const std::string& id, const std::string& model_id,
                                         int64_t created_unix, const nlohmann::json& delta,
                                         const std::optional<std::string>& finish_reason,
                                         bool include_usage_null,
                                         const std::optional<TimingStats>& timings) {
  nlohmann::json out = {{"id", id},
          {"object", "chat.completion.chunk"},
          {"created", created_unix},
          {"model", model_id},
          {"choices", nlohmann::json::array({{{"index", 0},
                                               {"delta", delta},
                                               {"finish_reason", finish_reason ? nlohmann::json(*finish_reason)
                                                                                : nlohmann::json(nullptr)}}})}};
  if (include_usage_null) out["usage"] = nullptr;
  if (timings) out["timings"] = BuildTimingsJson(*timings);
  return out;
}

nlohmann::json BuildChatCompletionUsageChunk(const std::string& id, const std::string& model_id,
                                              int64_t created_unix, const UsageStats& usage,
                                              const TimingStats& timings) {
  return {{"id", id},
          {"object", "chat.completion.chunk"},
          {"created", created_unix},
          {"model", model_id},
          {"choices", nlohmann::json::array()},
          {"usage", BuildUsageJson(usage)},
          {"timings", BuildTimingsJson(timings)}};
}

nlohmann::json BuildCompletionResponse(const std::string& id, const std::string& model_id,
                                        int64_t created_unix, const std::string& text,
                                        const std::string& finish_reason, const UsageStats& usage,
                                        const TimingStats& timings) {
  return {{"id", id},
          {"object", "text_completion"},
          {"created", created_unix},
          {"model", model_id},
          {"choices", nlohmann::json::array({{{"index", 0},
                                               {"text", text},
                                               {"logprobs", nullptr},
                                               {"finish_reason", finish_reason}}})},
          {"usage", BuildUsageJson(usage)},
          {"timings", BuildTimingsJson(timings)}};
}

nlohmann::json BuildCompletionChunk(const std::string& id, const std::string& model_id,
                                     int64_t created_unix, const std::string& text_delta,
                                     const std::optional<std::string>& finish_reason,
                                     bool include_usage_null,
                                     const std::optional<TimingStats>& timings) {
  nlohmann::json out = {{"id", id},
          {"object", "text_completion"},
          {"created", created_unix},
          {"model", model_id},
          {"choices", nlohmann::json::array({{{"index", 0},
                                               {"text", text_delta},
                                               {"logprobs", nullptr},
                                               {"finish_reason", finish_reason ? nlohmann::json(*finish_reason)
                                                                                : nlohmann::json(nullptr)}}})}};
  if (include_usage_null) out["usage"] = nullptr;
  if (timings) out["timings"] = BuildTimingsJson(*timings);
  return out;
}

nlohmann::json BuildCompletionUsageChunk(const std::string& id, const std::string& model_id,
                                          int64_t created_unix, const UsageStats& usage,
                                          const TimingStats& timings) {
  return {{"id", id},
          {"object", "text_completion"},
          {"created", created_unix},
          {"model", model_id},
          {"choices", nlohmann::json::array()},
          {"usage", BuildUsageJson(usage)},
          {"timings", BuildTimingsJson(timings)}};
}

}  // namespace r4dx::server
