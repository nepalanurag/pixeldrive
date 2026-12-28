#include "pixeldrive_core.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <queue>

#ifdef __ANDROID__
#include <jni.h>
#endif

namespace pixeldrive {

namespace {

constexpr char kMagic[4] = {'L', 'T', 'O', 'K'};
constexpr uint32_t kFormatVersion = 1;
constexpr size_t kHeaderSize = 32;
constexpr char kMetaspace[] = "\xE2\x96\x81"; // UTF-8 U+2581 LOWER ONE EIGHTH BLOCK
constexpr size_t kMetaspaceLen = 3;

inline bool read_u16_le(const uint8_t* data, size_t size, size_t& off, uint16_t& out) {
    if (off + 2 > size) return false;
    std::memcpy(&out, data + off, 2);
    off += 2;
    return true;
}

inline bool read_u32_le(const uint8_t* data, size_t size, size_t& off, uint32_t& out) {
    if (off + 4 > size) return false;
    std::memcpy(&out, data + off, 4);
    off += 4;
    return true;
}

inline bool read_i32_le(const uint8_t* data, size_t size, size_t& off, int32_t& out) {
    if (off + 4 > size) return false;
    std::memcpy(&out, data + off, 4);
    off += 4;
    return true;
}

inline uint64_t pack_pair(uint32_t left, uint32_t right) {
    return (static_cast<uint64_t>(left) << 32) | static_cast<uint64_t>(right);
}

inline bool is_added_token_id(uint32_t id, uint32_t vocab_size) {
    if (vocab_size >= 256000) {
        return id <= 216u || (id >= 255968u && id <= 255999u);
    }
    // Synthetic small LTOK tables treat IDs 0..4 and literal "\n" as added verbatim tokens.
    return id <= 4u;
}

// Returns UTF-8 sequence byte length at data[pos..size), or 1 for invalid bytes.
inline size_t utf8_char_len(const char* data, size_t size, size_t pos) {
    const uint8_t b0 = static_cast<uint8_t>(data[pos]);
    if (b0 < 0x80u) return 1;
    if ((b0 & 0xE0u) == 0xC0u && pos + 2 <= size) {
        const uint8_t b1 = static_cast<uint8_t>(data[pos + 1]);
        if ((b1 & 0xC0u) == 0x80u) return 2;
    } else if ((b0 & 0xF0u) == 0xE0u && pos + 3 <= size) {
        const uint8_t b1 = static_cast<uint8_t>(data[pos + 1]);
        const uint8_t b2 = static_cast<uint8_t>(data[pos + 2]);
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) return 3;
    } else if ((b0 & 0xF8u) == 0xF0u && pos + 4 <= size) {
        const uint8_t b1 = static_cast<uint8_t>(data[pos + 1]);
        const uint8_t b2 = static_cast<uint8_t>(data[pos + 2]);
        const uint8_t b3 = static_cast<uint8_t>(data[pos + 3]);
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) return 4;
    }
    return 1;
}

inline bool starts_with_metaspace(std::string_view s) {
    return s.size() >= kMetaspaceLen && std::memcmp(s.data(), kMetaspace, kMetaspaceLen) == 0;
}

inline bool is_ascii_ws(char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

struct HeapItem {
    uint32_t rank;
    int pos;
    int32_t left;
    int32_t right;
    uint32_t merged;

    bool operator>(const HeapItem& other) const {
        if (rank != other.rank) return rank > other.rank;
        return pos > other.pos;
    }
};

} // namespace

bool BpeTokenizer::load(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) return false;
    const std::streamsize len = ifs.tellg();
    if (len < static_cast<std::streamsize>(kHeaderSize)) return false;
    std::vector<uint8_t> buf(static_cast<size_t>(len));
    ifs.seekg(0, std::ios::beg);
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), len)) return false;
    return load_from_bytes(buf.data(), buf.size());
}

bool BpeTokenizer::load_from_bytes(const uint8_t* data, size_t size) {
    loaded_ = false;
    unk_id_ = -1;
    id_to_tok_.clear();
    tok_to_id_.clear();
    merges_.clear();
    added_tokens_.clear();
    for (auto& bucket : added_by_first_) bucket.clear();
    std::fill(std::begin(byte_token_ids_), std::end(byte_token_ids_), -1);

    if (!data || size < kHeaderSize) return false;
    if (std::memcmp(data, kMagic, 4) != 0) return false;

    size_t off = 4;
    uint32_t version = 0;
    uint32_t vocab_size = 0;
    uint32_t num_merges = 0;
    SpecialIds specials;
    if (!read_u32_le(data, size, off, version) || version != kFormatVersion) return false;
    if (!read_u32_le(data, size, off, vocab_size) || vocab_size == 0) return false;
    if (!read_u32_le(data, size, off, num_merges)) return false;
    if (!read_i32_le(data, size, off, specials.pad_id)) return false;
    if (!read_i32_le(data, size, off, specials.eos_id)) return false;
    if (!read_i32_le(data, size, off, specials.bos_id)) return false;
    if (!read_i32_le(data, size, off, specials.mask_id)) return false;

    if (vocab_size > 2'000'000u || num_merges > 5'000'000u) return false;

    id_to_tok_.resize(vocab_size);
    tok_to_id_.reserve(static_cast<size_t>(vocab_size));

    for (uint32_t tid = 0; tid < vocab_size; ++tid) {
        uint16_t byte_len = 0;
        if (!read_u16_le(data, size, off, byte_len)) return false;
        if (off + byte_len > size) return false;
        std::string tok(reinterpret_cast<const char*>(data + off), byte_len);
        off += byte_len;
        tok_to_id_.emplace(tok, static_cast<int32_t>(tid));
        id_to_tok_[tid] = std::move(tok);
    }

    // Validate exact remaining size for merges table (12 bytes per entry).
    const size_t merge_bytes = static_cast<size_t>(num_merges) * 12u;
    if (off + merge_bytes > size) return false;

    merges_.reserve(static_cast<size_t>(num_merges));
    for (uint32_t rank = 0; rank < num_merges; ++rank) {
        uint32_t left_id = 0, right_id = 0, merged_id = 0;
        if (!read_u32_le(data, size, off, left_id)) return false;
        if (!read_u32_le(data, size, off, right_id)) return false;
        if (!read_u32_le(data, size, off, merged_id)) return false;
        if (left_id >= vocab_size || right_id >= vocab_size || merged_id >= vocab_size) return false;
        merges_.emplace(pack_pair(left_id, right_id), MergeRule{rank, merged_id});
    }

    // Populate byte-fallback lookup table: <0x00>..<0xFF> map to 217 + byte (with 226 == '\t').
    char hex_buf[8];
    for (int b = 0; b < 256; ++b) {
        std::snprintf(hex_buf, sizeof(hex_buf), "<0x%02X>", b);
        auto it = tok_to_id_.find(std::string_view(hex_buf, 6));
        if (it != tok_to_id_.end()) {
            byte_token_ids_[b] = it->second;
        }
    }
    if (byte_token_ids_[0x09] < 0) {
        auto tab_it = tok_to_id_.find(std::string_view("\t", 1));
        if (tab_it != tok_to_id_.end()) {
            byte_token_ids_[0x09] = tab_it->second;
        } else if (vocab_size > 226u) {
            byte_token_ids_[0x09] = 226;
        }
    }
    if (auto unk_it = tok_to_id_.find(std::string_view("<unk>", 5)); unk_it != tok_to_id_.end()) {
        unk_id_ = unk_it->second;
    }

    // Collect added/special tokens (0..216 including '\n'=108, and 255968..255999) for verbatim split.
    for (uint32_t tid = 0; tid < vocab_size; ++tid) {
        const std::string& tok = id_to_tok_[tid];
        if (tok.empty()) continue;
        if (is_added_token_id(tid, vocab_size) || (vocab_size < 256000 && tok == "\n")) {
            added_tokens_.push_back(AddedToken{
                tok,
                static_cast<int32_t>(tid),
                static_cast<int32_t>(tid) == specials.mask_id,
            });
        }
    }
    std::sort(added_tokens_.begin(), added_tokens_.end(),
              [](const AddedToken& a, const AddedToken& b) {
                  if (a.text.size() != b.text.size()) return a.text.size() > b.text.size();
                  return a.id < b.id;
              });
    for (size_t i = 0; i < added_tokens_.size(); ++i) {
        added_by_first_[static_cast<uint8_t>(added_tokens_[i].text[0])].push_back(i);
    }

    vocab_size_ = vocab_size;
    num_merges_ = num_merges;
    specials_ = specials;
    loaded_ = true;
    return true;
}

std::vector<int32_t> BpeTokenizer::encode(std::string_view text) const {
    std::vector<int32_t> out;
    if (!loaded_ || text.empty()) return out;
    out.reserve(text.size() / 3 + 4);

    size_t seg_start = 0;
    size_t pos = 0;
    while (pos < text.size()) {
        const uint8_t b = static_cast<uint8_t>(text[pos]);
        const auto& bucket = added_by_first_[b];
        const AddedToken* matched = nullptr;
        if (!bucket.empty()) {
            const std::string_view rem = text.substr(pos);
            for (size_t idx : bucket) {
                const AddedToken& cand = added_tokens_[idx];
                if (rem.size() >= cand.text.size() &&
                    std::memcmp(rem.data(), cand.text.data(), cand.text.size()) == 0) {
                    matched = &cand;
                    break;
                }
            }
        }
        if (matched) {
            std::string_view seg = text.substr(seg_start, pos - seg_start);
            if (matched->lstrip) {
                while (!seg.empty() && is_ascii_ws(seg.back())) {
                    seg.remove_suffix(1);
                }
            }
            if (!seg.empty()) {
                encode_plain_segment(seg, out);
            }
            out.push_back(matched->id);
            pos += matched->text.size();
            seg_start = pos;
        } else {
            ++pos;
        }
    }
    if (seg_start < text.size()) {
        encode_plain_segment(text.substr(seg_start), out);
    }
    return out;
}

void BpeTokenizer::encode_plain_segment(std::string_view seg, std::vector<int32_t>& out) const {
    if (seg.empty()) return;

    // 1. Replace ASCII ' ' with UTF-8 "▁" (\xE2\x96\x81).
    std::string norm;
    norm.reserve(seg.size() + kMetaspaceLen + 8);
    // 2. Prepend "▁" ONLY if normalized segment does NOT already start with "▁".
    const bool already_starts_space = (seg[0] == ' ') || starts_with_metaspace(seg);
    if (!already_starts_space) {
        norm.append(kMetaspace, kMetaspaceLen);
    }
    for (char c : seg) {
        if (c == ' ') {
            norm.append(kMetaspace, kMetaspaceLen);
        } else {
            norm.push_back(c);
        }
    }

    // 3. Split into pieces on "▁", keeping "▁" attached to the start of each piece.
    size_t piece_start = 0;
    size_t pos = 0;
    while (pos < norm.size()) {
        if (pos > piece_start &&
            pos + kMetaspaceLen <= norm.size() &&
            std::memcmp(norm.data() + pos, kMetaspace, kMetaspaceLen) == 0) {
            encode_piece(std::string_view(norm.data() + piece_start, pos - piece_start), out);
            piece_start = pos;
            pos += kMetaspaceLen;
        } else {
            ++pos;
        }
    }
    if (piece_start < norm.size()) {
        encode_piece(std::string_view(norm.data() + piece_start, norm.size() - piece_start), out);
    }
}

void BpeTokenizer::encode_piece(std::string_view piece, std::vector<int32_t>& out) const {
    if (piece.empty()) return;

    std::vector<int32_t> ids;
    ids.reserve(piece.size());

    size_t pos = 0;
    while (pos < piece.size()) {
        const size_t clen = utf8_char_len(piece.data(), piece.size(), pos);
        const std::string_view key(piece.data() + pos, clen);
        auto it = tok_to_id_.find(key);
        if (it != tok_to_id_.end()) {
            ids.push_back(it->second);
        } else {
            for (size_t k = 0; k < clen; ++k) {
                const uint8_t byte = static_cast<uint8_t>(piece[pos + k]);
                const int32_t btid = byte_token_ids_[byte];
                if (btid >= 0) {
                    ids.push_back(btid);
                } else if (unk_id_ >= 0) {
                    ids.push_back(unk_id_);
                }
            }
        }
        pos += clen;
    }

    const int n = static_cast<int>(ids.size());
    if (n <= 1) {
        for (int32_t id : ids) out.push_back(id);
        return;
    }

    // Priority-queue BPE merge loop matching exact Hugging Face rank order.
    constexpr int kStackN = 64;
    int stack_prev[kStackN];
    int stack_next[kStackN];
    uint8_t stack_alive[kStackN];
    std::vector<int> heap_prev;
    std::vector<int> heap_next;
    std::vector<uint8_t> heap_alive;
    int* prev = stack_prev;
    int* next = stack_next;
    uint8_t* alive = stack_alive;
    if (n > kStackN) {
        heap_prev.resize(static_cast<size_t>(n));
        heap_next.resize(static_cast<size_t>(n));
        heap_alive.resize(static_cast<size_t>(n), 1);
        prev = heap_prev.data();
        next = heap_next.data();
        alive = heap_alive.data();
    } else {
        std::fill_n(alive, n, static_cast<uint8_t>(1));
    }

    std::vector<HeapItem> pq_buf;
    pq_buf.reserve(static_cast<size_t>(n));
    std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> pq(
        std::greater<HeapItem>{}, std::move(pq_buf));

    for (int i = 0; i < n; ++i) {
        prev[i] = i - 1;
        next[i] = i + 1;
    }
    for (int i = 0; i + 1 < n; ++i) {
        auto it = merges_.find(pack_pair(static_cast<uint32_t>(ids[static_cast<size_t>(i)]),
                                         static_cast<uint32_t>(ids[static_cast<size_t>(i + 1)])));
        if (it != merges_.end()) {
            pq.push(HeapItem{it->second.rank, i, ids[static_cast<size_t>(i)],
                             ids[static_cast<size_t>(i + 1)], it->second.merged_id});
        }
    }

    while (!pq.empty()) {
        const HeapItem top = pq.top();
        pq.pop();
        const int i = top.pos;
        const int j = next[i];
        if (!alive[i] || j >= n || !alive[j]) continue;
        if (ids[static_cast<size_t>(i)] != top.left || ids[static_cast<size_t>(j)] != top.right) continue;

        ids[static_cast<size_t>(i)] = static_cast<int32_t>(top.merged);
        alive[j] = 0;
        const int nj = next[j];
        next[i] = nj;
        if (nj < n) {
            prev[nj] = i;
            auto it = merges_.find(pack_pair(static_cast<uint32_t>(ids[static_cast<size_t>(i)]),
                                             static_cast<uint32_t>(ids[static_cast<size_t>(nj)])));
            if (it != merges_.end()) {
                pq.push(HeapItem{it->second.rank, i, ids[static_cast<size_t>(i)],
                                 ids[static_cast<size_t>(nj)], it->second.merged_id});
            }
        }
        const int pi = prev[i];
        if (pi >= 0) {
            auto it = merges_.find(pack_pair(static_cast<uint32_t>(ids[static_cast<size_t>(pi)]),
                                             static_cast<uint32_t>(ids[static_cast<size_t>(i)])));
            if (it != merges_.end()) {
                pq.push(HeapItem{it->second.rank, pi, ids[static_cast<size_t>(pi)],
                                 ids[static_cast<size_t>(i)], it->second.merged_id});
            }
        }
    }

    for (int i = 0; i < n; ++i) {
        if (alive[i]) {
            out.push_back(ids[static_cast<size_t>(i)]);
        }
    }
}

} // namespace pixeldrive

#ifdef __ANDROID__
namespace {

// Converts Java JNI Modified UTF-8 (CESU-8 surrogate pairs for astral codepoints like emoji)
// into standard UTF-8 bytes so token lookup matches Hugging Face byte-for-byte on Android.
std::string cesu8_to_utf8(const char* src, size_t len) {
    std::string dst;
    dst.reserve(len);
    size_t i = 0;
    while (i < len) {
        const uint8_t b0 = static_cast<uint8_t>(src[i]);
        // Detect 6-byte surrogate pair: ED A0..AF 80..BF ED B0..BF 80..BF
        if (b0 == 0xEDu && i + 6 <= len) {
            const uint8_t b1 = static_cast<uint8_t>(src[i + 1]);
            const uint8_t b2 = static_cast<uint8_t>(src[i + 2]);
            const uint8_t b3 = static_cast<uint8_t>(src[i + 3]);
            const uint8_t b4 = static_cast<uint8_t>(src[i + 4]);
            const uint8_t b5 = static_cast<uint8_t>(src[i + 5]);
            if (b1 >= 0xA0u && b1 <= 0xAFu && (b2 & 0xC0u) == 0x80u &&
                b3 == 0xEDu && b4 >= 0xB0u && b4 <= 0xBFu && (b5 & 0xC0u) == 0x80u) {
                const uint32_t high = 0xD800u | ((b1 & 0x0Fu) << 6) | (b2 & 0x3Fu);
                const uint32_t low = 0xDC00u | ((b4 & 0x0Fu) << 6) | (b5 & 0x3Fu);
                const uint32_t cp = 0x10000u + (((high - 0xD800u) << 10) | (low - 0xDC00u));
                dst.push_back(static_cast<char>(0xF0u | ((cp >> 18) & 0x07u)));
                dst.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
                dst.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
                dst.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                i += 6;
                continue;
            }
        }
        // Detect Modified UTF-8 NUL (0xC0 0x80) -> literal 0x00.
        if (b0 == 0xC0u && i + 2 <= len && static_cast<uint8_t>(src[i + 1]) == 0x80u) {
            dst.push_back('\0');
            i += 2;
            continue;
        }
        dst.push_back(src[i]);
        ++i;
    }
    return dst;
}

std::string bpe_jstr(JNIEnv* env, jstring s) {
    if (!env || !s) return "";
    const jsize byte_len = env->GetStringUTFLength(s);
    if (byte_len <= 0) return "";
    const char* chars = env->GetStringUTFChars(s, nullptr);
    if (!chars) return "";
    std::string out = cesu8_to_utf8(chars, static_cast<size_t>(byte_len));
    env->ReleaseStringUTFChars(s, chars);
    return out;
}

} // namespace

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_pixeldrive_agent_nativecore_NativeCore_nativeLoadLayaTokenizer(
    JNIEnv* env,
    jclass /* clazz */,
    jstring path_j) {
    if (!env || !path_j) return 0L;
    const std::string path = bpe_jstr(env, path_j);
    if (path.empty()) return 0L;
    auto tok = std::make_unique<pixeldrive::BpeTokenizer>();
    if (!tok->load(path)) return 0L;
    return reinterpret_cast<jlong>(tok.release());
}

JNIEXPORT jintArray JNICALL
Java_com_pixeldrive_agent_nativecore_NativeCore_nativeEncodeLaya(
    JNIEnv* env,
    jclass /* clazz */,
    jlong handle,
    jstring text_j) {
    if (!env) return nullptr;
    if (handle == 0L || !text_j) {
        return env->NewIntArray(0);
    }
    const auto* tok = reinterpret_cast<const pixeldrive::BpeTokenizer*>(handle);
    if (!tok->is_loaded()) {
        return env->NewIntArray(0);
    }
    const std::string text = bpe_jstr(env, text_j);
    const std::vector<int32_t> ids = tok->encode(text);
    const jsize n = ids.size() > static_cast<size_t>(std::numeric_limits<jsize>::max())
        ? std::numeric_limits<jsize>::max()
        : static_cast<jsize>(ids.size());
    jintArray out = env->NewIntArray(n);
    if (!out) return nullptr;
    if (n > 0) {
        env->SetIntArrayRegion(out, 0, n, reinterpret_cast<const jint*>(ids.data()));
    }
    return out;
}

JNIEXPORT void JNICALL
Java_com_pixeldrive_agent_nativecore_NativeCore_nativeDestroyLayaTokenizer(
    JNIEnv* /* env */,
    jclass /* clazz */,
    jlong handle) {
    if (handle == 0L) return;
    auto* tok = reinterpret_cast<pixeldrive::BpeTokenizer*>(handle);
    delete tok;
}

} // extern "C"
#endif
