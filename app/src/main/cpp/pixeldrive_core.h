#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace pixeldrive {

constexpr int kLumaW = 36;
constexpr int kLumaH = 64;
constexpr size_t kLumaSize = static_cast<size_t>(kLumaW * kLumaH);

/**
 * Single-pass bilinear RGBA_8888 resize into [dst_rgba] plus 36x64 grayscale
 * luma extraction into [out_gray] (size >= gray_w * gray_h).
 * Uses ARM64 NEON when __ARM_NEON is defined.
 */
void downscale_rgba_to_scaled_and_luma(
    const uint8_t* src_rgba,
    int src_w,
    int src_h,
    int src_stride,
    uint8_t* dst_rgba,
    int dst_w,
    int dst_h,
    int dst_stride,
    uint8_t* out_gray,
    int gray_w,
    int gray_h);

/** Mean absolute error between two grayscale byte buffers in [0.0, 255.0]. */
float frame_diff_mae(const uint8_t* prev, const uint8_t* curr, size_t n);

/** Pure normalized UI node passed from AccessibilityService / Kotlin (0..1000 bounds). */
struct NodeInput {
    int index = 0;
    std::string label;
    std::string kind;
    std::string context;
    std::string view_id;
    int left = 0;
    int top = 0;
    int right = 0;
    int bottom = 0;
    int checked_state = -1;   // -1 = null, 0 = false, 1 = true
    int selected_state = -1;  // -1 = null, 0 = false, 1 = true

    int width() const { return right > left ? right - left : 0; }
    int height() const { return bottom > top ? bottom - top : 0; }
    int center_x() const { return (left + right) / 2; }
    int center_y() const { return (top + bottom) / 2; }
};

struct RankedNode {
    int index = 0;
    double score = 0.0;
    std::string zones;           // e.g. "card, mid" or "modal, mid" or "header, top, edge"
    std::string cluster_context; // inferred card/dialog title when missing or reinforced
    bool is_key_affordance = false;
};

/**
 * Classifies UI nodes into geometric zones (modal/header/card/fab/nav + top/mid/bot + edge),
 * clusters flat-hierarchy elements by spatial band without sibling bleeding, and ranks
 * candidates using BM25-style token prefix + char trigram + bounded Levenshtein + salience.
 */
std::vector<RankedNode> rank_and_cluster_nodes(
    const std::string& goal,
    const std::vector<NodeInput>& nodes,
    int limit);

/** 64-bit FNV-1a structural screen hash over foreground package, labels, bounds, and states. */
uint64_t screen_hash_fnv1a(const std::string& pkg, const std::vector<NodeInput>& nodes);

/** Concise before/after transition string for unseen-app History. */
std::string summarize_transition(
    bool changed,
    const std::string& switch_change,
    bool repeated_tap,
    const std::string& before_title,
    const std::string& after_title,
    const std::vector<NodeInput>& before_nodes,
    const std::vector<NodeInput>& after_nodes);

/** ASCII-folded lowercase normalizer with dash folding, whitespace collapse, and optional okay->ok. */
std::string ascii_fold_normalize(std::string_view raw, bool map_okay_to_ok = true);

/** Bounded Levenshtein distance; returns max_dist + 1 if distance exceeds max_dist. */
int bounded_levenshtein(std::string_view a, std::string_view b, int max_dist = 3);

/**
 * Fast label-vs-query match score matching AccessibilityMatchPolicy semantics:
 *   0 = exact, 5 = compact exact, 10+ = whole-word prefix, 30+ = whole-word contains,
 *   50+ = bounded fuzzy (query len >= 5), -1 = no match.
 */
int text_match_score(std::string_view label, std::string_view query);

/** Sanitize single-line output strings (removes tabs/newlines/control chars). */
std::string sanitize_inline(std::string_view raw, size_t max_chars);

/**
 * Compact LTOK v1 Metaspace + BPE + byte-fallback tokenizer matching ByunByun/laya-android
 * (Gemma-style 256k vocab, 580,604 merges). Immutable and thread-safe after load().
 */
class BpeTokenizer {
public:
    struct SpecialIds {
        int32_t pad_id = 0;
        int32_t eos_id = 1;
        int32_t bos_id = 2;
        int32_t mask_id = 4;
    };

    bool load(const std::string& path);
    bool load_from_bytes(const uint8_t* data, size_t size);

    bool is_loaded() const { return loaded_; }
    uint32_t vocab_size() const { return vocab_size_; }
    uint32_t num_merges() const { return num_merges_; }
    const SpecialIds& specials() const { return specials_; }

    /** Encodes UTF-8 text without adding BOS/EOS tokens. */
    std::vector<int32_t> encode(std::string_view text) const;

private:
    struct MergeRule {
        uint32_t rank;
        uint32_t merged_id;
    };
    struct AddedToken {
        std::string text;
        int32_t id;
        bool lstrip;
    };

    void encode_plain_segment(std::string_view seg, std::vector<int32_t>& out) const;
    void encode_piece(std::string_view piece, std::vector<int32_t>& out) const;

    bool loaded_ = false;
    uint32_t vocab_size_ = 0;
    uint32_t num_merges_ = 0;
    SpecialIds specials_;
    std::vector<std::string> id_to_tok_;
    std::unordered_map<std::string, int32_t> tok_to_id_;
    std::unordered_map<uint64_t, MergeRule> merges_;
    std::vector<AddedToken> added_tokens_;
    std::unordered_map<uint8_t, std::vector<size_t>> added_by_first_;
    int32_t byte_token_ids_[256];
};

} // namespace pixeldrive
