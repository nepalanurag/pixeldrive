#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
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

/**
 * Strided RGBA_8888 mean absolute error (steps strictly by prev_stride_bytes / curr_stride_bytes,
 * never width * 4, to safely handle GPU/HardwareBuffer row padding).
 */
float frame_diff_mae_strided_rgba(
    const uint8_t* prev_rgba,
    int prev_stride_bytes,
    const uint8_t* curr_rgba,
    int curr_stride_bytes,
    int width,
    int height);

/** Safe clamped strided RGBA_8888 crop copy. */
void crop_strided_rgba(
    const uint8_t* src_rgba,
    int src_w,
    int src_h,
    int src_stride_bytes,
    int left,
    int top,
    int right,
    int bottom,
    uint8_t* dst_rgba,
    int dst_stride_bytes);

/**
 * Computes left-35% vs right-35% interior BT.601 luminance asymmetry (L_right - L_left)
 * inside [left, top, right, bottom] inset by 15% on each side, stepping strictly by stride_bytes.
 */
float switch_luminance_asymmetry(
    const uint8_t* rgba,
    int src_w,
    int src_h,
    int stride_bytes,
    int left,
    int top,
    int right,
    int bottom);

/** True iff pre/post asymmetry have opposite signs and both exceed [min_magnitude]. */
bool switch_asymmetry_flipped(float pre_asym, float post_asym, float min_magnitude = 25.0f);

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

/** Static chrome node input matching ChromeFingerprint.ChromeNode (0..1000 bounds). */
struct ChromeNodeInput {
    std::string role;
    std::string view_id;
    std::string label;
    int left = 0;
    int top = 0;
    int right = 0;
    int bottom = 0;
    bool is_scrollable = false;
    bool is_selected = false;
    std::string class_name;
    bool is_transient_window = false;

    int center_x() const { return (left + right) / 2; }
    int center_y() const { return (top + bottom) / 2; }
};

/** App index candidate input matching PhoneIndex.resolveApp semantics. */
struct AppCandidateInput {
    std::string label;
    std::string package_name;
    std::vector<std::string> aliases;
    bool denied = false;
};

struct AppMatchResult {
    int index = -1;      // -1 = no match
    int kind = 0;        // 0 = none, 1 = EXACT, 2 = FUZZY
    float score = 0.0f;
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

/** 64-bit FNV-1a stable-chrome hash matching ChromeFingerprint.hashLong semantics. */
uint64_t chrome_fingerprint_fnv1a(
    std::string_view package_name,
    const std::vector<ChromeNodeInput>& nodes);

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

/**
 * Offline app-index matcher matching PhoneIndex.resolveApp semantics:
 * exact label/alias/package -> unprefixed exact -> package token -> bounded fuzzy >= 0.80.
 */
AppMatchResult resolve_app_match(
    std::string_view query,
    const std::vector<AppCandidateInput>& apps);

/** Sanitize single-line output strings (removes tabs/newlines/control chars; UTF-8 boundary safe). */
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
    struct TransparentStringHash {
        using is_transparent = void;
        size_t operator()(std::string_view s) const noexcept {
            return std::hash<std::string_view>{}(s);
        }
        size_t operator()(const std::string& s) const noexcept {
            return std::hash<std::string_view>{}(s);
        }
    };

    void encode_plain_segment(std::string_view seg, std::vector<int32_t>& out) const;
    void encode_piece(std::string_view piece, std::vector<int32_t>& out) const;

    bool loaded_ = false;
    uint32_t vocab_size_ = 0;
    uint32_t num_merges_ = 0;
    SpecialIds specials_;
    int32_t unk_id_ = -1;
    std::vector<std::string> id_to_tok_;
    std::unordered_map<std::string, int32_t, TransparentStringHash, std::equal_to<>> tok_to_id_;
    std::unordered_map<uint64_t, MergeRule> merges_;
    std::vector<AddedToken> added_tokens_;
    std::array<std::vector<size_t>, 256> added_by_first_{};
    int32_t byte_token_ids_[256];
};

} // namespace pixeldrive
