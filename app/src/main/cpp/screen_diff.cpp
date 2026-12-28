#include "pixeldrive_core.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef __ANDROID__
#include <jni.h>
#endif

namespace pixeldrive {

namespace {

inline void fnv1a_byte(uint64_t& h, uint8_t b) {
    h ^= static_cast<uint64_t>(b);
    h *= 1099511628211ULL;
}

inline void fnv1a_bytes(uint64_t& h, const void* data, size_t len) {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) fnv1a_byte(h, p[i]);
}

inline void fnv1a_str(uint64_t& h, std::string_view s) {
    fnv1a_bytes(h, s.data(), s.size());
    fnv1a_byte(h, 0xFF);
}

inline void fnv1a_i32(uint64_t& h, int32_t v) {
    fnv1a_bytes(h, &v, sizeof(v));
}

bool is_dialog_action_label(std::string_view norm) {
    return norm == "ok" || norm == "cancel" || norm == "accept" || norm == "allow" ||
           norm == "deny" || norm == "don't allow" || norm == "dont allow" ||
           norm == "move to trash" || norm == "move to bin" || norm == "delete" ||
           norm == "remove" || norm == "confirm" || norm == "continue" ||
           norm == "dismiss" || norm == "agree" || norm == "got it" || norm == "not now" ||
           norm == "yes" || norm == "no" || norm == "while using the app" || norm == "only this time";
}

bool has_modal_dismiss_controls(
    const std::vector<NodeInput>& nodes,
    const std::vector<std::string>& norm_labels) {
    for (size_t i = 0; i < nodes.size(); ++i) {
        const auto& n = nodes[i];
        if (n.left >= 80 && n.right <= 920 && n.center_y() >= 250 && n.center_y() <= 790) {
            if (is_dialog_action_label(norm_labels[i])) return true;
        }
    }
    return false;
}

int region_bucket(const NodeInput& n) {
    const int row = std::max(0, std::min(6, n.center_y() / 150));
    const int col = std::max(0, std::min(2, n.center_x() / 334));
    return row * 3 + col;
}

bool has_edit_node(const std::vector<NodeInput>& nodes) {
    for (const auto& n : nodes) {
        if (n.kind == "edit") return true;
    }
    return false;
}

bool eq_ci(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        const unsigned char ca = static_cast<unsigned char>(a[i]);
        const unsigned char cb = static_cast<unsigned char>(b[i]);
        const int la = (ca >= 'A' && ca <= 'Z') ? ca + 32 : ca;
        const int lb = (cb >= 'A' && cb <= 'Z') ? cb + 32 : cb;
        if (la != lb) return false;
    }
    return true;
}

inline bool is_word_ascii(unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
           (c >= '0' && c <= '9') || c == '_';
}

inline bool is_digit_ascii(unsigned char c) {
    return c >= '0' && c <= '9';
}

inline unsigned char to_lower_ascii(unsigned char c) {
    return (c >= 'A' && c <= 'Z') ? static_cast<unsigned char>(c + 32) : c;
}

std::string trim_lower_ascii(std::string_view raw) {
    size_t start = 0;
    size_t end = raw.size();
    while (start < end && std::isspace(static_cast<unsigned char>(raw[start]))) ++start;
    while (end > start && std::isspace(static_cast<unsigned char>(raw[end - 1]))) --end;
    std::string out;
    out.reserve(end - start);
    for (size_t i = start; i < end; ++i) {
        out.push_back(static_cast<char>(to_lower_ascii(static_cast<unsigned char>(raw[i]))));
    }
    return out;
}

std::string view_id_tail(std::string_view view_id) {
    size_t start = 0;
    size_t end = view_id.size();
    while (start < end && std::isspace(static_cast<unsigned char>(view_id[start]))) ++start;
    while (end > start && std::isspace(static_cast<unsigned char>(view_id[end - 1]))) --end;
    if (start >= end) return "";
    const std::string_view trimmed = view_id.substr(start, end - start);
    const size_t id_pos = trimmed.rfind(":id/");
    if (id_pos != std::string_view::npos && id_pos + 4 < trimmed.size()) {
        return trim_lower_ascii(trimmed.substr(id_pos + 4));
    }
    const size_t slash_pos = trimmed.rfind('/');
    if (slash_pos != std::string_view::npos && slash_pos + 1 < trimmed.size()) {
        return trim_lower_ascii(trimmed.substr(slash_pos + 1));
    }
    return trim_lower_ascii(trimmed);
}

bool contains_scrollable_class(std::string_view class_name, std::string_view role) {
    static constexpr std::array<std::string_view, 5> kScrollable = {
        "recyclerview", "listview", "viewpager2", "nestedscrollview", "webview",
    };
    const std::string cls = trim_lower_ascii(class_name);
    const std::string r = trim_lower_ascii(role);
    for (std::string_view needle : kScrollable) {
        if (cls.find(needle) != std::string::npos || r.find(needle) != std::string::npos) {
            return true;
        }
    }
    return false;
}

// Matches ChromeFingerprint.normalizeLabel regex:
//   (?i)\b\d+\+(?!\w)|\b\d+\b|\bunread\b|\bnew\b  ->  " ", then \s+ -> " ", trim, lowercase.
std::string normalize_chrome_label(std::string_view raw) {
    std::string out;
    out.reserve(raw.size());
    bool prev_space = true;
    auto push_space = [&]() {
        if (!prev_space) {
            out.push_back(' ');
            prev_space = true;
        }
    };
    auto match_ci_word = [&](size_t pos, std::string_view word) -> bool {
        if (pos + word.size() > raw.size()) return false;
        const size_t end = pos + word.size();
        if (end < raw.size() && is_word_ascii(static_cast<unsigned char>(raw[end]))) return false;
        for (size_t k = 0; k < word.size(); ++k) {
            if (to_lower_ascii(static_cast<unsigned char>(raw[pos + k])) !=
                static_cast<unsigned char>(word[k])) {
                return false;
            }
        }
        return true;
    };

    size_t i = 0;
    while (i < raw.size()) {
        const unsigned char c = static_cast<unsigned char>(raw[i]);
        const bool at_word_start = (i == 0) || !is_word_ascii(static_cast<unsigned char>(raw[i - 1]));
        if (at_word_start) {
            if (is_digit_ascii(c)) {
                size_t j = i;
                while (j < raw.size() && is_digit_ascii(static_cast<unsigned char>(raw[j]))) ++j;
                // \b\d+\+(?!\w)
                if (j < raw.size() && raw[j] == '+' &&
                    (j + 1 == raw.size() || !is_word_ascii(static_cast<unsigned char>(raw[j + 1])))) {
                    push_space();
                    i = j + 1;
                    continue;
                }
                // \b\d+\b
                if (j == raw.size() || !is_word_ascii(static_cast<unsigned char>(raw[j]))) {
                    push_space();
                    i = j;
                    continue;
                }
            } else if (match_ci_word(i, "unread")) {
                push_space();
                i += 6;
                continue;
            } else if (match_ci_word(i, "new")) {
                push_space();
                i += 3;
                continue;
            }
        }
        if (std::isspace(c)) {
            push_space();
        } else {
            out.push_back(static_cast<char>(to_lower_ascii(c)));
            prev_space = false;
        }
        ++i;
    }
    while (!out.empty() && out.back() == ' ') out.pop_back();
    return out;
}

inline int quantize_16(int v) {
    return (v / 16) * 16;
}

} // namespace

uint64_t screen_hash_fnv1a(const std::string& pkg, const std::vector<NodeInput>& nodes) {
    uint64_t h = 14695981039346656037ULL;
    fnv1a_str(h, pkg);
    for (const auto& n : nodes) {
        fnv1a_i32(h, n.index);
        fnv1a_str(h, n.label);
        fnv1a_str(h, n.kind);
        fnv1a_i32(h, n.checked_state);
        fnv1a_i32(h, n.selected_state);
        fnv1a_str(h, n.context);
        fnv1a_i32(h, n.center_x());
        fnv1a_i32(h, n.center_y());
    }
    return h;
}

uint64_t chrome_fingerprint_fnv1a(
    std::string_view package_name,
    const std::vector<ChromeNodeInput>& nodes) {
    std::vector<std::string> tuples;
    tuples.reserve(nodes.size());
    for (const auto& n : nodes) {
        if (n.is_transient_window) continue;
        if (n.is_scrollable || contains_scrollable_class(n.class_name, n.role)) continue;
        if (n.top > 180 && n.bottom < 850) continue;
        const std::string role = trim_lower_ascii(n.role);
        const std::string id_tail = view_id_tail(n.view_id);
        const std::string norm_label = normalize_chrome_label(n.label);
        const int qx = quantize_16(n.center_x());
        const int qy = quantize_16(n.center_y());
        std::string tuple;
        tuple.reserve(role.size() + id_tail.size() + norm_label.size() + 24);
        tuple += role;
        tuple.push_back('|');
        tuple += id_tail;
        tuple.push_back('|');
        tuple += norm_label;
        tuple.push_back('|');
        tuple += std::to_string(qx);
        tuple.push_back('|');
        tuple += std::to_string(qy);
        tuple.push_back('|');
        tuple.push_back(n.is_selected ? '1' : '0');
        tuples.push_back(std::move(tuple));
    }
    std::sort(tuples.begin(), tuples.end());

    uint64_t h = 14695981039346656037ULL;
    const std::string pkg_norm = trim_lower_ascii(package_name);
    fnv1a_bytes(h, pkg_norm.data(), pkg_norm.size());
    fnv1a_byte(h, '|');
    for (size_t i = 0; i < tuples.size(); ++i) {
        if (i > 0) fnv1a_byte(h, ';');
        fnv1a_bytes(h, tuples[i].data(), tuples[i].size());
    }
    return h;
}

std::string summarize_transition(
    bool changed,
    const std::string& switch_change,
    bool repeated_tap,
    const std::string& before_title,
    const std::string& after_title,
    const std::vector<NodeInput>& before_nodes,
    const std::vector<NodeInput>& after_nodes) {
    if (!switch_change.empty()) {
        std::string out = changed ? "screen changed, switch " : "tapped, switch ";
        out += switch_change;
        const size_t arrow = switch_change.find("->");
        if (arrow != std::string::npos) {
            out += ", state now ";
            out += switch_change.substr(arrow + 2);
        }
        return out;
    }
    if (!changed) {
        return repeated_tap ? "screen unchanged" : "tapped";
    }

    const std::string bt = sanitize_inline(before_title, 36);
    const std::string at = sanitize_inline(after_title, 36);
    if (!bt.empty() && !at.empty() && !eq_ci(bt, at)) {
        return bt + " -> " + at;
    }

    // Precompute normalized labels once instead of normalizing up to 4x per node.
    std::vector<std::string> before_norm;
    before_norm.reserve(before_nodes.size());
    for (const auto& n : before_nodes) {
        before_norm.push_back(ascii_fold_normalize(n.label, true));
    }
    std::vector<std::string> after_norm;
    after_norm.reserve(after_nodes.size());
    for (const auto& n : after_nodes) {
        after_norm.push_back(ascii_fold_normalize(n.label, true));
    }

    const bool before_modal = has_modal_dismiss_controls(before_nodes, before_norm);
    const bool after_modal = has_modal_dismiss_controls(after_nodes, after_norm);
    if (before_modal && !after_modal && after_nodes.size() >= before_nodes.size()) {
        return at.empty() ? "modal dismissed" : "modal dismissed -> " + at;
    }

    if (!has_edit_node(before_nodes) && has_edit_node(after_nodes)) {
        return "screen changed; now in chat";
    }

    // Detect list scroll + collect added/removed labels in one pass with reserved buckets.
    std::unordered_map<std::string_view, int> before_y;
    std::unordered_set<std::string> before_keys;
    std::unordered_set<std::string> after_keys;
    before_y.reserve(before_nodes.size() * 2 + 1);
    before_keys.reserve(before_nodes.size() * 2 + 1);
    after_keys.reserve(after_nodes.size() * 2 + 1);

    std::string typed_key;
    for (size_t i = 0; i < before_nodes.size(); ++i) {
        const auto& n = before_nodes[i];
        const std::string& key = before_norm[i];
        if (key.empty()) continue;
        typed_key.clear();
        typed_key.reserve(n.kind.size() + 1 + key.size());
        typed_key += n.kind;
        typed_key.push_back('|');
        typed_key += key;
        before_keys.insert(typed_key);
        if (n.label.size() >= 2) before_y.emplace(key, n.center_y());
    }

    int shifted = 0;
    int new_items = 0;
    int added_dialog_actions = 0;
    std::unordered_set<std::string_view> after_seen;
    after_seen.reserve(after_nodes.size() * 2 + 1);
    std::vector<std::string> added_display;
    added_display.reserve(3);
    for (size_t i = 0; i < after_nodes.size(); ++i) {
        const auto& n = after_nodes[i];
        const std::string& key = after_norm[i];
        if (key.empty()) continue;
        typed_key.clear();
        typed_key.reserve(n.kind.size() + 1 + key.size());
        typed_key += n.kind;
        typed_key.push_back('|');
        typed_key += key;
        after_keys.insert(typed_key);
        if (n.label.size() >= 2 && after_seen.insert(key).second) {
            auto it = before_y.find(key);
            if (it != before_y.end()) {
                if (std::abs(n.center_y() - it->second) >= 40) ++shifted;
            } else {
                ++new_items;
            }
        }
        if (before_keys.find(typed_key) == before_keys.end()) {
            if (is_dialog_action_label(key)) ++added_dialog_actions;
            if (added_display.size() < 3) {
                const std::string disp = sanitize_inline(n.label, 24);
                if (!disp.empty() &&
                    std::find(added_display.begin(), added_display.end(), disp) == added_display.end()) {
                    added_display.push_back(disp);
                }
            }
        }
    }

    // Detect newly opened dialog / confirmation sheet (adapted from fullselfbrowsing/FSB Verifier.kt).
    const bool dialog_opened =
        after_nodes.size() >= 1 && after_nodes.size() <= 7 &&
        added_dialog_actions >= 1 &&
        ((!before_modal && after_modal) ||
         before_nodes.size() >= after_nodes.size() + 3 ||
         added_dialog_actions >= 2);
    if (dialog_opened) {
        std::string out = "dialog opened";
        if (!added_display.empty()) {
            out += " (";
            for (size_t i = 0; i < added_display.size(); ++i) {
                if (i > 0) out += ", ";
                out += added_display[i];
            }
            out += ")";
        }
        return out;
    }

    if (shifted >= 2 && new_items >= 1 && (bt.empty() || at.empty() || eq_ci(bt, at))) {
        return "scrolled list (" + std::to_string(new_items) + " new " + (new_items == 1 ? "item" : "items") + ")";
    }

    // Detect editable input mutation matched by spatial region bucket.
    for (const auto& post : after_nodes) {
        if (post.kind != "edit") continue;
        const int pb = region_bucket(post);
        const std::string post_norm = ascii_fold_normalize(post.label, false);
        for (const auto& pre : before_nodes) {
            if (pre.kind != "edit" || region_bucket(pre) != pb) continue;
            if (ascii_fold_normalize(pre.label, false) != post_norm) {
                const std::string disp = sanitize_inline(post.label.empty() ? pre.label : post.label, 24);
                return disp.empty() ? "input updated" : "input updated (" + disp + ")";
            }
        }
    }

    if (!at.empty() && !eq_ci(bt, at)) {
        return "screen changed; now on " + at;
    }

    // Report concise added/removed control cues instead of generic "screen changed".
    if (!added_display.empty()) {
        std::string out = "+";
        const size_t limit = std::min<size_t>(added_display.size(), 2);
        for (size_t i = 0; i < limit; ++i) {
            if (i > 0) out += ", ";
            out += added_display[i];
        }
        return out;
    }
    std::vector<std::string> removed_display;
    removed_display.reserve(2);
    for (size_t i = 0; i < before_nodes.size(); ++i) {
        const auto& n = before_nodes[i];
        const std::string& key = before_norm[i];
        if (key.empty()) continue;
        typed_key.clear();
        typed_key += n.kind;
        typed_key.push_back('|');
        typed_key += key;
        if (after_keys.find(typed_key) == after_keys.end()) {
            const std::string disp = sanitize_inline(n.label, 24);
            if (!disp.empty() &&
                std::find(removed_display.begin(), removed_display.end(), disp) == removed_display.end()) {
                removed_display.push_back(disp);
                if (removed_display.size() >= 2) break;
            }
        }
    }
    if (!removed_display.empty()) {
        std::string out = "-";
        for (size_t i = 0; i < removed_display.size(); ++i) {
            if (i > 0) out += ", ";
            out += removed_display[i];
        }
        return out;
    }
    return "screen changed";
}

} // namespace pixeldrive

#ifdef __ANDROID__
extern "C" {

static std::string sd_jstr(JNIEnv* env, jstring s) {
    if (!env || !s) return "";
    const char* chars = env->GetStringUTFChars(s, nullptr);
    if (!chars) return "";
    std::string out(chars);
    env->ReleaseStringUTFChars(s, chars);
    return out;
}

static std::string sd_jstr_elem(JNIEnv* env, jobjectArray arr, jsize i) {
    if (!env || !arr) return "";
    auto elem = static_cast<jstring>(env->GetObjectArrayElement(arr, i));
    if (!elem) return "";
    std::string out = sd_jstr(env, elem);
    env->DeleteLocalRef(elem);
    return out;
}

static std::vector<pixeldrive::NodeInput> sd_read_nodes(
    JNIEnv* env,
    jintArray indices_j,
    jobjectArray labels_j,
    jobjectArray kinds_j,
    jobjectArray contexts_j,
    jintArray bounds4_j,
    jintArray checked_j,
    jintArray selected_j) {
    if (!env || !labels_j || !kinds_j || !bounds4_j) return {};
    const jsize n = env->GetArrayLength(labels_j);
    if (n <= 0 ||
        n > std::numeric_limits<jsize>::max() / 4 ||
        env->GetArrayLength(kinds_j) < n ||
        env->GetArrayLength(bounds4_j) < n * 4 ||
        (indices_j && env->GetArrayLength(indices_j) < n) ||
        (contexts_j && env->GetArrayLength(contexts_j) < n) ||
        (checked_j && env->GetArrayLength(checked_j) < n) ||
        (selected_j && env->GetArrayLength(selected_j) < n)) {
        return {};
    }
    jint* indices = indices_j ? env->GetIntArrayElements(indices_j, nullptr) : nullptr;
    jint* bounds4 = env->GetIntArrayElements(bounds4_j, nullptr);
    jint* checked = checked_j ? env->GetIntArrayElements(checked_j, nullptr) : nullptr;
    jint* selected = selected_j ? env->GetIntArrayElements(selected_j, nullptr) : nullptr;
    if ((indices_j && !indices) || !bounds4 || (checked_j && !checked) || (selected_j && !selected)) {
        if (indices) env->ReleaseIntArrayElements(indices_j, indices, JNI_ABORT);
        if (bounds4) env->ReleaseIntArrayElements(bounds4_j, bounds4, JNI_ABORT);
        if (checked) env->ReleaseIntArrayElements(checked_j, checked, JNI_ABORT);
        if (selected) env->ReleaseIntArrayElements(selected_j, selected, JNI_ABORT);
        return {};
    }

    std::vector<pixeldrive::NodeInput> out;
    out.reserve(static_cast<size_t>(n));
    for (jsize i = 0; i < n; ++i) {
        pixeldrive::NodeInput node;
        node.index = indices ? indices[i] : static_cast<int>(i + 1);
        node.label = sd_jstr_elem(env, labels_j, i);
        node.kind = sd_jstr_elem(env, kinds_j, i);
        if (contexts_j) {
            node.context = sd_jstr_elem(env, contexts_j, i);
        }
        node.left = bounds4[i * 4];
        node.top = bounds4[i * 4 + 1];
        node.right = bounds4[i * 4 + 2];
        node.bottom = bounds4[i * 4 + 3];
        node.checked_state = checked ? checked[i] : -1;
        node.selected_state = selected ? selected[i] : -1;
        out.push_back(std::move(node));
    }

    if (indices) env->ReleaseIntArrayElements(indices_j, indices, JNI_ABORT);
    env->ReleaseIntArrayElements(bounds4_j, bounds4, JNI_ABORT);
    if (checked) env->ReleaseIntArrayElements(checked_j, checked, JNI_ABORT);
    if (selected) env->ReleaseIntArrayElements(selected_j, selected, JNI_ABORT);
    return out;
}

JNIEXPORT jlong JNICALL
Java_com_pixeldrive_agent_nativecore_NativeCore_nativeScreenHash(
    JNIEnv* env,
    jclass /* clazz */,
    jstring pkg_j,
    jintArray indices_j,
    jobjectArray labels_j,
    jobjectArray kinds_j,
    jobjectArray contexts_j,
    jintArray bounds4_j,
    jintArray checked_j,
    jintArray selected_j) {
    const std::string pkg = sd_jstr(env, pkg_j);
    const auto nodes = sd_read_nodes(env, indices_j, labels_j, kinds_j, contexts_j, bounds4_j, checked_j, selected_j);
    return static_cast<jlong>(pixeldrive::screen_hash_fnv1a(pkg, nodes));
}

JNIEXPORT jlong JNICALL
Java_com_pixeldrive_agent_nativecore_NativeCore_nativeChromeFingerprintHash(
    JNIEnv* env,
    jclass /* clazz */,
    jstring pkg_j,
    jobjectArray roles_j,
    jobjectArray view_ids_j,
    jobjectArray labels_j,
    jintArray bounds4_j,
    jobjectArray class_names_j,
    jintArray flags_j) {
    const std::string pkg = sd_jstr(env, pkg_j);
    if (!env || !roles_j || !labels_j || !bounds4_j || !flags_j) {
        return static_cast<jlong>(pixeldrive::chrome_fingerprint_fnv1a(pkg, {}));
    }
    const jsize n = env->GetArrayLength(labels_j);
    if (n <= 0 ||
        n > std::numeric_limits<jsize>::max() / 4 ||
        env->GetArrayLength(roles_j) < n ||
        env->GetArrayLength(bounds4_j) < n * 4 ||
        env->GetArrayLength(flags_j) < n ||
        (view_ids_j && env->GetArrayLength(view_ids_j) < n) ||
        (class_names_j && env->GetArrayLength(class_names_j) < n)) {
        return static_cast<jlong>(pixeldrive::chrome_fingerprint_fnv1a(pkg, {}));
    }
    jint* bounds4 = env->GetIntArrayElements(bounds4_j, nullptr);
    jint* flags = env->GetIntArrayElements(flags_j, nullptr);
    if (!bounds4 || !flags) {
        if (bounds4) env->ReleaseIntArrayElements(bounds4_j, bounds4, JNI_ABORT);
        if (flags) env->ReleaseIntArrayElements(flags_j, flags, JNI_ABORT);
        return static_cast<jlong>(pixeldrive::chrome_fingerprint_fnv1a(pkg, {}));
    }

    std::vector<pixeldrive::ChromeNodeInput> nodes;
    nodes.reserve(static_cast<size_t>(n));
    for (jsize i = 0; i < n; ++i) {
        pixeldrive::ChromeNodeInput node;
        node.role = sd_jstr_elem(env, roles_j, i);
        if (view_ids_j) node.view_id = sd_jstr_elem(env, view_ids_j, i);
        node.label = sd_jstr_elem(env, labels_j, i);
        node.left = bounds4[i * 4];
        node.top = bounds4[i * 4 + 1];
        node.right = bounds4[i * 4 + 2];
        node.bottom = bounds4[i * 4 + 3];
        const jint f = flags[i];
        node.is_scrollable = (f & 1) != 0;
        node.is_selected = (f & 2) != 0;
        node.is_transient_window = (f & 4) != 0;
        if (class_names_j) node.class_name = sd_jstr_elem(env, class_names_j, i);
        nodes.push_back(std::move(node));
    }
    env->ReleaseIntArrayElements(bounds4_j, bounds4, JNI_ABORT);
    env->ReleaseIntArrayElements(flags_j, flags, JNI_ABORT);
    return static_cast<jlong>(pixeldrive::chrome_fingerprint_fnv1a(pkg, nodes));
}

JNIEXPORT jstring JNICALL
Java_com_pixeldrive_agent_nativecore_NativeCore_nativeTransitionSummary(
    JNIEnv* env,
    jclass /* clazz */,
    jboolean changed,
    jstring switch_change_j,
    jboolean repeated_tap,
    jstring before_title_j,
    jstring after_title_j,
    jobjectArray before_labels_j,
    jobjectArray before_kinds_j,
    jintArray before_bounds4_j,
    jobjectArray after_labels_j,
    jobjectArray after_kinds_j,
    jintArray after_bounds4_j) {
    const auto before_nodes = sd_read_nodes(env, nullptr, before_labels_j, before_kinds_j, nullptr, before_bounds4_j, nullptr, nullptr);
    const auto after_nodes = sd_read_nodes(env, nullptr, after_labels_j, after_kinds_j, nullptr, after_bounds4_j, nullptr, nullptr);
    const std::string summary = pixeldrive::summarize_transition(
        changed == JNI_TRUE,
        sd_jstr(env, switch_change_j),
        repeated_tap == JNI_TRUE,
        sd_jstr(env, before_title_j),
        sd_jstr(env, after_title_j),
        before_nodes,
        after_nodes);
    return env->NewStringUTF(summary.c_str());
}

} // extern "C"
#endif
