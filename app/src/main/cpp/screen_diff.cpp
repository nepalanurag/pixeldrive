#include "pixeldrive_core.h"

#include <cstdint>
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

bool has_modal_dismiss_controls(const std::vector<NodeInput>& nodes) {
    for (const auto& n : nodes) {
        const std::string norm = ascii_fold_normalize(n.label, true);
        if (n.left >= 80 && n.right <= 920 && n.center_y() >= 250 && n.center_y() <= 790) {
            if (norm == "ok" || norm == "cancel" || norm == "accept" || norm == "allow" ||
                norm == "dismiss" || norm == "agree" || norm == "got it" || norm == "not now") {
                return true;
            }
        }
    }
    return false;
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

    const bool before_modal = has_modal_dismiss_controls(before_nodes);
    const bool after_modal = has_modal_dismiss_controls(after_nodes);
    if (before_modal && !after_modal && after_nodes.size() >= before_nodes.size()) {
        return at.empty() ? "modal dismissed" : "modal dismissed -> " + at;
    }

    if (!has_edit_node(before_nodes) && has_edit_node(after_nodes)) {
        return "screen changed; now in chat";
    }

    // Detect list scroll: shared non-empty labels shifted vertically + new items entered.
    std::unordered_map<std::string, int> before_y;
    std::unordered_set<std::string> before_labels;
    for (const auto& n : before_nodes) {
        if (n.label.size() < 2) continue;
        const std::string key = ascii_fold_normalize(n.label, false);
        if (key.empty()) continue;
        before_labels.insert(key);
        if (!before_y.count(key)) before_y[key] = n.center_y();
    }
    int shifted = 0;
    int new_items = 0;
    std::unordered_set<std::string> after_seen;
    for (const auto& n : after_nodes) {
        if (n.label.size() < 2) continue;
        const std::string key = ascii_fold_normalize(n.label, false);
        if (key.empty() || !after_seen.insert(key).second) continue;
        auto it = before_y.find(key);
        if (it != before_y.end()) {
            const int dy = std::abs(n.center_y() - it->second);
            if (dy >= 40) ++shifted;
        } else {
            ++new_items;
        }
    }
    if (shifted >= 2 && new_items >= 1 && (bt.empty() || at.empty() || eq_ci(bt, at))) {
        return "scrolled list (" + std::to_string(new_items) + " new " + (new_items == 1 ? "item" : "items") + ")";
    }

    if (!at.empty() && !eq_ci(bt, at)) {
        return "screen changed; now on " + at;
    }
    return "screen changed";
}

} // namespace pixeldrive

#ifdef __ANDROID__
extern "C" {

static std::string sd_jstr(JNIEnv* env, jstring s) {
    if (!s) return "";
    const char* chars = env->GetStringUTFChars(s, nullptr);
    if (!chars) return "";
    std::string out(chars);
    env->ReleaseStringUTFChars(s, chars);
    return out;
}

static std::string sd_jstr_elem(JNIEnv* env, jobjectArray arr, jsize i) {
    if (!arr) return "";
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
    if (!labels_j || !kinds_j || !bounds4_j) return {};
    const jsize n = env->GetArrayLength(labels_j);
    if (n <= 0 ||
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
