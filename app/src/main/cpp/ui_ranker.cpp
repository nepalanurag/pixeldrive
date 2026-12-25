#include "pixeldrive_core.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef __ANDROID__
#include <jni.h>
#endif

namespace pixeldrive {

namespace {

bool is_stop_word(std::string_view w) {
    static const std::unordered_set<std::string_view> kStops = {
        "tap", "click", "press", "open", "launch", "start", "go", "to", "the", "a", "an",
        "on", "off", "in", "of", "and", "then", "type", "enter", "write", "input", "scroll",
        "swipe", "up", "down", "left", "right", "turn", "enable", "disable", "switch",
        "toggle", "select", "choose", "option", "for", "it", "is", "at", "with", "from",
        "into", "app", "bar", "button", "field", "box", "my", "me", "this", "that",
        "current", "please", "can", "could", "you", "just",
    };
    return kStops.count(w) != 0;
}

bool is_generic_action_label(std::string_view norm) {
    static const std::unordered_set<std::string_view> kGeneric = {
        "like", "unlike", "reply", "repost", "retweet", "share", "bookmark", "save",
        "more", "menu", "options", "follow", "following", "comment", "send", "open",
        "close", "post", "video", "unmute", "mute", "ok", "cancel", "yes", "no",
        "dismiss", "accept", "allow", "continue", "got it", "add", "buy", "select",
        "remove", "delete", "edit", "next", "back", "skip",
    };
    if (kGeneric.count(norm) != 0) return true;
    // Strip trailing count tokens such as "like 53k" or "reply 12".
    const size_t sp = norm.find(' ');
    if (sp != std::string_view::npos) {
        const std::string_view first = norm.substr(0, sp);
        if (kGeneric.count(first) != 0) return true;
    }
    return false;
}

std::vector<std::string> tokenize(std::string_view norm, bool drop_stops) {
    std::vector<std::string> out;
    size_t i = 0;
    while (i < norm.size()) {
        while (i < norm.size() && (norm[i] == ' ' || norm[i] == '-')) ++i;
        size_t j = i;
        while (j < norm.size() && norm[j] != ' ' && norm[j] != '-') ++j;
        if (j > i) {
            std::string_view tok = norm.substr(i, j - i);
            if (tok.size() >= 2 && (!drop_stops || !is_stop_word(tok))) {
                out.emplace_back(tok);
            }
        }
        i = j;
    }
    return out;
}

bool contains_ci(std::string_view hay_lower, std::string_view needle_lower) {
    return !needle_lower.empty() && hay_lower.find(needle_lower) != std::string_view::npos;
}

bool is_key_affordance_node(const NodeInput& n, std::string_view label_norm) {
    if (n.kind == "edit" || n.kind == "switch") return true;
    if (contains_ci(label_norm, "search")) return true;
    static const std::unordered_set<std::string_view> kKeyLabels = {
        "send", "send message", "send now", "confirm", "ok", "yes", "done", "submit",
        "reply", "post", "trash", "delete", "remove", "move to trash", "move to bin",
        "shutter", "take photo", "take picture", "capture", "record", "start recording",
        "stop recording", "flip camera", "switch to front camera", "switch to rear camera",
    };
    if (kKeyLabels.count(label_norm) != 0) return true;
    const std::string id_norm = ascii_fold_normalize(n.view_id, false);
    return contains_ci(id_norm, "shutter") || contains_ci(id_norm, "camera_switch") ||
           contains_ci(id_norm, "record") || contains_ci(id_norm, "send") ||
           contains_ci(id_norm, "search") || contains_ci(id_norm, "edit") ||
           contains_ci(id_norm, "trash") || contains_ci(id_norm, "delete");
}

double char_trigram_overlap(std::string_view query, std::string_view doc) {
    if (query.size() < 3 || doc.size() < 3) return 0.0;
    std::unordered_set<uint32_t> q_grams;
    for (size_t i = 0; i + 3 <= query.size(); ++i) {
        const uint32_t g = (static_cast<uint32_t>(static_cast<uint8_t>(query[i])) << 16) |
                           (static_cast<uint32_t>(static_cast<uint8_t>(query[i + 1])) << 8) |
                           static_cast<uint32_t>(static_cast<uint8_t>(query[i + 2]));
        q_grams.insert(g);
    }
    if (q_grams.empty()) return 0.0;
    size_t hits = 0;
    std::unordered_set<uint32_t> seen_doc;
    for (size_t i = 0; i + 3 <= doc.size(); ++i) {
        const uint32_t g = (static_cast<uint32_t>(static_cast<uint8_t>(doc[i])) << 16) |
                           (static_cast<uint32_t>(static_cast<uint8_t>(doc[i + 1])) << 8) |
                           static_cast<uint32_t>(static_cast<uint8_t>(doc[i + 2]));
        if (seen_doc.insert(g).second && q_grams.count(g) != 0) ++hits;
    }
    return static_cast<double>(hits) / static_cast<double>(q_grams.size());
}

std::string primary_zone(const NodeInput& n, bool has_modal_band) {
    const int cx = n.center_x();
    const int cy = n.center_y();
    const int w = n.width();
    const int h = n.height();
    // Floating action button: compact control anchored bottom-right above nav bar.
    if (n.kind == "tap" && w > 0 && h > 0 && w <= 220 && h <= 160 && cx >= 760 && cy >= 680 && cy <= 910) {
        return "fab";
    }
    // Bottom navigation bar.
    if (n.bottom > 900 && n.top > 780 && h < 180) {
        return "nav";
    }
    // Top app bar / header strip.
    if (n.top < 170 && h < 160) {
        return "header";
    }
    // Centered modal/dialog action row.
    if (has_modal_band && n.left >= 70 && n.right <= 930 && cy >= 250 && cy <= 780 && h <= 160) {
        return "modal";
    }
    // Content card vs generic element.
    if (w >= 400 && h >= 120) {
        return "card";
    }
    return "";
}

std::string vertical_zone(const NodeInput& n) {
    const int cy = n.center_y();
    if (cy < 300) return "top";
    if (cy > 700) return "bot";
    return "mid";
}

bool detect_modal_band(const std::vector<NodeInput>& nodes) {
    int dialog_buttons = 0;
    int wide_edge_cards = 0;
    for (const auto& n : nodes) {
        const std::string norm = ascii_fold_normalize(n.label, true);
        if (n.left >= 80 && n.right <= 920 && n.center_y() >= 260 && n.center_y() <= 780) {
            if (norm == "ok" || norm == "cancel" || norm == "accept" || norm == "allow" ||
                norm == "dismiss" || norm == "continue" || norm == "got it" || norm == "agree" ||
                norm == "deny" || norm == "not now") {
                ++dialog_buttons;
            }
        }
        if (n.width() >= 900 && n.height() >= 140 && (n.top < 240 || n.bottom > 820)) {
            ++wide_edge_cards;
        }
    }
    return dialog_buttons >= 1 && (dialog_buttons >= 2 || wide_edge_cards <= 2);
}

/**
 * Pure geometric clustering for flat Flutter/React Native/Compose trees:
 * when a generic action button (Like/OK/Add/Buy/Select) has no context from
 * AccessibilityNodeInfo.parent, infer its nearest card/dialog heading inside the
 * same vertical band without crossing neighboring card titles.
 */
std::string infer_cluster_context(
    const NodeInput& target,
    const std::string& target_norm,
    const std::vector<NodeInput>& all_nodes,
    const std::vector<std::string>& norm_labels,
    bool has_modal_band) {
    if (!target.context.empty()) return sanitize_inline(target.context, 96);
    if (target.kind == "edit") return "";
    // Only synthesize context for action controls or modal buttons.
    const bool needs_cluster = is_generic_action_label(target_norm) ||
                               (has_modal_band && target.center_y() >= 250 && target.center_y() <= 780);
    if (!needs_cluster) return "";

    // 1. Prefer an enclosing card node whose bounds tightly wrap target.
    int best_card_idx = -1;
    int best_card_area = 1000 * 1000;
    for (size_t i = 0; i < all_nodes.size(); ++i) {
        const auto& c = all_nodes[i];
        if (&c == &target) continue;
        if (c.label.empty() || is_generic_action_label(norm_labels[i])) continue;
        const int cw = c.width();
        const int ch = c.height();
        if (cw <= 0 || ch <= 0 || ch > 620) continue;
        const int area = cw * ch;
        const bool wraps = c.left <= target.left + 16 && c.right >= target.right - 16 &&
                           c.top <= target.top + 16 && c.bottom >= target.bottom - 16;
        if (wraps && area < best_card_area && area > target.width() * target.height()) {
            best_card_area = area;
            best_card_idx = static_cast<int>(i);
        }
    }
    if (best_card_idx >= 0) {
        return sanitize_inline(all_nodes[best_card_idx].label, 96);
    }

    // 2. Otherwise search the nearest non-action header strictly ABOVE (or same row)
    // within the local card/dialog band (vertical gap <= 260, horizontal overlap or modal column).
    const int target_cy = target.center_y();
    int best_idx = -1;
    int best_dist = 261;
    for (size_t i = 0; i < all_nodes.size(); ++i) {
        const auto& c = all_nodes[i];
        if (&c == &target) continue;
        if (c.kind == "edit" || c.label.size() < 2) continue;
        if (is_generic_action_label(norm_labels[i])) continue;
        // Skip header bar & bottom nav bar chrome when clustering card/modal content.
        if (c.top < 140 && c.height() < 120) continue;
        if (c.bottom > 910 && c.top > 790) continue;

        const int c_cy = c.center_y();
        const int dy = target_cy - c_cy; // positive => c is above target
        if (dy < -30 || dy > 260) continue;

        const bool horiz_overlap = std::min(target.right, c.right) - std::max(target.left, c.left) >= -120;
        const bool same_modal_col = has_modal_band && c.left >= 60 && c.right <= 940 &&
                                    target.left >= 60 && target.right <= 940;
        if (!horiz_overlap && !same_modal_col) continue;

        // Avoid bleeding from a card that sits far below another card title in a different column.
        const int dx = std::abs(target.center_x() - c.center_x());
        if (!has_modal_band && std::min(target.right, c.right) < std::max(target.left, c.left) && dx > 380) {
            continue;
        }

        // Strongly prefer headings directly above over same-row siblings.
        const int weighted_dist = (dy >= 0 ? dy : 40 + (-dy)) + dx / 8;
        if (weighted_dist < best_dist) {
            best_dist = weighted_dist;
            best_idx = static_cast<int>(i);
        }
    }
    if (best_idx >= 0) {
        return sanitize_inline(all_nodes[best_idx].label, 96);
    }
    return "";
}

} // namespace

std::vector<RankedNode> rank_and_cluster_nodes(
    const std::string& goal,
    const std::vector<NodeInput>& nodes,
    int limit) {
    if (nodes.empty() || limit <= 0) return {};

    const std::string goal_norm = ascii_fold_normalize(goal, true);
    const std::vector<std::string> goal_tokens = tokenize(goal_norm, true);
    const bool has_modal_band = detect_modal_band(nodes);

    std::vector<std::string> norm_labels(nodes.size());
    std::vector<std::string> cluster_contexts(nodes.size());
    std::vector<std::vector<std::string>> doc_tokens(nodes.size());
    std::unordered_map<std::string, int> df;

    double total_len = 0.0;
    for (size_t i = 0; i < nodes.size(); ++i) {
        norm_labels[i] = ascii_fold_normalize(nodes[i].label, true);
    }
    for (size_t i = 0; i < nodes.size(); ++i) {
        cluster_contexts[i] = infer_cluster_context(nodes[i], norm_labels[i], nodes, norm_labels, has_modal_band);
        std::string combined = norm_labels[i];
        if (!cluster_contexts[i].empty()) {
            combined.push_back(' ');
            combined += ascii_fold_normalize(cluster_contexts[i], true);
        }
        doc_tokens[i] = tokenize(combined, false);
        total_len += static_cast<double>(doc_tokens[i].size());
        std::unordered_set<std::string_view> seen;
        for (const auto& t : doc_tokens[i]) {
            if (seen.insert(t).second) ++df[t];
        }
    }
    const double avg_dl = std::max(1.0, total_len / static_cast<double>(nodes.size()));
    const double n_docs = static_cast<double>(nodes.size());
    constexpr double k1 = 1.2;
    constexpr double b = 0.55;

    std::vector<RankedNode> ranked;
    ranked.reserve(nodes.size());
    for (size_t i = 0; i < nodes.size(); ++i) {
        const auto& n = nodes[i];
        const std::string& lnorm = norm_labels[i];
        const std::string cnorm = ascii_fold_normalize(cluster_contexts[i], true);
        std::string full_doc = lnorm;
        if (!cnorm.empty()) {
            full_doc.push_back(' ');
            full_doc += cnorm;
        }

        // 1. BM25-style token + prefix score.
        double bm25 = 0.0;
        const double dl = static_cast<double>(doc_tokens[i].size());
        for (const auto& qt : goal_tokens) {
            double tf = 0.0;
            int doc_freq = 0;
            for (const auto& dt : doc_tokens[i]) {
                if (dt == qt) {
                    tf += 1.0;
                } else if (qt.size() >= 4 && dt.size() >= 4 &&
                           (dt.rfind(qt, 0) == 0 || qt.rfind(dt, 0) == 0)) {
                    tf += 0.75;
                } else if (qt.size() >= 5 && bounded_levenshtein(qt, dt, 1) <= 1) {
                    tf += 0.6;
                }
            }
            if (tf > 0.0) {
                auto it = df.find(qt);
                doc_freq = (it != df.end()) ? it->second : 1;
                const double idf = std::log((n_docs - doc_freq + 0.5) / (doc_freq + 0.5) + 1.0);
                bm25 += idf * ((tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / avg_dl)));
            }
        }
        // 2. Exact phrase + char trigram overlap.
        double phrase = 0.0;
        if (!goal_norm.empty() && !lnorm.empty()) {
            if (lnorm == goal_norm) phrase = 3.0;
            else if (lnorm.size() >= 3 && contains_ci(goal_norm, lnorm)) phrase = 1.8;
            else if (goal_norm.size() >= 3 && contains_ci(full_doc, goal_norm)) phrase = 1.4;
        }
        const double tri = char_trigram_overlap(goal_norm, full_doc) * 1.1;

        // 3. Spatial salience + zone tags.
        const std::string pzone = primary_zone(n, has_modal_band);
        const std::string vzone = vertical_zone(n);
        const bool is_edge = n.top < 160 || n.bottom > 920;
        std::string zones;
        if (!pzone.empty()) {
            zones += pzone;
            zones += ", ";
        }
        zones += vzone;
        if (is_edge) zones += ", edge";

        double salience = 0.0;
        if (pzone == "modal") salience += 0.35;
        else if (pzone == "card") salience += 0.12;
        else if (pzone == "nav" || pzone == "header") salience -= 0.05;
        // Deprioritize top-edge clipped headerless feed action bars.
        if (n.top < 190 && cluster_contexts[i].empty() && is_generic_action_label(lnorm)) {
            salience -= 0.6;
        }
        const bool key_aff = is_key_affordance_node(n, lnorm);
        if (n.kind == "edit") salience += 0.18;
        else if (n.kind == "switch") salience += 0.14;
        if (key_aff) salience += 0.25;

        const double total = bm25 + phrase + tri + salience;
        ranked.push_back(RankedNode{
            .index = n.index,
            .score = total,
            .zones = std::move(zones),
            .cluster_context = std::move(cluster_contexts[i]),
            .is_key_affordance = key_aff,
        });
    }

    std::sort(ranked.begin(), ranked.end(), [](const RankedNode& a, const RankedNode& b) {
        if (std::abs(a.score - b.score) > 1e-9) return a.score > b.score;
        return a.index < b.index;
    });

    const size_t cap = std::min(static_cast<size_t>(limit), ranked.size());
    std::vector<RankedNode> top(ranked.begin(), ranked.begin() + static_cast<ptrdiff_t>(cap));
    auto contains_idx = [&top](int idx) {
        for (const auto& r : top) if (r.index == idx) return true;
        return false;
    };
    // Ensure key affordances stay in the shortlist (replacing lowest non-key item).
    for (const auto& r : ranked) {
        if (!r.is_key_affordance || contains_idx(r.index)) continue;
        if (top.size() < cap) {
            top.push_back(r);
        } else {
            for (size_t k = top.size(); k > 0; --k) {
                if (!top[k - 1].is_key_affordance) {
                    top[k - 1] = r;
                    break;
                }
            }
        }
    }
    return top;
}

} // namespace pixeldrive

#ifdef __ANDROID__
extern "C" {

static std::string jstr_to_std(JNIEnv* env, jstring s) {
    if (!s) return "";
    const char* chars = env->GetStringUTFChars(s, nullptr);
    if (!chars) return "";
    std::string out(chars);
    env->ReleaseStringUTFChars(s, chars);
    return out;
}

static std::string jstr_elem_to_std(JNIEnv* env, jobjectArray arr, jsize i) {
    if (!arr) return "";
    auto elem = static_cast<jstring>(env->GetObjectArrayElement(arr, i));
    if (!elem) return "";
    std::string out = jstr_to_std(env, elem);
    env->DeleteLocalRef(elem);
    return out;
}

JNIEXPORT jint JNICALL
Java_com_pixeldrive_agent_nativecore_NativeCore_nativeRankAndCluster(
    JNIEnv* env,
    jclass /* clazz */,
    jstring goal_j,
    jintArray indices_j,
    jobjectArray labels_j,
    jobjectArray kinds_j,
    jobjectArray contexts_j,
    jobjectArray view_ids_j,
    jintArray bounds4_j,
    jintArray checked_j,
    jintArray selected_j,
    jint limit,
    jintArray out_order_j,
    jdoubleArray out_scores_j,
    jobjectArray out_zones_j,
    jobjectArray out_contexts_j) {
    if (!indices_j || !labels_j || !kinds_j || !bounds4_j || !out_order_j || !out_scores_j || !out_zones_j || !out_contexts_j) {
        return 0;
    }
    const jsize n = env->GetArrayLength(indices_j);
    if (n <= 0 ||
        env->GetArrayLength(bounds4_j) < n * 4 ||
        env->GetArrayLength(labels_j) < n ||
        env->GetArrayLength(kinds_j) < n ||
        (contexts_j && env->GetArrayLength(contexts_j) < n) ||
        (view_ids_j && env->GetArrayLength(view_ids_j) < n) ||
        (checked_j && env->GetArrayLength(checked_j) < n) ||
        (selected_j && env->GetArrayLength(selected_j) < n)) {
        return 0;
    }

    jint* indices = env->GetIntArrayElements(indices_j, nullptr);
    jint* bounds4 = env->GetIntArrayElements(bounds4_j, nullptr);
    jint* checked = checked_j ? env->GetIntArrayElements(checked_j, nullptr) : nullptr;
    jint* selected = selected_j ? env->GetIntArrayElements(selected_j, nullptr) : nullptr;
    if (!indices || !bounds4 || (checked_j && !checked) || (selected_j && !selected)) {
        if (indices) env->ReleaseIntArrayElements(indices_j, indices, JNI_ABORT);
        if (bounds4) env->ReleaseIntArrayElements(bounds4_j, bounds4, JNI_ABORT);
        if (checked) env->ReleaseIntArrayElements(checked_j, checked, JNI_ABORT);
        if (selected) env->ReleaseIntArrayElements(selected_j, selected, JNI_ABORT);
        return 0;
    }

    std::vector<pixeldrive::NodeInput> nodes;
    nodes.reserve(static_cast<size_t>(n));
    for (jsize i = 0; i < n; ++i) {
        pixeldrive::NodeInput node;
        node.index = indices[i];
        node.label = jstr_elem_to_std(env, labels_j, i);
        node.kind = jstr_elem_to_std(env, kinds_j, i);
        if (contexts_j) {
            node.context = jstr_elem_to_std(env, contexts_j, i);
        }
        if (view_ids_j) {
            node.view_id = jstr_elem_to_std(env, view_ids_j, i);
        }
        node.left = bounds4[i * 4];
        node.top = bounds4[i * 4 + 1];
        node.right = bounds4[i * 4 + 2];
        node.bottom = bounds4[i * 4 + 3];
        node.checked_state = checked ? checked[i] : -1;
        node.selected_state = selected ? selected[i] : -1;
        nodes.push_back(std::move(node));
    }

    env->ReleaseIntArrayElements(indices_j, indices, JNI_ABORT);
    env->ReleaseIntArrayElements(bounds4_j, bounds4, JNI_ABORT);
    if (checked) env->ReleaseIntArrayElements(checked_j, checked, JNI_ABORT);
    if (selected) env->ReleaseIntArrayElements(selected_j, selected, JNI_ABORT);

    const std::string goal = jstr_to_std(env, goal_j);
    const auto ranked = pixeldrive::rank_and_cluster_nodes(goal, nodes, static_cast<int>(limit));

    const jsize out_cap = std::min({
        static_cast<jsize>(ranked.size()),
        env->GetArrayLength(out_order_j),
        env->GetArrayLength(out_scores_j),
        env->GetArrayLength(out_zones_j),
        env->GetArrayLength(out_contexts_j),
    });
    jint* out_order = env->GetIntArrayElements(out_order_j, nullptr);
    jdouble* out_scores = env->GetDoubleArrayElements(out_scores_j, nullptr);
    if (!out_order || !out_scores) {
        if (out_order) env->ReleaseIntArrayElements(out_order_j, out_order, JNI_ABORT);
        if (out_scores) env->ReleaseDoubleArrayElements(out_scores_j, out_scores, JNI_ABORT);
        return 0;
    }
    for (jsize i = 0; i < out_cap; ++i) {
        out_order[i] = ranked[static_cast<size_t>(i)].index;
        out_scores[i] = ranked[static_cast<size_t>(i)].score;
        jstring z = env->NewStringUTF(ranked[static_cast<size_t>(i)].zones.c_str());
        jstring c = env->NewStringUTF(ranked[static_cast<size_t>(i)].cluster_context.c_str());
        env->SetObjectArrayElement(out_zones_j, i, z);
        env->SetObjectArrayElement(out_contexts_j, i, c);
        env->DeleteLocalRef(z);
        env->DeleteLocalRef(c);
    }
    env->ReleaseIntArrayElements(out_order_j, out_order, 0);
    env->ReleaseDoubleArrayElements(out_scores_j, out_scores, 0);
    return out_cap;
}

} // extern "C"
#endif
