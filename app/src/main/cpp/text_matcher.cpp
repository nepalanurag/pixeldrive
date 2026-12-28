#include "pixeldrive_core.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#ifdef __ANDROID__
#include <jni.h>
#endif

namespace pixeldrive {

namespace {

inline bool is_alnum_ascii(unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9');
}

inline bool is_cjk_codepoint(uint32_t cp) {
    return (cp >= 0x4E00u && cp <= 0x9FFFu) || // CJK Unified Ideographs
           (cp >= 0x3400u && cp <= 0x4DBFu) || // CJK Extension A
           (cp >= 0x3040u && cp <= 0x30FFu) || // Hiragana & Katakana
           (cp >= 0xAC00u && cp <= 0xD7AFu);   // Hangul Syllables
}

uint32_t decode_utf8_at(std::string_view s, size_t pos, size_t& out_len) {
    const unsigned char b0 = static_cast<unsigned char>(s[pos]);
    if (b0 < 0x80u) {
        out_len = 1;
        return b0;
    }
    if ((b0 & 0xE0u) == 0xC0u && pos + 1 < s.size()) {
        out_len = 2;
        return ((static_cast<uint32_t>(b0 & 0x1Fu) << 6) |
                static_cast<uint32_t>(static_cast<unsigned char>(s[pos + 1]) & 0x3Fu));
    }
    if ((b0 & 0xF0u) == 0xE0u && pos + 2 < s.size()) {
        out_len = 3;
        return ((static_cast<uint32_t>(b0 & 0x0Fu) << 12) |
                (static_cast<uint32_t>(static_cast<unsigned char>(s[pos + 1]) & 0x3Fu) << 6) |
                static_cast<uint32_t>(static_cast<unsigned char>(s[pos + 2]) & 0x3Fu));
    }
    if ((b0 & 0xF8u) == 0xF0u && pos + 3 < s.size()) {
        out_len = 4;
        return ((static_cast<uint32_t>(b0 & 0x07u) << 18) |
                (static_cast<uint32_t>(static_cast<unsigned char>(s[pos + 1]) & 0x3Fu) << 12) |
                (static_cast<uint32_t>(static_cast<unsigned char>(s[pos + 2]) & 0x3Fu) << 6) |
                static_cast<uint32_t>(static_cast<unsigned char>(s[pos + 3]) & 0x3Fu));
    }
    out_len = 1;
    return b0;
}

uint32_t decode_utf8_before(std::string_view s, size_t end_pos) {
    if (end_pos == 0) return 0;
    size_t start = end_pos - 1;
    while (start > 0 && (static_cast<unsigned char>(s[start]) & 0xC0u) == 0x80u) {
        --start;
    }
    size_t len = 0;
    return decode_utf8_at(s, start, len);
}

bool contains_cjk(std::string_view s) {
    size_t i = 0;
    while (i < s.size()) {
        size_t len = 1;
        const uint32_t cp = decode_utf8_at(s, i, len);
        if (is_cjk_codepoint(cp)) return true;
        i += len;
    }
    return false;
}

size_t utf8_codepoint_count(std::string_view s) {
    size_t count = 0;
    size_t i = 0;
    while (i < s.size()) {
        size_t len = 1;
        decode_utf8_at(s, i, len);
        ++count;
        i += len;
    }
    return count;
}

std::string replace_okay_word(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        if (i + 4 <= s.size() && s.compare(i, 4, "okay") == 0) {
            const bool left_ok = (i == 0) || !is_alnum_ascii(static_cast<unsigned char>(s[i - 1]));
            const bool right_ok = (i + 4 == s.size()) || !is_alnum_ascii(static_cast<unsigned char>(s[i + 4]));
            if (left_ok && right_ok) {
                out += "ok";
                i += 4;
                continue;
            }
        }
        out.push_back(s[i]);
        ++i;
    }
    return out;
}

std::string compact_alnum(std::string_view norm) {
    std::string out;
    out.reserve(norm.size());
    for (char ch : norm) {
        if (ch != '-' && ch != ' ') out.push_back(ch);
    }
    return out;
}

std::string_view trim_spaces(std::string_view s) {
    while (!s.empty() && s.front() == ' ') s.remove_prefix(1);
    while (!s.empty() && s.back() == ' ') s.remove_suffix(1);
    return s;
}

// Matches query exactly against any separator-delimited segment (",", "|", "\n", "·", "•").
// Adapted from fullselfbrowsing/FSB act/TextTarget.kt (MIT License).
bool matches_row_segment(std::string_view norm_label, std::string_view norm_query) {
    size_t seg_start = 0;
    int seg_count = 0;
    bool hit = false;
    size_t i = 0;
    while (i <= norm_label.size()) {
        size_t sep_len = 0;
        if (i == norm_label.size()) {
            sep_len = 1;
        } else {
            const unsigned char b0 = static_cast<unsigned char>(norm_label[i]);
            if (b0 == ',' || b0 == '|' || b0 == '\n') {
                sep_len = 1;
            } else if (b0 == 0xC2u && i + 1 < norm_label.size() &&
                       static_cast<unsigned char>(norm_label[i + 1]) == 0xB7u) {
                sep_len = 2; // U+00B7 middle dot '·'
            } else if (b0 == 0xE2u && i + 2 < norm_label.size() &&
                       static_cast<unsigned char>(norm_label[i + 1]) == 0x80u &&
                       static_cast<unsigned char>(norm_label[i + 2]) == 0xA2u) {
                sep_len = 3; // U+2022 bullet '•'
            }
        }
        if (sep_len > 0) {
            const std::string_view seg = trim_spaces(norm_label.substr(seg_start, i - seg_start));
            if (!seg.empty()) {
                ++seg_count;
                if (seg == norm_query) hit = true;
            }
            if (i == norm_label.size()) break;
            i += sep_len;
            seg_start = i;
        } else {
            ++i;
        }
    }
    return seg_count > 1 && hit;
}

size_t find_whole_phrase_pos(std::string_view hay, std::string_view needle) {
    if (needle.empty() || hay.size() < needle.size()) return std::string_view::npos;
    size_t first_len = 1;
    const uint32_t first_cp = decode_utf8_at(needle, 0, first_len);
    const uint32_t last_cp = decode_utf8_before(needle, needle.size());
    const bool first_is_cjk = is_cjk_codepoint(first_cp);
    const bool last_is_cjk = is_cjk_codepoint(last_cp);

    size_t pos = 0;
    while ((pos = hay.find(needle, pos)) != std::string_view::npos) {
        const bool left_ok = (pos == 0) || first_is_cjk || !is_alnum_ascii(static_cast<unsigned char>(hay[pos - 1]));
        const size_t end = pos + needle.size();
        const bool right_ok = (end == hay.size()) || last_is_cjk || !is_alnum_ascii(static_cast<unsigned char>(hay[end]));
        if (left_ok && right_ok) return pos;
        ++pos;
    }
    return std::string_view::npos;
}

} // namespace

std::string sanitize_inline(std::string_view raw, size_t max_chars) {
    std::string out;
    out.reserve(std::min(raw.size(), max_chars));
    bool prev_space = true;
    size_t i = 0;
    while (i < raw.size() && out.size() < max_chars) {
        const unsigned char c = static_cast<unsigned char>(raw[i]);
        if (c < 0x20 || c == 0x7F) {
            if (!prev_space && out.size() < max_chars) {
                out.push_back(' ');
                prev_space = true;
            }
            ++i;
            continue;
        }
        if (c == ' ') {
            if (!prev_space) {
                out.push_back(' ');
                prev_space = true;
            }
            ++i;
            continue;
        }
        if (c < 0x80u) {
            out.push_back(static_cast<char>(c));
            prev_space = false;
            ++i;
            continue;
        }
        size_t seq_len = 1;
        if ((c & 0xE0u) == 0xC0u && i + 1 < raw.size() &&
            (static_cast<unsigned char>(raw[i + 1]) & 0xC0u) == 0x80u) {
            seq_len = 2;
        } else if ((c & 0xF0u) == 0xE0u && i + 2 < raw.size() &&
                   (static_cast<unsigned char>(raw[i + 1]) & 0xC0u) == 0x80u &&
                   (static_cast<unsigned char>(raw[i + 2]) & 0xC0u) == 0x80u) {
            seq_len = 3;
        } else if ((c & 0xF8u) == 0xF0u && i + 3 < raw.size() &&
                   (static_cast<unsigned char>(raw[i + 1]) & 0xC0u) == 0x80u &&
                   (static_cast<unsigned char>(raw[i + 2]) & 0xC0u) == 0x80u &&
                   (static_cast<unsigned char>(raw[i + 3]) & 0xC0u) == 0x80u) {
            seq_len = 4;
        }
        if (out.size() + seq_len > max_chars) break;
        out.append(raw.data() + i, seq_len);
        prev_space = false;
        i += seq_len;
    }
    while (!out.empty() && out.back() == ' ') out.pop_back();
    return out;
}

std::string ascii_fold_normalize(std::string_view raw, bool map_okay_to_ok) {
    std::string out;
    out.reserve(raw.size());
    bool prev_space = true;
    for (size_t i = 0; i < raw.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(raw[i]);
        // Fold UTF-8 en-dash/em-dash/minus (E2 80 90..95, E2 88 92) to '-'.
        if (c == 0xE2 && i + 2 < raw.size()) {
            const unsigned char b1 = static_cast<unsigned char>(raw[i + 1]);
            const unsigned char b2 = static_cast<unsigned char>(raw[i + 2]);
            if ((b1 == 0x80 && b2 >= 0x90 && b2 <= 0x95) || (b1 == 0x88 && b2 == 0x92)) {
                out.push_back('-');
                prev_space = false;
                i += 2;
                continue;
            }
        }
        if (c >= 'A' && c <= 'Z') {
            out.push_back(static_cast<char>(c + 32));
            prev_space = false;
        } else if (std::isspace(c)) {
            if (!prev_space) {
                out.push_back(' ');
                prev_space = true;
            }
        } else {
            out.push_back(static_cast<char>(c));
            prev_space = false;
        }
    }
    while (!out.empty() && out.back() == ' ') out.pop_back();
    if (map_okay_to_ok) {
        return replace_okay_word(out);
    }
    return out;
}

int bounded_levenshtein(std::string_view a, std::string_view b, int max_dist) {
    if (max_dist < 0) return 0;
    const size_t la = a.size();
    const size_t lb = b.size();
    const size_t diff = la > lb ? la - lb : lb - la;
    if (diff > static_cast<size_t>(max_dist)) return max_dist + 1;
    if (la == 0) return static_cast<int>(lb);
    if (lb == 0) return static_cast<int>(la);

    constexpr size_t kMaxStack = 96;
    std::array<int, kMaxStack> stack_prev{};
    std::array<int, kMaxStack> stack_curr{};
    int* prev = stack_prev.data();
    int* curr = stack_curr.data();
    std::vector<int> heap_storage;
    if (lb + 1 > kMaxStack) {
        heap_storage.resize((lb + 1) * 2);
        prev = heap_storage.data();
        curr = prev + lb + 1;
    }

    for (size_t j = 0; j <= lb; ++j) prev[j] = static_cast<int>(j);
    for (size_t i = 1; i <= la; ++i) {
        curr[0] = static_cast<int>(i);
        int row_min = curr[0];
        const char ca = a[i - 1];
        for (size_t j = 1; j <= lb; ++j) {
            const int cost = (ca == b[j - 1]) ? 0 : 1;
            int v = std::min(prev[j] + 1, curr[j - 1] + 1);
            v = std::min(v, prev[j - 1] + cost);
            curr[j] = v;
            if (v < row_min) row_min = v;
        }
        if (row_min > max_dist) return max_dist + 1;
        std::swap(prev, curr);
    }
    return prev[lb] <= max_dist ? prev[lb] : max_dist + 1;
}

int text_match_score(std::string_view label, std::string_view query) {
    const std::string l = ascii_fold_normalize(label, true);
    const std::string q = ascii_fold_normalize(query, true);
    if (l.empty() || q.empty()) return -1;
    if (l == q) return 0;

    const std::string lc = compact_alnum(l);
    const std::string qc = compact_alnum(q);
    if (!lc.empty() && !qc.empty() && lc == qc) return 5;

    if (matches_row_segment(l, q)) return 5;

    const bool cjk = contains_cjk(q);
    const size_t q_chars = cjk ? utf8_codepoint_count(q) : q.size();
    const size_t l_chars = cjk ? utf8_codepoint_count(l) : l.size();
    const size_t min_len = cjk ? 1u : 3u;
    if (q_chars >= min_len) {
        const size_t pos = find_whole_phrase_pos(l, q);
        if (pos != std::string_view::npos) {
            if (pos == 0) {
                return 10 + static_cast<int>(l_chars > q_chars ? l_chars - q_chars : 0);
            }
            return 30 + static_cast<int>(l_chars);
        }
    }
    if (!cjk && q.size() >= 5 && l.size() >= 4) {
        const int max_dist = q.size() >= 8 ? 2 : 1;
        const int d = bounded_levenshtein(qc, lc, max_dist);
        if (d <= max_dist) return 50 + d * 10 + static_cast<int>(l.size());
    }
    return -1;
}

namespace {

inline bool is_word_char_ascii(unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
           (c >= '0' && c <= '9') || c == '_';
}

inline unsigned char lower_ascii(unsigned char c) {
    return (c >= 'A' && c <= 'Z') ? static_cast<unsigned char>(c + 32) : c;
}

bool eq_ci_app(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (lower_ascii(static_cast<unsigned char>(a[i])) !=
            lower_ascii(static_cast<unsigned char>(b[i]))) {
            return false;
        }
    }
    return true;
}

std::string_view trim_ws_view(std::string_view s) {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
    return s;
}

// Matches PhoneIndex.normalizeQuery:
// trim -> lowercase -> strip \b(the|app|application|please|open|launch|start)\b -> [^a-z0-9]+ -> " " -> trim.
std::string normalize_app_query(std::string_view raw) {
    static constexpr std::array<std::string_view, 7> kStopVerbs = {
        "app", "application", "launch", "open", "please", "start", "the",
    };
    const std::string_view trimmed = trim_ws_view(raw);
    std::string out;
    out.reserve(trimmed.size());
    bool prev_space = true;
    size_t i = 0;
    while (i < trimmed.size()) {
        const unsigned char c = lower_ascii(static_cast<unsigned char>(trimmed[i]));
        const bool word_start = (i == 0) || !is_word_char_ascii(static_cast<unsigned char>(trimmed[i - 1]));
        if (word_start && c >= 'a' && c <= 'z') {
            bool skipped = false;
            for (std::string_view verb : kStopVerbs) {
                if (i + verb.size() <= trimmed.size() &&
                    (i + verb.size() == trimmed.size() ||
                     !is_word_char_ascii(static_cast<unsigned char>(trimmed[i + verb.size()])))) {
                    bool match = true;
                    for (size_t k = 0; k < verb.size(); ++k) {
                        if (lower_ascii(static_cast<unsigned char>(trimmed[i + k])) !=
                            static_cast<unsigned char>(verb[k])) {
                            match = false;
                            break;
                        }
                    }
                    if (match) {
                        if (!prev_space) {
                            out.push_back(' ');
                            prev_space = true;
                        }
                        i += verb.size();
                        skipped = true;
                        break;
                    }
                }
            }
            if (skipped) continue;
        }
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) {
            out.push_back(static_cast<char>(c));
            prev_space = false;
        } else if (!prev_space) {
            out.push_back(' ');
            prev_space = true;
        }
        ++i;
    }
    while (!out.empty() && out.back() == ' ') out.pop_back();
    return out;
}

std::string strip_spaces(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if (c != ' ') out.push_back(c);
    }
    return out;
}

// Matches PhoneIndex.stripVendorPrefix: ^(google|android|samsung|microsoft)\s+
std::string_view strip_vendor_prefix(std::string_view norm) {
    static constexpr std::array<std::string_view, 4> kPrefixes = {
        "google ", "android ", "samsung ", "microsoft ",
    };
    for (std::string_view p : kPrefixes) {
        if (norm.size() > p.size() && norm.compare(0, p.size(), p) == 0) {
            std::string_view rest = norm.substr(p.size());
            while (!rest.empty() && rest.front() == ' ') rest.remove_prefix(1);
            return rest;
        }
    }
    return norm;
}

// Matches PhoneIndex.packageWords:
// substringAfterLast('.') -> split camelCase (?<=[a-z0-9])(?=[A-Z]) -> [_\-.]+ -> ' ' -> trim.
std::string package_words(std::string_view pkg) {
    const size_t dot = pkg.rfind('.');
    const std::string_view tail = (dot == std::string_view::npos) ? pkg : pkg.substr(dot + 1);
    std::string out;
    out.reserve(tail.size() + 8);
    bool prev_space = true;
    for (size_t i = 0; i < tail.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(tail[i]);
        if (i > 0) {
            const unsigned char prev = static_cast<unsigned char>(tail[i - 1]);
            const bool prev_ld = (prev >= 'a' && prev <= 'z') || (prev >= '0' && prev <= '9');
            const bool cur_u = (c >= 'A' && c <= 'Z');
            if (prev_ld && cur_u && !prev_space) {
                out.push_back(' ');
                prev_space = true;
            }
        }
        if (c == '_' || c == '-' || c == '.') {
            if (!prev_space) {
                out.push_back(' ');
                prev_space = true;
            }
        } else {
            out.push_back(static_cast<char>(c));
            prev_space = false;
        }
    }
    while (!out.empty() && out.back() == ' ') out.pop_back();
    return out;
}

bool is_boilerplate_pkg_token(std::string_view tok) {
    static constexpr std::array<std::string_view, 14> kBoilerplate = {
        "ai", "android", "app", "apps", "client", "com", "google",
        "io", "lite", "mobile", "net", "org", "revanced", "ugc",
    };
    return std::binary_search(kBoilerplate.begin(), kBoilerplate.end(), tok);
}

bool matches_package_token(std::string_view pkg, std::string_view q_norm, std::string_view q_compact) {
    std::string tok;
    size_t i = 0;
    while (i <= pkg.size()) {
        if (i == pkg.size() || pkg[i] == '.') {
            const std::string_view t = trim_ws_view(tok);
            if (t.size() >= 3 && !is_boilerplate_pkg_token(t)) {
                if (t == q_norm || t == q_compact) return true;
            }
            tok.clear();
        } else {
            tok.push_back(static_cast<char>(lower_ascii(static_cast<unsigned char>(pkg[i]))));
        }
        ++i;
    }
    return false;
}

void split_space_tokens(std::string_view s, std::vector<std::string_view>& out) {
    out.clear();
    size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && s[i] == ' ') ++i;
        size_t j = i;
        while (j < s.size() && s[j] != ' ') ++j;
        if (j > i) out.push_back(s.substr(i, j - i));
        i = j;
    }
}

struct NormalizedCand {
    std::string norm;
    std::string compact;
};

void collect_app_candidates(const AppCandidateInput& app, std::vector<NormalizedCand>& out) {
    out.clear();
    auto push_raw = [&](std::string_view raw) {
        std::string n = normalize_app_query(raw);
        if (n.empty()) return;
        std::string c = strip_spaces(n);
        out.push_back(NormalizedCand{std::move(n), std::move(c)});
    };
    push_raw(app.label);
    for (const auto& alias : app.aliases) push_raw(alias);
    push_raw(package_words(app.package_name));
    const size_t dot = app.package_name.rfind('.');
    push_raw(dot == std::string::npos ? std::string_view(app.package_name)
                                      : std::string_view(app.package_name).substr(dot + 1));
}

float score_app_candidate(
    std::string_view q_norm,
    std::string_view q_compact,
    const std::vector<std::string_view>& q_tokens,
    const NormalizedCand& cand,
    std::vector<std::string_view>& c_tokens) {
    constexpr float kFuzzyMin = 0.80f;
    if (cand.norm.empty() || cand.compact.empty()) return 0.0f;
    if (cand.norm == q_norm || cand.compact == q_compact) return 1.0f;
    if (q_compact.size() >= 3 && cand.compact.compare(0, q_compact.size(), q_compact) == 0) return 0.88f;
    if (cand.compact.size() >= 3 && q_compact.compare(0, cand.compact.size(), cand.compact) == 0) return 0.82f;
    if (q_compact.size() >= 3 && cand.compact.find(q_compact) != std::string::npos) return 0.80f;

    split_space_tokens(cand.norm, c_tokens);
    if (!q_tokens.empty() && !c_tokens.empty()) {
        size_t hits = 0;
        for (std::string_view qt : q_tokens) {
            if (std::find(c_tokens.begin(), c_tokens.end(), qt) != c_tokens.end()) ++hits;
        }
        if (hits == q_tokens.size()) return 0.86f;
    }

    const size_t max_len = std::max(q_compact.size(), cand.compact.size());
    if (max_len == 0) return 0.0f;
    const int max_dist = static_cast<int>(std::floor(static_cast<double>(max_len) * 0.20001));
    const int dist = bounded_levenshtein(q_compact, cand.compact, max_dist);
    if (dist > max_dist) return 0.0f;
    const float sim = 1.0f - static_cast<float>(dist) / static_cast<float>(max_len);
    return sim >= kFuzzyMin ? sim : 0.0f;
}

} // namespace

AppMatchResult resolve_app_match(
    std::string_view query,
    const std::vector<AppCandidateInput>& apps) {
    const std::string_view q_trimmed = trim_ws_view(query);
    const std::string q_norm = normalize_app_query(query);
    const std::string q_compact = strip_spaces(q_norm);
    if (q_norm.empty() || q_compact.empty() || apps.empty()) return {};

    std::vector<std::vector<NormalizedCand>> all_cands(apps.size());
    bool any_allowed = false;
    for (size_t i = 0; i < apps.size(); ++i) {
        if (apps[i].denied) continue;
        any_allowed = true;
        collect_app_candidates(apps[i], all_cands[i]);
    }
    if (!any_allowed) return {};

    // 1. Exact label, alias, package name, or normalized package name.
    for (size_t i = 0; i < apps.size(); ++i) {
        if (apps[i].denied) continue;
        const bool pkg_exact = eq_ci_app(apps[i].package_name, q_trimmed) ||
                               normalize_app_query(apps[i].package_name) == q_norm;
        for (const auto& cand : all_cands[i]) {
            if (cand.norm == q_norm || cand.compact == q_compact || pkg_exact) {
                return AppMatchResult{static_cast<int>(i), 1, 1.0f};
            }
        }
    }

    // 1b. Exact match after stripping common vendor prefix.
    const std::string_view unprefixed = strip_vendor_prefix(q_norm);
    if (!unprefixed.empty() && unprefixed != q_norm) {
        const std::string u_compact = strip_spaces(unprefixed);
        for (size_t i = 0; i < apps.size(); ++i) {
            if (apps[i].denied) continue;
            for (const auto& cand : all_cands[i]) {
                if (cand.norm == unprefixed || cand.compact == u_compact) {
                    return AppMatchResult{static_cast<int>(i), 1, 0.98f};
                }
            }
        }
    }

    // 1c. Exact match on a distinctive package-name segment.
    if (q_norm.size() >= 3 && q_norm.find(' ') == std::string::npos) {
        for (size_t i = 0; i < apps.size(); ++i) {
            if (apps[i].denied) continue;
            if (matches_package_token(apps[i].package_name, q_norm, q_compact)) {
                return AppMatchResult{static_cast<int>(i), 1, 0.96f};
            }
        }
    }

    // 2. High-confidence fuzzy match (>= 0.80) using bounded Levenshtein.
    std::vector<std::string_view> q_tokens;
    split_space_tokens(q_norm, q_tokens);
    std::vector<std::string_view> c_tokens;

    AppMatchResult best;
    for (size_t i = 0; i < apps.size(); ++i) {
        if (apps[i].denied) continue;
        float app_best = 0.0f;
        for (const auto& cand : all_cands[i]) {
            const float s = score_app_candidate(q_norm, q_compact, q_tokens, cand, c_tokens);
            if (s > app_best) app_best = s;
        }
        if (app_best < 0.80f) continue;
        const bool better = (best.index < 0) ||
                            (app_best > best.score) ||
                            (app_best == best.score && apps[i].label.size() < apps[static_cast<size_t>(best.index)].label.size()) ||
                            (app_best == best.score &&
                             apps[i].label.size() == apps[static_cast<size_t>(best.index)].label.size() &&
                             apps[i].label < apps[static_cast<size_t>(best.index)].label);
        if (better) {
            best = AppMatchResult{static_cast<int>(i), 2, app_best};
        }
    }
    return best;
}

} // namespace pixeldrive

#ifdef __ANDROID__
extern "C" {

static std::string tm_jstr(JNIEnv* env, jstring s) {
    if (!env || !s) return "";
    const char* chars = env->GetStringUTFChars(s, nullptr);
    if (!chars) return "";
    std::string out(chars);
    env->ReleaseStringUTFChars(s, chars);
    return out;
}

static std::string tm_jstr_elem(JNIEnv* env, jobjectArray arr, jsize i) {
    if (!env || !arr) return "";
    auto elem = static_cast<jstring>(env->GetObjectArrayElement(arr, i));
    if (!elem) return "";
    std::string out = tm_jstr(env, elem);
    env->DeleteLocalRef(elem);
    return out;
}

JNIEXPORT jint JNICALL
Java_com_pixeldrive_agent_nativecore_NativeCore_nativeTextMatchScore(
    JNIEnv* env,
    jclass /* clazz */,
    jstring label_j,
    jstring query_j) {
    return static_cast<jint>(pixeldrive::text_match_score(tm_jstr(env, label_j), tm_jstr(env, query_j)));
}

JNIEXPORT jstring JNICALL
Java_com_pixeldrive_agent_nativecore_NativeCore_nativeNormalizeText(
    JNIEnv* env,
    jclass /* clazz */,
    jstring raw_j) {
    const std::string out = pixeldrive::ascii_fold_normalize(tm_jstr(env, raw_j), true);
    return env->NewStringUTF(out.c_str());
}

JNIEXPORT jint JNICALL
Java_com_pixeldrive_agent_nativecore_NativeCore_nativeBoundedLevenshtein(
    JNIEnv* env,
    jclass /* clazz */,
    jstring a_j,
    jstring b_j,
    jint max_dist) {
    return static_cast<jint>(pixeldrive::bounded_levenshtein(tm_jstr(env, a_j), tm_jstr(env, b_j), static_cast<int>(max_dist)));
}

JNIEXPORT jint JNICALL
Java_com_pixeldrive_agent_nativecore_NativeCore_nativeResolveAppMatch(
    JNIEnv* env,
    jclass /* clazz */,
    jstring query_j,
    jobjectArray labels_j,
    jobjectArray packages_j,
    jobjectArray aliases_joined_j,
    jbooleanArray denied_j,
    jintArray out_kind_j,
    jfloatArray out_score_j) {
    if (!env || !query_j || !labels_j || !packages_j) return -1;
    const jsize n = env->GetArrayLength(labels_j);
    if (n <= 0 ||
        env->GetArrayLength(packages_j) < n ||
        (aliases_joined_j && env->GetArrayLength(aliases_joined_j) < n) ||
        (denied_j && env->GetArrayLength(denied_j) < n)) {
        return -1;
    }

    jboolean* denied = denied_j ? env->GetBooleanArrayElements(denied_j, nullptr) : nullptr;
    if (denied_j && !denied) return -1;

    std::vector<pixeldrive::AppCandidateInput> apps;
    apps.reserve(static_cast<size_t>(n));
    for (jsize i = 0; i < n; ++i) {
        pixeldrive::AppCandidateInput app;
        app.label = tm_jstr_elem(env, labels_j, i);
        app.package_name = tm_jstr_elem(env, packages_j, i);
        app.denied = denied ? (denied[i] == JNI_TRUE) : false;
        if (aliases_joined_j) {
            const std::string joined = tm_jstr_elem(env, aliases_joined_j, i);
            size_t start = 0;
            while (start < joined.size()) {
                const size_t nl = joined.find('\n', start);
                const size_t end = (nl == std::string::npos) ? joined.size() : nl;
                if (end > start) app.aliases.emplace_back(joined.data() + start, end - start);
                if (nl == std::string::npos) break;
                start = nl + 1;
            }
        }
        apps.push_back(std::move(app));
    }
    if (denied) env->ReleaseBooleanArrayElements(denied_j, denied, JNI_ABORT);

    const std::string query = tm_jstr(env, query_j);
    const auto res = pixeldrive::resolve_app_match(query, apps);
    if (res.index >= 0) {
        if (out_kind_j && env->GetArrayLength(out_kind_j) >= 1) {
            const jint k = static_cast<jint>(res.kind);
            env->SetIntArrayRegion(out_kind_j, 0, 1, &k);
        }
        if (out_score_j && env->GetArrayLength(out_score_j) >= 1) {
            const jfloat s = static_cast<jfloat>(res.score);
            env->SetFloatArrayRegion(out_score_j, 0, 1, &s);
        }
    }
    return static_cast<jint>(res.index);
}

} // extern "C"
#endif
