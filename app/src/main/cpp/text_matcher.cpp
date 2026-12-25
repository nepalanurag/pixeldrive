#include "pixeldrive_core.h"

#include <algorithm>
#include <array>
#include <cctype>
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

bool contains_whole_phrase(std::string_view hay, std::string_view needle) {
    if (needle.empty() || hay.size() < needle.size()) return false;
    size_t pos = 0;
    while ((pos = hay.find(needle, pos)) != std::string_view::npos) {
        const bool left_ok = (pos == 0) || !is_alnum_ascii(static_cast<unsigned char>(hay[pos - 1]));
        const size_t end = pos + needle.size();
        const bool right_ok = (end == hay.size()) || !is_alnum_ascii(static_cast<unsigned char>(hay[end]));
        if (left_ok && right_ok) return true;
        ++pos;
    }
    return false;
}

} // namespace

std::string sanitize_inline(std::string_view raw, size_t max_chars) {
    std::string out;
    out.reserve(std::min(raw.size(), max_chars));
    bool prev_space = true;
    for (size_t i = 0; i < raw.size() && out.size() < max_chars; ++i) {
        const unsigned char c = static_cast<unsigned char>(raw[i]);
        if (c < 0x20 || c == 0x7F) {
            if (!prev_space && out.size() < max_chars) {
                out.push_back(' ');
                prev_space = true;
            }
            continue;
        }
        if (c == ' ') {
            if (!prev_space) {
                out.push_back(' ');
                prev_space = true;
            }
            continue;
        }
        out.push_back(static_cast<char>(c));
        prev_space = false;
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
    if (q.size() >= 3 && contains_whole_phrase(l, q)) {
        if (l.rfind(q, 0) == 0) {
            return 10 + static_cast<int>(l.size() - q.size());
        }
        return 30 + static_cast<int>(l.size());
    }
    if (q.size() >= 5 && l.size() >= 4) {
        const int max_dist = q.size() >= 8 ? 2 : 1;
        const int d = bounded_levenshtein(qc, lc, max_dist);
        if (d <= max_dist) return 50 + d * 10 + static_cast<int>(l.size());
    }
    return -1;
}

} // namespace pixeldrive

#ifdef __ANDROID__
extern "C" {

static std::string tm_jstr(JNIEnv* env, jstring s) {
    if (!s) return "";
    const char* chars = env->GetStringUTFChars(s, nullptr);
    if (!chars) return "";
    std::string out(chars);
    env->ReleaseStringUTFChars(s, chars);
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

} // extern "C"
#endif
