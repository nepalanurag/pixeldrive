#include "../pixeldrive_core.h"

#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

using namespace pixeldrive;

static void test_vision_prep_and_mae() {
    // 16x16 solid gray-ish RGBA frame -> bilinear resize to 8x8 + 36x64 luma.
    constexpr int sw = 16, sh = 16, dw = 8, dh = 8;
    std::vector<uint8_t> src(sw * sh * 4);
    for (int y = 0; y < sh; ++y) {
        for (int x = 0; x < sw; ++x) {
            uint8_t* p = src.data() + (y * sw + x) * 4;
            p[0] = 200; // R
            p[1] = 100; // G
            p[2] = 50;  // B
            p[3] = 255; // A
        }
    }
    std::vector<uint8_t> dst(dw * dh * 4, 0);
    std::vector<uint8_t> gray(kLumaSize, 0);
    downscale_rgba_to_scaled_and_luma(src.data(), sw, sh, sw * 4, dst.data(), dw, dh, dw * 4, gray.data(), kLumaW, kLumaH);
    assert(dst[0] == 200 && dst[1] == 100 && dst[2] == 50 && dst[3] == 255);
    const int expected_luma = (77 * 200 + 150 * 100 + 29 * 50) >> 8; // 122
    assert(std::abs(static_cast<int>(gray[0]) - expected_luma) <= 1);
    assert(std::abs(static_cast<int>(gray[kLumaSize - 1]) - expected_luma) <= 1);

    // Bilinear gradient smoothness check.
    std::vector<uint8_t> grad(4 * 4 * 4, 0);
    for (int y = 0; y < 4; ++y) {
        for (int x = 0; x < 4; ++x) {
            uint8_t* p = grad.data() + (y * 4 + x) * 4;
            p[0] = static_cast<uint8_t>(x * 80);
            p[1] = static_cast<uint8_t>(x * 80);
            p[2] = static_cast<uint8_t>(x * 80);
            p[3] = 255;
        }
    }
    std::vector<uint8_t> gdst(7 * 7 * 4, 0);
    std::vector<uint8_t> ggray(kLumaSize, 0);
    downscale_rgba_to_scaled_and_luma(grad.data(), 4, 4, 16, gdst.data(), 7, 7, 28, ggray.data(), kLumaW, kLumaH);
    // Midpoint column x=3 corresponds to src_x=1.5 -> between 80 and 160 -> ~120.
    assert(std::abs(static_cast<int>(gdst[3 * 4]) - 120) <= 2);

    // MAE checks (exercises NEON on Apple Silicon ARM64).
    std::vector<uint8_t> a(kLumaSize, 100);
    std::vector<uint8_t> b(kLumaSize, 100);
    assert(frame_diff_mae(a.data(), b.data(), kLumaSize) == 0.0f);
    std::fill(b.begin(), b.end(), 125);
    assert(std::fabs(frame_diff_mae(a.data(), b.data(), kLumaSize) - 25.0f) < 0.01f);
    // Odd tail length check.
    std::vector<uint8_t> c = {0, 10, 20, 30, 40};
    std::vector<uint8_t> d = {10, 10, 30, 30, 60};
    assert(std::fabs(frame_diff_mae(c.data(), d.data(), 5) - 8.0f) < 0.01f);
    std::cout << "[PASS] vision_prep & NEON MAE\n";
}

static void test_ui_ranker_and_flat_clustering() {
    // Flat Flutter/Compose hierarchy: no parent-child context provided.
    std::vector<NodeInput> flat_modal = {
        {1, "Search", "tap", "", "", 840, 60, 960, 140},
        {2, "Legal Disclaimer", "tap", "", "", 120, 300, 880, 380},
        {3, "OK", "tap", "", "", 540, 520, 840, 590},
        {4, "Cancel", "tap", "", "", 160, 520, 460, 590},
        {5, "Home", "tap", "", "", 40, 880, 240, 960},
        {6, "Post", "tap", "", "", 810, 740, 950, 870},
    };
    const auto modal_ranked = rank_and_cluster_nodes("tap okay", flat_modal, 6);
    assert(!modal_ranked.empty());
    assert(modal_ranked[0].index == 3); // OK matched "okay"
    assert(modal_ranked[0].zones.find("modal") != std::string::npos);
    assert(modal_ranked[0].cluster_context == "Legal Disclaimer");
    bool saw_header = false, saw_nav = false, saw_fab = false;
    for (const auto& r : modal_ranked) {
        if (r.index == 1) saw_header = r.zones.find("header") != std::string::npos && r.zones.find("edge") != std::string::npos;
        if (r.index == 5) saw_nav = r.zones.find("nav") != std::string::npos && r.zones.find("edge") != std::string::npos;
        if (r.index == 6) saw_fab = r.zones.find("fab") != std::string::npos;
    }
    assert(saw_header && saw_nav && saw_fab);

    // Sibling card clustering must NOT bleed across cards.
    std::vector<NodeInput> feed = {
        {1, "Alice builds NPU agents", "tap", "", "", 40, 220, 960, 340},
        {2, "Like 12", "tap", "", "", 60, 360, 200, 420},
        {3, "Bob reviews PRs", "tap", "", "", 40, 520, 960, 640},
        {4, "Like 44", "tap", "", "", 60, 660, 200, 720},
        {5, "Like 53K", "tap", "", "", 60, 120, 200, 175}, // clipped top-edge headerless action bar
    };
    const auto feed_ranked = rank_and_cluster_nodes("like bob", feed, 5);
    assert(feed_ranked[0].index == 4 || feed_ranked[0].index == 3);
    for (const auto& r : feed_ranked) {
        if (r.index == 2) assert(r.cluster_context == "Alice builds NPU agents");
        if (r.index == 4) assert(r.cluster_context == "Bob reviews PRs");
        if (r.index == 5) assert(r.cluster_context.empty());
    }

    // Typo tolerance via bounded Levenshtein + trigrams.
    std::vector<NodeInput> settings = {
        {1, "Bluetooth", "tap", "", "", 40, 200, 960, 280},
        {2, "Display & touch", "tap", "", "", 40, 300, 960, 380},
        {3, "Battery", "tap", "", "", 40, 400, 960, 480},
    };
    const auto t0 = std::chrono::steady_clock::now();
    const auto typo = rank_and_cluster_nodes("disply", settings, 3);
    const auto us = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
    assert(typo[0].index == 2);
    std::cout << "[PASS] ui_ranker & flat clustering (" << us << " us)\n";
}

static void test_screen_diff_and_hash() {
    std::vector<NodeInput> before_modal = {
        {1, "Legal Disclaimer", "tap", "", "", 120, 300, 880, 380},
        {2, "OK", "tap", "", "", 540, 520, 840, 590},
    };
    std::vector<NodeInput> after_dismiss = {
        {1, "POWERBALL", "tap", "", "", 40, 220, 480, 400},
        {2, "MEGA Millions", "tap", "", "", 520, 220, 960, 400},
        {3, "Check-A-Ticket", "tap", "", "", 40, 460, 960, 620},
    };
    assert(screen_hash_fnv1a("gov.ca.lot.caLotteryApp", before_modal) !=
           screen_hash_fnv1a("gov.ca.lot.caLotteryApp", after_dismiss));
    assert(screen_hash_fnv1a("a", before_modal) != screen_hash_fnv1a("b", before_modal));
    assert(summarize_transition(true, "", false, "Legal Disclaimer", "Draw Games", before_modal, after_dismiss) ==
           "Legal Disclaimer -> Draw Games");
    assert(summarize_transition(true, "", false, "", "", before_modal, after_dismiss) == "modal dismissed");
    assert(summarize_transition(true, "off->on", false, "", "", before_modal, after_dismiss) ==
           "screen changed, switch off->on, state now on");
    assert(summarize_transition(false, "", false, "A", "A", before_modal, before_modal) == "tapped");
    assert(summarize_transition(false, "", true, "A", "A", before_modal, before_modal) == "screen unchanged");

    std::vector<NodeInput> list_before = {
        {1, "Item A", "tap", "", "", 40, 200, 960, 320},
        {2, "Item B", "tap", "", "", 40, 350, 960, 470},
        {3, "Item C", "tap", "", "", 40, 500, 960, 620},
    };
    std::vector<NodeInput> list_after = {
        {1, "Item B", "tap", "", "", 40, 200, 960, 320},
        {2, "Item C", "tap", "", "", 40, 350, 960, 470},
        {3, "Item D", "tap", "", "", 40, 500, 960, 620},
        {4, "Item E", "tap", "", "", 40, 650, 960, 770},
    };
    assert(summarize_transition(true, "", false, "Feed", "Feed", list_before, list_after) ==
           "scrolled list (2 new items)");

    std::vector<NodeInput> chat_after = {
        {1, "Message", "edit", "", "", 40, 820, 820, 920},
    };
    assert(summarize_transition(true, "", false, "Chats", "Chats", list_before, chat_after) ==
           "screen changed; now in chat");
    std::cout << "[PASS] screen_diff & FNV-1a hash\n";
}

static void test_text_matcher() {
    assert(ascii_fold_normalize("  Display \u2013  Touch  ") == "display - touch");
    assert(ascii_fold_normalize("Tap Okay!") == "tap ok!");
    assert(text_match_score("OK", "okay") == 0);
    assert(text_match_score("Okay", "ok") == 0);
    assert(text_match_score("Wi-Fi", "wifi") == 5);
    assert(text_match_score("Dark theme", "dark") == 16);
    assert(text_match_score("Use dark theme", "dark") >= 30);
    assert(text_match_score("Wireless debugging", "dark mode") == -1);
    assert(bounded_levenshtein("bluetooth", "bluetoth", 2) == 1);
    assert(bounded_levenshtein("wireless", "dark", 2) > 2);
    assert(text_match_score("Bluetooth", "bluetoth") >= 50);
    std::cout << "[PASS] text_matcher & bounded Levenshtein\n";
}

int main() {
    test_vision_prep_and_mae();
    test_ui_ranker_and_flat_clustering();
    test_screen_diff_and_hash();
    test_text_matcher();
    std::cout << "ALL C++20 CORE TESTS PASSED\n";
    return 0;
}
