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

    // Dialog opened detection in C++20.
    std::vector<NodeInput> dialog_after = {
        {1, "Move to trash", "tap", "", "", 520, 560, 860, 640},
        {2, "Cancel", "tap", "", "", 140, 560, 480, 640},
    };
    const std::string dlg = summarize_transition(true, "", false, "Photos", "Photos", after_dismiss, dialog_after);
    assert(dlg.find("dialog opened") == 0);
    assert(dlg.find("Move to trash") != std::string::npos);

    // Input updated detection in C++20.
    std::vector<NodeInput> edit_before = {
        {1, "Search settings", "edit", "", "", 60, 120, 940, 200},
    };
    std::vector<NodeInput> edit_after = {
        {1, "Dark theme", "edit", "", "", 60, 120, 940, 200},
    };
    assert(summarize_transition(true, "", false, "Settings", "Settings", edit_before, edit_after) ==
           "input updated (Dark theme)");
    std::cout << "[PASS] screen_diff & FNV-1a hash\n";
}

static void test_text_matcher() {
    assert(ascii_fold_normalize("  Display \u2013  Touch  ") == "display - touch");
    assert(ascii_fold_normalize("Tap Okay!") == "tap ok!");
    assert(text_match_score("OK", "okay") == 0);
    assert(text_match_score("Okay", "ok") == 0);
    assert(text_match_score("Wi-Fi", "wifi") == 5);
    assert(text_match_score("Wi-Fi, Connected", "Wi-Fi") == 5);
    assert(text_match_score("Battery \xE2\x80\xA2 84%", "Battery") == 5);
    assert(text_match_score("Dark theme", "dark") == 16);
    assert(text_match_score("Use dark theme", "dark") >= 30);
    assert(text_match_score("Unfollow", "Follow") == -1);
    assert(text_match_score("Uninstall", "Install") == -1);
    assert(text_match_score("\xE8\xA8\xAD\xE5\xAE\x9A", "\xE8\xA8\xAD\xE5\xAE\x9A") == 0); // 設定
    assert(text_match_score("\xE8\xA8\xAD\xE5\xAE\x9A\xE3\x82\x92\xE9\x96\x8B\xE3\x81\x8F", "\xE8\xA8\xAD\xE5\xAE\x9A") == 13); // 設定を開く
    assert(text_match_score("Wireless debugging", "dark mode") == -1);
    assert(bounded_levenshtein("bluetooth", "bluetoth", 2) == 1);
    assert(bounded_levenshtein("wireless", "dark", 2) > 2);
    assert(text_match_score("Bluetooth", "bluetoth") >= 50);
    std::cout << "[PASS] text_matcher & bounded Levenshtein\n";
}

static void push_u16_le(std::vector<uint8_t>& buf, uint16_t v) {
    buf.push_back(static_cast<uint8_t>(v & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
}

static void push_u32_le(std::vector<uint8_t>& buf, uint32_t v) {
    buf.push_back(static_cast<uint8_t>(v & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
}

static void push_i32_le(std::vector<uint8_t>& buf, int32_t v) {
    push_u32_le(buf, static_cast<uint32_t>(v));
}

static void test_bpe_tokenizer() {
    // 1. Synthetic mini LTOK v1 buffer (tests header parsing, Metaspace, non-doubling, merges, and '\n').
    const std::vector<std::string> mini_vocab = {
        "<pad>", "<eos>", "<bos>", "<unk>", "<mask>",
        "\xE2\x96\x81", // 5: "▁"
        "a",            // 6
        "b",            // 7
        "\xE2\x96\x81" "a",  // 8: "▁a"
        "\xE2\x96\x81" "ab", // 9: "▁ab"
        "\n",           // 10
        "<0x41>",       // 11 (synthetic byte fallback for 'A')
    };
    std::vector<uint8_t> blob;
    blob.insert(blob.end(), {'L', 'T', 'O', 'K'});
    push_u32_le(blob, 1u);
    push_u32_le(blob, static_cast<uint32_t>(mini_vocab.size()));
    push_u32_le(blob, 2u); // 2 merges: ("▁", "a") -> "▁a", ("▁a", "b") -> "▁ab"
    push_i32_le(blob, 0);  // pad_id
    push_i32_le(blob, 1);  // eos_id
    push_i32_le(blob, 2);  // bos_id
    push_i32_le(blob, 4);  // mask_id
    for (const auto& tok : mini_vocab) {
        push_u16_le(blob, static_cast<uint16_t>(tok.size()));
        blob.insert(blob.end(), tok.begin(), tok.end());
    }
    push_u32_le(blob, 5u); push_u32_le(blob, 6u); push_u32_le(blob, 8u);
    push_u32_le(blob, 8u); push_u32_le(blob, 7u); push_u32_le(blob, 9u);

    BpeTokenizer mini;
    assert(mini.load_from_bytes(blob.data(), blob.size()));
    assert(mini.vocab_size() == mini_vocab.size());
    assert(mini.num_merges() == 2u);
    assert((mini.encode("ab") == std::vector<int32_t>{9}));
    assert((mini.encode(" ab") == std::vector<int32_t>{9})); // leading space must NOT double "▁"
    assert((mini.encode("ab\nab") == std::vector<int32_t>{9, 10, 9}));
    assert((mini.encode("A") == std::vector<int32_t>{5, 11})); // byte fallback

    // Invalid magic rejected cleanly.
    blob[0] = 'X';
    BpeTokenizer bad;
    assert(!bad.load_from_bytes(blob.data(), blob.size()));

    // 2. Full Laya-Android tokenizer exact HF AutoTokenizer parity (if artifact exists on disk).
    const std::string full_path = "/tmp/laya-convert/laya_tokenizer.bin";
    BpeTokenizer full;
    if (full.load(full_path)) {
        assert(full.vocab_size() == 256000u);
        assert(full.num_merges() == 580604u);
        assert(full.specials().pad_id == 0);
        assert(full.specials().eos_id == 1);
        assert(full.specials().bos_id == 2);
        assert(full.specials().mask_id == 4);

        const std::vector<int32_t> exp0 = {6241, 2872, 235292, 12236, 6791, 1412, 614, 8261, 2351, 235336};
        const std::vector<int32_t> got0 = full.encode("choice question: Which operation should be performed next?");
        assert(got0 == exp0);

        const std::vector<int32_t> exp1 = {
            19946, 25701, 1192, 664, 6047, 12215, 235290, 9024, 8791, 824, 664, 14868, 1192, 10890,
            30355, 235298, 11515, 20813, 12229, 664, 2030, 1192, 10890, 235309, 235276, 235307,
            10824, 724, 9574, 591, 32350, 21569, 31281, 235274, 235307, 12215, 235290, 9024, 591,
            11658, 235275, 193101
        };
        const std::vector<int32_t> got1 = full.encode(
            "{\"goal\": \"Open Wi-Fi settings\", \"history\": [\"OPEN_APP Settings\"], \"ui\": [\"[0] Network & internet (LinearLayout)\", \"[1] Wi-Fi (TextView)\"]}"
        );
        assert(got1 == exp1);

        const std::vector<int32_t> exp2 = {
            8682, 476, 14149, 14044, 9378, 2062, 96537, 72373, 18688, 226,
            235274, 235276, 235276, 235358, 108, 10210, 2017
        };
        const std::vector<int32_t> got2 = full.encode(
            " Find a nike casual shoes \xE2\x80\x94 r\xC3\xA9sum\xC3\xA9 \xF0\x9F\x94\xA5 caf\xC3\xA9\t100%\nNext line"
        );
        assert(got2 == exp2);
        std::cout << "[PASS] bpe_tokenizer (mini LTOK + full 256k HF parity 3/3)\n";
    } else {
        std::cout << "[PASS] bpe_tokenizer (mini LTOK; full bin absent)\n";
    }
}

static void test_strided_rgba_and_switch_asymmetry() {
    // Strided buffer where stride (40 px = 160 bytes) > width (32 px = 128 bytes) simulates GPU padding.
    constexpr int w = 32, h = 16, stride = 40 * 4;
    std::vector<uint8_t> off_buf(static_cast<size_t>(stride) * h, 0x77); // garbage padding bytes
    std::vector<uint8_t> on_buf(static_cast<size_t>(stride) * h, 0xEE);  // different garbage padding bytes

    for (int y = 0; y < h; ++y) {
        uint8_t* ro = off_buf.data() + y * stride;
        uint8_t* rn = on_buf.data() + y * stride;
        for (int x = 0; x < w; ++x) {
            const bool right_half = x >= w / 2;
            // OFF switch: bright thumb on left, dark track on right.
            const uint8_t lo = right_half ? 40 : 230;
            ro[x * 4 + 0] = lo; ro[x * 4 + 1] = lo; ro[x * 4 + 2] = lo; ro[x * 4 + 3] = 255;
            // ON switch: dark track on left, bright thumb on right.
            const uint8_t ln = right_half ? 230 : 40;
            rn[x * 4 + 0] = ln; rn[x * 4 + 1] = ln; rn[x * 4 + 2] = ln; rn[x * 4 + 3] = 255;
        }
    }

    // Padding bytes must NOT affect strided MAE when visible pixels are identical.
    std::vector<uint8_t> off_clone = off_buf;
    for (int y = 0; y < h; ++y) {
        for (int x = w * 4; x < stride; ++x) off_clone[y * stride + x] = 0x11;
    }
    assert(frame_diff_mae_strided_rgba(off_buf.data(), stride, off_clone.data(), stride, w, h) == 0.0f);
    assert(frame_diff_mae_strided_rgba(off_buf.data(), stride, on_buf.data(), stride, w, h) > 50.0f);

    // Switch luminance asymmetry flip (L_right - L_left) with 15% inset.
    const float pre_asym = switch_luminance_asymmetry(off_buf.data(), w, h, stride, 0, 0, w, h);
    const float post_asym = switch_luminance_asymmetry(on_buf.data(), w, h, stride, 0, 0, w, h);
    assert(pre_asym < -100.0f);
    assert(post_asym > 100.0f);
    assert(switch_asymmetry_flipped(pre_asym, post_asym, 25.0f));
    assert(!switch_asymmetry_flipped(pre_asym, pre_asym, 25.0f));
    assert(!switch_asymmetry_flipped(-10.0f, 10.0f, 25.0f));

    // Strided crop copy extracts exact region without reading padding.
    constexpr int cw = 12, ch = 6;
    std::vector<uint8_t> cropped(cw * ch * 4, 0);
    crop_strided_rgba(on_buf.data(), w, h, stride, 18, 4, 30, 10, cropped.data(), cw * 4);
    assert(cropped[0] == 230 && cropped[1] == 230 && cropped[2] == 230 && cropped[3] == 255);

    // Defensive stride guard: undersized stride must safely no-op without writing dst.
    std::vector<uint8_t> untouched(4 * 4 * 4, 0xAB);
    std::vector<uint8_t> gray_guard(kLumaSize, 0xCD);
    downscale_rgba_to_scaled_and_luma(on_buf.data(), w, h, w * 2, untouched.data(), 4, 4, 16, gray_guard.data(), kLumaW, kLumaH);
    assert(untouched[0] == 0xAB && gray_guard[0] == 0xCD);
    std::cout << "[PASS] strided RGBA NEON diff, crop, switch asymmetry flip & stride guards\n";
}

static uint64_t ref_fnv1a64(const std::string& s) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char b : s) {
        h ^= static_cast<uint64_t>(b);
        h *= 1099511628211ULL;
    }
    return h;
}

static void test_chrome_fingerprint() {
    std::vector<ChromeNodeInput> nodes = {
        {"TextView", "com.app:id/header_title", "Messages 12+", 40, 60, 440, 120, false, false, "android.widget.TextView", false},
        {"Button", "com.app/tab_new", "New 3 Unread", 40, 880, 260, 960, false, true, "android.widget.Button", false},
        {"RecyclerView", "com.app:id/feed", "Scrollable Feed", 0, 100, 1000, 900, false, false, "androidx.recyclerview.widget.RecyclerView", false},
        {"TextView", "com.app:id/mid_item", "Middle content", 40, 400, 960, 520, false, false, "android.widget.TextView", false},
        {"Button", "com.app:id/ime", "Key A", 10, 900, 100, 980, false, false, "android.widget.Button", true},
    };
    // Node 0: center=(240,90) -> q=(240,80), label="messages"
    // Node 1: center=(150,920) -> q=(144,912), label="" (New, 3, Unread stripped)
    // Nodes 2 (RecyclerView), 3 (middle band), 4 (transient) excluded.
    const std::string t0 = "textview|header_title|messages|240|80|0";
    const std::string t1 = "button|tab_new||144|912|1";
    const std::string expected_in = "com.app|" + t1 + ";" + t0; // sorted lexicographically ('b' < 't')
    assert(chrome_fingerprint_fnv1a("  Com.App ", nodes) == ref_fnv1a64(expected_in));

    // Order independence & badge-count invariance.
    std::vector<ChromeNodeInput> reordered = {nodes[1], nodes[0]};
    reordered[0].label = "new 99+ unread";
    reordered[1].label = "Messages 4";
    assert(chrome_fingerprint_fnv1a("com.app", nodes) == chrome_fingerprint_fnv1a("com.app", reordered));

    // Edge cases: word-boundary preservation for "12+abc", "v2", "unread_count", "newspaper".
    std::vector<ChromeNodeInput> boundary = {
        {"Text", "", "v2 unread_count newspaper 12+abc", 0, 0, 100, 100, false, false, "", false},
    };
    const uint64_t expected_b = ref_fnv1a64("p|text||v2 unread_count newspaper +abc|48|48|0");
    assert(chrome_fingerprint_fnv1a("p", boundary) == expected_b);

    // Trailing ":id/" falls through cleanly.
    std::vector<ChromeNodeInput> empty_tail = {
        {"Tab", "pkg:id/", "Home", 0, 0, 32, 32, false, false, "", false},
    };
    assert(chrome_fingerprint_fnv1a("p", empty_tail) == ref_fnv1a64("p|tab|pkg:id/|home|16|16|0"));
    std::cout << "[PASS] chrome_fingerprint_fnv1a exact parity\n";
}

static void test_resolve_app_match() {
    std::vector<AppCandidateInput> apps = {
        {"Settings", "com.android.settings", {"settings app"}, false},
        {"Maps", "com.google.android.apps.maps", {"navigation", "map"}, false},
        {"WhatsApp", "com.whatsapp", {"whats app"}, false},
        {"Twitter", "com.twitter.android", {"x", "tweet"}, false},
        {"Bank App", "com.example.bank", {"banking"}, true},
        {"Camera", "com.google.android.GoogleCamera", {"cam"}, false},
        {"MyFiles", "com.sec.android.myFilesPro", {}, false},
    };

    // Step 1: exact label / alias / package.
    auto r = resolve_app_match("open the WhatsApp app", apps);
    assert(r.index == 2 && r.kind == 1 && r.score == 1.0f);

    // Denied app must never match.
    assert(resolve_app_match("Bank App", apps).index == -1);
    assert(resolve_app_match("com.example.bank", apps).index == -1);

    // Step 1b: vendor prefix stripped ("Google Maps" -> Maps, 0.98).
    r = resolve_app_match("Google Maps", apps);
    assert(r.index == 1 && r.kind == 1 && std::fabs(r.score - 0.98f) < 1e-4f);

    // Step 1c: distinctive package token.
    r = resolve_app_match("twitter", apps);
    assert(r.index == 3 && r.kind == 1 && r.score == 1.0f);
    std::vector<AppCandidateInput> tok_only = {
        {"Social", "com.spotify.music", {}, false},
    };
    r = resolve_app_match("spotify", tok_only);
    assert(r.index == 0 && r.kind == 1 && std::fabs(r.score - 0.96f) < 1e-4f);

    // Step 2: camelCase package words + prefix/fuzzy bounded Levenshtein.
    r = resolve_app_match("my files pro", apps);
    assert(r.index == 6 && r.kind == 1);
    r = resolve_app_match("whatsap", apps); // edit dist 1 / 8 = 0.875 >= 0.80
    assert(r.index == 2 && r.kind == 2 && r.score >= 0.85f);
    r = resolve_app_match("setings", apps); // edit dist 1 / 8 = 0.875 >= 0.80
    assert(r.index == 0 && r.kind == 2 && r.score >= 0.85f);
    r = resolve_app_match("zzzzqqqqq", apps);
    assert(r.index == -1 && r.kind == 0);
    std::cout << "[PASS] resolve_app_match exact & bounded fuzzy parity\n";
}

static void test_sanitize_inline_utf8() {
    // 3-byte UTF-8 bullet '•' (E2 80 A2) must NOT be split at max_chars=4.
    const std::string bullet = "abc\xE2\x80\xA2" "def";
    assert(sanitize_inline(bullet, 4) == "abc");
    assert(sanitize_inline(bullet, 5) == "abc");
    assert(sanitize_inline(bullet, 6) == "abc\xE2\x80\xA2");
    // 4-byte emoji 🔥 (F0 9F 94 A5) must NOT be split at max_chars=5.
    const std::string emoji = "hi\xF0\x9F\x94\xA5!";
    assert(sanitize_inline(emoji, 5) == "hi");
    assert(sanitize_inline(emoji, 6) == "hi\xF0\x9F\x94\xA5");
    // Control chars collapse to single space and trim.
    assert(sanitize_inline("  a\t\nb\x7F c  ", 32) == "a b c");
    std::cout << "[PASS] sanitize_inline UTF-8 boundary safety\n";
}

static void test_bpe_edge_cases() {
    // Exercise lstrip mask token, unknown-byte unk_id_ fallback, and n > 64 heap path in encode_piece.
    const std::vector<std::string> vocab = {
        "<pad>", "<eos>", "<bos>", "<unk>", "<mask>",
        "\xE2\x96\x81", // 5: "▁"
        "a",            // 6
        "aa",           // 7 (merge 6+6 -> 7)
        "\xE2\x96\x81" "a", // 8 (merge 5+6 -> 8)
    };
    std::vector<uint8_t> blob;
    blob.insert(blob.end(), {'L', 'T', 'O', 'K'});
    push_u32_le(blob, 1u);
    push_u32_le(blob, static_cast<uint32_t>(vocab.size()));
    push_u32_le(blob, 2u);
    push_i32_le(blob, 0); push_i32_le(blob, 1); push_i32_le(blob, 2); push_i32_le(blob, 4);
    for (const auto& t : vocab) {
        push_u16_le(blob, static_cast<uint16_t>(t.size()));
        blob.insert(blob.end(), t.begin(), t.end());
    }
    push_u32_le(blob, 6u); push_u32_le(blob, 6u); push_u32_le(blob, 7u); // rank 0: a+a -> aa
    push_u32_le(blob, 5u); push_u32_le(blob, 6u); push_u32_le(blob, 8u); // rank 1: ▁+a -> ▁a

    BpeTokenizer tok;
    assert(tok.load_from_bytes(blob.data(), blob.size()));
    // lstrip on <mask> trims trailing whitespace before <mask>.
    assert((tok.encode("a   <mask>") == std::vector<int32_t>{8, 4}));
    // Unknown byte without <0xXX> falls back to cached unk_id_ (3).
    assert((tok.encode("z") == std::vector<int32_t>{5, 3}));
    // Long piece (>64 chars) exercises heap fallback branch cleanly.
    const std::string long_a(80, 'a');
    const auto got = tok.encode(long_a);
    assert(got.size() == 41 && got[0] == 5 && got[1] == 7 && got[40] == 7);
    std::cout << "[PASS] bpe_tokenizer edge cases (lstrip, unk_id, >64 heap path)\n";
}

int main() {
    test_vision_prep_and_mae();
    test_strided_rgba_and_switch_asymmetry();
    test_ui_ranker_and_flat_clustering();
    test_screen_diff_and_hash();
    test_chrome_fingerprint();
    test_text_matcher();
    test_resolve_app_match();
    test_sanitize_inline_utf8();
    test_bpe_tokenizer();
    test_bpe_edge_cases();
    std::cout << "ALL C++20 CORE TESTS PASSED\n";
    return 0;
}
