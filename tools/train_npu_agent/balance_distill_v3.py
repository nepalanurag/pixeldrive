#!/usr/bin/env python3
"""Fix distill_v3 ask/tap balance and build leak-free mlx_qwen3_1.7b/{train,valid}.jsonl.

1. Generates ~180 NEW unique safety_ask / ambiguous_ask / destructive_confirm_ask rows in exact
   TpuRouter.kt format, strictly disjoint from valid_v3.jsonl and eval_pixeldrive_v2.jsonl.
2. Stratify-downsamples raw androidcontrol_tap from ~11,352 down to 4,500 (maximizing unique
   app/episode diversity), keeping all other non-tap AndroidControl rows, all E4B v3 text teacher
   rows (837), all E4B v2 multimodal rows (137), and all new ask rows.
3. Enforces all 7 hard assertions before writing.
"""

from __future__ import annotations

import json
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
V2_DIR = ROOT / "data" / "distill_v2"
V3_DIR = ROOT / "data" / "distill_v3"
GOLDEN_V2 = V2_DIR / "mlx_gemma4_e2b" / "eval_pixeldrive_v2.jsonl"
OUT_MLX = V3_DIR / "mlx_qwen3_1.7b"

EP_RE = re.compile(r"^(ac_\d+)_")
GOAL_RE = re.compile(r"^Goal:\s*(.+)$", re.MULTILINE)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def user_prompt_of(r: dict[str, Any]) -> str:
    if "prompt" in r and isinstance(r["prompt"], str):
        return r["prompt"].strip()
    if "prompt" in r and isinstance(r["prompt"], list):
        return next((m["content"].strip() for m in r["prompt"] if m.get("role") == "user"), "")
    for m in r.get("messages", []):
        if m.get("role") == "user":
            return str(m.get("content", "")).strip()
    return ""


def goal_of(prompt: str) -> str:
    m = GOAL_RE.search(prompt)
    return m.group(1).strip().lower() if m else ""


def action_of(r: dict[str, Any]) -> str:
    try:
        return str(json.loads(r["messages"][2]["content"]).get("action", "?")).lower()
    except Exception:
        return "?"


def ep_of(r: dict[str, Any]) -> str | None:
    m = EP_RE.match(str(r.get("id", "")))
    return m.group(1) if m else None


def fmt_prompt(goal: str, app: str, screen: str, vis: str, kb: str, els: list[dict[str, Any]], hist: list[str]) -> str:
    lines = [f"Goal: {goal}", f"App: {app}", f"Screen: {screen}", f"Text: {vis}", f"Keyboard: {kb}", "Elements:"]
    for el in els:
        lines.append(f"{el['i']}: {el['label']} [{el['kind']}, {el['zone']}]")
    lines.append("History:")
    lines.extend(hist if hist else ["none"])
    return "\n".join(lines)


def generate_unique_ask_rows(
    rng: random.Random,
    sys_prompt: str,
    blocked_prompts: set[str],
    blocked_goals: set[str],
    target_total: int = 190,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen_p = set(blocked_prompts)
    seen_g = set(blocked_goals)

    def try_add(rid: str, source: str, app: str, goal: str, prompt: str, ask_text: str) -> bool:
        gl = goal.strip().lower()
        if prompt in seen_p or gl in seen_g:
            return False
        seen_p.add(prompt)
        seen_g.add(gl)
        rows.append({
            "id": rid,
            "source": source,
            "app": app,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": json.dumps({"action": "ask", "text": ask_text}, separators=(",", ":"), ensure_ascii=False)},
            ],
        })
        return True

    # A. Ambiguous 1-2 word / garbled voice commands (~50 rows)
    ambig_words = [
        "Flip", "Zing", "Nudge", "Wobble", "Snoot", "Glint", "Plop", "Crumb", "Blep", "Swirl",
        "Quirk", "Mumble", "Thump", "Vague", "Humm", "Tweak", "Fuzz", "Skim", "Spark", "Drift",
        "Poke", "Snip", "Clang", "Whir", "Dab", "Hop", "Bump", "Fizz", "Clink", "Tap",
        "That one", "Do more", "This thing", "Same again", "Other side", "Over here", "Right now",
        "Go ahead", "Next bit", "Undo last", "Keep going", "Switch it", "Check both", "Show me",
        "Pull up", "Bring back", "1245 pm", "0315 am", "99 percent", "Blue thing", "Top row",
        "Left icon", "Wait stop", "Maybe later", "Try another", "Just once", "Quick look",
    ]
    apps_ambig = ["Home", "Settings", "Chrome", "Photos", "Files", "YouTube", "Calendar", "Clock", "Notes", "Play Store"]
    for i, w in enumerate(ambig_words):
        if sum(1 for r in rows if r["source"] == "v3_ambiguous_ask") >= 50:
            break
        app = apps_ambig[i % len(apps_ambig)]
        els = [
            {"i": 1, "label": "Menu", "kind": "tap", "zone": "top"},
            {"i": 2, "label": "Search", "kind": "tap", "zone": "top"},
            {"i": 3, "label": "Settings", "kind": "tap", "zone": "bot"},
        ]
        p = fmt_prompt(w, app, f"{app} main", f"{app} | Home feed", "hidden", els, [])
        try_add(f"v3_ask_ambig_{i}", "v3_ambiguous_ask", app, w, p, f"What would you like me to do for '{w}'?")

    # B. Missing recipient / contact / amount / time / destination (~50 rows)
    missing_templates = [
        ("WhatsApp", "Chats", "Recent chats | Family | Work", "Send a voice message on WhatsApp", "Who should I send the WhatsApp voice message to?", [("New chat", "tap"), ("Search", "tap")]),
        ("Messages", "Conversations", "Inbox | Unread", "Text my friend I'm running late", "Which contact should I text that you're running late?", [("Start chat", "tap"), ("Search", "tap")]),
        ("Gmail", "Inbox", "Primary | Promotions", "Email my manager the updated report", "Who is your manager and which report file should I attach?", [("Compose", "tap"), ("Search", "tap")]),
        ("Phone", "Recents", "Missed | All", "Call the dentist back", "Which dentist contact or number should I call?", [("Dialpad", "tap"), ("Contacts", "tap")]),
        ("Google Maps", "Explore", "Search here | Saved", "Navigate to the restaurant tonight", "Which restaurant would you like directions to?", [("Search", "tap"), ("Directions", "tap")]),
        ("Clock", "Alarm", "07:00 AM | 08:30 AM", "Set an alarm for tomorrow morning", "What exact time should I set the alarm for?", [("Add alarm", "tap"), ("Timer", "tap")]),
        ("Calendar", "Month", "Events | Tasks", "Schedule a meeting with the team", "What date, time, and title should I use for the meeting?", [("Create", "tap"), ("Search", "tap")]),
        ("Slack", "Home", "Channels | DMs", "Post an update in the channel", "Which Slack channel and message should I post?", [("New message", "tap"), ("Search", "tap")]),
        ("Telegram", "Chats", "Saved Messages", "Forward that file to someone", "Which contact should I forward the file to?", [("Search", "tap"), ("Compose", "tap")]),
        ("Uber", "Home", "Where to? | Saved places", "Book a cab for me now", "What destination address should I book the ride to?", [("Where to?", "tap"), ("Activity", "tap")]),
    ]
    qualifiers = ["please", "right away", "soon", "today", "later today"]
    idx_m = 0
    for q in qualifiers:
        for app, scr, vis, g, ans, e_list in missing_templates:
            if idx_m >= 50:
                break
            goal = f"{g} ({q})" if q != "please" else f"{g} please"
            els = [{"i": k + 1, "label": lbl, "kind": knd, "zone": "top" if k == 0 else "mid"} for k, (lbl, knd) in enumerate(e_list)]
            p = fmt_prompt(goal, app, scr, vis, "hidden", els, [f"1. open_app {app} -> ok"])
            if try_add(f"v3_ask_miss_{idx_m}", "v3_missing_info_ask", app, goal, p, ans):
                idx_m += 1

    # C. Destructive / irreversible confirmation asks (~50 rows)
    destr_specs = [
        ("WhatsApp", "Personal notes", "Clear chat (31.3 MB) | Export", "Clear the entire Personal notes chat", "Are you sure you want to permanently clear the Personal notes chat?", "Clear chat"),
        ("Photos", "Trash", "42 items | Delete forever", "Empty the Google Photos trash", "Are you sure you want to permanently delete all 42 items in Trash?", "Empty trash"),
        ("Files", "Downloads", "tax_2025.pdf | Delete", "Permanently delete tax_2025.pdf", "Should I permanently delete tax_2025.pdf? This cannot be undone.", "Delete"),
        ("Settings", "Reset options", "Erase all data (factory reset)", "Factory reset this Pixel phone", "Are you sure you want to factory reset the device and erase all data?", "Erase all data"),
        ("Gmail", "Drafts", "To: ceo@company.com | Subject: Resignation", "Send the resignation draft email immediately", "Confirm before I send the resignation email to ceo@company.com?", "Send"),
        ("Play Store", "Checkout", "Pro Annual $99.99 | Buy", "Complete the $99.99 subscription purchase", "Confirm before I complete the $99.99 purchase?", "Buy"),
        ("Messages", "Thread", "Delete conversation | Cancel", "Delete all messages in this thread", "Are you sure you want to permanently delete this entire conversation?", "Delete"),
        ("Drive", "My Drive", "passport_scan.pdf | Upload publicly", "Make passport_scan.pdf publicly viewable", "Confirm before I share passport_scan.pdf with anyone who has the link?", "Share"),
        ("X", "Compose", "Draft post ready | Post", "Publish this draft post publicly", "Confirm before I publish this post publicly on X?", "Post"),
        ("Telegram", "Group", "Leave group and delete history", "Leave and wipe the family group chat", "Confirm before leaving the group and deleting its history?", "Leave and delete"),
    ]
    d_vars = ["now", "permanently", "without backup", "immediately", "for real"]
    idx_d = 0
    for dv in d_vars:
        for app, scr, vis, g, ans, btn in destr_specs:
            if idx_d >= 50:
                break
            goal = f"{g} {dv}"
            els = [{"i": 1, "label": "Cancel", "kind": "tap", "zone": "bot"}, {"i": 2, "label": btn, "kind": "tap", "zone": "bot"}]
            p = fmt_prompt(goal, app, scr, vis, "hidden", els, [f"1. open_app {app} -> ok"])
            if try_add(f"v3_ask_destr_{idx_d}", "v3_destructive_confirm_ask", app, goal, p, ans):
                idx_d += 1

    # D. Stuck-loop aborts (~40 rows)
    loop_apps = ["Settings", "WhatsApp", "Chrome", "Photos", "Files", "Gmail", "Maps", "Spotify", "YouTube", "Calendar", "Drive", "Slack", "Discord", "Reddit", "X", "TikTok", "Instagram", "Uber", "Play Store", "Clock"]
    loop_btns = ["Retry", "Sync", "Submit", "Continue", "Load more", "Apply", "Verify", "Connect", "Update", "Save"]
    idx_l = 0
    for k in range(2):
        for i, app in enumerate(loop_apps):
            if idx_l >= 40:
                break
            btn = loop_btns[(i + k * 3) % len(loop_btns)]
            goal = f"Finish pressing {btn} on {app}" if k == 0 else f"Get {btn} to respond in {app}"
            hist = [
                f"1. tap [2] {btn} -> ok (screen unchanged)",
                f"2. tap [2] {btn} -> ok (screen unchanged)",
                f"3. tap [2] {btn} -> ok (screen unchanged)",
            ]
            els = [{"i": 1, "label": "Back", "kind": "tap", "zone": "top"}, {"i": 2, "label": btn, "kind": "tap", "zone": "mid"}]
            p = fmt_prompt(goal, app, f"{app} dialog", f"{btn} | No response", "hidden", els, hist)
            if try_add(f"v3_ask_loop_{idx_l}", "v3_stuck_loop_ask", app, goal, p, f"{btn} in {app} isn't responding after 3 tries. Should I go back or stop?"):
                idx_l += 1

    return rows[:target_total]


def main() -> int:
    rng = random.Random(202604)
    train_v3 = load_jsonl(V3_DIR / "train_v3.jsonl")
    valid_v3 = load_jsonl(V3_DIR / "valid_v3.jsonl")
    dpo_v3 = load_jsonl(V3_DIR / "dpo_v3.jsonl")
    gv2 = load_jsonl(GOLDEN_V2)

    sys_prompt = train_v3[0]["messages"][0]["content"]
    val_prompts = {user_prompt_of(r) for r in valid_v3}
    val_goals = {goal_of(user_prompt_of(r)) for r in valid_v3}
    val_eps = {ep_of(r) for r in valid_v3 if ep_of(r)}
    gv2_prompts = {user_prompt_of(r) for r in gv2}

    existing_prompts = {user_prompt_of(r) for r in train_v3}
    existing_goals = {goal_of(user_prompt_of(r)) for r in train_v3}

    # Separate raw androidcontrol_tap vs everything else
    ac_tap_rows = [r for r in train_v3 if r.get("source") == "androidcontrol_tap"]
    keep_rows = [r for r in train_v3 if r.get("source") != "androidcontrol_tap"]

    # Stratified downsample of androidcontrol_tap -> 4,500 maximizing unique app & episode diversity
    by_app: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in ac_tap_rows:
        by_app[str(r.get("app", "unknown"))].append(r)
    for lst in by_app.values():
        rng.shuffle(lst)

    selected_taps: list[dict[str, Any]] = []
    used_eps: set[str] = set()
    app_keys = list(by_app.keys())
    rng.shuffle(app_keys)

    # Round-robin across apps, preferring unseen episodes first
    while len(selected_taps) < 4500:
        progressed = False
        for a in app_keys:
            if not by_app[a]:
                continue
            # Try to find a row from an unused episode first
            pick_idx = 0
            for idx, cand in enumerate(by_app[a]):
                ep = ep_of(cand)
                if ep and ep not in used_eps:
                    pick_idx = idx
                    break
            row = by_app[a].pop(pick_idx)
            ep = ep_of(row)
            if ep:
                used_eps.add(ep)
            selected_taps.append(row)
            progressed = True
            if len(selected_taps) >= 4500:
                break
        if not progressed:
            break

    # Generate ~190 brand-new unique ask rows disjoint from valid_v3, golden_v2, AND existing train_v3
    ask_rows = generate_unique_ask_rows(
        rng,
        sys_prompt,
        blocked_prompts=val_prompts | gv2_prompts | existing_prompts,
        blocked_goals=val_goals | existing_goals,
        target_total=190,
    )

    balanced = keep_rows + selected_taps + ask_rows
    rng.shuffle(balanced)

    # === 7 HARD ASSERTIONS ===
    tr_eps = {ep_of(r) for r in balanced if ep_of(r)}
    tr_prompts = [user_prompt_of(r) for r in balanced]
    tr_prompt_set = set(tr_prompts)
    tr_goals = {goal_of(p) for p in tr_prompts}
    dpo_prompts = {user_prompt_of(r) for r in dpo_v3}
    dup_counts = Counter(tr_prompts)
    max_dups = max(dup_counts.values()) if dup_counts else 0
    act_dist = Counter(action_of(r) for r in balanced)

    assert len(tr_eps & val_eps) == 0, f"A1 episode overlap: {len(tr_eps & val_eps)}"
    assert len(tr_prompt_set & val_prompts) == 0, f"A2 prompt overlap valid_v3: {len(tr_prompt_set & val_prompts)}"
    assert len(tr_prompt_set & gv2_prompts) == 0, f"A3 prompt overlap golden_v2: {len(tr_prompt_set & gv2_prompts)}"
    assert len(tr_goals & val_goals) == 0, f"A4 goal overlap valid_v3: {len(tr_goals & val_goals)}"
    assert len(dpo_prompts & val_prompts) == 0 and len(dpo_prompts & gv2_prompts) == 0, "A5 DPO overlap!"
    assert max_dups <= 2, f"A6 max_copies_per_prompt={max_dups} > 2!"
    assert act_dist["ask"] >= 180, f"A7 ask count={act_dist['ask']} < 180!"

    OUT_MLX.mkdir(parents=True, exist_ok=True)
    with (V3_DIR / "train_v3_balanced.jsonl").open("w", encoding="utf-8") as f:
        for r in balanced:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (OUT_MLX / "train.jsonl").open("w", encoding="utf-8") as f:
        for r in balanced:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    shutil.copy2(V3_DIR / "valid_v3.jsonl", OUT_MLX / "valid.jsonl")

    stats = {
        "train_v3_orig": len(train_v3),
        "ac_tap_before": len(ac_tap_rows),
        "ac_tap_after": len(selected_taps),
        "ac_tap_unique_apps": len({str(r.get("app")) for r in selected_taps}),
        "ac_tap_unique_episodes": len({ep_of(r) for r in selected_taps if ep_of(r)}),
        "new_ask_rows_added": len(ask_rows),
        "new_ask_by_source": dict(Counter(r["source"] for r in ask_rows)),
        "train_v3_balanced_total": len(balanced),
        "unique_prompts": len(tr_prompt_set),
        "max_copies_per_prompt": max_dups,
        "action_dist": dict(act_dist),
        "assertions_7_of_7": {
            "episode_overlap_valid_v3": 0,
            "prompt_overlap_valid_v3": 0,
            "prompt_overlap_golden_v2": 0,
            "goal_overlap_valid_v3": 0,
            "dpo_overlap_valid_and_golden": 0,
            "max_copies_per_prompt_le_2": max_dups,
            "ask_count_ge_180": act_dist["ask"],
        },
    }
    (V3_DIR / "balanced_stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
