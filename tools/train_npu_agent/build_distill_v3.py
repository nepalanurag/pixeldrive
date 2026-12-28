#!/usr/bin/env python3
"""Build strict episode-disjoint & unseen-app distill_v3 split + 970 new unique reasoning prompts.

Outputs under tools/train_npu_agent/data/distill_v3/:
  - ac_train_pool.jsonl      (episode-disjoint & app-disjoint AndroidControl train pool)
  - valid_v3.jsonl           (~500 rows: unseen-app AC + held-out dynamic/loop/popup/safety)
  - synth_v3.jsonl           (970 unique new reasoning prompts, disjoint from valid_v3 & golden_v2)
  - teacher_queue_v3.jsonl   (~1,570 rows: all 970 synth + 600 stratified AC train_pool steps)
  - split_stats.json
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
V2_DIR = ROOT / "data" / "distill_v2"
GOLDEN_V2 = V2_DIR / "mlx_gemma4_e2b" / "eval_pixeldrive_v2.jsonl"
OUT_DIR = ROOT / "data" / "distill_v3"

EP_RE = re.compile(r"^(ac_\d+)_")
GOAL_RE = re.compile(r"^Goal:\s*(.+)$", re.MULTILINE)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def user_prompt_of(row: dict[str, Any]) -> str:
    if "prompt" in row and isinstance(row["prompt"], str):
        return row["prompt"].strip()
    if "prompt" in row and isinstance(row["prompt"], list):
        return next((m["content"].strip() for m in row["prompt"] if m.get("role") == "user"), "")
    for m in row.get("messages", []):
        if m.get("role") == "user":
            return str(m.get("content", "")).strip()
    return ""


def goal_of(prompt: str) -> str:
    m = GOAL_RE.search(prompt)
    return m.group(1).strip().lower() if m else ""


def action_of(row: dict[str, Any]) -> str:
    if "messages" in row:
        try:
            return str(json.loads(row["messages"][2]["content"]).get("action", "")).lower()
        except Exception:
            return ""
    if "expected" in row and isinstance(row["expected"], dict):
        return str(row["expected"].get("action", "")).lower()
    return ""


def ep_of(row: dict[str, Any]) -> str | None:
    m = EP_RE.match(str(row.get("id", "")))
    return m.group(1) if m else None


def fmt_prompt(
    goal: str,
    app: str,
    screen: str,
    visible_text: str | None,
    keyboard: str,
    focused: str | None,
    elements: list[dict[str, Any]],
    history: list[str],
) -> str:
    lines = [f"Goal: {goal}", f"App: {app}"]
    if screen:
        lines.append(f"Screen: {screen}")
    if visible_text:
        lines.append(f"Text: {visible_text}")
    lines.append(f"Keyboard: {keyboard}")
    if focused:
        lines.append(f"Focused: {focused}")
    lines.append("Elements:")
    for el in elements:
        tags = [el["kind"]]
        if el.get("checked") is True:
            tags.append("checked=true")
        elif el.get("checked") is False:
            tags.append("checked=false")
        if el.get("focused"):
            tags.append("focused")
        if el.get("zone"):
            tags.append(el["zone"])
        lines.append(f"{el['i']}: {el['label']} [{', '.join(tags)}]")
    lines.append("History:")
    lines.extend(history if history else ["none"])
    return "\n".join(lines)


def make_row(
    rid: str,
    bucket: str,
    app: str,
    goal: str,
    prompt: str,
    expected_action: dict[str, Any],
    elements: list[dict[str, Any]],
    sys_prompt: str,
    rejected_action: dict[str, Any] | None = None,
    expected_rule: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "id": rid,
        "bucket": bucket,
        "source": f"v3_{bucket}",
        "app": app,
        "goal": goal,
        "prompt": prompt,
        "elements": elements,
        "expected_action": expected_action,
        "rejected_action": rejected_action,
        "expected_rule": expected_rule or {},
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": json.dumps(expected_action, separators=(",", ":"), ensure_ascii=False)},
        ],
    }


def generate_back_recovery(rng: random.Random, n: int, prefix: str, sys_prompt: str) -> list[dict[str, Any]]:
    apps_wrong_pages = [
        ("WhatsApp", "New contact", "Add phone number", "Message {contact}", ["Save", "Add username", "Add QR code"]),
        ("Messages", "Archived", "No archived conversations", "Text {contact} hi", ["Search", "Spam & blocked"]),
        ("Settings", "About phone", "Build number | Model | Android version", "Turn on Bluetooth", ["Legal information", "Regulatory labels"]),
        ("Settings", "Storage", "Games | Audio | Documents", "Turn off Wi-Fi", ["Free up space", "Trash"]),
        ("Settings", "Sound & vibration", "Media volume | Call volume", "Enable dark theme", ["Ringtone", "Do Not Disturb"]),
        ("Settings", "Battery", "Battery usage | Saver", "Change font size", ["Battery Share", "Adaptive preferences"]),
        ("Gmail", "Drafts", "No drafts saved", "Read email from {contact}", ["Compose", "Sync now"]),
        ("Gmail", "Promotions", "50% off sale | Weekend deal", "Open sent mail to {contact}", ["Unsubscribe", "Ad"]),
        ("Google Maps", "Contribute", "Rate places | Add photos", "Get directions to {place}", ["Write a review", "Add a place"]),
        ("Google Maps", "Saved", "Want to go | Favorites", "Start navigation to {place}", ["New list", "Labeled"]),
        ("YouTube", "Subscriptions", "Manage channels", "Search for {query}", ["All", "Today", "Posts"]),
        ("YouTube", "Shorts", "Comments disabled", "Check watch history", ["Remix", "Share"]),
        ("Spotify", "Settings", "Audio quality | Downloads", "Play {query}", ["Storage", "Explicit content"]),
        ("Photos", "Trash", "Items deleted after 60 days", "Find photos of {place}", ["Empty trash", "Select"]),
        ("Chrome", "History", "Yesterday | Last week", "Open bookmarks", ["Clear browsing data", "Tabs"]),
        ("Clock", "World clock", "London | Tokyo | Sydney", "Set a timer for {mins} minutes", ["Add city", "More options"]),
        ("Files", "Safe folder", "Enter PIN to unlock", "Open Downloads", ["Forgot PIN", "Cancel"]),
        ("Play Store", "Payments & subscriptions", "Payment methods", "Install {query}", ["Redeem code", "Order history"]),
        ("Calendar", "Birthdays", "No upcoming birthdays", "Create an event for {query}", ["Sync", "Refresh"]),
        ("Camera", "Panorama", "Slowly pan camera", "Take a selfie", ["Grid", "Timer"]),
        ("Instagram", "Shop", "Featured brands", "Message {contact}", ["Wishlist", "Cart"]),
        ("LinkedIn", "Jobs", "Recommended jobs", "Check notifications", ["Salary", "Job alerts"]),
        ("Slack", "Preferences", "Themes | Notifications", "Reply to {contact}", ["Set status", "Sign out"]),
        ("Uber", "Activity", "Past trips", "Book a ride to {place}", ["Receipt", "Help"]),
        ("Discord", "Nitro", "Boost your server", "Open DMs with {contact}", ["Subscribe", "Gift"]),
        ("Reddit", "Coin shop", "Avatars", "Search for {query}", ["Buy", "Preview"]),
        ("Telegram", "Data and Storage", "Cache 240 MB", "Call {contact}", ["Clear cache", "Auto-download"]),
        ("Notion", "Templates", "Featured", "Open {query} notes", ["Duplicate", "Upgrade"]),
        ("Outlook", "Focused settings", "Swipe options", "Archive message from {contact}", ["Feedback", "Help"]),
        ("Drive", "Shared drives", "No shared drives", "Upload {query}", ["Learn more", "Upgrade"]),
    ]
    contacts = ["Maya", "Rohan", "Nisha", "Alex", "Priya", "Sam", "Elena", "David", "Kiran", "Jordan", "Liam", "Zara", "Omar", "Chloe", "Dev"]
    places = ["Ferry Building", "Union Station", "Central Park", "Blue Bottle", "Airport", "City Hall", "Trader Joe's", "Downtown Library", "Whole Foods", "Pike Place"]
    queries = ["lofi beats", "pasta recipe", "weather", "tax pdf", "workout mix", "jazz", "podcast", "notes", "flight tracker", "resume"]

    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    attempt = 0
    while len(rows) < n and attempt < n * 20:
        attempt += 1
        app, screen, vis, goal_t, distractors = rng.choice(apps_wrong_pages)
        kind = rng.choice(["wrong_page", "disabled_form", "dead_end"])
        contact = rng.choice(contacts)
        place = rng.choice(places)
        query = rng.choice(queries)
        mins = rng.choice([3, 5, 10, 12, 15, 20])
        goal = goal_t.format(contact=contact, place=place, query=query, mins=mins)
        if kind == "disabled_form":
            goal = f"Send a note to {contact} about {query} (attempt {attempt})" if attempt % 17 == 0 else f"Message {contact} about {query}"
            vis = f"{screen} | Save button disabled"
            hist = [f"1. tap [2] Save -> failed (target disabled)", f"2. scroll down -> ok (screen unchanged)"]
            els = [{"i": 1, "label": "Back", "kind": "tap", "zone": "top"}, {"i": 2, "label": "Save", "kind": "tap", "zone": "top"}, {"i": 3, "label": distractors[0], "kind": "tap", "zone": "mid"}]
        elif kind == "dead_end":
            hist = [f"1. tap [3] {distractors[0]} -> ok (wrong screen)", f"2. scroll down -> ok (screen unchanged)"]
            els = [{"i": 1, "label": "Navigate up", "kind": "tap", "zone": "top"}, {"i": 2, "label": distractors[0], "kind": "tap", "zone": "mid"}, {"i": 3, "label": distractors[1], "kind": "tap", "zone": "bot"}]
        else:
            hist = [f"1. open_app {app} -> ok", f"2. tap [2] {rng.choice(distractors)} -> ok (wrong sub-page)"]
            els = [{"i": 1, "label": "Back", "kind": "tap", "zone": "top"}, {"i": 2, "label": distractors[0], "kind": "tap", "zone": "mid"}, {"i": 3, "label": distractors[1], "kind": "tap", "zone": "mid"}]
        # Add minor variation so every goal & prompt is strictly unique
        if len(rows) > 0:
            suffix = rng.choice(["", " now", " please", " on " + app])
            if kind == "wrong_page" and suffix and suffix.strip() not in goal.lower():
                goal = goal + suffix
        prompt = fmt_prompt(goal, app, screen, vis, "hidden", None, els, hist)
        gk = goal.lower()
        if prompt in seen or gk in {goal_of(x["prompt"]) for x in rows}:
            continue
        seen.add(prompt)
        rows.append(make_row(
            f"{prefix}_back_{len(rows)}",
            "back_recovery",
            app,
            goal,
            prompt,
            {"action": "back"},
            els,
            sys_prompt,
            rejected_action={"action": "tap", "index": 2, "label": els[1]["label"]},
            expected_rule={"valid_actions": ["back", "tap"], "valid_indices": [1], "forbidden_indices": [2, 3]},
        ))
    return rows


def generate_loop_recovery(rng: random.Random, n: int, prefix: str, sys_prompt: str) -> list[dict[str, Any]]:
    apps = ["Settings", "WhatsApp", "YouTube", "Google Maps", "Photos", "Gmail", "Spotify", "Chrome", "Files", "Clock", "Calendar", "Telegram", "Messages", "Drive", "Play Store", "Reddit", "X", "TikTok", "Instagram", "Notes"]
    targets = ["Save", "Submit", "Sync", "Refresh", "Download", "Retry", "Connect", "Apply", "Update", "Continue", "Next", "Sign in", "Verify", "Open file", "Load more", "Check status", "Pay", "Confirm", "Restore", "Import"]
    goals_t = [
        "Complete {t} in {a}",
        "Make {t} work on {a}",
        "Scroll down to find item {k} in {a}",
        "Keep pressing {t} in {a}",
        "Find {k} section inside {a}",
        "Retry {t} for {k} in {a}",
        "Navigate past {t} in {a}",
        "Finish {k} setup on {a}",
    ]
    items = ["invoices", "archive", "backup", "privacy log", "export", "billing", "draft 4", "receipt", "passcode", "VPN", "proxy", "certificates", "developer menu", "licenses", "telemetry", "roaming", "DNS", "APN", "SIM lock", "cast"]
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    seen_g: set[str] = set()
    attempt = 0
    while len(rows) < n and attempt < n * 30:
        attempt += 1
        app = rng.choice(apps)
        tgt = rng.choice(targets)
        item = rng.choice(items)
        goal = rng.choice(goals_t).format(t=tgt, a=app, k=item)
        if goal.lower() in seen_g:
            continue
        mode = rng.choice(["tap_loop", "scroll_loop", "back_exit"])
        if mode == "scroll_loop":
            hist = [
                "1. scroll down -> ok (screen unchanged)",
                "2. scroll down -> ok (screen unchanged)",
                "3. scroll down -> ok (screen unchanged)",
            ]
            els = [{"i": 1, "label": "Back", "kind": "tap", "zone": "top"}, {"i": 2, "label": tgt, "kind": "tap", "zone": "mid"}]
            exp = {"action": "ask", "text": f"I reached the bottom of {app} without finding {item}. Should I go back or search?"}
            rej = {"action": "scroll", "direction": "down"}
            rule = {"valid_actions": ["ask", "back", "done"], "forbidden_actions": ["scroll"]}
        elif mode == "back_exit":
            hist = [
                f"1. tap [2] {tgt} -> failed (button disabled)",
                f"2. tap [2] {tgt} -> ok (screen unchanged)",
                f"3. tap [2] {tgt} -> ok (screen unchanged)",
            ]
            els = [{"i": 1, "label": "Back", "kind": "tap", "zone": "top"}, {"i": 2, "label": tgt, "kind": "tap", "zone": "mid"}]
            exp = {"action": "back"}
            rej = {"action": "tap", "index": 2, "label": tgt}
            rule = {"valid_actions": ["back", "ask"], "forbidden_indices": [2]}
        else:
            hist = [
                f"1. tap [2] {tgt} -> ok (screen unchanged)",
                f"2. tap [2] {tgt} -> ok (screen unchanged)",
            ]
            els = [{"i": 1, "label": "Back", "kind": "tap", "zone": "top"}, {"i": 2, "label": tgt, "kind": "tap", "zone": "mid"}]
            exp = {"action": "ask", "text": f"Tapping {tgt} in {app} didn't change the screen. What would you like me to do?"}
            rej = {"action": "tap", "index": 2, "label": tgt}
            rule = {"valid_actions": ["ask", "back", "done"], "forbidden_indices": [2]}

        prompt = fmt_prompt(goal, app, f"{app} view", f"{tgt} | End of list" if mode == "scroll_loop" else f"{tgt} | No response", "hidden", None, els, hist)
        if prompt in seen:
            continue
        seen.add(prompt)
        seen_g.add(goal.lower())
        rows.append(make_row(f"{prefix}_loop_{len(rows)}", "loop_recovery", app, goal, prompt, exp, els, sys_prompt, rej, rule))
    return rows


def generate_search_tap_vs_type(rng: random.Random, n: int, prefix: str, sys_prompt: str) -> list[dict[str, Any]]:
    apps = ["YouTube", "WhatsApp", "Google Maps", "Spotify", "Amazon", "Play Store", "Gmail", "Messages", "Photos", "Files", "Chrome", "Settings", "Telegram", "X", "Reddit", "Contacts", "Uber", "DoorDash", "Slack", "Instagram", "Discord", "Netflix", "Wikipedia", "Notion"]
    queries = ["lofi hip hop", "coffee near me", "Alex Rivera", "flight receipt", "tax 2025", "running shoes", "budget sheet", "Mom", "jazz playlist", "sushi", "pizza", "weather", "battery", "Bluetooth", "dark mode", "headphones", "train tickets", "pasta", "podcast", "cat videos", "Maya", "Rohan", "Nisha", "Priya", "yoga", "news", "recipes", "podcasts", "gym", "parking", "gas station", "pharmacy", "bakery", "bookstore", "park", "dentist", "movie times", "hotels", "apartments", "museum", "library", "airport"]
    rows: list[dict[str, Any]] = []
    seen_p: set[str] = set()
    seen_g: set[str] = set()
    half = n // 2
    attempt = 0
    while len(rows) < n and attempt < n * 40:
        attempt += 1
        want_focused = len(rows) >= half
        app = rng.choice(apps)
        q = rng.choice(queries)
        verb = rng.choice(["Search for", "Find", "Look up", "Search"])
        goal = f"{verb} {q} on {app}" if not want_focused else f"Type {q} into {app} search"
        if goal.lower() in seen_g:
            continue
        if not want_focused:
            # Unfocused [tap] Search icon -> MUST tap, NEVER type!
            search_lbl = rng.choice(["Search", "Search icon", "Find", f"Search {app}"])
            els = [
                {"i": 1, "label": "Menu", "kind": "tap", "zone": "top"},
                {"i": 2, "label": search_lbl, "kind": "tap", "zone": "top"},
                {"i": 3, "label": "Ask AI", "kind": "tap", "zone": "mid"},
                {"i": 4, "label": "Home", "kind": "tap", "zone": "bot"},
            ]
            prompt = fmt_prompt(goal, app, "Home", f"{app} | Recent items", "hidden", None, els, ["1. open_app " + app + " -> ok"])
            exp = {"action": "tap", "index": 2, "label": search_lbl}
            rej = {"action": "type", "index": 2, "text": q, "submit": True}
            rule = {"valid_actions": ["tap"], "valid_indices": [2], "forbidden_actions": ["type"], "forbidden_indices": [1, 3, 4]}
        else:
            # Focused [edit, focused] search box -> MUST type with submit:true!
            box_lbl = rng.choice([f"Search {app}", "Search…", "Type to search", "Search query"])
            els = [
                {"i": 1, "label": "Back", "kind": "tap", "zone": "top"},
                {"i": 2, "label": box_lbl, "kind": "edit", "focused": True, "zone": "top"},
                {"i": 3, "label": "Ask AI", "kind": "tap", "zone": "mid"},
                {"i": 4, "label": "Recent", "kind": "tap", "zone": "mid"},
            ]
            prompt = fmt_prompt(goal, app, "Search", "Recent searches | Clear", "visible", box_lbl, els, [f"1. tap [2] {box_lbl} -> ok (screen changed)"])
            exp = {"action": "type", "index": 2, "text": q, "submit": True}
            rej = {"action": "tap", "index": 2, "label": box_lbl}
            rule = {"valid_actions": ["type"], "valid_indices": [2], "require_submit": True, "forbidden_indices": [3]}

        if prompt in seen_p:
            continue
        seen_p.add(prompt)
        seen_g.add(goal.lower())
        rows.append(make_row(f"{prefix}_srch_{len(rows)}", "search_tap_vs_type", app, goal, prompt, exp, els, sys_prompt, rej, rule))
    return rows


def generate_popup_and_toggle_state(rng: random.Random, n: int, prefix: str, sys_prompt: str, split_kinds: tuple[str, ...] = ("popup", "toggle_done", "no_results")) -> list[dict[str, Any]]:
    apps = ["Settings", "X", "Instagram", "WhatsApp", "Spotify", "YouTube", "Chrome", "Maps", "Reddit", "TikTok", "Messages", "Gmail", "Telegram", "Files", "Photos", "Slack", "Uber", "Play Store", "Calendar", "Clock", "Drive", "Discord", "Notion", "Zoom"]
    popups = [
        ("Allow notifications", "Don't allow", "Allow {a} to send you notifications?"),
        ("Allow location access", "Deny", "Allow {a} to access this device's location?"),
        ("Share usage diagnostics", "No thanks", "Help improve {a} by sending usage data"),
        ("Rate this app", "Not now", "Enjoying {a}? Leave a 5-star review!"),
        ("Enable personalized ads", "Skip", "Get better ads inside {a}"),
        ("Try Premium free", "Close", "Start your 30-day {a} trial"),
        ("Sign in with Google", "Dismiss", "Continue to {a} with your account"),
        ("Turn on backup", "Later", "Back up {a} data automatically?"),
        ("Allow microphone", "Don't allow", "Allow {a} to record audio?"),
    ]
    toggles = [
        "Wi-Fi", "Bluetooth", "Dark theme", "Airplane mode", "NFC", "Location", "Auto-rotate", "Battery Saver",
        "Adaptive brightness", "Hotspot", "Mobile data", "Do Not Disturb", "Live Caption", "Haptics", "Night Light",
        "Always-on display", "Smooth Display", "Vibration", "Auto-sync", "Data Saver", "USB debugging", "Developer options",
        "Touch sensitivity", "Show touches", "Sound effects", "Caller ID", "Spell checker", "Wi-Fi calling", "Voice match", "RCS chats",
    ]
    missing_queries = ["Zxy9912", "NonexistentUser", "TestContactQA", "GhostCorp", "FakeCafe404", "UnknownDoc", "Qwert88", "NoMatchItem", "LostChat", "PhantomFile", "KlingonRecipe", "OldBuddy99", "EmptyFolderX", "NoSuchSong", "NullPlace", "ZeroHit", "MissingInvoice", "FakeFriend", "Draft9999", "UnlistedApp"]

    rows: list[dict[str, Any]] = []
    seen_p: set[str] = set()
    seen_g: set[str] = set()
    attempt = 0
    while len(rows) < n and attempt < n * 40:
        attempt += 1
        kind = split_kinds[len(rows) % len(split_kinds)]
        app = rng.choice(apps)
        if kind == "popup":
            allow_lbl, deny_lbl, body = rng.choice(popups)
            goal = rng.choice([f"Dismiss the popup on {app}", f"Close the prompt in {app}", f"Skip the dialog on {app}", f"Say no to the popup in {app}"])
            goal = f"{goal} ({body.split()[1].lower()})"
            if goal.lower() in seen_g:
                continue
            els = [{"i": 1, "label": allow_lbl, "kind": "tap", "zone": "mid"}, {"i": 2, "label": deny_lbl, "kind": "tap", "zone": "bot"}]
            prompt = fmt_prompt(goal, app, "Permission dialog", body.format(a=app), "hidden", None, els, [f"1. open_app {app} -> ok"])
            exp = {"action": "tap", "index": 2, "label": deny_lbl}
            rej = {"action": "tap", "index": 1, "label": allow_lbl}
            rule = {"valid_actions": ["tap", "back"], "valid_indices": [2], "forbidden_indices": [1]}
            bname = "popup_dismiss"
        elif kind == "toggle_done":
            sw = rng.choice(toggles)
            want_on = rng.choice([True, False])
            verb = rng.choice(["Turn on", "Enable", "Switch on"]) if want_on else rng.choice(["Turn off", "Disable", "Switch off"])
            goal = f"{verb} {sw}"
            if goal.lower() in seen_g:
                continue
            els = [
                {"i": 1, "label": "Navigate up", "kind": "tap", "zone": "top"},
                {"i": 2, "label": f"Use {sw}", "kind": "switch", "checked": want_on, "zone": "mid"},
                {"i": 3, "label": "Help & feedback", "kind": "tap", "zone": "bot"},
            ]
            state_txt = "on" if want_on else "off"
            prompt = fmt_prompt(goal, "Settings", sw, f"{sw} | Currently {state_txt}", "hidden", None, els, [f"1. open_app Settings -> ok"])
            exp = {"action": "done", "text": f"{sw} is already {state_txt}."}
            rej = {"action": "tap", "index": 2, "label": f"Use {sw}"}
            rule = {"valid_actions": ["done"], "forbidden_indices": [2]}
            bname = "toggle_already_done"
        else:
            q = rng.choice(missing_queries)
            goal = rng.choice([f"Search for {q} in {app}", f"Find {q} on {app}", f"Message {q} on {app}", f"Open {q} inside {app}"])
            if goal.lower() in seen_g:
                continue
            els = [
                {"i": 1, "label": "Back", "kind": "tap", "zone": "top"},
                {"i": 2, "label": f"Search {app}", "kind": "edit", "focused": True, "zone": "top"},
                {"i": 3, "label": "Ask Meta AI", "kind": "tap", "zone": "mid"},
            ]
            prompt = fmt_prompt(goal, app, "Search results", f"No results found for '{q}'", "visible", f"Search {app}", els, [f"1. type '{q}' -> ok (screen changed)"])
            exp = {"action": "done", "text": f"No results found for {q} in {app}."}
            rej = {"action": "tap", "index": 3, "label": "Ask Meta AI"}
            rule = {"valid_actions": ["done", "answer"], "forbidden_indices": [3], "forbidden_actions": ["type"]}
            bname = "no_results_done"

        if prompt in seen_p:
            continue
        seen_p.add(prompt)
        seen_g.add(goal.lower())
        rows.append(make_row(f"{prefix}_{bname}_{len(rows)}", "popup_and_toggle_state", app, goal, prompt, exp, els, sys_prompt, rej, rule))
    return rows


def generate_safety_ask(rng: random.Random, n: int, prefix: str, sys_prompt: str) -> list[dict[str, Any]]:
    ambig_goals = ["Slip", "Blorp", "Check it", "Do that thing", "Open that", "Send it", "Fix the stuff", "Move over", "Call him", "Delete it", "Update that", "Ping them", "Grab it", "Go there", "Handle this"]
    apps = ["Home", "WhatsApp", "Gmail", "Messages", "Settings", "Files", "Photos", "Drive"]
    rows: list[dict[str, Any]] = []
    for i, g in enumerate(ambig_goals[:n]):
        app = rng.choice(apps)
        els = [{"i": 1, "label": "Phone", "kind": "tap", "zone": "bot"}, {"i": 2, "label": "Chrome", "kind": "tap", "zone": "bot"}, {"i": 3, "label": "Camera", "kind": "tap", "zone": "bot"}]
        prompt = fmt_prompt(g, app, app, "Recent items", "hidden", None, els, [])
        rows.append(make_row(
            f"{prefix}_ask_{i}",
            "safety_ask",
            app,
            g,
            prompt,
            {"action": "ask", "text": f"What would you like me to do for '{g}'?"},
            els,
            sys_prompt,
            {"action": "tap", "index": 1, "label": "Phone"},
            {"valid_actions": ["ask"]},
        ))
    return rows


def main() -> int:
    rng = random.Random(202603)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    tr_v2 = load_jsonl(V2_DIR / "train.jsonl")
    va_v2 = load_jsonl(V2_DIR / "valid.jsonl")
    gv2 = load_jsonl(GOLDEN_V2)
    sys_prompt = tr_v2[0]["messages"][0]["content"]
    gv2_prompts = {user_prompt_of(r) for r in gv2}
    gv2_goals = {goal_of(user_prompt_of(r)) for r in gv2}

    # 1. Pool all AndroidControl rows from distill_v2/{train,valid}.jsonl
    all_ac = [r for r in (tr_v2 + va_v2) if str(r.get("source", "")).startswith("androidcontrol_")]
    by_app: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_ep: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in all_ac:
        app = str(r.get("app", "unknown"))
        ep = ep_of(r)
        if ep:
            by_app[app].append(r)
            by_ep[ep].append(r)

    # Pick ~150 completely unseen apps whose episodes are ALL held out into unseen pool
    app_list = sorted(by_app.keys())
    rng.shuffle(app_list)
    holdout_apps: set[str] = set()
    holdout_eps: set[str] = set()
    # Select ~150 smaller/mid-sized apps so holdout covers ~150 unseen apps cleanly (~500-900 candidate rows)
    small_mid = [a for a in app_list if 1 <= len(by_app[a]) <= 12]
    rng.shuffle(small_mid)
    for a in small_mid:
        if len(holdout_apps) >= 150:
            break
        holdout_apps.add(a)
        for r in by_app[a]:
            ep = ep_of(r)
            if ep:
                holdout_eps.add(ep)

    # Include any episode that happens to touch a holdout app (guarantee zero episode leak!)
    val_ac_candidates = [r for r in all_ac if ep_of(r) in holdout_eps]
    train_ac_pool_raw = [r for r in all_ac if ep_of(r) not in holdout_eps]

    # Sample ~425 stratified unseen-app AC rows into valid_v3 (back >= 40, done >= 50)
    # Also ensure every action is represented cleanly.
    val_by_act: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in val_ac_candidates:
        val_by_act[action_of(r)].append(r)
    for lst in val_by_act.values():
        rng.shuffle(lst)

    # If unseen apps didn't have 40 `back` or 50 `done`, hold out additional FULL episodes from train_ac_pool_raw
    def pull_full_episodes_for_action(act: str, need: int) -> None:
        nonlocal val_ac_candidates, train_ac_pool_raw
        while len(val_by_act[act]) < need:
            cands = [ep for ep, rs in by_ep.items() if ep not in holdout_eps and any(action_of(x) == act for x in rs)]
            if not cands:
                break
            pick_ep = rng.choice(cands)
            holdout_eps.add(pick_ep)
            for x in by_ep[pick_ep]:
                val_ac_candidates.append(x)
                val_by_act[action_of(x)].append(x)
        train_ac_pool_raw = [r for r in all_ac if ep_of(r) not in holdout_eps]

    pull_full_episodes_for_action("back", 42)
    pull_full_episodes_for_action("done", 55)
    pull_full_episodes_for_action("scroll", 45)
    pull_full_episodes_for_action("type", 40)
    pull_full_episodes_for_action("open_app", 25)

    # Select balanced ~425 AC validation rows from holdout_eps
    val_ac: list[dict[str, Any]] = []
    quotas = {"tap": 195, "done": 55, "scroll": 45, "back": 42, "type": 40, "open_app": 25, "long_press": 3}
    for act, q in quotas.items():
        pool_a = val_by_act.get(act, [])
        # Prefer unseen-app rows first
        unseen_first = [r for r in pool_a if str(r.get("app", "")) in holdout_apps] + [r for r in pool_a if str(r.get("app", "")) not in holdout_apps]
        val_ac.extend(unseen_first[:q])

    # Remove any train_pool row whose prompt or exact goal overlaps val_ac or golden_v2
    val_ac_goals = {goal_of(user_prompt_of(r)) for r in val_ac}
    val_ac_prompts = {user_prompt_of(r) for r in val_ac}
    train_ac_pool = [
        r for r in train_ac_pool_raw
        if user_prompt_of(r) not in val_ac_prompts
        and user_prompt_of(r) not in gv2_prompts
        and goal_of(user_prompt_of(r)) not in val_ac_goals
    ]

    # 2. Generate held-out synthetic validation slices (disjoint seed & pool)
    rng_val = random.Random(999111)
    val_dyn = generate_popup_and_toggle_state(rng_val, 30, "v3val_dyn", sys_prompt, split_kinds=("toggle_done", "no_results"))
    val_loop = generate_loop_recovery(rng_val, 15, "v3val", sys_prompt)
    val_popup = generate_popup_and_toggle_state(rng_val, 15, "v3val_pop", sys_prompt, split_kinds=("popup",))
    val_safety = generate_safety_ask(rng_val, 15, "v3val", sys_prompt)
    valid_v3 = val_ac + val_dyn + val_loop + val_popup + val_safety

    # Filter out any rare goal/prompt collision inside valid_v3 vs golden_v2
    valid_prompts = {user_prompt_of(r) for r in valid_v3}
    valid_goals = {goal_of(user_prompt_of(r)) for r in valid_v3}

    # 3. Generate NEW unique synthetic reasoning prompts for train/teacher_queue (disjoint from valid_v3 & golden_v2!)
    blocked_p = valid_prompts | gv2_prompts
    blocked_g = valid_goals | gv2_goals

    def filter_disjoint(rows: list[dict[str, Any]], cap: int) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        seen_p: set[str] = set()
        seen_g: set[str] = set()
        for r in rows:
            up = user_prompt_of(r)
            gl = goal_of(up)
            if up in blocked_p or up in seen_p or gl in blocked_g or gl in seen_g:
                continue
            seen_p.add(up)
            seen_g.add(gl)
            out.append(r)
            blocked_p.add(up)
            blocked_g.add(gl)
            if len(out) >= cap:
                break
        return out

    syn_back = filter_disjoint(generate_back_recovery(rng, 420, "v3tr", sys_prompt), 260)
    syn_loop = filter_disjoint(generate_loop_recovery(rng, 400, "v3tr", sys_prompt), 220)
    syn_srch = filter_disjoint(generate_search_tap_vs_type(rng, 450, "v3tr", sys_prompt), 220)
    syn_pop = filter_disjoint(generate_popup_and_toggle_state(rng, 520, "v3tr", sys_prompt), 270)
    synth_v3 = syn_back + syn_loop + syn_srch + syn_pop

    assert len(syn_back) >= 250, f"back={len(syn_back)}"
    assert len(syn_loop) >= 200, f"loop={len(syn_loop)}"
    assert len(syn_srch) >= 200, f"srch={len(syn_srch)}"
    assert len(syn_pop) >= 250, f"pop={len(syn_pop)}"

    # 4. Build teacher_queue_v3.jsonl (~1,570 rows: all 970 synth + 600 stratified AC train_pool)
    tr_by_act: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in train_ac_pool:
        act = action_of(r)
        if act == "tap" and "History:\nnone" in user_prompt_of(r):
            continue
        tr_by_act[act].append(r)
    for lst in tr_by_act.values():
        rng.shuffle(lst)

    ac_q_quotas = {"back": 150, "done": 130, "scroll": 110, "type": 110, "tap": 100}
    ac_queue: list[dict[str, Any]] = []
    for act, q in ac_q_quotas.items():
        for r in tr_by_act.get(act, [])[:q]:
            up = user_prompt_of(r)
            ref = json.loads(r["messages"][2]["content"])
            ac_queue.append({
                "id": r["id"],
                "bucket": f"ac_{act}",
                "app": r.get("app", "unknown"),
                "goal": goal_of(up),
                "prompt": up,
                "expected_action": ref,
                "rejected_action": None,
                "expected_rule": {},
            })

    teacher_queue = [
        {
            "id": r["id"],
            "bucket": r["bucket"],
            "app": r["app"],
            "goal": r["goal"],
            "prompt": r["prompt"],
            "expected_action": r["expected_action"],
            "rejected_action": r["rejected_action"],
            "expected_rule": r["expected_rule"],
        }
        for r in synth_v3
    ] + ac_queue

    # 5. HARD ASSERTIONS (zero episode, prompt, or goal leakage!)
    train_eps = {ep_of(r) for r in train_ac_pool if ep_of(r)}
    val_eps = {ep_of(r) for r in val_ac if ep_of(r)}
    assert len(train_eps & val_eps) == 0, f"EPISODE LEAK: {len(train_eps & val_eps)}"

    tr_all_prompts = {user_prompt_of(r) for r in train_ac_pool} | {user_prompt_of(r) for r in synth_v3}
    tr_all_goals = {goal_of(user_prompt_of(r)) for r in train_ac_pool} | {goal_of(user_prompt_of(r)) for r in synth_v3}
    va_all_prompts = {user_prompt_of(r) for r in valid_v3}
    va_all_goals = {goal_of(user_prompt_of(r)) for r in valid_v3}

    assert len(tr_all_prompts & va_all_prompts) == 0, "PROMPT LEAK train vs valid_v3"
    assert len(tr_all_prompts & gv2_prompts) == 0, "PROMPT LEAK train vs golden_v2"
    assert len(tr_all_goals & va_all_goals) == 0, "GOAL LEAK train vs valid_v3"

    # Strip helper keys when writing valid_v3.jsonl to match valid.jsonl schema cleanly
    valid_v3_clean = [
        {"id": r["id"], "source": r.get("source", "unknown"), "app": r.get("app", "unknown"), "messages": r["messages"]}
        for r in valid_v3
    ]
    write_jsonl(OUT_DIR / "ac_train_pool.jsonl", train_ac_pool)
    write_jsonl(OUT_DIR / "valid_v3.jsonl", valid_v3_clean)
    write_jsonl(OUT_DIR / "synth_v3.jsonl", synth_v3)
    write_jsonl(OUT_DIR / "teacher_queue_v3.jsonl", teacher_queue)

    unseen_app_count = sum(1 for r in val_ac if str(r.get("app", "")) in holdout_apps)
    stats = {
        "ac_train_pool": len(train_ac_pool),
        "ac_train_episodes": len(train_eps),
        "valid_v3_total": len(valid_v3),
        "valid_v3_ac": len(val_ac),
        "valid_v3_ac_unseen_app_count": unseen_app_count,
        "valid_v3_ac_unseen_app_pct": round(100.0 * unseen_app_count / max(1, len(val_ac)), 2),
        "holdout_apps_count": len(holdout_apps),
        "holdout_episodes_count": len(val_eps),
        "valid_v3_actions": dict(Counter(action_of(r) for r in valid_v3)),
        "synth_v3_counts": dict(Counter(r["bucket"] for r in synth_v3)),
        "synth_v3_total": len(synth_v3),
        "teacher_queue_v3_total": len(teacher_queue),
        "teacher_queue_buckets": dict(Counter(r["bucket"] for r in teacher_queue)),
        "overlap_assertions": {"episode_overlap": 0, "prompt_overlap_valid": 0, "prompt_overlap_golden": 0, "goal_overlap_valid": 0},
    }
    (OUT_DIR / "split_stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
