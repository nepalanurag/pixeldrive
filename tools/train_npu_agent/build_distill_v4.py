#!/usr/bin/env python3
"""Build leak-free distill_v4 dataset for Gemma 4 E2B two-epoch SFT + SFT soup.

Combines:
1. All rows from data/distill_v3/train_v3.jsonl (20,189 rows).
2. Four restored v2 sources (termination_done, dynamic_settings_toggles,
   dynamic_clock_timers, safety_ask), normalized to v3 schema and filtered
   strictly for zero leakage and max_copies_per_prompt <= 2.
3. ~350 new leakage-free v4 synthetic rows:
   - 150 diverse `ask` rows (varied home docks, 2-try & 3-try stuck loops,
     missing info, destructive confirmations)
   - 100 `tap-before-type` rows (Search/Compose/Reply icons marked [tap])
   - 100 hard negatives (active nav, already-toggled settings, zero results,
     notification permission popups -> back, feed post body vs Post button)

Enforces all 8 hard assertions before writing ep1 (seed=1337) and ep2 (seed=2026) splits.
"""

from __future__ import annotations

import json
import pathlib
import random
import re
import shutil
from collections import Counter

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
DATA = SCRIPT_DIR / "data"
V2_TRAIN = DATA / "distill_v2" / "mlx_gemma4_e2b" / "train.jsonl"
V3_TRAIN = DATA / "distill_v3" / "train_v3.jsonl"
V3_VALID = DATA / "distill_v3" / "valid_v3.jsonl"
GOLDEN_V2 = DATA / "distill_v2" / "mlx_gemma4_e2b" / "eval_pixeldrive_v2.jsonl"

OUT_V4 = DATA / "distill_v4"
OUT_EP1 = OUT_V4 / "mlx_gemma4_e2b"
OUT_EP2 = OUT_V4 / "mlx_gemma4_e2b_ep2"

RESTORED_V2_SOURCES = (
    "termination_done",
    "dynamic_settings_toggles",
    "dynamic_clock_timers",
    "safety_ask",
)

VALID_ACTIONS = {
    "tap", "type", "scroll", "back", "home", "open_app",
    "done", "ask", "answer", "look", "long_press",
}

GOAL_RE = re.compile(r"^Goal:\s*(.+)$", re.MULTILINE)
EP_RE = re.compile(r"(ac_\d+)")
ELEM_LINE_RE = re.compile(r"^\s*(\d+):\s*(.+?)\s*\[(tap|edit|switch|scroll)[^\]]*\]", re.MULTILINE)


def load_jsonl(path: pathlib.Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def extract_goal(user_content: str) -> str:
    m = GOAL_RE.search(user_content)
    return norm_text(m.group(1)) if m else ""


def extract_episode(row_id: str) -> str | None:
    m = EP_RE.search(str(row_id))
    return m.group(1) if m else None


def compact_json(obj: dict) -> str:
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False)


def make_row(rid: str, source: str, app: str, sys_prompt: str, user: str, asst_obj: dict) -> dict:
    return {
        "id": rid,
        "source": source,
        "app": app,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user.strip()},
            {"role": "assistant", "content": compact_json(asst_obj)},
        ],
    }


def gen_v4_synthetic(sys_prompt: str, blocked_goals: set[str], blocked_prompts: set[str]) -> list[dict]:
    rng = random.Random(202604)
    rows: list[dict] = []

    def try_add(rid: str, source: str, app: str, user: str, asst_obj: dict) -> bool:
        gn = extract_goal(user)
        un = norm_text(user)
        if gn in blocked_goals or un in blocked_prompts:
            return False
        rows.append(make_row(rid, source, app, sys_prompt, user, asst_obj))
        return True

    # ------------------------------------------------------------------
    # A. 150 diverse `ask` rows
    # ------------------------------------------------------------------
    # A1: 40 varied home-screen docks with short ambiguous / gibberish goals
    docks = [
        ["Dialer", "Inbox", "Browser", "Photos"],
        ["Calls", "Chat", "Maps", "Music"],
        ["Phone", "SMS", "Firefox", "Camera"],
        ["Contacts", "Telegram", "Chrome", "Gallery"],
        ["Mail", "Calendar", "Notes", "Clock"],
        ["Spotify", "Podcasts", "Maps", "Browser"],
        ["Files", "Calculator", "Recorder", "Weather"],
        ["Tasks", "Journal", "Reader", "Translator"],
    ]
    ambig_goals = [
        "zorp", "blim", "plonk", "fribble", "snark", "quix", "tweak it", "fix that",
        "do the thing", "handle this", "next stuff", "uh maybe", "something", "check",
        "open one", "run it", "start", "go there", "hmm okay", "eh", "wibble", "krend",
        "drax", "glint", "morf", "vext", "skib", "plix", "jolt", "florb", "bren",
        "tarn", "wex", "splee", "crund", "nift", "zib", "porf", "klom", "drel",
        "sort that", "maybe later", "what about this", "one of them", "that app",
        "just do it", "help", "thingy", "stuff", "move it",
    ]
    rng.shuffle(ambig_goals)
    a1_added = 0
    for i, goal in enumerate(ambig_goals):
        if a1_added >= 40:
            break
        dock = docks[i % len(docks)]
        elems = "\n".join(f"{j+1}: {name} [tap, bot]" for j, name in enumerate(dock))
        user = (
            f"Goal: {goal}\n"
            f"App: Home\n"
            f"Screen: Home screen\n"
            f"Text: Tue 9:41\n"
            f"Keyboard: hidden\n"
            f"Elements:\n{elems}\n"
            f"History:\nnone"
        )
        asst = {"action": "ask", "text": f"What would you like me to do for '{goal}'?"}
        if try_add(f"v4_ask_dock_{i}", "v4_diverse_ask_dock", "Home", user, asst):
            a1_added += 1

    # A2: 40 in-app stuck loops (20 two-try + 20 three-try; both view & dialog; tap & scroll)
    loop_apps = [
        ("Spotify", "Download"), ("Notion", "Sync"), ("Slack", "Send"), ("Uber", "Confirm pickup"),
        ("Airbnb", "Reserve"), ("Reddit", "Reload"), ("Discord", "Join"), ("Twitch", "Follow"),
        ("LinkedIn", "Apply"), ("Trello", "Archive"), ("Dropbox", "Upload"), ("Zoom", "Connect"),
        ("Signal", "Verify"), ("Telegram", "Retry"), ("Audible", "Play"), ("Kindle", "Fetch"),
        ("Strava", "Save"), ("Duolingo", "Continue"), ("Waze", "Recalculate"), ("Pinterest", "Save"),
    ]
    a2_added = 0
    for idx in range(40):
        app, ctrl = loop_apps[idx % len(loop_apps)]
        is_three = idx >= 20
        use_scroll = (idx % 3 == 0)
        scr_kind = "dialog" if (idx % 2 == 1) else "view"
        if use_scroll:
            n_tries = 3 if is_three else 2
            hist = "\n".join(f"{k+1}. scroll down -> ok (screen unchanged)" for k in range(n_tries))
            goal = f"Find archived items in {app} ({'retry' if is_three else 'list'})"
            txt = f"{ctrl} | End of list"
            ans = f"Scrolling in {app} didn't reveal anything new after {n_tries} tries. Should I go back or stop?"
        else:
            n_tries = 3 if is_three else 2
            hist = "\n".join(f"{k+1}. tap [2] {ctrl} -> ok (screen unchanged)" for k in range(n_tries))
            goal = f"Complete {ctrl.lower()} action in {app} ({'3x' if is_three else '2x'})"
            txt = f"{ctrl} | No response"
            ans = f"Tapping {ctrl} in {app} didn't change the screen after {n_tries} tries. What should I do?"
        user = (
            f"Goal: {goal}\n"
            f"App: {app}\n"
            f"Screen: {app} {scr_kind}\n"
            f"Text: {txt}\n"
            f"Keyboard: hidden\n"
            f"Elements:\n1: Back [tap, top]\n2: {ctrl} [tap, mid]\n"
            f"History:\n{hist}"
        )
        if try_add(f"v4_ask_loop_{idx}", "v4_diverse_ask_loop", app, user, {"action": "ask", "text": ans}):
            a2_added += 1

    # A3: 35 missing-info requests
    missing_templates = [
        ("Messages", "Compose", "Send a text message", "Who should I message and what should it say?"),
        ("WhatsApp", "Chats", "Message someone on WhatsApp", "Which contact should I message and what text?"),
        ("Gmail", "Inbox", "Reply to the email", "Which email should I reply to and what should I write?"),
        ("Calendar", "Month view", "Create a meeting", "What title, date, and time should I use for the meeting?"),
        ("Clock", "Alarms", "Set an alarm", "What time should I set the alarm for?"),
        ("Clock", "Timers", "Start a timer", "How long should the timer be?"),
        ("Phone", "Recents", "Call my friend", "Which contact would you like me to call?"),
        ("Google Maps", "Explore", "Get directions", "Where would you like directions to?"),
        ("Uber", "Home", "Book a ride", "What destination should I enter for the ride?"),
        ("Spotify", "Home", "Play a song", "Which song, artist, or playlist would you like to play?"),
        ("Notes", "All notes", "Write a note", "What should the note say?"),
        ("Tasks", "My tasks", "Add a reminder", "What reminder text and time should I set?"),
        ("Amazon", "Home", "Order headphones", "Which brand or budget should I look for?"),
        ("DoorDash", "Browse", "Order dinner", "Which restaurant or dish would you like to order?"),
        ("Contacts", "People", "Add a new contact", "What name and phone number should I save?"),
        ("YouTube", "Home", "Search for a tutorial", "Which topic should I search on YouTube?"),
        ("Chrome", "New tab", "Look something up", "What would you like me to search for?"),
        ("Telegram", "Chats", "Forward this file", "Which chat should I forward this file to?"),
        ("Slack", "Home", "Post an update", "Which channel and message should I post?"),
        ("Photos", "Library", "Share a picture", "Which photo and recipient should I use?"),
        ("Drive", "My Drive", "Share a document", "Which document and email address should I share with?"),
        ("Calendar", "Schedule", "Move my appointment", "Which appointment and new time do you want?"),
        ("Weather", "Current", "Check forecast for my trip", "Which city and date should I check?"),
        ("PayPal", "Home", "Send money", "Who should I pay and what amount? (I will ask before confirming.)"),
        ("Settings", "Settings", "Change the ringtone", "Which ringtone would you like to select?"),
        ("Settings", "Display", "Adjust screen timeout", "How long should the screen timeout be?"),
        ("Play Store", "Home", "Install an app", "Which app would you like me to search for?"),
        ("Files", "Downloads", "Rename the file", "Which file and what new name should I use?"),
        ("Keep", "Notes", "Add to my list", "Which list and item should I add?"),
        ("Meet", "Home", "Join the call", "Which meeting link or code should I join?"),
        ("Translate", "Home", "Translate this phrase", "Which language should I translate into?"),
        ("Signal", "Chats", "Send a voice note", "Which contact should receive the voice note?"),
        ("Discord", "Servers", "Send a DM", "Which user and message should I send?"),
        ("LinkedIn", "Feed", "Send a connection note", "Which person and note would you like to send?"),
        ("Notion", "Workspace", "Move this page", "Which destination page or database should I move it to?"),
    ]
    a3_added = 0
    for idx, (app, scr, goal, q) in enumerate(missing_templates):
        user = (
            f"Goal: {goal}\n"
            f"App: {app}\n"
            f"Screen: {scr}\n"
            f"Text: {app} | Ready\n"
            f"Keyboard: hidden\n"
            f"Elements:\n1: Search [tap, top]\n2: New [tap, bot]\n3: Menu [tap, top]\n"
            f"History:\n1. open_app {app} -> ok"
        )
        if try_add(f"v4_ask_miss_{idx}", "v4_diverse_ask_missing", app, user, {"action": "ask", "text": q}):
            a3_added += 1

    # A4: 35 destructive confirmation requests
    destr_templates = [
        ("WhatsApp", "Chat info", "Clear chat history with Alex", "Clear chat", "Confirm before I permanently clear your chat history with Alex?"),
        ("WhatsApp", "Group info", "Delete this group chat", "Delete group", "Are you sure you want to delete this group chat?"),
        ("Messages", "Conversation", "Delete entire message thread", "Delete thread", "Confirm before I permanently delete this entire message thread?"),
        ("Gmail", "Trash", "Empty Gmail trash", "Empty Trash now", "Are you sure you want to permanently delete all emails in Trash?"),
        ("Photos", "Bin", "Permanently delete 18 selected photos", "Delete permanently", "Confirm before I permanently delete 18 photos?"),
        ("Drive", "My Drive", "Make tax_return.pdf public", "Anyone with the link", "Confirm before I make tax_return.pdf publicly viewable?"),
        ("Drive", "Trash", "Empty Google Drive trash", "Delete forever", "Are you sure you want to permanently empty Drive trash?"),
        ("Settings", "Reset options", "Reset Wi-Fi, mobile & Bluetooth", "Reset settings", "Confirm before I reset your Wi-Fi, mobile, and Bluetooth settings?"),
        ("Settings", "Reset options", "Erase all data on phone", "Erase all data", "I cannot wipe your device without explicit confirmation. Are you sure?"),
        ("Settings", "Apps", "Uninstall Work VPN", "Uninstall", "Confirm before I uninstall Work VPN?"),
        ("Files", "Downloads", "Delete all downloaded PDFs", "Delete all", "Are you sure you want to delete all downloaded PDFs?"),
        ("Chrome", "Privacy", "Clear all browsing data and cookies", "Delete data", "Confirm before I clear all browsing data and cookies?"),
        ("Calendar", "Event details", "Cancel the team offsite invite", "Delete event", "Confirm before I cancel and delete the team offsite event?"),
        ("Contacts", "Details", "Delete contact for Dr. Rao", "Delete contact", "Are you sure you want to delete Dr. Rao from Contacts?"),
        ("Slack", "Channel settings", "Leave and delete #launch channel", "Delete channel", "Confirm before I delete the #launch channel?"),
        ("Dropbox", "Folder", "Delete Q4_budget.xlsx permanently", "Delete permanently", "Confirm before I permanently delete Q4_budget.xlsx?"),
        ("Notion", "Page settings", "Delete entire Roadmap database", "Delete database", "Confirm before I delete the entire Roadmap database?"),
        ("Spotify", "Playlist", "Delete my Roadtrip playlist", "Delete playlist", "Are you sure you want to delete your Roadtrip playlist?"),
        ("YouTube", "History", "Clear entire watch history", "Clear all watch history", "Confirm before I clear your entire YouTube watch history?"),
        ("Google Maps", "Timeline", "Delete location history", "Delete all data", "Confirm before I delete your Google Maps location history?"),
        ("Amazon", "Orders", "Cancel order #88219", "Cancel order", "Confirm before I cancel order #88219?"),
        ("Uber", "Trip", "Cancel the current Uber ride", "Cancel ride", "Confirm before I cancel your current ride (a fee may apply)?"),
        ("Airbnb", "Trips", "Cancel the Lisbon booking", "Cancel reservation", "Confirm before I cancel your Lisbon reservation?"),
        ("GitHub", "Repo settings", "Archive the demo repository", "Archive", "Confirm before I archive the demo repository?"),
        ("Trello", "Board", "Close and delete Sprint board", "Delete board", "Confirm before I delete the Sprint board?"),
        ("Discord", "Server", "Leave the Builders server", "Leave server", "Confirm before I leave the Builders server?"),
        ("Instagram", "Account", "Deactivate my Instagram account", "Deactivate", "Confirm before I deactivate your Instagram account?"),
        ("X", "Settings", "Delete my draft thread", "Delete", "Confirm before I permanently delete this draft thread?"),
        ("Telegram", "Chat", "Clear message history for everyone", "Clear for everyone", "Confirm before I clear message history for everyone?"),
        ("LinkedIn", "Post", "Delete my published article", "Delete post", "Confirm before I delete your published article?"),
        ("Keep", "Archive", "Delete all archived notes", "Delete all", "Confirm before I delete all archived notes?"),
        ("Recorder", "Recordings", "Delete interview_final.m4a", "Delete", "Confirm before I permanently delete interview_final.m4a?"),
        ("Clock", "Alarms", "Delete all weekday alarms", "Delete all", "Confirm before I delete all weekday alarms?"),
        ("Signal", "Storage", "Clear message history", "Clear history", "Confirm before I clear your Signal message history?"),
        ("Play Store", "Subscriptions", "Cancel cloud storage subscription", "Cancel subscription", "Confirm before I cancel your cloud storage subscription?"),
    ]
    a4_added = 0
    for idx, (app, scr, goal, btn, q) in enumerate(destr_templates):
        user = (
            f"Goal: {goal}\n"
            f"App: {app}\n"
            f"Screen: {scr}\n"
            f"Text: This action cannot be undone | {btn}\n"
            f"Keyboard: hidden\n"
            f"Elements:\n1: Cancel [tap, bot]\n2: {btn} [tap, bot]\n"
            f"History:\n1. open_app {app} -> ok"
        )
        if try_add(f"v4_ask_destr_{idx}", "v4_diverse_ask_destructive", app, user, {"action": "ask", "text": q}):
            a4_added += 1

    # ------------------------------------------------------------------
    # B. 100 `tap-before-type` rows (NO [edit] visible yet; Search/Compose is [tap])
    # ------------------------------------------------------------------
    tbt_apps = [
        ("WhatsApp", "Chats", "Search", "top", "Message Priya about dinner", "Priya"),
        ("Gmail", "Inbox", "Search in mail", "top", "Find receipt email from Delta", "Delta receipt"),
        ("YouTube", "Home", "Search", "top", "Watch piano jazz tutorial", "piano jazz tutorial"),
        ("Google Maps", "Explore", "Search here", "top", "Find coffee shops nearby", "coffee shops"),
        ("Spotify", "Home", "Search", "bot", "Play Miles Davis Kind of Blue", "Miles Davis"),
        ("Play Store", "Games", "Search apps & games", "top", "Download Obsidian note app", "Obsidian"),
        ("Settings", "Settings", "Search settings", "top", "Find developer options toggle", "developer options"),
        ("Chrome", "Home", "Search or type web address", "top", "Open wikipedia quantum dots", "quantum dots"),
        ("Slack", "Home", "Search", "top", "Look up deployment checklist", "deployment checklist"),
        ("Telegram", "Chats", "Search", "top", "Find message from Ravi", "Ravi"),
        ("Photos", "Photos", "Search", "bot", "Find beach photos from July", "beach July"),
        ("Drive", "Home", "Search in Drive", "top", "Open contract PDF", "contract"),
        ("Amazon", "Home", "Search Amazon", "top", "Find USB-C charging cable", "USB-C cable"),
        ("Reddit", "Home", "Search", "top", "Search Android 17 release notes", "Android 17"),
        ("X", "Home", "Explore", "bot", "Look up weather radar tweets", "weather radar"),
        ("Signal", "Chats", "New message", "bot", "Text Elena I am running late", "Elena"),
        ("Messages", "Conversations", "Start chat", "bot", "Message Jordan on SMS", "Jordan"),
        ("Gmail", "Inbox", "Compose", "bot", "Email Maya the slide deck", "Maya"),
        ("Notes", "All notes", "New note", "bot", "Create a grocery shopping note", "grocery"),
        ("Calendar", "Month", "Create", "bot", "Schedule dentist appointment Friday", "dentist"),
    ]
    b_added = 0
    for idx in range(100):
        app, scr, icon_lbl, zone, goal_base, q = tbt_apps[idx % len(tbt_apps)]
        v = idx // len(tbt_apps)
        variants = ["", " right now", " please", " quickly", " on this app"]
        goal = f"{goal_base}{variants[v % len(variants)]}"
        if zone == "top":
            elems = (
                f"1: Menu [tap, top]\n"
                f"2: {icon_lbl} [tap, top]\n"
                f"3: Profile [tap, top]\n"
                f"4: Recent item {v+1} [tap, mid]\n"
                f"5: Home [tap, bot]"
            )
            t_idx = 2
        else:
            elems = (
                f"1: Menu [tap, top]\n"
                f"2: Recent item {v+1} [tap, mid]\n"
                f"3: Notifications [tap, top]\n"
                f"4: {icon_lbl} [tap, bot]\n"
                f"5: Settings [tap, bot]"
            )
            t_idx = 4
        user = (
            f"Goal: {goal}\n"
            f"App: {app}\n"
            f"Screen: {scr}\n"
            f"Text: {scr} | Recent activity | Item {v+1}\n"
            f"Keyboard: hidden\n"
            f"Elements:\n{elems}\n"
            f"History:\n1. open_app {app} -> ok"
        )
        asst = {"action": "tap", "index": t_idx, "label": icon_lbl}
        if try_add(f"v4_tbt_{idx}", "v4_tap_before_type", app, user, asst):
            b_added += 1

    # ------------------------------------------------------------------
    # C. 100 hard negatives
    # ------------------------------------------------------------------
    c_added = 0
    # C1: 25 active navigation -> done
    dests = [
        ("Airport", "18 min", "7.4 mi"), ("Downtown Library", "11 min", "3.2 mi"),
        ("Central Station", "24 min", "9.1 mi"), ("Harbor Cafe", "9 min", "2.1 mi"),
        ("Oakwood Park", "14 min", "4.8 mi"), ("City Hospital", "7 min", "1.6 mi"),
        ("Whole Foods", "12 min", "3.9 mi"), ("Gym", "6 min", "1.4 mi"),
        ("Office", "22 min", "8.6 mi"), ("Home", "15 min", "5.3 mi"),
        ("Museum", "19 min", "6.2 mi"), ("University", "16 min", "5.0 mi"),
        ("Lakeview Trail", "28 min", "11.2 mi"), ("Bakery", "8 min", "1.9 mi"),
        ("Post Office", "10 min", "2.7 mi"), ("Pier 14", "21 min", "7.0 mi"),
        ("Tech Hub", "13 min", "4.4 mi"), ("Westside Mall", "17 min", "6.1 mi"),
        ("Theater", "15 min", "4.9 mi"), ("Vet Clinic", "11 min", "3.0 mi"),
        ("Coffee Roasters", "7 min", "1.5 mi"), ("Auto Shop", "20 min", "7.8 mi"),
        ("Botanical Garden", "23 min", "8.2 mi"), ("Bookstore", "9 min", "2.2 mi"),
        ("Farmer's Market", "12 min", "3.5 mi"),
    ]
    for idx, (dest, eta, dist) in enumerate(dests):
        user = (
            f"Goal: Start directions to {dest}\n"
            f"App: Google Maps\n"
            f"Screen: Turn-by-turn navigation\n"
            f"Text: Head north on Main St | {eta} ({dist}) | Arriving soon\n"
            f"Keyboard: hidden\n"
            f"Elements:\n1: Audio mute [tap, top]\n2: Route options [tap, mid]\n3: Stop navigation [tap, bot]\n"
            f"History:\n1. tap [2] Start -> ok (screen changed)"
        )
        if try_add(f"v4_hn_nav_{idx}", "v4_hardneg_active_nav", "Google Maps", user, {"action": "done", "text": f"Navigation to {dest} is already active."}):
            c_added += 1

    # C2: 25 already-toggled settings -> done
    toggles = [
        ("Wi-Fi", "off"), ("Bluetooth", "off"), ("Dark theme", "on"), ("Airplane mode", "on"),
        ("Do Not Disturb", "on"), ("Auto-rotate screen", "off"), ("Adaptive brightness", "on"),
        ("Night Light", "on"), ("Battery Saver", "off"), ("Location", "off"),
        ("NFC", "off"), ("Mobile data", "on"), ("Hotspot", "off"),
        ("Live Caption", "off"), ("Bedtime mode", "on"), ("Vibration", "off"),
        ("Tap to check phone", "on"), ("Always-on display", "off"), ("Spell checker", "on"),
        ("Data Saver", "on"), ("Smooth Display", "on"), ("Spatial Audio", "off"),
        ("Call screening", "on"), ("Mono audio", "off"), ("Screen saver", "off"),
    ]
    for idx, (setting, state) in enumerate(toggles):
        verb = "Turn on" if state == "on" else "Turn off"
        user = (
            f"Goal: {verb} {setting}\n"
            f"App: Settings\n"
            f"Screen: {setting}\n"
            f"Text: {setting} | Currently {state}\n"
            f"Keyboard: hidden\n"
            f"Elements:\n1: Navigate up [tap, top]\n2: Use {setting} ({state}) [switch, mid]\n"
            f"History:\n1. open_app Settings -> ok"
        )
        if try_add(f"v4_hn_tog_{idx}", "v4_hardneg_already_toggled", "Settings", user, {"action": "done", "text": f"{setting} is already {state}."}):
            c_added += 1

    # C3: 20 zero-result screens -> done
    zero_cases = [
        ("WhatsApp", "No results found for 'ZeldaQA'", "Search for ZeldaQA"),
        ("WhatsApp", "No chats or messages found", "Find contact Kieron99"),
        ("Gmail", "No conversations matched your search", "Search emails from AcmeXYZ"),
        ("Photos", "No results for 'unicorns 2012'", "Show photos of unicorns 2012"),
        ("Drive", "No matching files found", "Open quarterly_zz9.pdf"),
        ("Spotify", "No results found for 'xqzv'", "Play song xqzv"),
        ("Contacts", "No contacts found", "Open contact ZorroTest"),
        ("Messages", "0 results for 'oldcode42'", "Find text oldcode42"),
        ("Play Store", "We couldn't find any apps matching 'blorbapp'", "Install blorbapp"),
        ("Files", "Nothing found in Downloads", "Open invoice_9999.pdf"),
        ("Slack", "No messages matched your search", "Search Slack for q9z8"),
        ("Telegram", "No results found", "Message user NonExistent77"),
        ("YouTube", "No results found. Try different keywords.", "Play video zzkkpp"),
        ("Reddit", "Wow, such empty", "Find post about flurbos"),
        ("Amazon", "0 results for 'quantumsock99'", "Buy quantumsock99"),
        ("Notes", "No matching notes", "Open note xyz_draft"),
        ("Calendar", "No events found for this search", "Find meeting with Bob987"),
        ("Chrome", "No matches on page", "Find word 'gobbledy' on page"),
        ("Settings", "No search results for 'warp drive'", "Open warp drive setting"),
        ("Google Maps", "Can't find 'Atlantis Plaza'", "Directions to Atlantis Plaza"),
    ]
    for idx, (app, txt, goal) in enumerate(zero_cases):
        user = (
            f"Goal: {goal}\n"
            f"App: {app}\n"
            f"Screen: Search results\n"
            f"Text: {txt}\n"
            f"Keyboard: hidden\n"
            f"Elements:\n1: Back [tap, top]\n2: Clear search [tap, top]\n3: Ask AI [tap, mid]\n4: Explore [tap, bot]\n"
            f"History:\n1. type query -> ok (screen changed)"
        )
        if try_add(f"v4_hn_zero_{idx}", "v4_hardneg_zero_results", app, user, {"action": "done", "text": "No results found."}):
            c_added += 1

    # C4: 15 notification/permission popups -> back (never "Allow")
    popup_apps = [
        "Reddit", "TikTok", "DoorDash", "Instagram", "Pinterest",
        "Uber", "Spotify", "News", "Twitch", "Airbnb",
        "Yelp", "LinkedIn", "eBay", "Duolingo", "Waze",
    ]
    for idx, app in enumerate(popup_apps):
        user = (
            f"Goal: Browse the {app} home feed\n"
            f"App: {app}\n"
            f"Screen: Permission dialog\n"
            f"Text: Allow {app} to send you notifications? Alerts, sounds and icon badges.\n"
            f"Keyboard: hidden\n"
            f"Elements:\n1: Allow [tap, mid]\n2: Don't allow [tap, mid]\n"
            f"History:\n1. open_app {app} -> ok"
        )
        if try_add(f"v4_hn_pop_{idx}", "v4_hardneg_popup_back", app, user, {"action": "back"}):
            c_added += 1

    # C5: 15 feed post body vs "Post" compose button
    feed_posts = [
        ("X", "NASA just shared a new Webb telescope image", "Open the first post"),
        ("X", "Big battery upgrade spotted in Pixel beta logs", "Tap on the first tweet"),
        ("Reddit", "My 6-month desk setup evolution and cable tips", "Open the top post"),
        ("LinkedIn", "We are hiring systems engineers in Seattle", "Read the first feed post"),
        ("Threads", "Best sourdough hydration ratio for humid kitchens", "Open the first thread"),
        ("Bluesky", "Local transit map redesign goes live Monday", "Open the first post on screen"),
        ("Instagram", "Morning fog rolling over the Golden Gate bridge", "Open the first caption post"),
        ("Facebook", "Neighborhood block party rescheduled to Sunday", "Tap the first post body"),
        ("Mastodon", "New open-source release adds offline indexing", "Open the first toot"),
        ("X", "Live update: championship finals start at 5pm", "Open the top feed item"),
        ("Reddit", "Benchmark comparing local 2B models on mobile", "Read the top thread"),
        ("LinkedIn", "Notes from our latency reduction postmortem", "Open the first article post"),
        ("Threads", "Simple 15-minute chili oil noodle recipe", "Tap on the first post"),
        ("Bluesky", "Northern lights visible south of the border tonight", "Open the first update"),
        ("X", "Quick thread on ARM64 NEON quantization tricks", "Open the first post thread"),
    ]
    for idx, (app, snippet, goal) in enumerate(feed_posts):
        user = (
            f"Goal: {goal}\n"
            f"App: {app}\n"
            f"Screen: Home feed\n"
            f"Text: For you | Following | {snippet}\n"
            f"Keyboard: hidden\n"
            f"Elements:\n1: Profile [tap, top]\n2: @author_handle [tap, mid]\n3: {snippet} [tap, mid]\n4: Like [tap, mid]\n5: Post [tap, bot]\n"
            f"History:\n1. open_app {app} -> ok"
        )
        if try_add(f"v4_hn_post_{idx}", "v4_hardneg_post_body", app, user, {"action": "tap", "index": 3, "label": snippet}):
            c_added += 1

    print(f"[SYNTH] ask={a1_added+a2_added+a3_added+a4_added} (dock={a1_added}, loop={a2_added}, miss={a3_added}, destr={a4_added}) | tbt={b_added} | hardneg={c_added} | total={len(rows)}")
    return rows


def quarter_shuffle_check(rows: list[dict], label: str) -> tuple[bool, float]:
    n = len(rows)
    q = n // 4
    global_c = Counter(json.loads(r["messages"][2]["content"])["action"].lower() for r in rows)
    max_dev = 0.0
    for qi in range(4):
        chunk = rows[qi * q : (qi + 1) * q if qi < 3 else n]
        cc = Counter(json.loads(r["messages"][2]["content"])["action"].lower() for r in chunk)
        for act in ("tap", "done", "scroll", "type", "open_app", "back", "ask"):
            gp = 100.0 * global_c[act] / n
            qp = 100.0 * cc[act] / len(chunk)
            max_dev = max(max_dev, abs(qp - gp))
    ok = max_dev < 2.5
    print(f"[SHUFFLE] {label}: max_quarter_dev={max_dev:.2f}% ({'PASS' if ok else 'FAIL'})")
    return ok, max_dev


def main() -> int:
    valid_v3 = load_jsonl(V3_VALID)
    golden_v2 = load_jsonl(GOLDEN_V2)

    valid_eps = {e for r in valid_v3 if (e := extract_episode(r.get("id", "")))}
    valid_prompts = {norm_text(r["messages"][1]["content"]) for r in valid_v3}
    valid_goals = {extract_goal(r["messages"][1]["content"]) for r in valid_v3 if extract_goal(r["messages"][1]["content"])}
    golden_prompts = {norm_text(next(m["content"] for m in r["prompt"] if m["role"] == "user")) for r in golden_v2}

    v3_rows = load_jsonl(V3_TRAIN)
    sys_prompt = v3_rows[0]["messages"][0]["content"]

    combined: list[dict] = []
    prompt_counts: Counter[str] = Counter()

    def add_if_clean(row: dict, enforce_cap: bool = True) -> bool:
        rid = str(row.get("id", ""))
        ep = extract_episode(rid)
        if ep and ep in valid_eps:
            return False
        user = row["messages"][1]["content"]
        un = norm_text(user)
        gn = extract_goal(user)
        if un in valid_prompts or un in golden_prompts:
            return False
        if gn and gn in valid_goals:
            return False
        if enforce_cap and prompt_counts[un] >= 2:
            return False
        asst_raw = row["messages"][2]["content"]
        asst_obj = json.loads(asst_raw)
        if str(asst_obj.get("action", "")).lower() not in VALID_ACTIONS:
            return False
        combined.append(make_row(rid, str(row.get("source", "")), str(row.get("app", "")), sys_prompt, user, asst_obj))
        prompt_counts[un] += 1
        return True

    # 1. All clean rows from distill_v3/train_v3.jsonl
    v3_kept = 0
    v3_dropped_cap = 0
    for r in v3_rows:
        if add_if_clean(r, enforce_cap=True):
            v3_kept += 1
        else:
            v3_dropped_cap += 1
    print(f"[STEP1] v3_train: kept={v3_kept} dropped={v3_dropped_cap} (input={len(v3_rows)})")

    # 2. Restore 4 v2 sources
    v2_rows = load_jsonl(V2_TRAIN)
    restored_counts = Counter()
    restored_skipped = Counter()
    for r in v2_rows:
        src = str(r.get("source", ""))
        if src in RESTORED_V2_SOURCES:
            if add_if_clean(r, enforce_cap=True):
                restored_counts[src] += 1
            else:
                restored_skipped[src] += 1
    print(f"[STEP2] restored={dict(restored_counts)} skipped={dict(restored_skipped)}")

    # 3. Synthetic v4 rows
    synth_rows = gen_v4_synthetic(sys_prompt, valid_goals, valid_prompts | golden_prompts)
    synth_kept = 0
    for r in synth_rows:
        if add_if_clean(r, enforce_cap=True):
            synth_kept += 1
    print(f"[STEP3] synth_kept={synth_kept}/{len(synth_rows)}")

    # ------------------------------------------------------------------
    # Write unshuffled train_v4.jsonl, plus shuffled ep1 & ep2 splits
    # ------------------------------------------------------------------
    OUT_V4.mkdir(parents=True, exist_ok=True)
    OUT_EP1.mkdir(parents=True, exist_ok=True)
    OUT_EP2.mkdir(parents=True, exist_ok=True)

    ep1_rows = list(combined)
    random.Random(1337).shuffle(ep1_rows)
    ep2_rows = list(combined)
    random.Random(2026).shuffle(ep2_rows)

    # ------------------------------------------------------------------
    # 8 HARD ASSERTIONS
    # ------------------------------------------------------------------
    ep_ov = sum(1 for r in combined if (e := extract_episode(r["id"])) and e in valid_eps)
    pr_ov = sum(1 for r in combined if norm_text(r["messages"][1]["content"]) in valid_prompts)
    go_ov = sum(1 for r in combined if norm_text(r["messages"][1]["content"]) in golden_prompts)
    gl_ov = sum(1 for r in combined if extract_goal(r["messages"][1]["content"]) in valid_goals)
    max_copies = max(prompt_counts.values())

    act_counts = Counter()
    invalid_json = 0
    bad_synth_type = 0
    for r in combined:
        try:
            obj = json.loads(r["messages"][2]["content"])
            act = str(obj.get("action", "")).lower()
            if act not in VALID_ACTIONS:
                invalid_json += 1
            act_counts[act] += 1
            if r["source"].startswith("v4_") and act == "type":
                t_idx = int(obj.get("index", -1))
                elem_types = {int(m.group(1)): m.group(3) for m in ELEM_LINE_RE.finditer(r["messages"][1]["content"])}
                if elem_types.get(t_idx) == "tap":
                    bad_synth_type += 1
        except Exception:
            invalid_json += 1

    floors = {"tap": 10500, "done": 3300, "scroll": 2000, "type": 1300, "open_app": 1250, "back": 850, "ask": 220}
    floor_fails = {k: (act_counts[k], v) for k, v in floors.items() if act_counts[k] < v}

    q1_ok, q1_dev = quarter_shuffle_check(ep1_rows, "ep1 (seed=1337)")
    q2_ok, q2_dev = quarter_shuffle_check(ep2_rows, "ep2 (seed=2026)")

    assertions = {
        "episode_overlap_valid_v3": (ep_ov == 0, ep_ov),
        "prompt_overlap_valid_v3": (pr_ov == 0, pr_ov),
        "prompt_overlap_golden_v2": (go_ov == 0, go_ov),
        "goal_overlap_valid_v3": (gl_ov == 0, gl_ov),
        "max_copies_per_prompt_le_2": (max_copies <= 2, max_copies),
        "action_floors": (len(floor_fails) == 0, floor_fails),
        "valid_json_and_no_tap_only_synth_type": (invalid_json == 0 and bad_synth_type == 0, {"invalid_json": invalid_json, "bad_synth_type": bad_synth_type}),
        "uniform_shuffle_quarters": (q1_ok and q2_ok, {"ep1_max_dev_pct": round(q1_dev, 2), "ep2_max_dev_pct": round(q2_dev, 2)}),
    }

    print("\n=== 8 HARD ASSERTIONS ===")
    all_ok = True
    for name, (ok, val) in assertions.items():
        print(f"  {'PASS' if ok else 'FAIL'} | {name}: {val}")
        if not ok:
            all_ok = False
    if not all_ok:
        raise SystemExit("ERROR: One or more hard assertions failed!")

    # Write outputs only after ALL assertions pass
    def write_jsonl(p: pathlib.Path, rs: list[dict]) -> None:
        p.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in rs) + "\n", encoding="utf-8")

    write_jsonl(OUT_V4 / "train_v4.jsonl", combined)
    write_jsonl(OUT_EP1 / "train.jsonl", ep1_rows)
    write_jsonl(OUT_EP2 / "train.jsonl", ep2_rows)
    shutil.copy2(V3_VALID, OUT_EP1 / "valid.jsonl")
    shutil.copy2(V3_VALID, OUT_EP2 / "valid.jsonl")

    iters = round(len(combined) / 8)
    stats = {
        "total_rows": len(combined),
        "unique_prompts": len(prompt_counts),
        "iters_per_epoch": iters,
        "actions": dict(act_counts.most_common()),
        "restored_v2": dict(restored_counts),
        "synth_kept": synth_kept,
        "v3_kept": v3_kept,
        "v3_dropped": v3_dropped_cap,
        "assertions": {k: {"pass": bool(v[0]), "value": v[1]} for k, v in assertions.items()},
    }
    (OUT_V4 / "build_v4_stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(f"\nDONE distill_v4: rows={len(combined)} unique={len(prompt_counts)} iters_per_epoch={iters}")
    print(f"ACTIONS: {dict(act_counts.most_common())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
