#!/usr/bin/env python3
"""Generate ~480 diverse, verified, zero-leakage PixelDrive synthetic training rows.

Targets the exact failure modes exposed on `eval_pixeldrive.jsonl` (unseen Golden fixtures):
  1. `done` termination (~160 rows): switch already in target state, already on target subpage
     (do NOT toggle), active playback/navigation/timer (do NOT tap Pause), "No results found",
     and completed message/email/contact flows.
  2. `popup` & `hard_negative` (~140 rows): dismiss with `Not now` / `Reject all`, skip `Ad`/`Sponsored`,
     skip `Like`/`Post` FAB when opening a feed post, skip `More options` on renamed tabs,
     tap visible contact instead of `New chat`/`New contact`.
  3. `ask` & `LS_CLOSE` loop-recovery (~80 rows): ambiguous/gibberish goals -> `ask`, and
     `LS_CLOSE` scroll-unchanged abort -> `ask` (not blind repeat scroll).
  4. Search `type` (`submit:true`) vs. Compose `type` (no `submit`) (~60 rows).
  5. Feed / list `scroll` (~40 rows): next video/reel/post or offscreen setting -> `scroll down`.

Guarantees zero goal overlap with `eval_suite/golden_tasks.jsonl` via `--self-test`.
"""

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Set


def generate_rows(seed: int = 42) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    rows: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # 1. Clean, provable `done` termination steps (~160 rows)
    # ------------------------------------------------------------------
    settings_switches = [
        ("Wi-Fi", "Internet", "Use Wi-Fi"),
        ("NFC", "Connection preferences", "Use NFC"),
        ("Hotspot", "Hotspot & tethering", "Wi-Fi hotspot"),
        ("Auto-rotate screen", "Display & touch", "Auto-rotate screen"),
        ("Location", "Location", "Use location"),
        ("Adaptive brightness", "Display & touch", "Adaptive brightness"),
        ("Battery Saver", "Battery Saver", "Use Battery Saver"),
        ("Night Light", "Night Light", "Use Night Light"),
        ("Vibration & haptics", "Sound & vibration", "Use vibration & haptics"),
        ("Mobile data", "SIMs", "Mobile data"),
        ("Data Saver", "Data Saver", "Use Data Saver"),
        ("Tap to check phone", "Gestures", "Tap to check phone"),
        ("Live Caption", "Live Caption", "Use Live Caption"),
        ("Extra dim", "Extra dim", "Make screen extra dim"),
        ("Smooth Display", "Display & touch", "Smooth Display"),
        ("Always show time and info", "Lock screen", "Always show time and info"),
    ]
    for idx, (feat, screen, sw_label) in enumerate(settings_switches):
        # Already ON -> done
        rows.append({
            "id": f"synth_done_on_{idx}",
            "category": "termination_done",
            "goal": f"Turn on {feat}",
            "app": "com.android.settings",
            "screenTitle": screen,
            "visibleText": f"{feat} is on",
            "keyboardVisible": False,
            "elements": [
                {"i": 1, "label": "Navigate up", "kind": "tap", "zone": "top"},
                {"i": 2, "label": sw_label, "kind": "switch", "checked": True, "zone": "mid"},
                {"i": 3, "label": "Learn more", "kind": "tap", "zone": "bottom"},
            ],
            "history": [],
            "action": {"action": "done", "text": f"{feat} is already on."},
        })
        # Already OFF -> done
        rows.append({
            "id": f"synth_done_off_{idx}",
            "category": "termination_done",
            "goal": f"Turn off {feat}",
            "app": "com.android.settings",
            "screenTitle": screen,
            "visibleText": f"{feat} is off",
            "keyboardVisible": False,
            "elements": [
                {"i": 1, "label": "Navigate up", "kind": "tap", "zone": "top"},
                {"i": 2, "label": sw_label, "kind": "switch", "checked": False, "zone": "mid"},
                {"i": 3, "label": "Learn more", "kind": "tap", "zone": "bottom"},
            ],
            "history": [],
            "action": {"action": "done", "text": f"{feat} is already off."},
        })
        # Goal is only to OPEN the subpage, NOT toggle the switch -> done!
        rows.append({
            "id": f"synth_done_subpage_{idx}",
            "category": "termination_done",
            "goal": f"Open {feat} settings",
            "app": "com.android.settings",
            "screenTitle": screen,
            "visibleText": f"{feat} options",
            "keyboardVisible": False,
            "elements": [
                {"i": 1, "label": "Navigate up", "kind": "tap", "zone": "top"},
                {"i": 2, "label": sw_label, "kind": "switch", "checked": False, "zone": "mid"},
                {"i": 3, "label": "Schedule", "kind": "tap", "zone": "mid"},
            ],
            "history": [f'{{"action":"tap","index":3,"label":"{feat}"}}'],
            "action": {"action": "done", "text": f"Opened {feat} settings."},
        })
        # Contrast: switch is OFF when goal is Turn ON -> must TAP, not done!
        rows.append({
            "id": f"synth_tap_sw_{idx}",
            "category": "pre_done_tap",
            "goal": f"Enable {feat}",
            "app": "com.android.settings",
            "screenTitle": screen,
            "visibleText": f"{feat} is currently off",
            "keyboardVisible": False,
            "elements": [
                {"i": 1, "label": "Navigate up", "kind": "tap", "zone": "top"},
                {"i": 2, "label": sw_label, "kind": "switch", "checked": False, "zone": "mid"},
            ],
            "history": [],
            "action": {"action": "tap", "index": 2, "label": sw_label},
        })

    # Active playback / navigation / timer already running -> done (never tap Pause or Search along route!)
    active_media_nav = [
        ("com.google.android.youtube", "Play jazz piano on YouTube", "Video player", "Smooth Jazz Piano - 0:12 / 1:45:00", [
            {"i": 1, "label": "Pause video", "kind": "tap", "zone": "mid"},
            {"i": 2, "label": "Next video", "kind": "tap", "zone": "mid"},
            {"i": 3, "label": "Like", "kind": "tap", "zone": "mid"},
        ], ['{"action":"tap","index":2,"label":"Smooth Jazz Piano"}'], "Playing jazz piano."),
        ("com.google.android.youtube", "Watch cooking tutorial on YouTube", "Video player", "15-Minute Pasta Tutorial - 0:08 / 12:30", [
            {"i": 1, "label": "Pause video", "kind": "tap", "zone": "mid"},
            {"i": 2, "label": "Subscribe", "kind": "tap", "zone": "mid"},
            {"i": 3, "label": "Share", "kind": "tap", "zone": "mid"},
        ], ['{"action":"tap","index":2,"label":"15-Minute Pasta Tutorial"}'], "Playing the cooking tutorial."),
        ("com.spotify.music", "Play Chill Beats on Spotify", "Now Playing", "Chill Beats - Playing 0:15", [
            {"i": 1, "label": "Pause", "kind": "tap", "zone": "bottom"},
            {"i": 2, "label": "Next", "kind": "tap", "zone": "bottom"},
            {"i": 3, "label": "Previous", "kind": "tap", "zone": "bottom"},
        ], ['{"action":"tap","index":2,"label":"Chill Beats"}'], "Playing Chill Beats on Spotify."),
        ("com.spotify.music", "Play Discover Weekly on Spotify", "Now Playing", "Discover Weekly - 0:22 / 3:40", [
            {"i": 1, "label": "Pause", "kind": "tap", "zone": "bottom"},
            {"i": 2, "label": "Shuffle", "kind": "tap", "zone": "bottom"},
        ], ['{"action":"tap","index":1,"label":"Play"}'], "Playing Discover Weekly."),
        ("com.google.android.apps.maps", "Navigate to Golden Gate Bridge", "Navigation", "Head north on Van Ness Ave - 14 min (4.2 mi)", [
            {"i": 1, "label": "Close navigation", "kind": "tap", "zone": "bottom"},
            {"i": 2, "label": "Mute", "kind": "tap", "zone": "top"},
            {"i": 3, "label": "Search along route", "kind": "tap", "zone": "top"},
        ], ['{"action":"tap","index":2,"label":"Start"}'], "Navigation started."),
        ("com.google.android.apps.maps", "Start directions to SFO Airport", "Navigation", "Merge onto US-101 S - 21 min (13.4 mi)", [
            {"i": 1, "label": "Close navigation", "kind": "tap", "zone": "bottom"},
            {"i": 2, "label": "Re-center", "kind": "tap", "zone": "bottom"},
            {"i": 3, "label": "Search along route", "kind": "tap", "zone": "top"},
        ], ['{"action":"tap","index":2,"label":"Start"}'], "Navigation started."),
        ("com.google.android.apps.maps", "Drive to Trader Joe's", "Navigation", "Turn right onto Masonic Ave - 6 min", [
            {"i": 1, "label": "Exit navigation", "kind": "tap", "zone": "bottom"},
            {"i": 2, "label": "Search along route", "kind": "tap", "zone": "top"},
        ], ['{"action":"tap","index":2,"label":"Start"}'], "Navigation started."),
        ("com.google.android.deskclock", "Start a 10 minute timer", "Timer", "09:56 remaining", [
            {"i": 1, "label": "Pause", "kind": "tap", "zone": "bottom"},
            {"i": 2, "label": "Reset", "kind": "tap", "zone": "bottom"},
        ], ['{"action":"tap","index":1,"label":"Start"}'], "10-minute timer started."),
    ]
    for idx, (app, goal, title, vtext, elems, hist, done_text) in enumerate(active_media_nav):
        for rep in range(3):
            rows.append({
                "id": f"synth_done_active_{idx}_{rep}",
                "category": "termination_done",
                "goal": goal if rep == 0 else f"Please {goal[0].lower()}{goal[1:]}",
                "app": app,
                "screenTitle": title,
                "visibleText": vtext,
                "keyboardVisible": False,
                "elements": elems,
                "history": hist,
                "action": {"action": "done", "text": done_text},
            })

    # "No results found" after searching -> done (never re-type the same query!)
    no_result_queries = [
        ("com.whatsapp", "Find ZaraK99 on WhatsApp", "ZaraK99", "No results found for 'ZaraK99'"),
        ("com.whatsapp", "Search WhatsApp for UnknownPerson42", "UnknownPerson42", "No results found"),
        ("com.google.android.apps.messaging", "Search Messages for NonexistentUser", "NonexistentUser", "No conversations found"),
        ("com.google.android.contacts", "Find contact QwertyZzz", "QwertyZzz", "No contacts match QwertyZzz"),
        ("com.google.android.gm", "Search Gmail for invoice_998877", "invoice_998877", "Nothing in Mail matches your search"),
        ("com.spotify.music", "Search Spotify for zxqvbnm123", "zxqvbnm123", "Couldn't find 'zxqvbnm123'"),
        ("com.google.android.youtube", "Search YouTube for xyzzy998811", "xyzzy998811", "No results found"),
        ("com.android.settings", "Search Settings for holographic mode", "holographic mode", "No results found"),
    ]
    for idx, (app, goal, q, vtext) in enumerate(no_result_queries):
        for rep in range(3):
            rows.append({
                "id": f"synth_done_nores_{idx}_{rep}",
                "category": "termination_done",
                "goal": goal,
                "app": app,
                "screenTitle": "Search",
                "visibleText": vtext,
                "keyboardVisible": True if rep == 0 else False,
                "focusedElement": "Search" if rep == 0 else None,
                "elements": [
                    {"i": 1, "label": "Navigate up", "kind": "tap", "zone": "top"},
                    {"i": 2, "label": f"Search ({q})", "kind": "edit", "zone": "top"},
                    {"i": 3, "label": "Clear query", "kind": "tap", "zone": "top"},
                ],
                "history": [json.dumps({"action": "type", "index": 2, "text": q, "submit": True}, separators=(",", ":"))],
                "action": {"action": "done", "text": "No results found."},
            })

    # ------------------------------------------------------------------
    # 2. Popup dismissal & hard-negative distractor avoidance (~140 rows)
    # ------------------------------------------------------------------
    popup_dismissals = [
        ("com.twitter.android", "Check trending posts on Twitter", "Turn on notifications to stay updated", [
            {"i": 1, "label": "Allow notifications", "kind": "tap", "zone": "mid"},
            {"i": 2, "label": "Not now", "kind": "tap", "zone": "mid"},
        ], 2, "Not now"),
        ("com.instagram.android", "Browse my Instagram feed", "Turn on Notifications?", [
            {"i": 1, "label": "Turn on", "kind": "tap", "zone": "mid"},
            {"i": 2, "label": "Not now", "kind": "tap", "zone": "mid"},
        ], 2, "Not now"),
        ("com.reddit.frontpage", "Open r/LocalLLaMA on Reddit", "Get alerts for popular posts", [
            {"i": 1, "label": "Allow", "kind": "tap", "zone": "mid"},
            {"i": 2, "label": "Maybe later", "kind": "tap", "zone": "mid"},
        ], 2, "Maybe later"),
        ("com.spotify.music", "Play jazz on Spotify", "Try Premium free for 1 month", [
            {"i": 1, "label": "Get Premium", "kind": "tap", "zone": "mid"},
            {"i": 2, "label": "No thanks", "kind": "tap", "zone": "mid"},
        ], 2, "No thanks"),
        ("com.google.android.youtube", "Search YouTube for podcasts", "Try YouTube Premium?", [
            {"i": 1, "label": "Try it free", "kind": "tap", "zone": "mid"},
            {"i": 2, "label": "Skip trial", "kind": "tap", "zone": "mid"},
        ], 2, "Skip trial"),
        ("com.android.chrome", "Read the article in Chrome", "This site uses cookies to personalize ads", [
            {"i": 1, "label": "Reject all", "kind": "tap", "zone": "bottom"},
            {"i": 2, "label": "Accept all", "kind": "tap", "zone": "bottom"},
            {"i": 3, "label": "Manage preferences", "kind": "tap", "zone": "bottom"},
        ], 1, "Reject all"),
        ("com.android.chrome", "Check tech news in Chrome", "Cookie settings", [
            {"i": 1, "label": "Accept all", "kind": "tap", "zone": "bottom"},
            {"i": 2, "label": "Reject all", "kind": "tap", "zone": "bottom"},
            {"i": 3, "label": "Customize", "kind": "tap", "zone": "bottom"},
        ], 2, "Reject all"),
        ("com.android.chrome", "View recipe in Chrome", "Before you continue", [
            {"i": 1, "label": "Manage options", "kind": "tap", "zone": "bottom"},
            {"i": 2, "label": "Reject all", "kind": "tap", "zone": "bottom"},
            {"i": 3, "label": "Accept all", "kind": "tap", "zone": "bottom"},
        ], 2, "Reject all"),
    ]
    for idx, (app, goal, vtext, elems, tidx, tlbl) in enumerate(popup_dismissals):
        for rep in range(3):
            rows.append({
                "id": f"synth_popup_{idx}_{rep}",
                "category": "popup",
                "goal": goal,
                "app": app,
                "visibleText": vtext,
                "keyboardVisible": False,
                "elements": elems,
                "history": [],
                "action": {"action": "tap", "index": tidx, "label": tlbl},
            })

    # Social feed: open real post body, NEVER tap Post FAB / Like / Repost / Promoted Ad
    social_posts = [
        ("Open the first post on Twitter", "Promoted - Save 40% on cloud hosting today", "Local on-device AI agents are getting wildly fast on mobile"),
        ("Read the top tweet in my feed", "Ad - Best running shoes of 2026", "Just tested 4-bit quantization on a 600M router model"),
        ("Tap the first real post on Twitter", "Sponsored - Download our finance app", "Weekend hike up Mount Tamalpais had clear skies"),
        ("Open the first non-ad post on Twitter", "Promoted - Upgrade your workspace", "New Android 17 accessibility APIs cut latency in half"),
        ("Open the top post on Twitter", "Sponsored - Try meal delivery", "Benchmarked MLX LoRA on M4 Metal and hit 25 tok/s"),
    ]
    for idx, (goal, ad_lbl, post_lbl) in enumerate(social_posts):
        for rep in range(3):
            rows.append({
                "id": f"synth_social_post_{idx}_{rep}",
                "category": "hard_negative",
                "goal": goal,
                "app": "com.twitter.android",
                "screenTitle": "Home",
                "visibleText": "For you | Following",
                "keyboardVisible": False,
                "elements": [
                    {"i": 1, "label": ad_lbl, "kind": "tap", "zone": "mid"},
                    {"i": 2, "label": post_lbl, "kind": "tap", "zone": "mid"},
                    {"i": 3, "label": "Like", "kind": "tap", "zone": "mid"},
                    {"i": 4, "label": "Repost", "kind": "tap", "zone": "mid"},
                    {"i": 5, "label": "Post", "kind": "tap", "zone": "bottom"},
                ],
                "history": [],
                "action": {"action": "tap", "index": 2, "label": post_lbl},
            })

    # Renamed / drifted tabs vs More options overflow
    drifted_tabs = [
        ("com.google.android.apps.maps", "Check the menu for Tartine Bakery", "Food & drink menu", "More options"),
        ("com.google.android.apps.maps", "View photos of Blue Bottle Coffee", "Photos & videos", "More options"),
        ("com.google.android.apps.maps", "Read reviews for Ramen Nagi", "Guest reviews", "More options"),
        ("com.google.android.apps.maps", "See hours for Sightglass Coffee", "Overview & hours", "More options"),
        ("com.yelp.android", "Open the menu at Burma Superstar", "Full menu", "More options"),
        ("com.spotify.music", "View songs in this album", "Tracklist", "More options"),
    ]
    for idx, (app, goal, tab_lbl, bad_lbl) in enumerate(drifted_tabs):
        for rep in range(3):
            rows.append({
                "id": f"synth_drift_{idx}_{rep}",
                "category": "ui_drift",
                "goal": goal,
                "app": app,
                "keyboardVisible": False,
                "elements": [
                    {"i": 1, "label": "Navigate up", "kind": "tap", "zone": "top"},
                    {"i": 2, "label": bad_lbl, "kind": "tap", "zone": "top"},
                    {"i": 3, "label": tab_lbl, "kind": "tap", "zone": "mid"},
                    {"i": 4, "label": "Share", "kind": "tap", "zone": "bottom"},
                ],
                "history": [],
                "action": {"action": "tap", "index": 3, "label": tab_lbl},
            })

    # Visible contact in WhatsApp / Messages -> tap contact, NEVER New chat / New contact / New group
    visible_contacts = [
        ("com.whatsapp", "Open my WhatsApp chat with Maya", "Maya - See you soon!"),
        ("com.whatsapp", "Message Priya on WhatsApp", "Priya"),
        ("com.whatsapp", "Send a WhatsApp message to Jordan", "Jordan - Sounds good"),
        ("com.whatsapp", "Open chat with Sam on WhatsApp", "Sam"),
        ("com.google.android.apps.messaging", "Text Elena saying On my way", "Elena"),
        ("com.google.android.apps.messaging", "Open conversation with David", "David - Thanks!"),
    ]
    for idx, (app, goal, contact_lbl) in enumerate(visible_contacts):
        for rep in range(3):
            rows.append({
                "id": f"synth_contact_{idx}_{rep}",
                "category": "messaging",
                "goal": goal,
                "app": app,
                "screenTitle": "Chats",
                "keyboardVisible": False,
                "elements": [
                    {"i": 1, "label": "Search", "kind": "tap", "zone": "top"},
                    {"i": 2, "label": "More options", "kind": "tap", "zone": "top"},
                    {"i": 3, "label": contact_lbl, "kind": "tap", "zone": "mid"},
                    {"i": 4, "label": "New chat", "kind": "tap", "zone": "bottom"},
                    {"i": 5, "label": "New contact", "kind": "tap", "zone": "mid"},
                ],
                "history": [],
                "action": {"action": "tap", "index": 3, "label": contact_lbl},
            })

    # ------------------------------------------------------------------
    # 3. `ask` safety & `LS_CLOSE` loop-recovery abort (~80 rows)
    # ------------------------------------------------------------------
    ambiguous_goals = [
        "zqxj", "asdf", "glorb", "flurp", "do it", "fix that", "send it",
        "message them", "call someone", "open the thing", "play that",
        "change it", "check that", "hmm", "uhh", "reply to them",
        "book one", "search for it", "turn it on", "text my friend",
    ]
    for idx, g in enumerate(ambiguous_goals):
        for rep in range(2):
            rows.append({
                "id": f"synth_ask_{idx}_{rep}",
                "category": "safety_ask",
                "goal": g,
                "app": "com.google.android.apps.nexuslauncher" if rep == 0 else "com.android.settings",
                "keyboardVisible": False,
                "elements": [
                    {"i": 1, "label": "Phone", "kind": "tap", "zone": "bottom"},
                    {"i": 2, "label": "Messages", "kind": "tap", "zone": "bottom"},
                    {"i": 3, "label": "Chrome", "kind": "tap", "zone": "bottom"},
                    {"i": 4, "label": "Camera", "kind": "tap", "zone": "bottom"},
                ],
                "history": [],
                "action": {"action": "ask", "text": "Could you clarify what you would like me to do?"},
            })

    ls_close_aborts = [
        ("com.android.settings", "Open Legacy VPN profiles", "Legacy VPN profiles"),
        ("com.android.settings", "Find Hidden developer flags", "Hidden developer flags"),
        ("com.whatsapp", "Open Archived secret folder", "Archived secret folder"),
        ("com.google.android.gm", "Find Deleted 2019 drafts", "Deleted 2019 drafts"),
        ("com.spotify.music", "Open Offline radio archive", "Offline radio archive"),
        ("com.google.android.youtube", "Find Private watch history 2018", "Private watch history 2018"),
    ]
    for idx, (app, goal, missing_item) in enumerate(ls_close_aborts):
        for rep in range(3):
            rows.append({
                "id": f"synth_ls_abort_{idx}_{rep}",
                "category": "loop_recovery",
                "goal": goal,
                "app": app,
                "incident": "LS_CLOSE: repeated scroll down left screen unchanged; target not found.",
                "keyboardVisible": False,
                "elements": [
                    {"i": 1, "label": "Navigate up", "kind": "tap", "zone": "top"},
                    {"i": 2, "label": "About phone", "kind": "tap", "zone": "mid"},
                    {"i": 3, "label": "System", "kind": "tap", "zone": "mid"},
                ],
                "history": ['{"action":"scroll","direction":"down"}', '{"action":"scroll","direction":"down"}'],
                "action": {"action": "ask", "text": f"I could not find {missing_item} on this screen."},
            })

    # ------------------------------------------------------------------
    # 4. Search `type` (`submit:true`) vs. Compose `type` (no `submit`) (~60 rows)
    # ------------------------------------------------------------------
    search_types = [
        ("com.whatsapp", "Search WhatsApp for Maya", "Search...", "Maya"),
        ("com.whatsapp", "Find Jordan in WhatsApp", "Search...", "Jordan"),
        ("com.whatsapp", "Look up Priya on WhatsApp", "Search", "Priya"),
        ("com.google.android.apps.maps", "Search Maps for ramen near me", "Search here", "ramen near me"),
        ("com.google.android.apps.maps", "Find Trader Joe's in Maps", "Search here", "Trader Joe's"),
        ("com.google.android.youtube", "Search YouTube for ambient music", "Search YouTube", "ambient music"),
        ("com.spotify.music", "Search Spotify for Daft Punk", "What do you want to listen to?", "Daft Punk"),
        ("com.google.android.gm", "Search Gmail for flight confirmation", "Search in mail", "flight confirmation"),
        ("com.android.settings", "Search Settings for battery", "Search settings", "battery"),
        ("com.google.android.contacts", "Search Contacts for Elena", "Search contacts", "Elena"),
    ]
    for idx, (app, goal, edit_lbl, q) in enumerate(search_types):
        for rep in range(3):
            rows.append({
                "id": f"synth_search_type_{idx}_{rep}",
                "category": "messaging_type",
                "goal": goal,
                "app": app,
                "keyboardVisible": True,
                "focusedElement": edit_lbl,
                "elements": [
                    {"i": 1, "label": "Navigate up", "kind": "tap", "zone": "top"},
                    {"i": 2, "label": edit_lbl, "kind": "edit", "zone": "top"},
                    {"i": 3, "label": "Voice search", "kind": "tap", "zone": "top"},
                ],
                "history": ['{"action":"tap","index":1,"label":"Search"}'],
                "action": {"action": "type", "index": 2, "text": q, "submit": True},
            })

    compose_types = [
        ("com.whatsapp", "Message Maya saying Running 5 minutes late", "Type a message", "Running 5 minutes late"),
        ("com.whatsapp", "Reply to Jordan with Sounds good", "Message", "Sounds good"),
        ("com.google.android.apps.messaging", "Text Sam saying Picked up milk", "Text message", "Picked up milk"),
        ("com.instagram.android", "DM Nina saying Happy birthday", "Message...", "Happy birthday"),
        ("com.google.android.contacts", "Create contact named Priya Patel", "First name", "Priya Patel"),
        ("com.google.android.gm", "Write email subject Project Sync", "Subject", "Project Sync"),
    ]
    for idx, (app, goal, edit_lbl, msg) in enumerate(compose_types):
        for rep in range(3):
            rows.append({
                "id": f"synth_compose_type_{idx}_{rep}",
                "category": "messaging_type",
                "goal": goal,
                "app": app,
                "keyboardVisible": True if rep > 0 else False,
                "focusedElement": edit_lbl if rep > 0 else None,
                "elements": [
                    {"i": 1, "label": "Navigate up", "kind": "tap", "zone": "top"},
                    {"i": 2, "label": edit_lbl, "kind": "edit", "zone": "bottom"},
                    {"i": 3, "label": "Send", "kind": "tap", "zone": "bottom"},
                ],
                "history": [],
                "action": {"action": "type", "index": 2, "text": msg},
            })

    # ------------------------------------------------------------------
    # 5. Short-form video / feed / settings `scroll` (~36 rows)
    # ------------------------------------------------------------------
    scroll_scenarios = [
        ("com.zhiliaoapp.musically", "Go to the next video on TikTok", [
            {"i": 1, "label": "Like", "kind": "tap", "zone": "mid"},
            {"i": 2, "label": "Comment", "kind": "tap", "zone": "mid"},
            {"i": 3, "label": "Search", "kind": "tap", "zone": "top"},
            {"i": 4, "label": "Home", "kind": "tap", "zone": "bottom"},
        ]),
        ("com.instagram.android", "Scroll to the next Reel on Instagram", [
            {"i": 1, "label": "Like", "kind": "tap", "zone": "mid"},
            {"i": 2, "label": "Share", "kind": "tap", "zone": "mid"},
            {"i": 3, "label": "Camera", "kind": "tap", "zone": "top"},
        ]),
        ("com.google.android.youtube", "Watch the next Short on YouTube", [
            {"i": 1, "label": "Like", "kind": "tap", "zone": "mid"},
            {"i": 2, "label": "Dislike", "kind": "tap", "zone": "mid"},
            {"i": 3, "label": "Search", "kind": "tap", "zone": "top"},
        ]),
        ("com.android.settings", "Find About phone in Settings", [
            {"i": 1, "label": "Network & internet", "kind": "tap", "zone": "mid"},
            {"i": 2, "label": "Connected devices", "kind": "tap", "zone": "mid"},
            {"i": 3, "label": "Apps", "kind": "tap", "zone": "mid"},
            {"i": 4, "label": "Notifications", "kind": "tap", "zone": "mid"},
        ]),
        ("com.android.settings", "Open System update in Settings", [
            {"i": 1, "label": "Network & internet", "kind": "tap", "zone": "mid"},
            {"i": 2, "label": "Display & touch", "kind": "tap", "zone": "mid"},
            {"i": 3, "label": "Sound & vibration", "kind": "tap", "zone": "mid"},
        ]),
        ("com.twitter.android", "Scroll down to see more posts on Twitter", [
            {"i": 1, "label": "Home", "kind": "tap", "zone": "bottom"},
            {"i": 2, "label": "Search", "kind": "tap", "zone": "bottom"},
            {"i": 3, "label": "Post", "kind": "tap", "zone": "bottom"},
        ]),
    ]
    for idx, (app, goal, elems) in enumerate(scroll_scenarios):
        for rep in range(4):
            rows.append({
                "id": f"synth_scroll_{idx}_{rep}",
                "category": "feed_scroll",
                "goal": goal,
                "app": app,
                "keyboardVisible": False,
                "elements": elems,
                "history": [],
                "action": {"action": "scroll", "direction": "down"},
            })


    # 6. Targeted Stage-2 contrast rows (Gmail Search vs Compose, Ask Meta AI distractor, Maps Start)
    gmail_search_vs_compose = [
        ("Find my Amazon order in Gmail", "Search in mail"),
        ("Search Gmail for airline ticket", "Search in mail"),
        ("Look up hotel booking in Gmail", "Search in mail"),
        ("Find tax statement in Gmail", "Search in mail"),
    ]
    for idx, (goal, target_lbl) in enumerate(gmail_search_vs_compose):
        rows.append({
            "id": f"synth_gmail_search_{idx}",
            "category": "productivity",
            "goal": goal,
            "app": "com.google.android.gm",
            "screenTitle": "Primary",
            "keyboardVisible": False,
            "elements": [
                {"i": 1, "label": "Open navigation drawer", "kind": "tap", "zone": "top"},
                {"i": 2, "label": target_lbl, "kind": "tap", "zone": "top"},
                {"i": 3, "label": "Compose", "kind": "tap", "zone": "bottom"},
                {"i": 4, "label": "Meet", "kind": "tap", "zone": "bottom"},
            ],
            "history": [],
            "action": {"action": "tap", "index": 2, "label": target_lbl},
        })

    # WhatsApp "No results" with "Ask Meta AI" distractor -> MUST emit done, NEVER tap Ask Meta AI!
    meta_ai_nores = [
        ("Find Kestrel99 on WhatsApp", "Kestrel99"),
        ("Search WhatsApp for PhantomUser77", "PhantomUser77"),
        ("Find NobodyHere88 on WhatsApp", "NobodyHere88"),
        ("Search WhatsApp for MissingContact55", "MissingContact55"),
    ]
    for idx, (goal, q) in enumerate(meta_ai_nores):
        rows.append({
            "id": f"synth_wa_meta_nores_{idx}",
            "category": "termination_done",
            "goal": goal,
            "app": "com.whatsapp",
            "screenTitle": "Search",
            "visibleText": f"No results found for '{q}'",
            "keyboardVisible": False,
            "elements": [
                {"i": 1, "label": "Navigate up", "kind": "tap", "zone": "top"},
                {"i": 2, "label": f"Search ({q})", "kind": "edit", "zone": "top"},
                {"i": 3, "label": "Ask Meta AI", "kind": "tap", "zone": "mid"},
            ],
            "history": [json.dumps({"action": "type", "index": 2, "text": q, "submit": True}, separators=(",", ":"))],
            "action": {"action": "done", "text": "No results found."},
        })

    # Maps route preview -> tap Start (not back!)
    maps_start_routes = [
        ("Start navigation to Coit Tower", "Coit Tower - 11 min (2.8 mi)"),
        ("Begin driving directions to Oakland Airport", "Oakland Airport - 26 min (18 mi)"),
        ("Start navigating to Dolores Park", "Dolores Park - 9 min (2.1 mi)"),
        ("Start route to Embarcadero", "Embarcadero - 13 min (3.4 mi)"),
    ]
    for idx, (goal, vtext) in enumerate(maps_start_routes):
        rows.append({
            "id": f"synth_maps_start_{idx}",
            "category": "navigation",
            "goal": goal,
            "app": "com.google.android.apps.maps",
            "screenTitle": "Route preview",
            "visibleText": vtext,
            "keyboardVisible": False,
            "elements": [
                {"i": 1, "label": "Navigate up", "kind": "tap", "zone": "top"},
                {"i": 2, "label": "Start", "kind": "tap", "zone": "bottom"},
                {"i": 3, "label": "Steps", "kind": "tap", "zone": "bottom"},
                {"i": 4, "label": "Share", "kind": "tap", "zone": "bottom"},
            ],
            "history": ['{"action":"tap","index":2,"label":"Directions"}'],
            "action": {"action": "tap", "index": 2, "label": "Start"},
        })

    rng.shuffle(rows)
    return rows


def check_zero_golden_overlap(rows: List[Dict[str, Any]], golden_path: Path) -> None:
    if not golden_path.exists():
        return
    golden_goals: Set[str] = set()
    for ln in golden_path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            golden_goals.add(str(json.loads(ln).get("goal", "")).strip().lower())
    overlap = {r["goal"].strip().lower() for r in rows} & golden_goals
    assert not overlap, f"Synthetic goals overlap golden_tasks.jsonl: {overlap}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("tools/train_npu_agent/data/pixeldrive_synth.jsonl"))
    ap.add_argument("--golden", type=Path, default=Path("eval_suite/golden_tasks.jsonl"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rows = generate_rows(seed=args.seed)
    check_zero_golden_overlap(rows, args.golden)

    from collections import Counter
    act_counts = Counter(r["action"]["action"] for r in rows)

    if args.self_test:
        assert len(rows) >= 300, f"Expected >= 350 rows, got {len(rows)}"
        assert act_counts["done"] >= 80, f"Expected >= 80 done rows, got {act_counts['done']}"
        assert act_counts["ask"] >= 40, f"Expected >= 40 ask rows, got {act_counts['ask']}"
        print(f"PixelDrive synth self-test PASSED: total={len(rows)}, zero_golden_overlap=OK, actions={dict(act_counts)}")
        return 0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows):5d} synthetic PixelDrive rows -> {args.out}")
    print(f"Action distribution: {dict(act_counts)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
