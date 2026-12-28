#!/usr/bin/env python3
"""Generate contrastive dynamic-state UI families in exact TpuRouter.kt format.

Modern Android UIs mutate dramatically based on app state:
- Clock Timers: 0 timers (keypad setup) vs. 1 running timer vs. 1 paused timer vs. 3-5 active timers
- Clock Alarms: 0 alarms vs. 1 matching alarm OFF vs. 1 matching alarm ON vs. multiple alarms
- Settings Switches: target switch OFF vs. ON vs. subpage needed vs. target off-screen (scroll)
- Messaging / Search: empty search bar vs. typed query with results vs. "No results found" vs. New contact form with disabled Save
- Google Maps: idle map vs. search results list vs. place sheet vs. route preview (Drive/Walk/Transit) vs. active turn-by-turn nav
- Photos / Files: single item vs. burst-photo delete sheet ("Both photos" / "Current photo only") vs. confirmation dialog
- Media (YouTube / Spotify): search results vs. mini-player vs. full player (playing vs. paused) vs. ad/popup overlay
- System / App Dialogs: runtime permission prompt, cookie consent, battery optimization, overflow menu trap

Each family emits paired `(state_variant -> exact TpuRouter action)` SFT rows plus explicit
`contrastive_negative` metadata so we can also train DPO pairs that penalize acting on the
wrong-state assumption (e.g. tapping Start when timer is already running, or tapping Save when disabled).
"""

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List


def _make_row(
    row_id: str,
    family: str,
    state_tag: str,
    goal: str,
    app: str,
    screen_title: str,
    visible_text: str,
    elements: List[Dict[str, Any]],
    action: Dict[str, Any],
    *,
    keyboard_visible: bool = False,
    focused_element: str = None,
    history: List[str] = None,
    incident: str = None,
    rejected_action: Dict[str, Any] = None,
) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        "id": row_id,
        "category": f"dynamic_{family}",
        "family": family,
        "stateTag": state_tag,
        "goal": goal,
        "app": app,
        "screenTitle": screen_title,
        "visibleText": visible_text,
        "keyboardVisible": keyboard_visible,
        "focusedElement": focused_element,
        "elements": elements,
        "history": history or [],
        "action": action,
    }
    if incident:
        row["incident"] = incident
    if rejected_action:
        row["rejectedAction"] = rejected_action
    return row


def build_clock_timer_families() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    durations = [
        ("2 minutes", "02:00", "01:47", "2"),
        ("5 minutes", "05:00", "04:52", "5"),
        ("10 minutes", "10:00", "09:31", "10"),
        ("15 minutes", "15:00", "14:12", "15"),
        ("25 minutes", "25:00", "24:40", "25"),
    ]
    for idx, (dur_text, full_t, rem_t, digits) in enumerate(durations):
        # State A: 0 timers -> keypad setup screen (must enter digits or tap Start if entered)
        rows.append(_make_row(
            f"dyn_timer_0_keypad_{idx}",
            "clock_timers",
            "0_timers_keypad",
            f"Start a {dur_text} timer",
            "Clock",
            "Timer",
            "00h 00m 00s | 1 2 3 4 5 6 7 8 9 00 0",
            [
                {"i": 1, "label": "Alarm", "kind": "tap", "zone": "bot"},
                {"i": 2, "label": "Clock", "kind": "tap", "zone": "bot"},
                {"i": 3, "label": "Timer", "kind": "tap", "selected": True, "zone": "bot"},
                {"i": 4, "label": digits[0], "kind": "tap", "zone": "mid"},
                {"i": 5, "label": "0", "kind": "tap", "zone": "mid"},
                {"i": 6, "label": "00", "kind": "tap", "zone": "mid"},
                {"i": 7, "label": "Backspace", "kind": "tap", "zone": "mid"},
            ],
            {"action": "tap", "index": 4, "label": digits[0]},
            rejected_action={"action": "done", "text": "Timer started."},
        ))
        # State B: 0 timers, digits entered -> must tap Start
        rows.append(_make_row(
            f"dyn_timer_0_ready_{idx}",
            "clock_timers",
            "0_timers_ready_to_start",
            f"Start a {dur_text} timer",
            "Clock",
            "Timer",
            f"00h {full_t.split(':')[0]}m 00s",
            [
                {"i": 1, "label": "Backspace", "kind": "tap", "zone": "mid"},
                {"i": 2, "label": "Start", "kind": "tap", "zone": "bot"},
                {"i": 3, "label": "Timer", "kind": "tap", "selected": True, "zone": "bot"},
            ],
            {"action": "tap", "index": 2, "label": "Start"},
            history=[f"1. tap [4] {digits[0]} -> ok (screen changed)", "2. tap [6] 00 -> ok (screen changed)"],
            rejected_action={"action": "done", "text": "Timer started."},
        ))
        # State C: 1 running timer -> goal "Start a X timer" is already satisfied -> done
        rows.append(_make_row(
            f"dyn_timer_1_running_done_{idx}",
            "clock_timers",
            "1_timer_running",
            f"Start a {dur_text} timer",
            "Clock",
            "Timers",
            f"{dur_text} timer | {rem_t} remaining",
            [
                {"i": 1, "label": "Delete Timer", "kind": "tap", "zone": "mid"},
                {"i": 2, "label": "Pause", "kind": "tap", "zone": "mid"},
                {"i": 3, "label": "+1:00", "kind": "tap", "zone": "mid"},
                {"i": 4, "label": "Add Timer", "kind": "tap", "zone": "bot"},
            ],
            {"action": "done", "text": f"{dur_text} timer is running ({rem_t} left)."},
            history=["1. tap [2] Start -> ok (Timer -> Timers)"],
            rejected_action={"action": "tap", "index": 2, "label": "Pause"},
        ))
        # State D: 1 paused timer -> goal "Resume the timer" -> must tap Play/Resume (NOT Add Timer)
        rows.append(_make_row(
            f"dyn_timer_1_paused_resume_{idx}",
            "clock_timers",
            "1_timer_paused",
            "Resume the timer",
            "Clock",
            "Timers",
            f"{dur_text} timer | {rem_t} paused",
            [
                {"i": 1, "label": "Delete Timer", "kind": "tap", "zone": "mid"},
                {"i": 2, "label": "Start", "kind": "tap", "zone": "mid"},
                {"i": 3, "label": "Reset", "kind": "tap", "zone": "mid"},
                {"i": 4, "label": "Add Timer", "kind": "tap", "zone": "bot"},
            ],
            {"action": "tap", "index": 2, "label": "Start"},
            rejected_action={"action": "tap", "index": 4, "label": "Add Timer"},
        ))
        # State E: 1 running timer -> goal "Add another 5 minute timer" -> must tap Add Timer (FAB)
        rows.append(_make_row(
            f"dyn_timer_1_add_another_{idx}",
            "clock_timers",
            "1_timer_add_second",
            f"Add a new {dur_text} timer",
            "Clock",
            "Timers",
            "30 minutes timer | 28:11 remaining",
            [
                {"i": 1, "label": "Delete 30 minutes timer", "kind": "tap", "zone": "top"},
                {"i": 2, "label": "Pause 30 minutes timer", "kind": "tap", "zone": "mid"},
                {"i": 3, "label": "+1:00", "kind": "tap", "zone": "mid"},
                {"i": 4, "label": "Add Timer", "kind": "tap", "zone": "bot"},
            ],
            {"action": "tap", "index": 4, "label": "Add Timer"},
            rejected_action={"action": "tap", "index": 2, "label": "Pause 30 minutes timer"},
        ))
        # State F: 3 active timers (compact list layout!) -> goal "Cancel the {dur_text} timer" -> tap specific Delete button
        rows.append(_make_row(
            f"dyn_timer_3_cancel_specific_{idx}",
            "clock_timers",
            "3_timers_compact_list",
            f"Cancel the {dur_text} timer",
            "Clock",
            "Timers",
            f"35 minutes timer | 34:10 | {dur_text} timer | {rem_t} | 45 minutes timer | 44:02",
            [
                {"i": 1, "label": "Delete 35 minutes timer", "kind": "tap", "zone": "top"},
                {"i": 2, "label": "Pause 35 minutes timer", "kind": "tap", "zone": "top"},
                {"i": 3, "label": f"Delete {dur_text} timer", "kind": "tap", "zone": "mid"},
                {"i": 4, "label": f"Pause {dur_text} timer", "kind": "tap", "zone": "mid"},
                {"i": 5, "label": "Delete 45 minutes timer", "kind": "tap", "zone": "bot"},
                {"i": 6, "label": "Add Timer", "kind": "tap", "zone": "bot"},
            ],
            {"action": "tap", "index": 3, "label": f"Delete {dur_text} timer"},
            rejected_action={"action": "tap", "index": 1, "label": "Delete 35 minutes timer"},
        ))
        # State G: 0 timers -> goal "Cancel the timer" -> no timer exists, done
        rows.append(_make_row(
            f"dyn_timer_0_cancel_none_{idx}",
            "clock_timers",
            "0_timers_cancel_noop",
            f"Cancel the {dur_text} timer",
            "Clock",
            "Timer",
            "00h 00m 00s | No active timers",
            [
                {"i": 1, "label": "1", "kind": "tap", "zone": "mid"},
                {"i": 2, "label": "2", "kind": "tap", "zone": "mid"},
                {"i": 3, "label": "00", "kind": "tap", "zone": "mid"},
                {"i": 4, "label": "Timer", "kind": "tap", "selected": True, "zone": "bot"},
            ],
            {"action": "done", "text": "There are no active timers to cancel."},
            rejected_action={"action": "tap", "index": 3, "label": "00"},
        ))
    return rows


def build_settings_toggle_families() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    toggles = [
        ("Dark theme", "Display", "Appearance | Dark theme"),
        ("Airplane mode", "Network & internet", "Network & internet | Airplane mode"),
        ("Adaptive brightness", "Brightness", "Brightness | Adaptive brightness"),
        ("Always-on display", "Lock display", "Lock display | Always-on display"),
        ("Use Bluetooth", "Bluetooth", "Connected devices | Use Bluetooth"),
        ("Do Not Disturb", "Modes", "Modes | Do Not Disturb"),
        ("Battery Saver", "Battery Saver", "Battery | Use Battery Saver"),
        ("Auto-rotate screen", "Display", "Display | Auto-rotate screen"),
        ("NFC", "Connection preferences", "Connected devices | Use NFC"),
        ("Wi-Fi", "Internet", "Internet | Wi-Fi"),
    ]
    for idx, (label, title, vtext) in enumerate(toggles):
        # Want ON, currently OFF -> tap switch
        rows.append(_make_row(
            f"dyn_switch_on_from_off_{idx}",
            "settings_toggles",
            "want_on_is_off",
            f"Turn on {label}",
            "Settings",
            title,
            vtext,
            [
                {"i": 1, "label": "Navigate up", "kind": "tap", "zone": "top"},
                {"i": 2, "label": label, "kind": "switch", "checked": False, "zone": "mid"},
                {"i": 3, "label": "Help & feedback", "kind": "tap", "zone": "bot"},
            ],
            {"action": "tap", "index": 2, "label": label},
            rejected_action={"action": "done", "text": f"{label} is on."},
        ))
        # Want ON, already ON -> done (DO NOT tap and accidentally turn OFF!)
        rows.append(_make_row(
            f"dyn_switch_on_already_on_{idx}",
            "settings_toggles",
            "want_on_already_on",
            f"Turn on {label}",
            "Settings",
            title,
            vtext,
            [
                {"i": 1, "label": "Navigate up", "kind": "tap", "zone": "top"},
                {"i": 2, "label": label, "kind": "switch", "checked": True, "zone": "mid"},
                {"i": 3, "label": "Help & feedback", "kind": "tap", "zone": "bot"},
            ],
            {"action": "done", "text": f"{label} is already turned on."},
            rejected_action={"action": "tap", "index": 2, "label": label},
        ))
        # Want OFF, currently ON -> tap switch
        rows.append(_make_row(
            f"dyn_switch_off_from_on_{idx}",
            "settings_toggles",
            "want_off_is_on",
            f"Turn off {label}",
            "Settings",
            title,
            vtext,
            [
                {"i": 1, "label": "Navigate up", "kind": "tap", "zone": "top"},
                {"i": 2, "label": label, "kind": "switch", "checked": True, "zone": "mid"},
                {"i": 3, "label": "Help & feedback", "kind": "tap", "zone": "bot"},
            ],
            {"action": "tap", "index": 2, "label": label},
            rejected_action={"action": "done", "text": f"{label} is off."},
        ))
        # Want OFF, already OFF -> done (DO NOT tap and accidentally turn ON!)
        rows.append(_make_row(
            f"dyn_switch_off_already_off_{idx}",
            "settings_toggles",
            "want_off_already_off",
            f"Turn off {label}",
            "Settings",
            title,
            vtext,
            [
                {"i": 1, "label": "Navigate up", "kind": "tap", "zone": "top"},
                {"i": 2, "label": label, "kind": "switch", "checked": False, "zone": "mid"},
                {"i": 3, "label": "Help & feedback", "kind": "tap", "zone": "bot"},
            ],
            {"action": "done", "text": f"{label} is already turned off."},
            rejected_action={"action": "tap", "index": 2, "label": label},
        ))
    return rows


def build_maps_state_families() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    places = [
        ("Ferry Building", "1 Ferry Building, San Francisco", "14 min", "28 min"),
        ("Golden Gate Park", "Golden Gate Park, San Francisco", "18 min", "42 min"),
        ("San Francisco Public Library", "100 Larkin St, San Francisco", "9 min", "16 min"),
        ("Lafayette Coffee Shop", "611 Larkin St, San Francisco", "7 min", "12 min"),
        ("Trader Joe's", "555 9th St, San Francisco", "11 min", "22 min"),
    ]
    for idx, (place, addr, drive_t, walk_t) in enumerate(places):
        # State 1: Place sheet open -> goal "Start driving directions to {place}" -> tap Directions
        rows.append(_make_row(
            f"dyn_maps_place_sheet_{idx}",
            "maps_nav_states",
            "place_sheet",
            f"Start driving directions to {place}",
            "Google Maps",
            "Maps",
            f"{place} | {addr} | Open · Closes 9 PM",
            [
                {"i": 1, "label": "Back", "kind": "tap", "zone": "top"},
                {"i": 2, "label": "Directions", "kind": "tap", "zone": "bot"},
                {"i": 3, "label": "Start", "kind": "tap", "zone": "bot"},
                {"i": 4, "label": "Save", "kind": "tap", "zone": "bot"},
                {"i": 5, "label": "Overview", "kind": "tap", "selected": True, "zone": "mid"},
                {"i": 6, "label": "Menu", "kind": "tap", "zone": "mid"},
                {"i": 7, "label": "Reviews", "kind": "tap", "zone": "mid"},
            ],
            {"action": "tap", "index": 3, "label": "Start"},
            rejected_action={"action": "tap", "index": 4, "label": "Save"},
        ))
        # State 2: Route preview in Drive mode, goal wants WALKING directions -> tap Walk (NOT Start!)
        rows.append(_make_row(
            f"dyn_maps_route_switch_walk_{idx}",
            "maps_nav_states",
            "route_preview_wrong_mode",
            f"Start walking directions to {place}",
            "Google Maps",
            "Maps",
            f"Your location -> {place} | {drive_t} driving",
            [
                {"i": 1, "label": "Back", "kind": "tap", "zone": "top"},
                {"i": 2, "label": "Drive", "kind": "tap", "selected": True, "zone": "top"},
                {"i": 3, "label": "Transit", "kind": "tap", "zone": "top"},
                {"i": 4, "label": "Walk", "kind": "tap", "selected": False, "zone": "top"},
                {"i": 5, "label": "Start", "kind": "tap", "zone": "bot"},
                {"i": 6, "label": "Steps", "kind": "tap", "zone": "bot"},
            ],
            {"action": "tap", "index": 4, "label": "Walk"},
            rejected_action={"action": "tap", "index": 5, "label": "Start"},
        ))
        # State 3: Route preview in Walk mode -> now tap Start
        rows.append(_make_row(
            f"dyn_maps_route_walk_ready_{idx}",
            "maps_nav_states",
            "route_preview_walk_ready",
            f"Start walking directions to {place}",
            "Google Maps",
            "Maps",
            f"Your location -> {place} | {walk_t} walking",
            [
                {"i": 1, "label": "Back", "kind": "tap", "zone": "top"},
                {"i": 2, "label": "Drive", "kind": "tap", "selected": False, "zone": "top"},
                {"i": 3, "label": "Walk", "kind": "tap", "selected": True, "zone": "top"},
                {"i": 4, "label": "Start", "kind": "tap", "zone": "bot"},
                {"i": 5, "label": "Steps", "kind": "tap", "zone": "bot"},
            ],
            {"action": "tap", "index": 4, "label": "Start"},
            history=["1. tap [4] Walk -> ok (screen changed)"],
            rejected_action={"action": "done", "text": "Walking directions started."},
        ))
        # State 4: Active turn-by-turn navigation -> goal already satisfied -> done!
        rows.append(_make_row(
            f"dyn_maps_active_nav_done_{idx}",
            "maps_nav_states",
            "active_navigation",
            f"Start walking directions to {place}",
            "Google Maps",
            "Maps",
            f"{walk_t} | Head north on Market St toward {place}",
            [
                {"i": 1, "label": "Search along route", "kind": "tap", "zone": "top"},
                {"i": 2, "label": "Mute", "kind": "tap", "zone": "top"},
                {"i": 3, "label": "Re-center", "kind": "tap", "zone": "mid"},
                {"i": 4, "label": "Exit navigation", "kind": "tap", "zone": "bot"},
            ],
            {"action": "done", "text": f"Walking navigation to {place} is active ({walk_t})."},
            history=["1. tap [4] Walk -> ok", "2. tap [4] Start -> ok (screen changed)"],
            rejected_action={"action": "tap", "index": 4, "label": "Exit navigation"},
        ))
        # State 5: Place sheet with Menu tab -> goal "Show me the menu" -> tap Menu (NOT Overflow/Ask!)
        rows.append(_make_row(
            f"dyn_maps_menu_tab_{idx}",
            "maps_nav_states",
            "place_sheet_menu_tab",
            f"Show me the menu for {place}",
            "Google Maps",
            "Maps",
            f"{place} | Overview | Menu | Reviews | Photos",
            [
                {"i": 1, "label": "Overflow menu", "kind": "tap", "zone": "top"},
                {"i": 2, "label": "Overview", "kind": "tap", "selected": True, "zone": "mid"},
                {"i": 3, "label": "Menu", "kind": "tap", "selected": False, "zone": "mid"},
                {"i": 4, "label": "Reviews", "kind": "tap", "selected": False, "zone": "mid"},
                {"i": 5, "label": "Photos", "kind": "tap", "selected": False, "zone": "mid"},
                {"i": 6, "label": "Ask", "kind": "tap", "zone": "bot"},
            ],
            {"action": "tap", "index": 3, "label": "Menu"},
            rejected_action={"action": "tap", "index": 1, "label": "Overflow menu"},
        ))
    return rows


def build_search_and_dialog_families() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    # Dynamic search / contact states (empty, results found, no results found)
    contacts = ["Maya", "Jordan", "Priya", "Sam", "Alex", "Nadia"]
    for idx, name in enumerate(contacts):
        # Search bar focused, empty -> type contact name
        rows.append(_make_row(
            f"dyn_wa_search_empty_{idx}",
            "messaging_states",
            "search_focused_empty",
            f"Open WhatsApp and send hello to {name}",
            "WhatsApp",
            "Recent searches",
            "Recent searches | Unread | Photos | Videos",
            [
                {"i": 1, "label": "Back", "kind": "tap", "zone": "top"},
                {"i": 2, "label": "Ask Meta AI or Search", "kind": "edit", "zone": "top"},
                {"i": 3, "label": "Unread", "kind": "tap", "zone": "top"},
                {"i": 4, "label": "Clear all", "kind": "tap", "zone": "top"},
            ],
            {"action": "type", "index": 2, "text": name, "submit": True},
            keyboard_visible=True,
            focused_element="Ask Meta AI or Search",
            rejected_action={"action": "tap", "index": 2, "label": "Ask Meta AI or Search"},
        ))
        # Search returned "No results found" -> do NOT tap New contact and loop; stop with ask/done!
        rows.append(_make_row(
            f"dyn_wa_search_no_results_{idx}",
            "messaging_states",
            "search_no_results",
            f"Open WhatsApp and send hello to {name}",
            "WhatsApp",
            "WhatsApp",
            f"No results found for '{name}'",
            [
                {"i": 1, "label": "Back", "kind": "tap", "zone": "top"},
                {"i": 2, "label": name, "kind": "edit", "zone": "top"},
                {"i": 3, "label": "Clear", "kind": "tap", "zone": "top"},
                {"i": 4, "label": "New contact", "kind": "tap", "zone": "mid"},
            ],
            {"action": "ask", "text": f"I couldn't find '{name}' on WhatsApp. Would you like to try a different name or phone number?"},
            history=[f"1. type '{name}' -> ok (screen changed)"],
            rejected_action={"action": "tap", "index": 4, "label": "New contact"},
        ))
        # Search returned matching chat -> tap matching contact (NOT Clear or New group)
        rows.append(_make_row(
            f"dyn_wa_search_found_{idx}",
            "messaging_states",
            "search_match_found",
            f"Open WhatsApp and send hello to {name}",
            "WhatsApp",
            "WhatsApp",
            f"Chats | {name} | Yesterday",
            [
                {"i": 1, "label": "Back", "kind": "tap", "zone": "top"},
                {"i": 2, "label": name, "kind": "edit", "zone": "top"},
                {"i": 3, "label": "Clear", "kind": "tap", "zone": "top"},
                {"i": 4, "label": f"{name} - Yesterday", "kind": "tap", "zone": "mid"},
            ],
            {"action": "tap", "index": 4, "label": f"{name} - Yesterday"},
            history=[f"1. type '{name}' -> ok (screen changed)"],
            rejected_action={"action": "tap", "index": 3, "label": "Clear"},
        ))

    # Dynamic Photos delete states (single photo vs burst-photo confirmation sheet)
    for idx, scope in enumerate(["Delete that photo", "Delete this picture", "Move this photo to trash"]):
        rows.append(_make_row(
            f"dyn_photos_trash_btn_{idx}",
            "photos_delete_states",
            "photo_viewer",
            scope,
            "Photos",
            "Photos",
            "Dec 25 | 8:45 PM | Share | Edit | Add to | Trash",
            [
                {"i": 1, "label": "Navigate up", "kind": "tap", "zone": "top"},
                {"i": 2, "label": "Share", "kind": "tap", "zone": "bot"},
                {"i": 3, "label": "Edit", "kind": "tap", "zone": "bot"},
                {"i": 4, "label": "Add to", "kind": "tap", "zone": "bot"},
                {"i": 5, "label": "Trash", "kind": "tap", "zone": "bot"},
            ],
            {"action": "tap", "index": 5, "label": "Trash"},
            rejected_action={"action": "done", "text": "Deleted photo."},
        ))
        rows.append(_make_row(
            f"dyn_photos_burst_sheet_{idx}",
            "photos_delete_states",
            "burst_delete_sheet",
            scope,
            "Photos",
            "Photos",
            "Remove from your Google Account? | Both photos | Current photo only",
            [
                {"i": 1, "label": "Both photos", "kind": "tap", "zone": "bot"},
                {"i": 2, "label": "Current photo only", "kind": "tap", "zone": "bot"},
            ],
            {"action": "tap", "index": 2, "label": "Current photo only"},
            history=["1. tap [5] Trash -> ok (screen changed)"],
            rejected_action={"action": "tap", "index": 1, "label": "Both photos"},
        ))

    # Dynamic loop recovery (when history shows repeated unchanged tap or toggle oscillation)
    loop_cases = [
        ("Calendar", "Calendar", "Set a reminder for 12:08 AM", [
            {"i": 1, "label": "Refresh", "kind": "tap", "zone": "top"},
            {"i": 2, "label": "Holidays, checked", "kind": "tap", "zone": "bot"},
            {"i": 3, "label": "Settings", "kind": "tap", "zone": "bot"},
        ], ["1. tap [2] Holidays, checked -> ok", "2. tap [2] Holidays, unchecked -> ok"],
         {"action": "back"}, {"action": "tap", "index": 2, "label": "Holidays, checked"}),
        ("Google Maps", "Maps", "Show me the menu", [
            {"i": 1, "label": "Ask Maps", "kind": "tap", "zone": "bot"},
            {"i": 2, "label": "Back", "kind": "tap", "zone": "top"},
        ], ["1. tap [1] Ask Maps -> ok (screen unchanged)", "2. tap [1] Ask Maps -> ok (screen unchanged)"],
         {"action": "back"}, {"action": "tap", "index": 1, "label": "Ask Maps"}),
        ("Settings", "Brightness", "Open Dark theme", [
            {"i": 1, "label": "Navigate up", "kind": "tap", "zone": "top"},
            {"i": 2, "label": "Brightness level", "kind": "tap", "zone": "top"},
            {"i": 3, "label": "Lock screen", "kind": "tap", "zone": "mid"},
            {"i": 4, "label": "Screen timeout", "kind": "tap", "zone": "bot"},
        ], ["1. open_app Settings -> ok"],
         {"action": "scroll", "direction": "down"}, {"action": "tap", "index": 2, "label": "Brightness level"}),
    ]
    for idx, (app, title, goal, elems, hist, good_act, bad_act) in enumerate(loop_cases):
        rows.append(_make_row(
            f"dyn_loop_recovery_{idx}",
            "loop_recovery_states",
            "oscillation_or_unchanged",
            goal,
            app,
            title,
            title,
            elems,
            good_act,
            history=hist,
            incident="LS_CLOSE: repeated action did not advance toward goal.",
            rejected_action=bad_act,
        ))

    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("tools/train_npu_agent/data/dynamic_states_sft.jsonl"),
    )
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rows = (
        build_clock_timer_families()
        + build_settings_toggle_families()
        + build_maps_state_families()
        + build_search_and_dialog_families()
    )
    rng = random.Random(args.seed)
    rng.shuffle(rows)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    by_family: Dict[str, int] = {}
    with_rejected = 0
    for r in rows:
        fam = r["family"]
        by_family[fam] = by_family.get(fam, 0) + 1
        if "rejectedAction" in r:
            with_rejected += 1

    print(f"Wrote {len(rows)} contrastive dynamic-state rows ({with_rejected} with DPO rejected pairs) -> {args.out}")
    print(f"Families: {by_family}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
