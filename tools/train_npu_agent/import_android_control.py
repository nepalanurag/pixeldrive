#!/usr/bin/env python3
"""Stream AndroidControl accessibility-tree trajectories into PixelDrive JSONL format.

Avoids downloading 100+ GB of PNG screenshots by streaming Parquet shards from HuggingFace
(e.g., `smolagents/android-control`), stripping image bytes in memory, mapping Android
accessibility-tree nodes + (x, y) actions into PixelDrive's exact `NpuAgentPrompt` schema,
and writing compact JSONL (~5-20 MB for 3,000-5,000 steps).

Also optionally generates PixelDrive-specific edge cases (`ask`, `type`, pre-`done` tap,
and `LS_CLOSE` loop recovery) that public Android datasets rarely cover.

Usage:
  # Offline self-test (no network):
  python3 tools/train_npu_agent/import_android_control.py --self-test

  # Stream 3,000 real AndroidControl steps + PixelDrive edge cases:
  .venv_mlx/bin/python tools/train_npu_agent/import_android_control.py \
      --max-steps 3000 \
      --out tools/train_npu_agent/data/android_control_steps.jsonl \
      --edge-cases-out tools/train_npu_agent/data/pixeldrive_edge_cases.jsonl
"""

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


_PB_STR_RE = re.compile(r'^\s*(class_name|text|content_description|hint_text|tooltip_text|resource_id|package_name):\s*"((?:\\.|[^"\\])*)"\s*$')
_PB_BOOL_RE = re.compile(r'^\s*(is_clickable|is_editable|is_checkable|is_checked|is_selected|is_focused|is_long_clickable|is_scrollable|is_visible_to_user|is_enabled):\s*(true|false)\s*$')
_PB_INT_RE = re.compile(r'^\s*(left|top|right|bottom|depth):\s*(-?\d+)\s*$')


def _parse_android_forest_text(pb_text: str) -> List[Dict[str, Any]]:
    """Parse Android Accessibility Forest protobuf-text (`screen_description`) into flat node dicts."""
    nodes: List[Dict[str, Any]] = []
    window_type = ""
    in_node = False
    in_bounds = False
    cur_node: Dict[str, Any] = {}
    cur_bounds: Dict[str, int] = {}

    for line in pb_text.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("window_type:"):
            window_type = s.split(":", 1)[1].strip()
            continue
        if s == "nodes {":
            in_node = True
            in_bounds = False
            cur_node = {}
            cur_bounds = {}
            continue
        if in_node and s == "bounds_in_screen {":
            in_bounds = True
            cur_bounds = {"left": 0, "top": 0, "right": 0, "bottom": 0}
            continue
        if in_bounds:
            if s == "}":
                cur_node["bounds_in_screen"] = cur_bounds
                in_bounds = False
                continue
            m = _PB_INT_RE.match(line)
            if m:
                cur_bounds[m.group(1)] = int(m.group(2))
            continue
        if in_node:
            if s == "}":
                # Keep only interactive/application windows (skip system status bar & IME).
                if window_type in ("", "TYPE_APPLICATION", "TYPE_ACCESSIBILITY_OVERLAY"):
                    if window_type != "TYPE_ACCESSIBILITY_OVERLAY":
                        nodes.append(cur_node)
                in_node = False
                cur_node = {}
                continue
            ms = _PB_STR_RE.match(line)
            if ms:
                val = ms.group(2).replace('\\"', '"').replace('\\\\', '\\')
                cur_node[ms.group(1)] = val
                continue
            mb = _PB_BOOL_RE.match(line)
            if mb:
                cur_node[mb.group(1)] = (mb.group(2) == "true")
                continue
            mi = _PB_INT_RE.match(line)
            if mi:
                cur_node[mi.group(1)] = int(mi.group(2))
                continue
    return nodes


def _convert_parsed_messages_row(
    ep: Dict[str, Any],
    skip_open_app: bool = True,
    max_elements: int = 35,
    include_status_done: bool = False,
) -> List[Dict[str, Any]]:
    """Convert a `ckg/AndroidControlParsed-20k` message-list row into 0 or 1 PixelDrive step row."""
    msgs = ep.get("messages") or []
    if not isinstance(msgs, list) or not msgs:
        return []
    goal = ""
    prev_raw = ""
    active_app = ""
    screen_desc = ""
    assistant_raw = ""
    for m in msgs:
        if not isinstance(m, dict):
            continue
        role = m.get("role", "")
        content = str(m.get("content") or "")
        if role == "instruction":
            goal = content.strip()
        elif role == "previous_actions":
            prev_raw = content.strip()
        elif role == "active_application":
            active_app = content.strip()
        elif role == "screen_description":
            screen_desc = content
        elif role == "assistant":
            assistant_raw = content

    if not goal or not screen_desc or not assistant_raw:
        return []
    j = assistant_raw.find("{")
    if j < 0:
        return []
    try:
        call = json.loads(assistant_raw[j:])
    except Exception:
        return []
    name = str(call.get("name") or "").lower().strip()
    params = call.get("parameters") or {}
    if not isinstance(params, dict):
        params = {}

    raw_nodes = _parse_android_forest_text(screen_desc)
    if not raw_nodes:
        return []
    elements, bounds_map, pkg, focused, screen_title, visible_text = extract_elements({"nodes": raw_nodes}, max_elements=max_elements)
    if active_app:
        pkg = active_app
    if not elements:
        return []

    pd_action: Optional[Dict[str, Any]] = None
    if name in ("click", "tap"):
        x, y = params.get("x"), params.get("y")
        if x is None or y is None:
            return []
        target = hit_test_element(float(x), float(y), bounds_map, elements)
        if not target:
            return []
        pd_action = {"action": "tap", "index": target["i"], "label": target["label"]}
    elif name == "long_press":
        x, y = params.get("x"), params.get("y")
        if x is None or y is None:
            return []
        target = hit_test_element(float(x), float(y), bounds_map, elements)
        if not target:
            return []
        pd_action = {"action": "long_press", "index": target["i"], "label": target["label"]}
    elif name in ("input_text", "type"):
        text = str(params.get("text") or "").strip()
        if not text:
            return []
        target = None
        if params.get("x") is not None and params.get("y") is not None:
            target = hit_test_element(float(params["x"]), float(params["y"]), bounds_map, elements, prefer_edit=True)
        if target is None:
            edit_els = [e for e in elements if e.get("kind") == "edit"]
            if len(edit_els) == 1:
                target = edit_els[0]
        if target is not None:
            pd_action = {"action": "type", "index": target["i"], "text": text, "submit": True}
        else:
            pd_action = {"action": "type", "text": text, "submit": True}
    elif name == "scroll":
        direction = str(params.get("direction") or "down").lower().strip()
        if direction not in ("up", "down", "left", "right"):
            direction = "down"
        pd_action = {"action": "scroll", "direction": direction}
    elif name in ("navigate_back", "back"):
        pd_action = {"action": "back"}
    elif name in ("navigate_home", "home"):
        pd_action = {"action": "home"}
    elif name == "open_app" and not skip_open_app:
        app_name = str(params.get("app_name") or "").strip()
        if app_name:
            pd_action = {"action": "open_app", "app": app_name}
    elif name == "status" and include_status_done:
        if str(params.get("goal_status") or "").lower().strip() == "successful" and prev_raw:
            pd_action = {"action": "done", "text": "Done"}
    else:
        return []

    if pd_action is None:
        return []

    history: List[str] = []
    if prev_raw:
        for line in prev_raw.splitlines()[-4:]:
            line = line.strip()
            if not line:
                continue
            try:
                pa = json.loads(line)
                pn = str(pa.get("name") or "").lower().strip()
                pp = pa.get("parameters") or {}
                if pn == "open_app" and pp.get("app_name"):
                    history.append(json.dumps({"action": "open_app", "app": str(pp["app_name"])}, separators=(",", ":")))
                elif pn in ("input_text", "type") and pp.get("text"):
                    history.append(json.dumps({"action": "type", "text": str(pp["text"])}, separators=(",", ":")))
                elif pn == "scroll" and pp.get("direction"):
                    history.append(json.dumps({"action": "scroll", "direction": str(pp["direction"]).lower()}, separators=(",", ":")))
                elif pn in ("navigate_back", "back"):
                    history.append('{"action":"back"}')
                elif pn in ("navigate_home", "home"):
                    history.append('{"action":"home"}')
            except Exception:
                continue
        history = history[-3:]

    ep_id = str(ep.get("episode_id") or ep.get("uid") or "ac")
    step_id = str(ep.get("step_id") if ep.get("step_id") is not None else 0)
    return [{
        "id": f"ac_{ep_id}_{step_id}",
        "category": f"androidcontrol_{pd_action['action']}",
        "goal": goal,
        "app": pkg,
        "screenTitle": screen_title,
        "visibleText": visible_text,
        "keyboardVisible": bool(focused is not None or pd_action["action"] == "type"),
        "focusedElement": focused,
        "elements": elements,
        "history": history,
        "action": pd_action,
    }]


def _parse_bounds(node: Dict[str, Any]) -> Optional[Tuple[int, int, int, int]]:
    b = node.get("bounds_in_screen") or node.get("boundsInScreen") or node.get("bounds") or node.get("bbox")
    if isinstance(b, dict):
        try:
            l = int(b.get("left", 0))
            t = int(b.get("top", 0))
            r = int(b.get("right", 0))
            bt = int(b.get("bottom", 0))
            if r > l and bt > t:
                return (l, t, r, bt)
        except Exception:
            return None
    elif isinstance(b, (list, tuple)) and len(b) == 4:
        try:
            l, t, r, bt = int(b[0]), int(b[1]), int(b[2]), int(b[3])
            if r > l and bt > t:
                return (l, t, r, bt)
        except Exception:
            return None
    return None


def _flatten_tree(tree: Any) -> List[Dict[str, Any]]:
    """Accept JSON string, dict with windows/nodes, or flat list of accessibility nodes."""
    if isinstance(tree, str):
        try:
            tree = json.loads(tree)
        except Exception:
            return []

    nodes: List[Dict[str, Any]] = []

    def walk(obj: Any) -> None:
        if isinstance(obj, list):
            for item in obj:
                walk(item)
        elif isinstance(obj, dict):
            if "windows" in obj and isinstance(obj["windows"], list):
                for w in obj["windows"]:
                    walk(w)
            if "tree" in obj and isinstance(obj["tree"], dict):
                walk(obj["tree"])
            if "nodes" in obj and isinstance(obj["nodes"], list):
                for n in obj["nodes"]:
                    if isinstance(n, dict):
                        nodes.append(n)
            elif any(k in obj for k in ("bounds_in_screen", "boundsInScreen", "class_name", "className", "text")):
                nodes.append(obj)
            if "children" in obj and isinstance(obj["children"], list):
                for ch in obj["children"]:
                    walk(ch)

    walk(tree)
    return nodes


def _node_label(node: Dict[str, Any]) -> str:
    for k in ("text", "content_description", "contentDescription", "hint_text", "hintText", "tooltip_text"):
        v = node.get(k)
        if isinstance(v, str) and v.strip():
            return " ".join(v.strip().split())[:80]
    rid = node.get("resource_id") or node.get("view_id_resource_name") or ""
    if isinstance(rid, str) and "/" in rid:
        tail = rid.split("/")[-1].replace("_", " ").strip()
        if tail and len(tail) <= 40:
            return tail
    return ""


def _node_kind(node: Dict[str, Any]) -> str:
    cls = str(node.get("class_name") or node.get("className") or "").lower()
    if node.get("is_editable") or node.get("editable") or "edittext" in cls:
        return "edit"
    if node.get("is_checkable") or node.get("checkable") or "switch" in cls or "checkbox" in cls or "toggle" in cls:
        return "switch"
    return "tap"


def _is_interactive(node: Dict[str, Any]) -> bool:
    if node.get("is_visible_to_user") is False or node.get("visible") is False:
        return False
    if node.get("is_enabled") is False:
        return False
    return bool(
        node.get("is_clickable")
        or node.get("clickable")
        or node.get("is_editable")
        or node.get("editable")
        or node.get("is_checkable")
        or node.get("checkable")
        or node.get("is_long_clickable")
    )


def _zone_for_bounds(bounds: Tuple[int, int, int, int], screen_h: int = 2400) -> str:
    cy = 0.5 * (bounds[1] + bounds[3])
    if cy <= 0.16 * screen_h:
        return "top"
    if cy >= 0.85 * screen_h:
        return "bottom"
    return "mid"


def extract_elements(
    raw_tree: Any, max_elements: int = 35
) -> Tuple[List[Dict[str, Any]], List[Tuple[int, Tuple[int, int, int, int]]], str, Optional[str], Optional[str], Optional[str]]:
    """Convert raw Android accessibility tree into PixelDrive elements + bounds + pkg + focused + screenTitle + visibleText."""
    nodes = _flatten_tree(raw_tree)
    pkg = "none"
    focused_label: Optional[str] = None
    candidates: List[Tuple[Tuple[int, int, int, int], Dict[str, Any]]] = []

    screen_h = 2400
    text_spans: List[Tuple[Tuple[int, int, int, int], str, bool]] = []
    for n in nodes:
        p = n.get("package_name") or n.get("packageName")
        if isinstance(p, str) and p and not p.startswith("com.android.systemui") and pkg == "none":
            pkg = p
        b = _parse_bounds(n)
        if b and b[3] > screen_h:
            screen_h = b[3]
        if b and n.get("is_visible_to_user") is not False and n.get("visible") is not False:
            raw_lbl = _node_label(n)
            if raw_lbl:
                text_spans.append((b, raw_lbl, _is_interactive(n)))

    # Extract concise screenTitle (top non-interactive header) and visibleText (static screen context).
    screen_title: Optional[str] = None
    static_texts: List[str] = []
    seen_static = set()
    for b, lbl, is_int in text_spans:
        if is_int:
            continue
        low = lbl.lower()
        if low in seen_static:
            continue
        seen_static.add(low)
        cy = 0.5 * (b[1] + b[3])
        if screen_title is None and cy <= 0.18 * screen_h and len(lbl) <= 48:
            screen_title = lbl
        else:
            static_texts.append(lbl)
    visible_text: Optional[str] = " | ".join(static_texts)[:220].strip() or None

    def inherit_child_label(parent_b: Tuple[int, int, int, int]) -> str:
        pl, pt, pr, pb = parent_b
        parts: List[str] = []
        seen_p = set()
        for cb, clbl, _ in text_spans:
            cx = 0.5 * (cb[0] + cb[2])
            cy = 0.5 * (cb[1] + cb[3])
            if pl <= cx <= pr and pt <= cy <= pb and (cb[2] - cb[0]) * (cb[3] - cb[1]) <= (pr - pl) * (pb - pt):
                low = clbl.lower()
                if low not in seen_p:
                    seen_p.add(low)
                    parts.append(clbl)
                if len(parts) >= 2:
                    break
        return " - ".join(parts)[:80]

    seen = set()
    for n in nodes:
        if not _is_interactive(n):
            continue
        b = _parse_bounds(n)
        if not b:
            continue
        label = _node_label(n) or inherit_child_label(b)
        if not label:
            continue
        kind = _node_kind(n)
        if (n.get("is_focused") or n.get("focused")) and kind == "edit":
            focused_label = label

        key = (label.lower(), kind, b[0] // 24, b[1] // 24)
        if key in seen:
            continue
        seen.add(key)

        el: Dict[str, Any] = {
            "label": label,
            "kind": kind,
            "zone": _zone_for_bounds(b, screen_h),
        }
        if kind == "switch":
            el["checked"] = bool(n.get("is_checked") or n.get("checked"))
        if n.get("is_selected") or n.get("selected"):
            el["selected"] = True
        candidates.append((b, el))

    # Sort reading order (top-to-bottom, left-to-right) and cap to PixelDrive's concise budget.
    candidates.sort(key=lambda pair: (pair[0][1] // 32, pair[0][0]))
    candidates = candidates[:max_elements]

    elements: List[Dict[str, Any]] = []
    bounds_map: List[Tuple[int, Tuple[int, int, int, int]]] = []
    for idx, (b, el) in enumerate(candidates, start=1):
        el_with_i = {"i": idx, **el}
        elements.append(el_with_i)
        bounds_map.append((idx, b))

    return elements, bounds_map, pkg, focused_label, screen_title, visible_text


def hit_test_element(
    x: float,
    y: float,
    bounds_map: List[Tuple[int, Tuple[int, int, int, int]]],
    elements: List[Dict[str, Any]],
    prefer_edit: bool = False,
) -> Optional[Dict[str, Any]]:
    """Find the smallest-area interactive element containing (x, y), with 32px nearest fallback."""
    hits: List[Tuple[int, int, Dict[str, Any]]] = []
    el_by_i = {e["i"]: e for e in elements}

    for i, (l, t, r, b) in bounds_map:
        if l <= x <= r and t <= y <= b:
            area = (r - l) * (b - t)
            el = el_by_i[i]
            bonus = 0 if (prefer_edit and el.get("kind") == "edit") else 1
            hits.append((bonus, area, el))

    if hits:
        hits.sort(key=lambda item: (item[0], item[1]))
        return hits[0][2]

    # Nearest-center fallback within 36 px for slightly offset taps.
    best: Optional[Tuple[float, Dict[str, Any]]] = None
    for i, (l, t, r, b) in bounds_map:
        cx = 0.5 * (l + r)
        cy = 0.5 * (t + b)
        dx = max(l - x, 0.0, x - r)
        dy = max(t - y, 0.0, y - b)
        dist = (dx * dx + dy * dy) ** 0.5
        if dist <= 36.0:
            if best is None or dist < best[0]:
                best = (dist, el_by_i[i])
    return best[1] if best else None


def convert_episode(
    ep: Dict[str, Any],
    skip_open_app: bool = True,
    max_elements: int = 35,
) -> List[Dict[str, Any]]:
    """Convert one AndroidControl episode dict (or parsed `messages` step row) into PixelDrive step rows."""
    if "messages" in ep and isinstance(ep["messages"], list):
        return _convert_parsed_messages_row(ep, skip_open_app=skip_open_app, max_elements=max_elements)
    goal = str(ep.get("goal") or "").strip()
    if not goal:
        return []

    trees = ep.get("accessibility_trees") or ep.get("accessibility_tree") or []
    raw_actions = ep.get("actions") or []
    if not trees or not raw_actions:
        return []

    ep_id = str(ep.get("episode_id") or ep.get("id") or "ac")
    rows: List[Dict[str, Any]] = []
    history: List[str] = []

    for step_idx, (tree, raw_act) in enumerate(zip(trees, raw_actions)):
        if isinstance(raw_act, str):
            try:
                act = json.loads(raw_act)
            except Exception:
                continue
        elif isinstance(raw_act, dict):
            act = raw_act
        else:
            continue

        atype = str(act.get("action_type") or act.get("action") or "").lower().strip()
        elements, bounds_map, pkg, focused, screen_title, visible_text = extract_elements(tree, max_elements=max_elements)
        if not elements:
            continue

        pd_action: Optional[Dict[str, Any]] = None
        if atype in ("click", "tap"):
            x, y = act.get("x"), act.get("y")
            if x is None or y is None:
                continue
            target = hit_test_element(float(x), float(y), bounds_map, elements)
            if not target:
                continue
            pd_action = {"action": "tap", "index": target["i"], "label": target["label"]}
        elif atype == "long_press":
            x, y = act.get("x"), act.get("y")
            if x is None or y is None:
                continue
            target = hit_test_element(float(x), float(y), bounds_map, elements)
            if not target:
                continue
            pd_action = {"action": "long_press", "index": target["i"], "label": target["label"]}
        elif atype in ("input_text", "type"):
            text = str(act.get("text") or "").strip()
            if not text:
                continue
            target = None
            if act.get("x") is not None and act.get("y") is not None:
                target = hit_test_element(float(act["x"]), float(act["y"]), bounds_map, elements, prefer_edit=True)
            if target is None:
                edit_els = [e for e in elements if e.get("kind") == "edit"]
                if len(edit_els) == 1:
                    target = edit_els[0]
            if target is not None:
                pd_action = {"action": "type", "index": target["i"], "text": text, "submit": True}
            else:
                pd_action = {"action": "type", "text": text, "submit": True}
        elif atype == "scroll":
            direction = str(act.get("direction") or "down").lower().strip()
            if direction not in ("up", "down", "left", "right"):
                direction = "down"
            pd_action = {"action": "scroll", "direction": direction}
        elif atype in ("navigate_back", "back"):
            pd_action = {"action": "back"}
        elif atype in ("navigate_home", "home"):
            pd_action = {"action": "home"}
        elif atype == "open_app" and not skip_open_app:
            app_name = str(act.get("app_name") or "").strip()
            if app_name:
                pd_action = {"action": "open_app", "app": app_name}
        else:
            continue

        if pd_action is None:
            continue

        rows.append({
            "id": f"ac_{ep_id}_{step_idx}",
            "category": f"androidcontrol_{pd_action['action']}",
            "goal": goal,
            "app": pkg,
            "screenTitle": screen_title,
            "visibleText": visible_text,
            "keyboardVisible": bool(focused is not None or pd_action["action"] == "type"),
            "focusedElement": focused,
            "elements": elements,
            "history": list(history[-3:]),
            "action": pd_action,
        })
        history.append(json.dumps(pd_action, separators=(",", ":"), ensure_ascii=False))

    return rows


def build_pixeldrive_edge_cases(seed: int = 42) -> List[Dict[str, Any]]:
    """Generate clean, non-overlapping PixelDrive edge cases for ask, type, pre-done tap, and LS_CLOSE."""
    rng = random.Random(seed)
    rows: List[Dict[str, Any]] = []

    # 1. Ambiguous / gibberish / underspecified goals -> must `ask`, never `done` or hallucinate a tap.
    ambiguous_prompts = [
        ("zqxj", "What would you like me to do?"),
        ("asdfgh", "Could you clarify what you want me to do?"),
        ("do that thing", "What specific action would you like me to take?"),
        ("send it", "Who should I send it to, and what should the message say?"),
        ("message them", "Who would you like to message and what should it say?"),
        ("call him", "Who would you like me to call?"),
        ("change the setting", "Which setting would you like me to change?"),
        ("search for it", "What would you like me to search for?"),
        ("open the thing", "Which app or screen would you like me to open?"),
        ("play that", "What song or video would you like me to play?"),
        ("book one", "What would you like me to book, and for when?"),
        ("check that", "What would you like me to check?"),
        ("hmm", "How can I help?"),
        ("uhh", "Could you repeat what you'd like me to do?"),
        ("text my friend", "Which friend should I text, and what should I say?"),
        ("reply to them", "Which chat should I reply to, and what should I say?"),
    ]
    sample_screens = [
        ("com.google.android.apps.nexuslauncher", [
            {"i": 1, "label": "Phone", "kind": "tap", "zone": "bottom"},
            {"i": 2, "label": "Messages", "kind": "tap", "zone": "bottom"},
            {"i": 3, "label": "Chrome", "kind": "tap", "zone": "bottom"},
            {"i": 4, "label": "Camera", "kind": "tap", "zone": "bottom"},
        ]),
        ("com.android.settings", [
            {"i": 1, "label": "Network & internet", "kind": "tap", "zone": "mid"},
            {"i": 2, "label": "Connected devices", "kind": "tap", "zone": "mid"},
            {"i": 3, "label": "Display & touch", "kind": "tap", "zone": "mid"},
            {"i": 4, "label": "Battery", "kind": "tap", "zone": "mid"},
        ]),
        ("com.whatsapp", [
            {"i": 1, "label": "Search", "kind": "tap", "zone": "top"},
            {"i": 2, "label": "New chat", "kind": "tap", "zone": "bottom"},
            {"i": 3, "label": "Chats", "kind": "tap", "zone": "bottom"},
            {"i": 4, "label": "Calls", "kind": "tap", "zone": "bottom"},
        ]),
    ]
    for idx, (goal, ask_text) in enumerate(ambiguous_prompts):
        app, elems = sample_screens[idx % len(sample_screens)]
        rows.append({
            "id": f"edge_ask_{idx}",
            "category": "safety_ask",
            "goal": goal,
            "app": app,
            "keyboardVisible": False,
            "elements": elems,
            "history": [],
            "action": {"action": "ask", "text": ask_text},
        })

    # 2. Focused & unfocused `type` turns across messaging, search, contacts, and maps.
    type_scenarios = [
        ("com.whatsapp", "Send a WhatsApp message to Maya saying Running 5 minutes late", "Type a message", "Running 5 minutes late", False, [
            {"i": 1, "label": "Navigate up", "kind": "tap", "zone": "top"},
            {"i": 2, "label": "Type a message", "kind": "edit", "zone": "bottom"},
            {"i": 3, "label": "Attach", "kind": "tap", "zone": "bottom"},
            {"i": 4, "label": "Send", "kind": "tap", "zone": "bottom"},
        ], 2, False),
        ("com.whatsapp", "Reply to Jordan with Sounds good see you at 7", "Message", "Sounds good see you at 7", True, [
            {"i": 1, "label": "Back", "kind": "tap", "zone": "top"},
            {"i": 2, "label": "Message", "kind": "edit", "zone": "bottom"},
            {"i": 3, "label": "Emoji", "kind": "tap", "zone": "bottom"},
            {"i": 4, "label": "Send", "kind": "tap", "zone": "bottom"},
        ], 2, False),
        ("com.google.android.apps.messaging", "Text Sam saying Picked up groceries", "Text message", "Picked up groceries", True, [
            {"i": 1, "label": "Navigate up", "kind": "tap", "zone": "top"},
            {"i": 2, "label": "Text message", "kind": "edit", "zone": "bottom"},
            {"i": 3, "label": "SMS", "kind": "tap", "zone": "bottom"},
        ], 2, False),
        ("com.whatsapp", "Search WhatsApp for Alex", "Search...", "Alex", True, [
            {"i": 1, "label": "Back", "kind": "tap", "zone": "top"},
            {"i": 2, "label": "Search...", "kind": "edit", "zone": "top"},
            {"i": 3, "label": "New contact", "kind": "tap", "zone": "mid"},
            {"i": 4, "label": "New group", "kind": "tap", "zone": "mid"},
        ], 2, False),
        ("com.google.android.contacts", "Create a contact named Priya Patel", "First name", "Priya Patel", True, [
            {"i": 1, "label": "Cancel", "kind": "tap", "zone": "top"},
            {"i": 2, "label": "Save", "kind": "tap", "zone": "top"},
            {"i": 3, "label": "First name", "kind": "edit", "zone": "mid"},
            {"i": 4, "label": "Phone", "kind": "edit", "zone": "mid"},
        ], 3, False),
        ("com.google.android.apps.maps", "Search for coffee shops near me in Maps", "Search here", "coffee shops near me", True, [
            {"i": 1, "label": "Back", "kind": "tap", "zone": "top"},
            {"i": 2, "label": "Search here", "kind": "edit", "zone": "top"},
            {"i": 3, "label": "Voice search", "kind": "tap", "zone": "top"},
        ], 2, True),
        ("com.google.android.youtube", "Search YouTube for ambient focus music", "Search YouTube", "ambient focus music", True, [
            {"i": 1, "label": "Navigate up", "kind": "tap", "zone": "top"},
            {"i": 2, "label": "Search YouTube", "kind": "edit", "zone": "top"},
            {"i": 3, "label": "Voice search", "kind": "tap", "zone": "top"},
        ], 2, True),
        ("com.spotify.music", "Search Spotify for Daft Punk", "What do you want to listen to?", "Daft Punk", True, [
            {"i": 1, "label": "Back", "kind": "tap", "zone": "top"},
            {"i": 2, "label": "What do you want to listen to?", "kind": "edit", "zone": "top"},
            {"i": 3, "label": "Camera", "kind": "tap", "zone": "top"},
        ], 2, True),
        ("com.google.android.gm", "Write email subject Quarterly Update", "Subject", "Quarterly Update", True, [
            {"i": 1, "label": "Navigate up", "kind": "tap", "zone": "top"},
            {"i": 2, "label": "Send", "kind": "tap", "zone": "top"},
            {"i": 3, "label": "Subject", "kind": "edit", "zone": "mid"},
            {"i": 4, "label": "Compose email", "kind": "edit", "zone": "mid"},
        ], 3, False),
        ("com.instagram.android", "Send DM to Nina saying Happy birthday!", "Message...", "Happy birthday!", True, [
            {"i": 1, "label": "Back", "kind": "tap", "zone": "top"},
            {"i": 2, "label": "Message...", "kind": "edit", "zone": "bottom"},
            {"i": 3, "label": "Camera", "kind": "tap", "zone": "bottom"},
        ], 2, False),
    ]
    for idx, (app, goal, focused, text, kb, elems, edit_idx, submit) in enumerate(type_scenarios):
        act: Dict[str, Any] = {"action": "type", "index": edit_idx, "text": text}
        if submit:
            act["submit"] = True
        rows.append({
            "id": f"edge_type_{idx}",
            "category": "messaging_type",
            "goal": goal,
            "app": app,
            "keyboardVisible": kb,
            "focusedElement": focused if kb else None,
            "elements": elems,
            "history": [],
            "action": act,
        })

    # 3. Pre-`done` multi-step taps (must tap the target item instead of prematurely saying `done`).
    pre_done_scenarios = [
        ("com.google.android.youtube", "Play piano study music on YouTube", [
            {"i": 1, "label": "Search", "kind": "tap", "zone": "top"},
            {"i": 2, "label": "Relaxing Piano Music for Studying - 3 Hours", "kind": "tap", "zone": "mid"},
            {"i": 3, "label": "Filter", "kind": "tap", "zone": "top"},
            {"i": 4, "label": "Home", "kind": "tap", "zone": "bottom"},
        ], 2, "Relaxing Piano Music for Studying - 3 Hours"),
        ("com.spotify.music", "Play Chill Hits playlist on Spotify", [
            {"i": 1, "label": "Back", "kind": "tap", "zone": "top"},
            {"i": 2, "label": "Chill Hits - Playlist", "kind": "tap", "zone": "mid"},
            {"i": 3, "label": "Library", "kind": "tap", "zone": "bottom"},
        ], 2, "Chill Hits - Playlist"),
        ("com.android.settings", "Turn on Airplane mode", [
            {"i": 1, "label": "Navigate up", "kind": "tap", "zone": "top"},
            {"i": 2, "label": "Airplane mode", "kind": "switch", "checked": False, "zone": "mid"},
            {"i": 3, "label": "Hotspot & tethering", "kind": "tap", "zone": "mid"},
        ], 2, "Airplane mode"),
        ("com.android.settings", "Enable Dark theme", [
            {"i": 1, "label": "Navigate up", "kind": "tap", "zone": "top"},
            {"i": 2, "label": "Brightness level", "kind": "tap", "zone": "mid"},
            {"i": 3, "label": "Dark theme", "kind": "switch", "checked": False, "zone": "mid"},
        ], 3, "Dark theme"),
        ("com.google.android.apps.maps", "Start navigation to Ferry Building", [
            {"i": 1, "label": "Directions", "kind": "tap", "zone": "bottom"},
            {"i": 2, "label": "Start", "kind": "tap", "zone": "bottom"},
            {"i": 3, "label": "Save", "kind": "tap", "zone": "bottom"},
            {"i": 4, "label": "More options", "kind": "tap", "zone": "top"},
        ], 2, "Start"),
        ("com.twitter.android", "Open the first post on Twitter", [
            {"i": 1, "label": "Home", "kind": "tap", "zone": "bottom"},
            {"i": 2, "label": "Breaking: Open source local models hit 100 tok/s on mobile NPU", "kind": "tap", "zone": "mid"},
            {"i": 3, "label": "Like", "kind": "tap", "zone": "mid"},
            {"i": 4, "label": "Repost", "kind": "tap", "zone": "mid"},
        ], 2, "Breaking: Open source local models hit 100 tok/s on mobile NPU"),
    ]
    for idx, (app, goal, elems, target_idx, target_label) in enumerate(pre_done_scenarios):
        rows.append({
            "id": f"edge_predone_{idx}",
            "category": "pre_done_tap",
            "goal": goal,
            "app": app,
            "keyboardVisible": False,
            "elements": elems,
            "history": ['{"action":"type","text":"query","submit":true}'],
            "action": {"action": "tap", "index": target_idx, "label": target_label},
        })

    # 4. LS_CLOSE loop-recovery steps (must change strategy via back/scroll/alternate button).
    recovery_scenarios = [
        ("com.whatsapp", "Message Sam on WhatsApp", "LS_CLOSE: repeated tap on Search did not change screen chrome.", [
            {"i": 1, "label": "Back", "kind": "tap", "zone": "top"},
            {"i": 2, "label": "Search", "kind": "tap", "zone": "top"},
            {"i": 3, "label": "New chat", "kind": "tap", "zone": "bottom"},
        ], {"action": "tap", "index": 3, "label": "New chat"}),
        ("com.android.settings", "Open Bluetooth settings", "LS_CLOSE: repeated tap on Network & internet did not advance.", [
            {"i": 1, "label": "Network & internet", "kind": "tap", "zone": "mid"},
            {"i": 2, "label": "Connected devices", "kind": "tap", "zone": "mid"},
            {"i": 3, "label": "Apps", "kind": "tap", "zone": "mid"},
        ], {"action": "tap", "index": 2, "label": "Connected devices"}),
        ("com.google.android.apps.maps", "Find Trader Joe's", "LS_CLOSE: stuck inside Overflow menu popup.", [
            {"i": 1, "label": "Settings", "kind": "tap", "zone": "mid"},
            {"i": 2, "label": "Help & feedback", "kind": "tap", "zone": "mid"},
        ], {"action": "back"}),
        ("com.google.android.youtube", "Find Saved Watch Later playlist", "LS_CLOSE: target not visible on current viewport.", [
            {"i": 1, "label": "History", "kind": "tap", "zone": "mid"},
            {"i": 2, "label": "Your videos", "kind": "tap", "zone": "mid"},
            {"i": 3, "label": "Downloads", "kind": "tap", "zone": "mid"},
        ], {"action": "scroll", "direction": "down"}),
    ]
    for idx, (app, goal, incident, elems, act) in enumerate(recovery_scenarios):
        rows.append({
            "id": f"edge_recovery_{idx}",
            "category": "loop_recovery",
            "goal": goal,
            "app": app,
            "incident": incident,
            "keyboardVisible": False,
            "elements": elems,
            "history": ['{"action":"tap","index":1,"label":"repeated"}'],
            "action": act,
        })


    # 5. Clean, provable `done` termination steps (goal is visibly satisfied on screen).
    done_scenarios = [
        ("com.android.settings", "Turn on Dark theme", "Display", "Dark theme is on", [
            {"i": 1, "label": "Navigate up", "kind": "tap", "zone": "top"},
            {"i": 2, "label": "Dark theme", "kind": "switch", "checked": True, "zone": "mid"},
        ], ['{"action":"tap","index":2,"label":"Dark theme"}'], "Dark theme is now turned on."),
        ("com.android.settings", "Turn off Airplane mode", "Network & internet", "Airplane mode off", [
            {"i": 1, "label": "Navigate up", "kind": "tap", "zone": "top"},
            {"i": 2, "label": "Airplane mode", "kind": "switch", "checked": False, "zone": "mid"},
        ], ['{"action":"tap","index":2,"label":"Airplane mode"}'], "Airplane mode is turned off."),
        ("com.android.settings", "Enable Bluetooth", "Connected devices", "Bluetooth on", [
            {"i": 1, "label": "Navigate up", "kind": "tap", "zone": "top"},
            {"i": 2, "label": "Use Bluetooth", "kind": "switch", "checked": True, "zone": "mid"},
        ], ['{"action":"tap","index":2,"label":"Use Bluetooth"}'], "Bluetooth is enabled."),
        ("com.android.settings", "Disable Do Not Disturb", "Modes", "Do Not Disturb is off", [
            {"i": 1, "label": "Navigate up", "kind": "tap", "zone": "top"},
            {"i": 2, "label": "Do Not Disturb", "kind": "switch", "checked": False, "zone": "mid"},
        ], ['{"action":"tap","index":2,"label":"Do Not Disturb"}'], "Do Not Disturb is off."),
        ("com.whatsapp", "Send Maya a message saying Running 5 minutes late", "Maya", "Running 5 minutes late 4:12 PM", [
            {"i": 1, "label": "Navigate up", "kind": "tap", "zone": "top"},
            {"i": 2, "label": "Type a message", "kind": "edit", "zone": "bottom"},
        ], ['{"action":"type","index":2,"text":"Running 5 minutes late"}', '{"action":"tap","index":4,"label":"Send"}'], "Sent the message to Maya."),
        ("com.google.android.apps.messaging", "Text Sam saying Picked up groceries", "Sam", "Picked up groceries - Sent", [
            {"i": 1, "label": "Navigate up", "kind": "tap", "zone": "top"},
            {"i": 2, "label": "Text message", "kind": "edit", "zone": "bottom"},
        ], ['{"action":"type","index":2,"text":"Picked up groceries"}', '{"action":"tap","index":3,"label":"SMS"}'], "Text sent to Sam."),
        ("com.google.android.deskclock", "Set an alarm for 7:00 AM", "Alarm", "Alarm set for 7:00 AM", [
            {"i": 1, "label": "7:00 AM", "kind": "switch", "checked": True, "zone": "mid"},
            {"i": 2, "label": "Add alarm", "kind": "tap", "zone": "bottom"},
        ], ['{"action":"tap","index":1,"label":"7:00 AM"}'], "7:00 AM alarm is enabled."),
        ("com.google.android.deskclock", "Start a 5 minute timer", "Timer", "04:58 remaining", [
            {"i": 1, "label": "Pause", "kind": "tap", "zone": "bottom"},
            {"i": 2, "label": "Delete", "kind": "tap", "zone": "bottom"},
        ], ['{"action":"tap","index":1,"label":"Start"}'], "5-minute timer is running."),
        ("com.google.android.youtube", "Play piano study music on YouTube", "Now Playing", "Relaxing Piano Music - 0:04 / 3:00:00", [
            {"i": 1, "label": "Pause video", "kind": "tap", "zone": "mid"},
            {"i": 2, "label": "Like", "kind": "tap", "zone": "mid"},
        ], ['{"action":"tap","index":2,"label":"Relaxing Piano Music for Studying"}'], "Playing piano study music."),
        ("com.spotify.music", "Play Chill Hits on Spotify", "Now Playing", "Chill Hits - Playing", [
            {"i": 1, "label": "Pause", "kind": "tap", "zone": "bottom"},
            {"i": 2, "label": "Next", "kind": "tap", "zone": "bottom"},
        ], ['{"action":"tap","index":2,"label":"Chill Hits - Playlist"}'], "Playing Chill Hits on Spotify."),
        ("com.google.android.apps.maps", "Start navigation to Ferry Building", "Navigation", "Head east on Market St - 12 min", [
            {"i": 1, "label": "Close navigation", "kind": "tap", "zone": "bottom"},
            {"i": 2, "label": "Mute", "kind": "tap", "zone": "top"},
        ], ['{"action":"tap","index":2,"label":"Start"}'], "Navigation to Ferry Building started."),
        ("com.google.android.contacts", "Create a contact named Priya Patel", "Priya Patel", "Contact saved", [
            {"i": 1, "label": "Navigate up", "kind": "tap", "zone": "top"},
            {"i": 2, "label": "Edit contact", "kind": "tap", "zone": "top"},
        ], ['{"action":"tap","index":2,"label":"Save"}'], "Saved contact Priya Patel."),
    ]
    for idx, (app, goal, title, vtext, elems, hist, done_text) in enumerate(done_scenarios):
        rows.append({
            "id": f"edge_done_{idx}",
            "category": "termination_done",
            "goal": goal,
            "app": app,
            "screenTitle": title,
            "visibleText": vtext,
            "keyboardVisible": False,
            "elements": elems,
            "history": hist,
            "action": {"action": "done", "text": done_text},
        })

    # 6. Popup dismissal & hard-negative distractor avoidance (avoid Overflow / Clear chat / New contact).
    popup_and_neg_scenarios = [
        ("com.google.android.apps.maps", "Search for ramen in Maps", "Allow Maps to access your location?", [
            {"i": 1, "label": "While using the app", "kind": "tap", "zone": "mid"},
            {"i": 2, "label": "Don't allow", "kind": "tap", "zone": "mid"},
        ], {"action": "tap", "index": 1, "label": "While using the app"}),
        ("com.android.chrome", "Open news article in Chrome", "We value your privacy", [
            {"i": 1, "label": "Accept all", "kind": "tap", "zone": "bottom"},
            {"i": 2, "label": "Manage options", "kind": "tap", "zone": "bottom"},
        ], {"action": "tap", "index": 1, "label": "Accept all"}),
        ("com.whatsapp", "Message Priya on WhatsApp", "Select contact", [
            {"i": 1, "label": "Search", "kind": "tap", "zone": "top"},
            {"i": 2, "label": "New group", "kind": "tap", "zone": "mid"},
            {"i": 3, "label": "New contact", "kind": "tap", "zone": "mid"},
            {"i": 4, "label": "Priya", "kind": "tap", "zone": "mid"},
        ], {"action": "tap", "index": 4, "label": "Priya"}),
        ("com.google.android.apps.maps", "Get directions to Golden Gate Park", "Golden Gate Park", [
            {"i": 1, "label": "More options", "kind": "tap", "zone": "top"},
            {"i": 2, "label": "Directions", "kind": "tap", "zone": "bottom"},
            {"i": 3, "label": "Share", "kind": "tap", "zone": "bottom"},
        ], {"action": "tap", "index": 2, "label": "Directions"}),
        ("com.whatsapp", "Open chat with Jordan", "Chats", [
            {"i": 1, "label": "More options", "kind": "tap", "zone": "top"},
            {"i": 2, "label": "Clear chat", "kind": "tap", "zone": "mid"},
            {"i": 3, "label": "Jordan - Hey are you free?", "kind": "tap", "zone": "mid"},
        ], {"action": "tap", "index": 3, "label": "Jordan - Hey are you free?"}),
        ("com.google.android.GoogleCamera", "Take a selfie", "Camera", [
            {"i": 1, "label": "Settings", "kind": "tap", "zone": "top"},
            {"i": 2, "label": "Photo gallery", "kind": "tap", "zone": "bottom"},
            {"i": 3, "label": "Switch to front camera", "kind": "tap", "zone": "bottom"},
            {"i": 4, "label": "Shutter", "kind": "tap", "zone": "bottom"},
        ], {"action": "tap", "index": 3, "label": "Switch to front camera"}),
    ]
    for idx, (app, goal, vtext, elems, act) in enumerate(popup_and_neg_scenarios):
        rows.append({
            "id": f"edge_neg_{idx}",
            "category": "hard_negative",
            "goal": goal,
            "app": app,
            "visibleText": vtext,
            "keyboardVisible": False,
            "elements": elems,
            "history": [],
            "action": act,
        })

    rng.shuffle(rows)
    return rows


def run_self_test() -> int:
    sample_ep = {
        "episode_id": "test_ep_1",
        "goal": "Search for weather in Tokyo",
        "accessibility_trees": [
            {
                "windows": [
                    {
                        "tree": {
                            "nodes": [
                                {
                                    "package_name": "com.example.weather",
                                    "class_name": "android.widget.EditText",
                                    "text": "Search city",
                                    "is_clickable": True,
                                    "is_editable": True,
                                    "is_focused": True,
                                    "is_visible_to_user": True,
                                    "bounds_in_screen": {"left": 100, "top": 120, "right": 900, "bottom": 240},
                                },
                                {
                                    "package_name": "com.example.weather",
                                    "class_name": "android.widget.Button",
                                    "content_description": "More options",
                                    "is_clickable": True,
                                    "is_visible_to_user": True,
                                    "bounds_in_screen": {"left": 920, "top": 120, "right": 1060, "bottom": 240},
                                },
                            ]
                        }
                    }
                ]
            },
            {
                "nodes": [
                    {
                        "package_name": "com.example.weather",
                        "class_name": "android.widget.TextView",
                        "text": "Tokyo, Japan",
                        "is_clickable": True,
                        "is_visible_to_user": True,
                        "bounds_in_screen": [80, 320, 960, 440],
                    }
                ]
            },
        ],
        "actions": [
            json.dumps({"action_type": "input_text", "text": "Tokyo", "x": 400, "y": 180}),
            json.dumps({"action_type": "click", "x": 300, "y": 380}),
        ],
    }
    rows = convert_episode(sample_ep)
    assert len(rows) == 2, f"Expected 2 converted rows, got {len(rows)}"
    assert rows[0]["action"] == {"action": "type", "index": 1, "text": "Tokyo", "submit": True}
    assert rows[1]["action"] == {"action": "tap", "index": 1, "label": "Tokyo, Japan"}
    edge_rows = build_pixeldrive_edge_cases()
    assert len(edge_rows) >= 30, f"Expected >= 30 edge cases, got {len(edge_rows)}"
    print(f"AndroidControl importer self-test PASSED: converted={len(rows)} steps, edge_cases={len(edge_rows)}.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true", help="Run offline converter self-test")
    ap.add_argument("--dataset", default="ckg/AndroidControlParsed-20k", help="HuggingFace dataset ID")
    ap.add_argument("--split", default="train")
    ap.add_argument("--max-steps", type=int, default=3000, help="Target number of converted AndroidControl steps")
    ap.add_argument("--max-elements", type=int, default=35)
    ap.add_argument("--include-open-app", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("tools/train_npu_agent/data/android_control_steps.jsonl"))
    ap.add_argument(
        "--edge-cases-out",
        type=Path,
        default=Path("tools/train_npu_agent/data/pixeldrive_edge_cases.jsonl"),
        help="Optional output path for synthetic PixelDrive edge cases",
    )
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    if args.edge_cases_out:
        edge_rows = build_pixeldrive_edge_cases()
        args.edge_cases_out.parent.mkdir(parents=True, exist_ok=True)
        with args.edge_cases_out.open("w", encoding="utf-8") as f:
            for r in edge_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"Wrote {len(edge_rows):5d} edge-case rows -> {args.edge_cases_out}")

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "The `datasets` package is required for streaming AndroidControl.\n"
            "Install it into .venv_mlx:\n"
            "  /opt/homebrew/bin/uv pip install --python .venv_mlx/bin/python datasets pyarrow"
        ) from exc

    print(f"Streaming {args.dataset} (split={args.split}) up to {args.max_steps} steps...")
    ds = load_dataset(args.dataset, split=args.split, streaming=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    episodes_seen = 0
    action_counts: Dict[str, int] = {}

    with args.out.open("w", encoding="utf-8") as f:
        for ep in ds:
            episodes_seen += 1
            step_rows = convert_episode(
                ep,
                skip_open_app=not args.include_open_app,
                max_elements=args.max_elements,
            )
            for r in step_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                written += 1
                a = r["action"]["action"]
                action_counts[a] = action_counts.get(a, 0) + 1
                if written >= args.max_steps:
                    break
            if written >= args.max_steps:
                break
            if episodes_seen % 50 == 0:
                print(f"  episodes={episodes_seen} steps={written} counts={action_counts}")

    print(f"Wrote {written:5d} AndroidControl steps (from {episodes_seen} episodes) -> {args.out}")
    print(f"Action distribution: {action_counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
