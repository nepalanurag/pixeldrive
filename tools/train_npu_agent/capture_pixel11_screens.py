#!/usr/bin/env python3
"""Safe, read-only Pixel 11 screen + accessibility-tree harvester for Gemma 4 E4B distillation.

Captures paired (PNG screenshot, uiautomator XML, TpuRouter.kt-exact Elements/Text prompt)
across diverse non-personal Android 17 screens via USB ADB.

Strict safety guarantees:
- NEVER sends messages, places calls, posts/likes/replies, deletes files, or toggles settings.
- Only navigates non-personal system/media apps (Home, Settings, Maps, YouTube, Clock,
  Calculator, Camera, Play Store, Files) unless --include-draft-apps is explicitly passed.
- Writes strictly to gitignored tools/train_npu_agent/data/pixel11_captures/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

ADB = os.environ.get(
    "PD_ADB",
    "/opt/homebrew/share/android-commandlinetools/platform-tools/adb",
)
SERIAL = os.environ.get("PD_SERIAL", "66050DLKY002X4")
PKG = "com.pixeldrive.agent.debug"
TRACE_DEVICE_PATH = f"/sdcard/Android/data/{PKG}/files/traces/session.jsonl"
DEFAULT_OUT = Path(__file__).resolve().parent / "data" / "pixel11_captures"

# Exact copy of NpuAgentPrompt.knownAppNames from TpuRouter.kt
KNOWN_APP_NAMES = {
    "com.android.settings": "Settings",
    "com.whatsapp": "WhatsApp",
    "com.google.android.apps.maps": "Google Maps",
    "com.android.chrome": "Chrome",
    "com.twitter.android": "X",
    "com.reddit.frontpage": "Reddit",
    "com.google.android.gm": "Gmail",
    "com.google.android.youtube": "YouTube",
    "app.revanced.android.youtube": "YouTube",
    "com.google.android.googlecamera": "Camera",
    "com.google.android.deskclock": "Clock",
    "com.google.android.calendar": "Calendar",
    "com.google.android.apps.messaging": "Messages",
    "com.google.android.dialer": "Phone",
    "com.google.android.calculator": "Calculator",
    "com.android.vending": "Play Store",
    "com.google.android.apps.nbu.files": "Files",
}

LAUNCHER_SUBSTRINGS = ("nexuslauncher", "launcher", "trebuchet", "lawnchair")
BOUNDS_RE = re.compile(r"\[(\d+),(\d+)\]\[(\d+),(\d+)\]")
WS_RE = re.compile(r"\s+")


def adb(*args: str, binary: bool = False, timeout: int = 25) -> tuple[Any, Any, int]:
    cmd = [ADB, "-s", SERIAL, *args]
    r = subprocess.run(cmd, capture_output=True, text=not binary, timeout=timeout)
    return r.stdout, r.stderr, r.returncode


def human_app_name(pkg: str | None) -> str:
    raw = (pkg or "").strip()
    low = raw.lower()
    if any(k in low for k in LAUNCHER_SUBSTRINGS):
        return "Home"
    if low in KNOWN_APP_NAMES:
        return KNOWN_APP_NAMES[low]
    if not raw:
        return "none"
    if "." not in raw:
        return raw
    tail = re.sub(r"[_-]+", " ", raw.rsplit(".", 1)[-1]).strip()
    return tail[:1].upper() + tail[1:] if tail else raw


def get_screen_size() -> tuple[int, int]:
    out, _, rc = adb("shell", "wm size")
    if rc == 0:
        m = re.search(r"(\d+)x(\d+)", out)
        if m:
            return int(m.group(1)), int(m.group(2))
    return 1080, 2400


def get_top_activity() -> tuple[str, str]:
    out, _, _ = adb(
        "shell",
        "dumpsys activity activities | grep -E 'topResumedActivity|mResumedActivity' | head -n 1",
    )
    m = re.search(r"([a-zA-Z0-9_.]+)/([a-zA-Z0-9_.$]+)", out or "")
    if m:
        return m.group(1), m.group(2)
    return "", ""


def is_keyboard_visible() -> bool:
    out, _, _ = adb("shell", "dumpsys input_method | grep -m 1 'mInputShown='")
    return "mInputShown=true" in (out or "")


def parse_bounds(bounds_str: str, w: int, h: int) -> dict[str, int] | None:
    m = BOUNDS_RE.match(bounds_str or "")
    if not m:
        return None
    l, t, r, b = map(int, m.groups())
    if r <= l or b <= t:
        return None
    nl = max(0, min(1000, int(l * 1000 / max(1, w))))
    nt = max(0, min(1000, int(t * 1000 / max(1, h))))
    nr = max(0, min(1000, int(r * 1000 / max(1, w))))
    nb = max(0, min(1000, int(b * 1000 / max(1, h))))
    return {
        "left": nl,
        "top": nt,
        "right": nr,
        "bottom": nb,
        "centerX": (nl + nr) // 2,
        "centerY": (nt + nb) // 2,
        "px_cx": (l + r) // 2,
        "px_cy": (t + b) // 2,
        "px_w": r - l,
        "px_h": b - t,
    }


def zone_tags(bounds: dict[str, int]) -> list[str]:
    cy = bounds["centerY"]
    vert = "top" if cy < 300 else ("bot" if cy > 700 else "mid")
    if bounds["top"] < 160 or bounds["bottom"] > 920:
        return [vert, "edge"]
    return [vert]


def infer_kind(cls: str, checkable: bool, editable: bool) -> str:
    c = (cls or "").lower()
    if editable or "edittext" in c or "autocompletetextview" in c:
        return "edit"
    if checkable or "switch" in c or "checkbox" in c or "radiobutton" in c or "toggle" in c:
        return "switch"
    return "tap"


def clean_text(s: str, max_len: int = 70) -> str:
    return WS_RE.sub(" ", (s or "")).strip()[:max_len]


def collect_descendant_texts(elem: ET.Element) -> list[str]:
    out: list[str] = []
    for child in elem.iter("node"):
        if child is elem:
            continue
        t = clean_text(child.attrib.get("text", ""), 80)
        d = clean_text(child.attrib.get("content-desc", ""), 80)
        if t and t not in out:
            out.append(t)
        elif d and d not in out:
            out.append(d)
    return out


def parse_ui_xml(xml_text: str, screen_w: int, screen_h: int) -> dict[str, Any]:
    """Converts uiautomator XML into TpuRouter.kt-compatible PickNodes + visibleText + screenTitle."""
    root = ET.fromstring(xml_text)
    interactive: list[dict[str, Any]] = []
    visible_texts: list[str] = []
    seen_vt: set[str] = set()
    focused_label: str | None = None
    screen_title: str | None = None

    for node in root.iter("node"):
        attrib = node.attrib
        pkg = attrib.get("package", "")
        if pkg == "com.android.systemui":
            continue
        bounds = parse_bounds(attrib.get("bounds", ""), screen_w, screen_h)
        if not bounds:
            continue

        cls = attrib.get("class", "")
        text = clean_text(attrib.get("text", ""), 120)
        desc = clean_text(attrib.get("content-desc", ""), 120)
        rid = attrib.get("resource-id", "")
        clickable = attrib.get("clickable") == "true"
        checkable = attrib.get("checkable") == "true"
        checked = attrib.get("checked") == "true"
        selected = attrib.get("selected") == "true"
        focused = attrib.get("focused") == "true"
        password = attrib.get("password") == "true"
        editable = "edittext" in cls.lower() or "autocompletetextview" in cls.lower()

        own_label = text or desc
        if focused and own_label and not password:
            focused_label = clean_text(own_label, 60)

        # Heuristic screen title: non-clickable header near top (top < 200)
        if (
            screen_title is None
            and not clickable
            and not editable
            and text
            and 2 <= len(text) <= 48
            and bounds["top"] < 200
        ):
            screen_title = text

        # Read-only visibleText (matches ScreenTextExtractor)
        if not clickable and not editable and not password and text:
            informative = len(text) >= 2 or any(ch.isdigit() or ch == "%" for ch in text)
            low = text.lower()
            if informative and low not in seen_vt:
                seen_vt.add(low)
                visible_texts.append(text)

        if not (clickable or checkable or editable):
            continue

        kind = infer_kind(cls, checkable, editable)
        label = own_label
        context = None
        if not label:
            desc_texts = collect_descendant_texts(node)
            if desc_texts:
                label = desc_texts[0]
                if len(desc_texts) > 1:
                    context = " · ".join(desc_texts[1:3])[:96]
        else:
            desc_texts = [t for t in collect_descendant_texts(node) if t.lower() != label.lower()]
            if desc_texts:
                context = " · ".join(desc_texts[:2])[:96]

        if not label and rid:
            tail = rid.split(":id/")[-1].replace("_", " ").strip()
            if tail:
                label = tail

        if not label:
            continue

        # Tiny-node visibility filter matching NodeVisibilityPolicy (<1% area)
        area_ok = (bounds["px_w"] * bounds["px_h"] * 100) >= (screen_w * screen_h)
        if not area_ok and kind not in ("edit", "switch") and not own_label:
            continue

        interactive.append(
            {
                "label": clean_text(label, 70),
                "kind": kind,
                "checked": checked if kind == "switch" else None,
                "selected": True if selected else None,
                "context": clean_text(context, 96) if context else None,
                "bounds": bounds,
                "zones": zone_tags(bounds),
                "viewId": rid or None,
            }
        )

    # Deduplicate overlapping identical (label, center) controls and sort spatially
    deduped: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, int, int]] = set()
    interactive.sort(key=lambda n: (n["bounds"]["top"], n["bounds"]["left"]))
    for n in interactive:
        key = (n["label"].lower(), n["bounds"]["centerX"] // 25, n["bounds"]["centerY"] // 25)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        deduped.append(n)
        if len(deduped) >= 24:  # NpuAgentPrompt.SHORTLIST_SIZE
            break

    for idx, n in enumerate(deduped, start=1):
        n["index"] = idx

    # Format exact TpuRouter.kt Elements block
    elem_lines: list[str] = []
    for n in deduped:
        tags = [n["kind"]]
        if n["kind"] == "switch" and n["checked"] is not None:
            tags.append(f"checked={str(n['checked']).lower()}")
        if n["selected"] is not None:
            tags.append(f"selected={str(n['selected']).lower()}")
        tags.extend(n["zones"])
        line = f"{n['index']}: {n['label']} [{', '.join(tags)}]"
        if n["context"]:
            line += f" (in: {n['context']})"
        elem_lines.append(line)

    vt_joined = " | ".join(visible_texts)[:260]
    return {
        "screen_title": screen_title,
        "visible_text": vt_joined,
        "focused_element": focused_label or "none",
        "elements": deduped,
        "elements_block": "\n".join(elem_lines) if elem_lines else "none",
    }


def dump_ui_xml() -> str | None:
    adb("shell", "rm -f /sdcard/pd_harvest_dump.xml")
    _, _, rc = adb("shell", "uiautomator dump /sdcard/pd_harvest_dump.xml", timeout=20)
    if rc != 0:
        return None
    out, _, rc2 = adb("shell", "cat /sdcard/pd_harvest_dump.xml", timeout=15)
    if rc2 == 0 and out and "<hierarchy" in out:
        return out
    return None


def capture_current_screen(
    tag: str,
    out_dir: Path,
    screen_w: int,
    screen_h: int,
    seen_fps: set[str],
    counter: list[int],
) -> dict[str, Any] | None:
    xml_text = dump_ui_xml()
    if not xml_text:
        return None
    pkg, act = get_top_activity()
    try:
        parsed = parse_ui_xml(xml_text, screen_w, screen_h)
    except Exception as exc:
        print(f"  [warn] XML parse failed on {tag}: {exc}", file=sys.stderr)
        return None

    fp_src = f"{pkg}|{parsed['screen_title']}|{parsed['elements_block']}"
    fp = hashlib.sha256(fp_src.encode("utf-8")).hexdigest()[:16]
    if fp in seen_fps:
        return None
    seen_fps.add(fp)

    counter[0] += 1
    cid = f"p11_{counter[0]:04d}_{re.sub(r'[^a-zA-Z0-9_]+', '_', tag)[:32]}"
    png_path = out_dir / "screens" / f"{cid}.png"
    xml_path = out_dir / "xml" / f"{cid}.xml"

    png_bytes, _, rc = adb("exec-out", "screencap", "-p", binary=True, timeout=20)
    if rc != 0 or not png_bytes or not png_bytes.startswith(b"\x89PNG"):
        return None

    png_path.write_bytes(png_bytes)
    xml_path.write_text(xml_text, encoding="utf-8")

    kb = is_keyboard_visible()
    app_name = human_app_name(pkg)

    record = {
        "id": cid,
        "tag": tag,
        "app_pkg": pkg,
        "app_name": app_name,
        "activity": act,
        "screen_title": parsed["screen_title"],
        "visible_text": parsed["visible_text"],
        "keyboard": "visible" if kb else "hidden",
        "focused": parsed["focused_element"],
        "element_count": len(parsed["elements"]),
        "elements": parsed["elements"],
        "elements_block": parsed["elements_block"],
        "screenshot": str(png_path.relative_to(out_dir)),
        "xml": str(xml_path.relative_to(out_dir)),
        "fingerprint": fp,
    }
    print(f"  [+] {cid} | App={app_name} | Title={parsed['screen_title'] or '-'} | elems={len(parsed['elements'])}")
    return record


def tap_matching(record: dict[str, Any] | None, keywords: tuple[str, ...]) -> bool:
    if not record:
        return False
    for el in record["elements"]:
        lbl = el["label"].lower()
        if any(k in lbl for k in keywords):
            cx = el["bounds"]["px_cx"]
            cy = el["bounds"]["px_cy"]
            adb("shell", f"input tap {cx} {cy}")
            time.sleep(1.3)
            return True
    return False


def swipe_down(w: int, h: int) -> None:
    adb("shell", f"input swipe {w // 2} {int(h * 0.78)} {w // 2} {int(h * 0.28)} 350")
    time.sleep(1.1)


def run_harvest(out_dir: Path, max_screens: int) -> list[dict[str, Any]]:
    (out_dir / "screens").mkdir(parents=True, exist_ok=True)
    (out_dir / "xml").mkdir(parents=True, exist_ok=True)

    w, h = get_screen_size()
    print(f"Pixel 11 screen size: {w}x{h}")

    records: list[dict[str, Any]] = []
    seen_fps: set[str] = set()
    counter = [0]

    def grab(tag: str) -> dict[str, Any] | None:
        if len(records) >= max_screens:
            return None
        rec = capture_current_screen(tag, out_dir, w, h, seen_fps, counter)
        if rec:
            records.append(rec)
        return rec

    # 1. Home & App Drawer
    adb("shell", "input keyevent KEYCODE_HOME")
    time.sleep(1.2)
    grab("home_main")
    swipe_down(w, h)
    grab("app_drawer")
    adb("shell", "input keyevent KEYCODE_HOME")
    time.sleep(0.8)

    # 2. Settings + Safe Read-Only Subpages
    settings_intents = [
        ("settings_root", "android.settings.SETTINGS"),
        ("settings_network", "android.settings.WIRELESS_SETTINGS"),
        ("settings_wifi", "android.settings.WIFI_SETTINGS"),
        ("settings_bluetooth", "android.settings.BLUETOOTH_SETTINGS"),
        ("settings_display", "android.settings.DISPLAY_SETTINGS"),
        ("settings_sound", "android.settings.SOUND_SETTINGS"),
        ("settings_battery", "android.intent.action.POWER_USAGE_SUMMARY"),
        ("settings_storage", "android.settings.INTERNAL_STORAGE_SETTINGS"),
        ("settings_apps", "android.settings.APPLICATION_SETTINGS"),
        ("settings_notifications", "android.settings.ALL_APPS_NOTIFICATION_SETTINGS"),
        ("settings_accessibility", "android.settings.ACCESSIBILITY_SETTINGS"),
        ("settings_privacy", "android.settings.PRIVACY_SETTINGS"),
        ("settings_location", "android.settings.LOCATION_SOURCE_SETTINGS"),
        ("settings_about", "android.settings.DEVICE_INFO_SETTINGS"),
    ]
    for tag, action in settings_intents:
        if len(records) >= max_screens:
            break
        adb("shell", f"am start -f 0x10008000 -a {action}")
        time.sleep(1.5)
        rec = grab(tag)
        if tag in ("settings_root", "settings_display", "settings_sound", "settings_apps"):
            swipe_down(w, h)
            grab(f"{tag}_scrolled")
        if tag == "settings_display" and rec:
            if tap_matching(rec, ("dark theme",)):
                grab("settings_dark_theme_subpage")
                adb("shell", "input keyevent KEYCODE_BACK")
                time.sleep(0.8)

    # 3. Google Maps (read-only search + place sheet)
    if len(records) < max_screens:
        adb("shell", "am start -a android.intent.action.VIEW -d 'geo:37.7749,-122.4194?q=coffee+near+Golden+Gate+Park' com.google.android.apps.maps")
        time.sleep(3.2)
        rec = grab("maps_search_coffee")
        swipe_down(w, h)
        grab("maps_search_coffee_scrolled")
        adb("shell", "am start -a android.intent.action.VIEW -d 'geo:0,0?q=Ferry+Building+San+Francisco' com.google.android.apps.maps")
        time.sleep(3.2)
        rec_place = grab("maps_place_ferry_building")
        if tap_matching(rec_place, ("reviews", "photos", "about")):
            grab("maps_place_tab")

    # 4. Clock (Alarm / Clock / Timer / Stopwatch tabs)
    if len(records) < max_screens:
        adb("shell", "monkey -p com.google.android.deskclock -c android.intent.category.LAUNCHER 1")
        time.sleep(1.8)
        rec = grab("clock_home")
        for tab in ("clock", "timer", "stopwatch", "alarm"):
            if len(records) >= max_screens:
                break
            if tap_matching(rec, (tab,)):
                rec = grab(f"clock_tab_{tab}") or rec

    # 5. Calculator
    if len(records) < max_screens:
        adb("shell", "monkey -p com.google.android.calculator -c android.intent.category.LAUNCHER 1")
        time.sleep(1.5)
        grab("calculator_main")

    # 6. YouTube (home, scrolled, subscriptions, search bar - read only)
    for yt_pkg in ("com.google.android.youtube", "app.revanced.android.youtube"):
        if len(records) >= max_screens:
            break
        chk, _, _ = adb("shell", f"pm path {yt_pkg}")
        if "package:" in (chk or ""):
            adb("shell", f"monkey -p {yt_pkg} -c android.intent.category.LAUNCHER 1")
            time.sleep(3.0)
            rec = grab("youtube_home")
            swipe_down(w, h)
            grab("youtube_home_scrolled")
            if tap_matching(rec, ("subscriptions",)):
                grab("youtube_subscriptions")
            if tap_matching(rec, ("search",)):
                grab("youtube_search_bar")
                adb("shell", "input keyevent KEYCODE_BACK")
                time.sleep(0.8)
            break

    # 7. Play Store (read-only home + scrolled)
    if len(records) < max_screens:
        adb("shell", "monkey -p com.android.vending -c android.intent.category.LAUNCHER 1")
        time.sleep(2.5)
        grab("play_store_home")
        swipe_down(w, h)
        grab("play_store_scrolled")

    # 8. Camera viewfinder (never taps shutter)
    if len(records) < max_screens:
        adb("shell", "monkey -p com.google.android.GoogleCamera -c android.intent.category.LAUNCHER 1")
        time.sleep(2.2)
        grab("camera_viewfinder")

    # 9. Files app (read-only browse)
    for files_pkg in ("com.google.android.apps.nbu.files", "com.google.android.documentsui"):
        if len(records) >= max_screens:
            break
        chk, _, _ = adb("shell", f"pm path {files_pkg}")
        if "package:" in (chk or ""):
            adb("shell", f"monkey -p {files_pkg} -c android.intent.category.LAUNCHER 1")
            time.sleep(2.0)
            grab("files_home")
            break

    # Return cleanly to Home
    adb("shell", "input keyevent KEYCODE_HOME")
    adb("shell", "rm -f /sdcard/pd_harvest_dump.xml")

    manifest_path = out_dir / "manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\nCaptured {len(records)} unique Pixel 11 screens -> {manifest_path}")
    return records


def pull_pixeldrive_traces(out_dir: Path) -> int:
    out, _, rc = adb("shell", f"cat {TRACE_DEVICE_PATH} 2>/dev/null || true")
    if rc != 0 or not out.strip():
        print("No PixelDrive session traces found on device.")
        return 0
    trace_file = out_dir / "pixeldrive_device_traces.jsonl"
    trace_file.write_text(out, encoding="utf-8")
    n = sum(1 for ln in out.splitlines() if ln.strip())
    print(f"Pulled {n} PixelDrive device trace events -> {trace_file}")
    return n


def main() -> None:
    parser = argparse.ArgumentParser(description="Harvest safe Pixel 11 screenshots + TpuRouter a11y trees.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output directory")
    parser.add_argument("--max-screens", type=int, default=60, help="Maximum unique screens to capture")
    parser.add_argument("--pull-traces", action="store_true", help="Also pull PixelDrive session.jsonl traces")
    args = parser.parse_args()

    out, err, rc = adb("get-state")
    if rc != 0 or "device" not in (out or ""):
        print(f"Pixel 11 ({SERIAL}) not reachable via {ADB}: {err or out}", file=sys.stderr)
        sys.exit(1)

    run_harvest(args.out, args.max_screens)
    if args.pull_traces:
        pull_pixeldrive_traces(args.out)


if __name__ == "__main__":
    main()
