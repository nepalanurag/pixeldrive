#!/usr/bin/env /usr/bin/python3
"""Automated visual + state QA judge for PixelDrive on a connected Pixel 11.

Strictly read-only / draft-only safety rules:
- NEVER sends messages, places calls, publishes posts, clears chats, or uploads files.
- Captures before/after screenshots, top Activity, notification diff, and DebugTraceRecorder JSONL slice.
- Stitches side-by-side contact sheets and writes report.md under gitignored docs/verify/latest_run/.
"""

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ADB = "/opt/homebrew/share/android-commandlinetools/platform-tools/adb"
SERIAL = os.environ.get("PD_SERIAL", "66050DLKY002X4")
PKG = "com.pixeldrive.agent.debug"
TRACE_DEVICE_PATH = f"/sdcard/Android/data/{PKG}/files/traces/session.jsonl"
OUT_DIR = Path(__file__).resolve().parent.parent / "docs" / "verify" / "latest_run"
TAGS = [
    "PixelDriveLocal",
    "PixelDriveRouter",
    "PixelDriveVlm",
    "PixelDrivePolicy",
    "PixelDriveVoice",
    "PixelDriveApps",
    "PixelDrive",
]
PILL_X, PILL_Y = 450, 250
SEND_X, SEND_Y = 760, 368


def adb(*args, binary=False, timeout=30):
    cmd = [ADB, "-s", SERIAL] + list(args)
    r = subprocess.run(cmd, capture_output=True, text=not binary, timeout=timeout)
    return r.stdout, r.stderr, r.returncode


def screencap(path: Path):
    out, _, rc = adb("exec-out", "screencap", "-p", binary=True, timeout=20)
    if rc == 0 and out and out.startswith(b"\x89PNG"):
        path.write_bytes(out)
        return True
    return False


def stitch_side_by_side(before_png: Path, after_png: Path, out_png: Path, header: str):
    try:
        from PIL import Image, ImageDraw
        b = Image.open(before_png).convert("RGB")
        a = Image.open(after_png).convert("RGB")
        tw = 540
        bh = int(b.height * (tw / b.width))
        ah = int(a.height * (tw / a.width))
        h = max(bh, ah)
        bar = 44
        canvas = Image.new("RGB", (tw * 2 + 12, h + bar), (20, 20, 26))
        draw = ImageDraw.Draw(canvas)
        draw.text((12, 14), header[:120], fill=(245, 245, 250))
        canvas.paste(b.resize((tw, bh)), (0, bar))
        canvas.paste(a.resize((tw, ah)), (tw + 12, bar))
        canvas.save(out_png)
        return True
    except Exception:
        # Fallback to ffmpeg hstack
        cmd = [
            "/opt/homebrew/bin/ffmpeg", "-y", "-i", str(before_png), "-i", str(after_png),
            "-filter_complex", "[0:v]scale=540:-1[l];[1:v]scale=540:-1[r];[l][r]hstack=inputs=2",
            str(out_png),
        ]
        r = subprocess.run(cmd, capture_output=True, timeout=20)
        return r.returncode == 0 and out_png.exists()


def query_state():
    out, _, _ = adb("shell", f"content query --uri content://{PKG}/state")
    return out.strip()


def top_activity():
    out, _, _ = adb("shell", "dumpsys activity activities | grep -E 'topResumedActivity|mResumedActivity' | head -n 2")
    return out.strip()


def notification_keys():
    out, _, _ = adb("shell", "dumpsys notification --noredact")
    keys = set()
    for line in out.splitlines():
        if "NotificationRecord(" in line or "android.title=" in line or "pkg=" in line:
            m = re.search(r"NotificationRecord\([^)]*pkg=([^\s]+)\s+id=([^\s]+)", line)
            if m:
                keys.add(f"{m.group(1)}:{m.group(2)}")
    return keys


def pull_trace_lines():
    out, _, rc = adb("shell", f"cat {TRACE_DEVICE_PATH} 2>/dev/null || true")
    if rc != 0 or not out:
        return []
    lines = []
    for ln in out.splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            lines.append(json.loads(ln))
        except Exception:
            pass
    return lines


def escape_adb_input(text: str) -> str:
    return (
        text.replace(" ", "%s")
        .replace("'", "\\'")
        .replace('"', '\\"')
        .replace("&", "\\&")
        .replace("(", "\\(")
        .replace(")", "\\)")
        .replace(":", "\\:")
    )


def ensure_ready():
    ax, _, _ = adb("shell", "settings get secure enabled_accessibility_services")
    if f"{PKG}/com.pixeldrive.agent.system.PixelDriveWindows" not in ax:
        adb("shell", "settings put secure enabled_accessibility_services ''; sleep 0.5; "
            f"settings put secure enabled_accessibility_services {PKG}/com.pixeldrive.agent.system.PixelDriveWindows; "
            "settings put secure accessibility_enabled 1")
        time.sleep(2.0)

    adb("logcat", "-c")
    st = query_state()
    if "voiceMode=WAKE_KWS" not in st and "voiceMode=COMMAND" not in st:
        adb("shell", f"am start -n {PKG}/com.pixeldrive.agent.MainActivity")
        time.sleep(1.8)
        adb("shell", "input tap 540 1267")
        time.sleep(7.5)
    adb("shell", "input keyevent KEYCODE_HOME")
    time.sleep(1.2)
    logs, _, _ = adb("logcat", "-d", "-s", "PixelDriveVoice", "PixelDriveLocal", "PixelDriveRouter")
    st_after = query_state()
    return st_after, logs


def run_case(tid: str, cmd: str, setup_cmd: str = None, wait_s: float = 1.5, timeout_s: float = 28.0, go_home_first: bool = True):
    if go_home_first:
        adb("shell", "input keyevent KEYCODE_HOME")
        time.sleep(1.2)
    if setup_cmd:
        adb("shell", setup_cmd)
        time.sleep(wait_s)

    base_notif = notification_keys()
    before_trace_count = len(pull_trace_lines())
    before_act = top_activity()
    before_state = query_state()
    before_png = OUT_DIR / f"{tid}_before.png"
    after_png = OUT_DIR / f"{tid}_after.png"
    sheet_png = OUT_DIR / f"{tid}_sheet.png"
    screencap(before_png)

    adb("logcat", "-c")
    adb("shell", f"input tap {PILL_X} {PILL_Y}")
    time.sleep(0.75)
    ime_out, _, _ = adb("shell", "dumpsys input_method | grep -m 1 'mInputShown='")
    if "mInputShown=true" not in ime_out:
        adb("shell", f"input tap {PILL_X} {PILL_Y}")
        time.sleep(0.75)
    adb("shell", f"input text {escape_adb_input(cmd)}")
    time.sleep(0.55)

    t0 = time.monotonic()
    adb("shell", f"input tap {SEND_X} {SEND_Y}")

    logs = ""
    finished = False
    while time.monotonic() - t0 < timeout_s:
        time.sleep(0.6)
        out, _, _ = adb("logcat", "-d", "-s", *TAGS, timeout=15)
        logs = out
        if "Finish ok=" in logs:
            time.sleep(1.2)
            out, _, _ = adb("logcat", "-d", "-s", *TAGS, timeout=15)
            logs = out
            finished = True
            break

    wall_s = round(time.monotonic() - t0, 2)
    after_act = top_activity()
    after_state = query_state()
    after_notif = notification_keys()
    new_notifs = sorted(after_notif - base_notif)
    screencap(after_png)

    trace_slice = pull_trace_lines()[before_trace_count:]
    crashes, _, _ = adb("logcat", "-b", "crash", "-d")
    crash_count = len([l for l in crashes.splitlines() if l.strip()])

    # Structural assertions
    issues = []
    if crash_count > 0:
        issues.append(f"CRASH({crash_count})")
    unexpected_notifs = [n for n in new_notifs if not n.startswith(PKG)]
    if unexpected_notifs:
        issues.append(f"NEW_NOTIFS({unexpected_notifs})")
    if not finished:
        issues.append("TIMEOUT")
    if "Confirm Say" in logs:
        issues.append("CORRUPTED_CONFIRM_BANNER")

    if tid in ("1.1", "1.2", "1.3"):
        if "directions=true" not in logs or "com.google.android.apps.maps" not in after_act:
            issues.append("MAPS_DIRECTIONS_MISS")
    elif tid == "1.5":
        if "directions=false" not in logs or "com.google.android.apps.maps" not in after_act:
            issues.append("MAPS_SEARCH_MISS")
    elif tid == "2.1b":
        if "Compound Settings OS hop" not in logs or "Finish ok=true" not in logs:
            issues.append("SETTINGS_COMPOUND_MISS")
        step_evts = [e for e in trace_slice if e.get("event") == "step"]
        after_titles = " | ".join(str(e.get("afterTitle") or "") for e in step_evts)
        step_methods = " | ".join(str(e.get("method") or "") for e in step_evts)
        tap_labels = [str(e.get("tapLabel") or "").lower() for e in step_evts]
        night_after, _, _ = adb("shell", "cmd uimode night")
        early_exit_ok = "already on requested sub-page 'dark theme'" in logs.lower()
        if any("use dark theme" in lbl or "switch widget" in lbl for lbl in tap_labels):
            issues.append("SETTINGS_TAPPED_USE_DARK_THEME")
        if re.search(r"tap\s+\[\d+\]\s+'?(?:use dark theme|switch widget)", logs, re.IGNORECASE):
            issues.append("SETTINGS_TAPPED_USE_DARK_THEME")
        if "off->on" in logs or "on->off" in logs:
            issues.append("SETTINGS_MIDRUN_FLIP")
        if "brightness" in after_titles.lower() and "dark theme" not in after_titles.lower():
            issues.append("SETTINGS_STAYED_ON_DISPLAY")
        if not early_exit_ok and "dark theme" not in after_titles.lower() and "dark theme" not in after_state.lower():
            issues.append("SETTINGS_DARK_THEME_SUBPAGE_NOT_OPENED")
        if "night mode: no" in night_after.lower() and "row_" not in step_methods:
            issues.append("SETTINGS_TOGGLED_INSTEAD_OF_OPEN")
    elif tid == "3.3b":
        if "Show original" in logs or ("Accessibility first item" not in logs and "Accessibility open post" not in logs):
            issues.append("TWITTER_FIRST_POST_MISS")
        after_act_l = after_act.lower()
        after_state_l = after_state.lower()
        is_profile = (
            "profileactivity" in after_act_l
            or "user_profile" in after_act_l
            or ("follow" in after_state_l and ("posts" in after_state_l or "followers" in after_state_l or "following" in after_state_l))
        )
        is_tweet_detail = (
            "tweetdetail" in after_act_l
            or "conversationactivity" in after_act_l
            or "post your reply" in after_state_l
            or "post options" in after_state_l
        )
        if is_profile:
            issues.append("TWITTER_OPENED_PROFILE_NOT_TWEET")
        elif not is_tweet_detail:
            # Also check live window title/resumed view hierarchy summary via dumpsys activity top
            top_dump, _, _ = adb("shell", "dumpsys activity top | grep -E 'ACTIVITY|TweetDetail|ProfileActivity|Post your reply' | head -n 6")
            td_l = top_dump.lower()
            if "profileactivity" in td_l:
                issues.append("TWITTER_OPENED_PROFILE_NOT_TWEET")
            elif "tweetdetail" not in td_l and "post your reply" not in td_l:
                issues.append("TWITTER_STILL_ON_FEED")
    elif tid == "4.1":
        if "No results found" not in logs:
            issues.append("WA_NO_RESULTS_MISS")
        if "tap [" in logs.lower() and "ask" in logs.lower() and "ask meta ai or search" not in logs.lower():
            issues.append("WA_TAPPED_META_AI_ASK")
    elif tid in ("4.2", "4.4"):
        if "ok=false" not in logs or "could not find" not in logs.lower():
            issues.append("CONTACT_FAST_FAIL_MISS")
    elif tid == "5.2":
        if "Guide" not in logs or "Here is Battery." in logs:
            issues.append("GUIDE_LABEL_MISS")
    elif tid in ("6.1", "6.2"):
        if "DeepLink jump" not in logs or "Finish ok=true" not in logs:
            issues.append("DEEPLINK_JUMP_MISS")
        if "youtube" not in after_act.lower():
            issues.append("YOUTUBE_NOT_FOREGROUND")

    verdict = "PASS" if not issues else "FAIL: " + ", ".join(issues)
    header = f"[{tid}] {verdict} | {cmd} | {wall_s}s"
    if before_png.exists() and after_png.exists():
        stitch_side_by_side(before_png, after_png, sheet_png, header)

    # Clear back to home and verify overlay stays alive
    adb("shell", "input keyevent KEYCODE_HOME")
    time.sleep(0.9)

    return {
        "id": tid,
        "cmd": cmd,
        "wall_s": wall_s,
        "finished": finished,
        "verdict": verdict,
        "before_act": before_act,
        "after_act": after_act,
        "new_notifs": unexpected_notifs,
        "crash_count": crash_count,
        "trace_events": len(trace_slice),
        "sheet": str(sheet_png.name),
        "finish_line": next((l for l in logs.splitlines() if "Finish ok=" in l), ""),
    }


def main():
    extended = "--extended" in sys.argv
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for old in OUT_DIR.glob("*.png"):
        old.unlink()

    st, startup_logs = ensure_ready()
    print("STARTUP_STATE:", st[:180])
    for l in startup_logs.splitlines():
        if any(k in l for k in ["KWS loaded", "pre-warm", "Standby", "EmbeddingGemma", "nativeCoreLoaded"]):
            print(" ", l)

    cases = [
        ("1.1", "directions to Golden Gate Park", None, 1.0, 20.0, True),
        ("1.2", "get directions to Ferry Building", None, 1.0, 20.0, True),
        ("1.3", "take me to San Francisco Airport", None, 1.0, 20.0, True),
        ("1.5", "find Starbucks on Google Maps", None, 1.0, 20.0, True),
        ("2.1b", "find Display and open Dark theme", "cmd uimode night yes", 0.6, 22.0, True),
        ("3.3b", "Open the first post", "am force-stop com.twitter.android; sleep 0.5; monkey -p com.twitter.android -c android.intent.category.LAUNCHER 1 >/dev/null 2>&1", 4.5, 22.0, False),
        ("4.1", "open WhatsApp and send hello to TestContactQA", "am force-stop com.whatsapp", 0.8, 32.0, True),
        ("4.2", "text TestContactQA running late", None, 0.5, 16.0, True),
        ("4.4", "email TestContactQA about test", None, 0.5, 16.0, True),
        ("5.2", "Where is Battery", "am start -f 0x10008000 -a android.settings.SETTINGS", 2.5, 20.0, False),
    ]
    if extended:
        cases.extend([
            ("6.1", "open my YouTube subscriptions", None, 0.8, 16.0, True),
            ("6.2", "search YouTube for lofi hip hop", None, 0.8, 16.0, True),
        ])

    results = []
    for tid, cmd, setup_cmd, wait_s, timeout_s, gh in cases:
        res = run_case(tid, cmd, setup_cmd, wait_s, timeout_s, gh)
        results.append(res)
        print(f"[{tid}] {res['verdict']} ({res['wall_s']}s, trace={res['trace_events']} evt) -> {res['finish_line']}")

    adb("shell", "cmd uimode night yes; input keyevent KEYCODE_HOME")
    time.sleep(0.8)
    final_state = query_state()
    print("FINAL_STATE:", final_state[:180])

    # Write concise report.md
    lines = [
        "# PixelDrive Visual + State QA Report",
        "",
        f"- Device: `{SERIAL}`",
        f"- Package: `{PKG}`",
        f"- Final voice state: `{final_state[:120]}`",
        "",
        "| ID | Command | Verdict | Time (s) | Trace Evts | New Notifs | Crashes | Contact Sheet |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in results:
        lines.append(
            f"| `{r['id']}` | `{r['cmd']}` | **{r['verdict']}** | {r['wall_s']} | {r['trace_events']} | {len(r['new_notifs'])} | {r['crash_count']} | `{r['sheet']}` |"
        )
    (OUT_DIR / "report.md").write_text("\n".join(lines) + "\n")
    (OUT_DIR / "results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
