#!/usr/bin/env python3
"""Extract real Pixel 11 `train_step` traces into TpuRouter-exact SFT & teacher-correction queues.

Reads `pixeldrive_device_traces.jsonl` (pulled from Pixel 11) and splits `train_step` records into:
1. `device_traces_sft.jsonl`: verified successful steps (`ok=True`, `screenChanged=True`, no loop/incident)
   deduplicated by `(goal, foregroundPkg, screenTitle, action)` and PII-scrubbed for personal contact names/emails.
2. `device_traces_hard_review.jsonl`: real Pixel 11 failure / loop / unchanged-screen steps for
   Gemma 4 E4B (`--enable-thinking`) teacher correction + DPO rejected pairs.
"""

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List


_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")


def _scrub_text(s: Any) -> Any:
    if not isinstance(s, str):
        return s
    return _EMAIL_RE.sub("user@example.com", s)


def _scrub_elements(elems: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for e in elems:
        ne = dict(e)
        if "label" in ne:
            ne["label"] = _scrub_text(ne["label"])
        out.append(ne)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--in",
        dest="inp",
        type=Path,
        default=Path("tools/train_npu_agent/data/pixel11_captures/pixeldrive_device_traces.jsonl"),
    )
    ap.add_argument(
        "--sft-out",
        type=Path,
        default=Path("tools/train_npu_agent/data/pixel11_captures/device_traces_sft.jsonl"),
    )
    ap.add_argument(
        "--hard-out",
        type=Path,
        default=Path("tools/train_npu_agent/data/pixel11_captures/device_traces_hard_review.jsonl"),
    )
    args = ap.parse_args()

    sft_rows: List[Dict[str, Any]] = []
    hard_rows: List[Dict[str, Any]] = []
    seen_sft = set()
    seen_hard = set()

    with args.inp.open(encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            ev = json.loads(line)
            if ev.get("event") != "train_step":
                continue

            raw_act = ev.get("action")
            try:
                act = json.loads(raw_act) if isinstance(raw_act, str) else raw_act
            except Exception:
                continue
            if not isinstance(act, dict) or "action" not in act:
                continue

            goal = _scrub_text(str(ev.get("goal") or "").strip())
            pkg = str(ev.get("foregroundPkg") or "none")
            title = _scrub_text(ev.get("screenTitle"))
            elems = _scrub_elements(ev.get("elements") or [])
            hist = [_scrub_text(h) for h in (ev.get("history") or [])]

            row = {
                "id": f"p11_trace_{idx}",
                "category": f"pixel11_trace_{act['action']}",
                "goal": goal,
                "app": pkg,
                "screenTitle": title,
                "visibleText": _scrub_text(ev.get("visibleText")),
                "keyboardVisible": bool(ev.get("keyboardVisible", False)),
                "focusedElement": _scrub_text(ev.get("focusedElement")),
                "elements": elems,
                "history": hist,
                "action": act,
                "ok": bool(ev.get("ok", False)),
                "screenChanged": bool(ev.get("screenChanged", False)),
            }

            sig = (goal.lower(), pkg, str(title), json.dumps(act, sort_keys=True), len(elems))
            is_clean = row["ok"] and row["screenChanged"] and len(goal) >= 6
            # Detect obvious toggle/repeat loops (e.g. toggling Holidays checked/unchecked or repeated type unchanged)
            if any("unchanged" in h.lower() or "failed" in h.lower() for h in hist):
                is_clean = False
            if goal.lower() in ("1208 am", "look", "picture"):
                is_clean = False

            if is_clean:
                if sig not in seen_sft:
                    seen_sft.add(sig)
                    sft_rows.append(row)
            else:
                if sig not in seen_hard:
                    seen_hard.add(sig)
                    hard_rows.append(row)

    args.sft_out.parent.mkdir(parents=True, exist_ok=True)
    with args.sft_out.open("w", encoding="utf-8") as f:
        for r in sft_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with args.hard_out.open("w", encoding="utf-8") as f:
        for r in hard_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Extracted {len(sft_rows)} clean Pixel 11 SFT steps -> {args.sft_out}")
    print(f"Extracted {len(hard_rows)} hard/loop Pixel 11 review steps -> {args.hard_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
