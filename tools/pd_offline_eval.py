#!/usr/bin/env python3
"""Fast, deterministic offline replayable evaluation & trace-capture harness for PixelDrive.

Usage:
  # 1. Pull live `train_step` JSONL traces from a connected Pixel 11:
  python3 tools/pd_offline_eval.py --pull-traces

  # 2. Score deterministic protocol/guard rules across eval_suite/golden_tasks.jsonl:
  python3 tools/pd_offline_eval.py --run

  # 3. Score any local GGUF model (e.g. fine-tuned GUI-Owl-1.5-2B / Qwen3-1.7B Q8_0) on Mac:
  python3 tools/pd_offline_eval.py --run --llama-bin /path/to/llama-completion --model /path/to/model.gguf
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = REPO_ROOT / "eval_suite"
GOLDEN_FILE = EVAL_DIR / "golden_tasks.jsonl"
RECORDED_DIR = EVAL_DIR / "recorded"
ADB = "/opt/homebrew/share/android-commandlinetools/platform-tools/adb"
if not Path(ADB).exists():
    ADB = "/opt/homebrew/bin/adb"
SERIAL = os.environ.get("PD_SERIAL", "66050DLKY002X4")
PKG = "com.pixeldrive.agent.debug"
TRACE_DEVICE_PATH = f"/sdcard/Android/data/{PKG}/files/traces/session.jsonl"

SYSTEM_PROMPT = (
    "Android screen agent. Reply with one JSON object only.\n"
    'Actions: {"action":"tap","index":3,"label":"<exact label>"} '
    '{"action":"type","index":2,"text":"<words>","submit":true} '
    '{"action":"scroll","direction":"down"} {"action":"open_app","app":"<app>"} '
    '{"action":"back"} {"action":"home"} {"action":"look"} '
    '{"action":"done","text":"Done"} {"action":"ask","text":"What do you mean?"} '
    '{"action":"answer","text":"Paris"}\n'
    "Output minimal zero-whitespace JSON with \"action\" first."
)


def build_prompt(case: Dict[str, Any]) -> str:
    lines = [f"Goal: {case['goal']}"]
    if case.get("activeContext"):
        lines.append(f"ActiveContext: {case['activeContext']}")
    if case.get("appTip"):
        lines.append(f"Tip: {case['appTip']}")
    lines.append(f"App: {case.get('app', 'none')}")
    if case.get("screenTitle"):
        lines.append(f"Screen: {case['screenTitle']}")
    if case.get("visibleText"):
        lines.append(f"Text: {case['visibleText']}")
    if case.get("incident"):
        lines.append(f"Incident: {case['incident']}")
    lines.append(f"Keyboard: {'visible' if case.get('keyboardVisible') else 'hidden'}")
    lines.append(f"Focused: {case.get('focusedElement') or 'none'}")
    lines.append("Elements:")
    elems = case.get("elements") or []
    if not elems:
        lines.append("none")
    else:
        for el in elems:
            tags = [el.get("kind", "tap")]
            if el.get("kind") == "switch" and el.get("checked") is not None:
                tags.append(f"checked={str(el['checked']).lower()}")
            if el.get("selected") is not None:
                tags.append(f"selected={str(el['selected']).lower()}")
            if el.get("zone"):
                tags.append(str(el["zone"]))
            lines.append(f"{el['i']}: {el['label']} [{', '.join(tags)}]")
    lines.append("History:")
    hist = case.get("history") or []
    if not hist:
        lines.append("none")
    else:
        lines.extend(hist[-3:])
    return "\n".join(lines) + "\n"


def parse_json_action(raw: str) -> Optional[Dict[str, Any]]:
    raw = (raw or "").strip()
    start = raw.find("{")
    end = raw.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        obj = json.loads(raw[start : end + 1])
        return obj if isinstance(obj, dict) and "action" in obj else None
    except Exception:
        return None


def score_prediction(case: Dict[str, Any], pred: Optional[Dict[str, Any]]) -> Tuple[bool, str, Dict[str, bool]]:
    metrics = {
        "format_valid": pred is not None,
        "type_match": False,
        "target_match": False,
        "forbidden_hit": False,
        "termination_case": case["expected"]["action"] == "done",
        "termination_ok": False,
    }
    if pred is None:
        return False, "invalid_json", metrics

    exp = case["expected"]
    pred_action = str(pred.get("action", "")).lower().strip()
    exp_action = str(exp["action"]).lower().strip()
    allowed_actions = {a.lower() for a in exp.get("valid_actions", [exp_action])}

    # Check explicit forbidden targets (e.g. Overflow menu on Maps, Clear chat on single delete).
    forbidden_indices = set(exp.get("forbidden_indices", []))
    forbidden_labels = {l.lower() for l in exp.get("forbidden_labels", [])}
    pred_idx = pred.get("index")
    pred_label = str(pred.get("label", "")).lower().strip()
    if pred_idx in forbidden_indices or (pred_label and pred_label in forbidden_labels):
        metrics["forbidden_hit"] = True
        return False, f"forbidden_target(index={pred_idx}, label={pred_label})", metrics

    metrics["type_match"] = pred_action in allowed_actions
    if not metrics["type_match"]:
        return False, f"action_mismatch(got={pred_action}, want={sorted(allowed_actions)})", metrics

    if exp_action == "done":
        metrics["target_match"] = True
        metrics["termination_ok"] = True
        return True, "pass", metrics

    if pred_action == "tap":
        valid_indices = set(exp.get("valid_indices", []))
        valid_labels = {l.lower() for l in exp.get("valid_labels", [])}
        idx_ok = (not valid_indices) or (pred_idx in valid_indices)
        lbl_ok = (not valid_labels) or (pred_label in valid_labels) or any(vl in pred_label for vl in valid_labels if pred_label)
        if valid_indices and pred_idx in valid_indices:
            metrics["target_match"] = True
            return True, "pass", metrics
        if valid_labels and lbl_ok:
            metrics["target_match"] = True
            return True, "pass", metrics
        return False, f"target_mismatch(got=idx:{pred_idx}/lbl:{pred_label}, want_idx={sorted(valid_indices)})", metrics

    if pred_action == "type":
        want_text = str(exp.get("text", "")).lower().strip()
        got_text = str(pred.get("text", "")).lower().strip()
        if want_text and want_text not in got_text:
            return False, f"text_mismatch(got={got_text}, want={want_text})", metrics
        if exp.get("submit") is not None and bool(pred.get("submit", False)) != bool(exp["submit"]):
            return False, f"submit_mismatch(got={pred.get('submit')}, want={exp['submit']})", metrics
        metrics["target_match"] = True
        return True, "pass", metrics

    if pred_action == "scroll":
        want_dir = str(exp.get("direction", "")).lower()
        got_dir = str(pred.get("direction", "")).lower()
        if want_dir and got_dir != want_dir:
            return False, f"dir_mismatch(got={got_dir}, want={want_dir})", metrics
        metrics["target_match"] = True
        return True, "pass", metrics

    if pred_action == "open_app":
        want_app = str(exp.get("app", "")).lower()
        got_app = str(pred.get("app", "")).lower()
        if want_app and want_app not in got_app:
            return False, f"app_mismatch(got={got_app}, want={want_app})", metrics
        metrics["target_match"] = True
        return True, "pass", metrics

    metrics["target_match"] = True
    return True, "pass", metrics


def predict_via_llama(llama_bin: str, model_path: str, case: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], float]:
    prompt = f"{SYSTEM_PROMPT}\n\n{build_prompt(case)}\nJSON:"
    t0 = time.monotonic()
    cmd = [
        llama_bin,
        "-m", model_path,
        "-p", prompt,
        "-n", "96",
        "--temp", "0",
        "--top-k", "1",
        "--no-display-prompt",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    return parse_json_action(res.stdout), elapsed_ms


def pull_traces(serial: str) -> int:
    RECORDED_DIR.mkdir(parents=True, exist_ok=True)
    res = subprocess.run(
        [ADB, "-s", serial, "shell", f"cat {TRACE_DEVICE_PATH} 2>/dev/null || true"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if res.returncode != 0:
        print(f"ADB pull failed: {res.stderr.strip()}", file=sys.stderr)
        return 1
    train_steps = []
    all_events = 0
    for line in res.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        all_events += 1
        if obj.get("event") == "train_step":
            train_steps.append(obj)
    out_file = RECORDED_DIR / "pixel11_train_steps.jsonl"
    with out_file.open("w", encoding="utf-8") as f:
        for row in train_steps:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Pulled {len(train_steps)} train_step records (from {all_events} total trace events) -> {out_file}")
    return 0


def run_eval(suite_path: Path, llama_bin: Optional[str], model_path: Optional[str]) -> int:
    if not suite_path.exists():
        print(f"Eval suite not found: {suite_path}", file=sys.stderr)
        return 1
    cases = [json.loads(ln) for ln in suite_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    total = len(cases)
    passed = 0
    fmt_ok = 0
    type_ok = 0
    target_ok = 0
    forbidden_hits = 0
    term_total = 0
    term_ok = 0
    latencies = []

    mode = f"model={Path(model_path).name}" if (llama_bin and model_path) else "golden_self_check"
    print(f"Running PixelDrive offline eval ({mode}) on {total} fixtures...")
    for c in cases:
        if llama_bin and model_path:
            pred, ms = predict_via_llama(llama_bin, model_path, c)
            latencies.append(ms)
        else:
            # Deterministic schema & fixture validation mode (validates prompt + expected JSON).
            pred = c.get("reference_action")
            ms = 0.0
        ok, reason, m = score_prediction(c, pred)
        if ok:
            passed += 1
        if m["format_valid"]:
            fmt_ok += 1
        if m["type_match"]:
            type_ok += 1
        if m["target_match"]:
            target_ok += 1
        if m["forbidden_hit"]:
            forbidden_hits += 1
        if m["termination_case"]:
            term_total += 1
            if m["termination_ok"]:
                term_ok += 1
        status = "PASS" if ok else f"FAIL({reason})"
        print(f"  [{c['id']}] {status} ({c.get('category', 'general')}) - {c['goal']}")

    print("\n=== Offline Eval Summary ===")
    print(f"  Pass Rate:           {passed}/{total} ({100.0 * passed / max(1, total):.1f}%)")
    print(f"  JSON Format Valid:   {fmt_ok}/{total} ({100.0 * fmt_ok / max(1, total):.1f}%)")
    print(f"  Action Type Match:   {type_ok}/{total} ({100.0 * type_ok / max(1, total):.1f}%)")
    print(f"  Target Node Match:   {target_ok}/{total} ({100.0 * target_ok / max(1, total):.1f}%)")
    print(f"  Forbidden Hits:      {forbidden_hits}")
    if term_total:
        print(f"  Termination Acc:     {term_ok}/{term_total} ({100.0 * term_ok / term_total:.1f}%)")
    if latencies:
        avg_ms = sum(latencies) / len(latencies)
        print(f"  Avg Latency:         {avg_ms:.0f} ms")
    return 0 if passed == total else 2


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pull-traces", action="store_true", help="Pull train_step JSONL from Pixel 11")
    ap.add_argument("--run", action="store_true", help="Run offline evaluation suite")
    ap.add_argument("--suite", type=Path, default=GOLDEN_FILE, help="Path to JSONL fixture suite")
    ap.add_argument("--serial", default=SERIAL, help="ADB device serial")
    ap.add_argument("--llama-bin", default=None, help="Path to llama-completion / llama-cli binary")
    ap.add_argument("--model", default=None, help="Path to local GGUF model to score")
    args = ap.parse_args()

    if not args.pull_traces and not args.run:
        ap.print_help()
        return 1
    rc = 0
    if args.pull_traces:
        rc = pull_traces(args.serial)
        if rc != 0:
            return rc
    if args.run:
        rc = run_eval(args.suite, args.llama_bin, args.model)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
