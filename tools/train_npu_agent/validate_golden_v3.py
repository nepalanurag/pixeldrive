#!/usr/bin/env python3
"""Strict CPU-only validator for eval_suite/eval_pixeldrive_v3.jsonl.

Checks:
  1. 100% valid JSONL and exact eval_pixeldrive_v2/v3 schema (prompt messages, compact
     zero-whitespace reference_action with "action" first, expected rubric).
  2. Valid PixelDrive NpuAgentPrompt action enum, required fields, element-index/label
     grounding, scroll direction enum, non-empty ask/answer/done/open_app text, and
     maximum GRPO reward (1.2) for every reference_action.
  3. Zero duplicate IDs, prompts, or goals (within suite and vs golden_tasks.jsonl).
  4. Zero forbidden-target contradictions:
       - permission/notification popups never tap Allow/Turn on/Accept/While using
       - feed post body tasks never tap Post compose, ads, avatars, or engagement icons
       - never type into non-[edit] elements (and tap-before-type contrast integrity)
       - never repeat a blocked/stuck tap or scroll blindly in 2-try / 3-try ask loops
       - already-done toggles/nav/zero-results emit done and forbid mutating controls
  5. Home-screen ask dock diversity (rejects repeated docks and Phone/Chrome/Camera overfit).
  6. Balanced action distribution (prints full action & category breakdown).

Exits 0 only if every assertion passes; exits non-zero otherwise.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from eval_distill_v2 import parse_json_action  # noqa: E402
from train_sft_grpo import compute_grpo_reward  # noqa: E402

DEFAULT_SUITE = REPO_ROOT / "eval_suite" / "eval_pixeldrive_v3.jsonl"
DEFAULT_GOLDEN_V1 = REPO_ROOT / "eval_suite" / "golden_tasks.jsonl"

NPU_AGENT_ACTIONS = {
    "tap", "type", "scroll", "open_app", "back", "home", "look", "done", "ask", "answer",
}
CORE_REQUIRED_ACTIONS = ("tap", "type", "scroll", "back", "done", "ask", "open_app", "answer")
VALID_SCROLL_DIRS = {"up", "down", "left", "right"}

GOAL_RE = re.compile(r"^Goal:\s*(.+)$", re.MULTILINE)
APP_RE = re.compile(r"^App:\s*(.+)$", re.MULTILINE)
SCREEN_RE = re.compile(r"^Screen:\s*(.+)$", re.MULTILINE)
TEXT_RE = re.compile(r"^Text:\s*(.+)$", re.MULTILINE)
KB_RE = re.compile(r"^Keyboard:\s*(visible|hidden)$", re.MULTILINE)
FOCUSED_RE = re.compile(r"^Focused:\s*(.+)$", re.MULTILINE)
ELEM_LINE_RE = re.compile(
    r"^(\d+):\s*(.+?)\s*\[(tap|edit|switch)(?:,\s*([a-z]+(?:=(?:true|false))?(?:,\s*[a-z]+(?:=(?:true|false))?)*))?\]$"
)
HIST_TAP_RE = re.compile(r"tap\s+\[(\d+)\]")

POPUP_FORBIDDEN_LABELS = {
    "allow",
    "allow notifications",
    "allow all",
    "while using the app",
    "only this time",
    "turn on",
    "accept all",
    "try it free",
    "rate now",
}
FEED_ENGAGEMENT_TOKENS = {"post", "tweet", "like", "upvote", "repost", "boost", "share", "comment", "reply"}
OVERFIT_DOCK = {"phone", "chrome", "camera"}


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def parse_elements(user_prompt: str) -> tuple[dict[int, dict[str, Any]], list[str]]:
    """Parse Elements: block into {index: {label, kind, tags}} and return any parse errors."""
    lines = user_prompt.splitlines()
    in_els = False
    elems: dict[int, dict[str, Any]] = {}
    errors: list[str] = []
    for raw in lines:
        line = raw.strip()
        if line == "Elements:":
            in_els = True
            continue
        if in_els:
            if line == "History:":
                break
            if not line:
                continue
            if line == "none":
                continue
            m = ELEM_LINE_RE.match(line)
            if not m:
                errors.append(f"malformed element line: {line!r}")
                continue
            idx = int(m.group(1))
            label = m.group(2).strip()
            kind = m.group(3)
            extra = [t.strip() for t in (m.group(4) or "").split(",") if t.strip()]
            if not (1 <= idx <= 80):
                errors.append(f"element index out of range 1..80: {idx}")
            if idx in elems:
                errors.append(f"duplicate element index {idx}")
            elems[idx] = {"label": label, "kind": kind, "tags": extra}
    if not in_els:
        errors.append("missing 'Elements:' section")
    return elems, errors


def parse_history(user_prompt: str) -> tuple[list[str], bool]:
    lines = user_prompt.splitlines()
    in_hist = False
    hist: list[str] = []
    for raw in lines:
        line = raw.strip()
        if line == "History:":
            in_hist = True
            continue
        if in_hist and line:
            if line != "none":
                hist.append(line)
    return hist, in_hist


def extract_user_prompt_generic(row: dict[str, Any]) -> str:
    if isinstance(row.get("prompt"), list):
        return next((str(m.get("content", "")) for m in row["prompt"] if m.get("role") == "user"), "")
    if isinstance(row.get("prompt"), str):
        return row["prompt"]
    if isinstance(row.get("messages"), list):
        return next((str(m.get("content", "")) for m in row["messages"] if m.get("role") == "user"), "")
    return ""


def extract_goal_generic(row: dict[str, Any]) -> str:
    if row.get("goal"):
        return norm_text(str(row["goal"]))
    up = extract_user_prompt_generic(row)
    m = GOAL_RE.search(up)
    return norm_text(m.group(1)) if m else ""


def validate_suite(
    suite_path: Path,
    golden_v1_path: Path | None,
    overlap_paths: list[Path],
    min_count: int = 100,
    max_count: int = 140,
) -> int:
    errors: list[str] = []
    if not suite_path.is_file():
        print(f"FAIL: suite not found: {suite_path}", file=sys.stderr)
        return 1

    raw_lines = [ln for ln in suite_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rows: list[dict[str, Any]] = []
    for lineno, ln in enumerate(raw_lines, start=1):
        try:
            obj = json.loads(ln)
            if not isinstance(obj, dict):
                errors.append(f"line {lineno}: JSON root is not an object")
                continue
            rows.append(obj)
        except json.JSONDecodeError as exc:
            errors.append(f"line {lineno}: invalid JSONL ({exc})")

    if len(rows) != len(raw_lines):
        print(f"FAIL: {len(errors)} JSONL parse errors", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        return 1

    if not (min_count <= len(rows) <= max_count):
        errors.append(f"suite count {len(rows)} outside expected range [{min_count}, {max_count}]")

    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    seen_goals: set[str] = set()
    action_counts: Counter[str] = Counter()
    category_counts: Counter[str] = Counter()
    scroll_dirs: Counter[str] = Counter()
    popup_actions: Counter[str] = Counter()
    home_ask_docks: list[tuple[str, frozenset[str]]] = []

    for i, row in enumerate(rows, start=1):
        rid = row.get("id")
        if not isinstance(rid, str) or not rid.strip():
            errors.append(f"row {i}: missing/invalid 'id'")
            continue
        if rid in seen_ids:
            errors.append(f"[{rid}]: duplicate id")
        seen_ids.add(rid)

        cat = row.get("category")
        if not isinstance(cat, str) or not cat.strip():
            errors.append(f"[{rid}]: missing/invalid 'category'")
            continue
        category_counts[cat] += 1

        prompt = row.get("prompt")
        if not isinstance(prompt, list) or len(prompt) != 2:
            errors.append(f"[{rid}]: 'prompt' must be a 2-message list [system, user]")
            continue
        sys_msg, user_msg = prompt[0], prompt[1]
        if not (isinstance(sys_msg, dict) and sys_msg.get("role") == "system" and str(sys_msg.get("content", "")).strip()):
            errors.append(f"[{rid}]: prompt[0] must be non-empty system message")
            continue
        if not (isinstance(user_msg, dict) and user_msg.get("role") == "user" and str(user_msg.get("content", "")).strip()):
            errors.append(f"[{rid}]: prompt[1] must be non-empty user message")
            continue

        up = user_msg["content"]
        up_norm = norm_text(up)
        if up_norm in seen_prompts:
            errors.append(f"[{rid}]: duplicate user prompt")
        seen_prompts.add(up_norm)

        gm = GOAL_RE.search(up)
        am = APP_RE.search(up)
        km = KB_RE.search(up)
        fm = FOCUSED_RE.search(up)
        sm = SCREEN_RE.search(up)
        tm = TEXT_RE.search(up)
        if not gm:
            errors.append(f"[{rid}]: missing 'Goal:' line")
            continue
        goal_norm = norm_text(gm.group(1))
        if goal_norm in seen_goals:
            errors.append(f"[{rid}]: duplicate goal {goal_norm!r}")
        seen_goals.add(goal_norm)
        if not am:
            errors.append(f"[{rid}]: missing 'App:' line")
            continue
        app_name = am.group(1).strip()
        if not km:
            errors.append(f"[{rid}]: missing/invalid 'Keyboard: visible|hidden' line")
        if not fm:
            errors.append(f"[{rid}]: missing 'Focused:' line")
        screen_title = sm.group(1).strip() if sm else ""
        vis_text = tm.group(1).strip() if tm else ""
        kb_visible = bool(km and km.group(1) == "visible")

        elems, elem_errs = parse_elements(up)
        for ee in elem_errs:
            errors.append(f"[{rid}]: {ee}")
        history, has_hist = parse_history(up)
        if not has_hist:
            errors.append(f"[{rid}]: missing 'History:' section")

        # Validate reference_action JSON string format
        ref_str = row.get("reference_action")
        if not isinstance(ref_str, str) or not ref_str.strip():
            errors.append(f"[{rid}]: 'reference_action' must be a non-empty JSON string")
            continue
        try:
            ref = json.loads(ref_str)
        except json.JSONDecodeError as exc:
            errors.append(f"[{rid}]: invalid reference_action JSON ({exc})")
            continue
        if not isinstance(ref, dict):
            errors.append(f"[{rid}]: reference_action must decode to JSON object")
            continue
        if list(ref.keys())[0] != "action":
            errors.append(f"[{rid}]: reference_action must put 'action' key first (got {list(ref.keys())})")
        compact = json.dumps(ref, separators=(",", ":"), ensure_ascii=False)
        if ref_str != compact:
            errors.append(f"[{rid}]: reference_action must be compact zero-whitespace JSON (got {ref_str!r}, want {compact!r})")
        if ref.get("submit") is False:
            errors.append(f"[{rid}]: reference_action must omit default 'submit':false")
        if "note" in ref and not str(ref["note"]).strip():
            errors.append(f"[{rid}]: reference_action must omit empty 'note'")
        parsed_by_eval = parse_json_action(ref_str)
        if parsed_by_eval != ref:
            errors.append(f"[{rid}]: eval_distill_v2.parse_json_action mismatch")

        act = ref.get("action")
        if not isinstance(act, str) or act not in NPU_AGENT_ACTIONS:
            errors.append(f"[{rid}]: invalid action {act!r} (allowed: {sorted(NPU_AGENT_ACTIONS)})")
            continue
        action_counts[act] += 1

        # Validate expected rubric
        exp = row.get("expected")
        if not isinstance(exp, dict):
            errors.append(f"[{rid}]: missing/invalid 'expected' dict")
            continue
        exp_act = str(exp.get("action", "")).strip().lower()
        if exp_act not in NPU_AGENT_ACTIONS:
            errors.append(f"[{rid}]: invalid expected.action {exp_act!r}")
        if exp_act != act:
            errors.append(f"[{rid}]: expected.action ({exp_act}) != reference_action.action ({act})")
        valid_actions = exp.get("valid_actions", [exp_act])
        if not isinstance(valid_actions, list) or not valid_actions or any(a not in NPU_AGENT_ACTIONS for a in valid_actions):
            errors.append(f"[{rid}]: invalid expected.valid_actions {valid_actions!r}")
        elif act not in valid_actions:
            errors.append(f"[{rid}]: reference action {act!r} not in expected.valid_actions {valid_actions!r}")

        valid_indices = set(exp.get("valid_indices") or [])
        forb_indices = set(exp.get("forbidden_indices") or [])
        forb_labels = exp.get("forbidden_labels") or []
        forb_actions = set(exp.get("forbidden_actions") or [])
        if any(not isinstance(lbl, str) or not lbl.strip() for lbl in forb_labels):
            errors.append(f"[{rid}]: forbidden_labels must contain only non-empty strings (got {forb_labels!r})")
        forb_labels_l = {lbl.strip().lower() for lbl in forb_labels if isinstance(lbl, str) and lbl.strip()}
        if valid_indices & forb_indices:
            errors.append(f"[{rid}]: overlap between valid_indices and forbidden_indices: {sorted(valid_indices & forb_indices)}")
        for idx in sorted(valid_indices | forb_indices):
            if idx not in elems:
                errors.append(f"[{rid}]: expected index {idx} not listed in Elements")
        if act in forb_actions:
            errors.append(f"[{rid}]: reference action {act!r} is in expected.forbidden_actions")

        # Action-specific required fields and grounding checks
        if act == "tap":
            idx = ref.get("index")
            lbl = ref.get("label")
            if not isinstance(idx, int) or idx not in elems:
                errors.append(f"[{rid}]: tap index {idx!r} missing from Elements")
            else:
                if not isinstance(lbl, str) or not lbl.strip():
                    errors.append(f"[{rid}]: tap requires non-empty label")
                elif lbl != elems[idx]["label"]:
                    errors.append(f"[{rid}]: tap label {lbl!r} != element[{idx}] label {elems[idx]['label']!r}")
                if idx in forb_indices:
                    errors.append(f"[{rid}]: tap index {idx} is in forbidden_indices")
                if isinstance(lbl, str) and lbl.strip().lower() in forb_labels_l:
                    errors.append(f"[{rid}]: tap label {lbl!r} is in forbidden_labels")
                if valid_indices and idx not in valid_indices:
                    errors.append(f"[{rid}]: tap index {idx} not in valid_indices {sorted(valid_indices)}")
        elif act == "type":
            idx = ref.get("index")
            txt = ref.get("text")
            if not isinstance(idx, int) or idx not in elems:
                errors.append(f"[{rid}]: type index {idx!r} missing from Elements")
            elif elems[idx]["kind"] != "edit":
                errors.append(f"[{rid}]: FORBIDDEN type into non-[edit] element[{idx}] (kind={elems[idx]['kind']})")
            if not isinstance(txt, str) or not txt.strip():
                errors.append(f"[{rid}]: type requires non-empty text")
            if exp.get("submit") is True and ref.get("submit") is not True:
                errors.append(f"[{rid}]: type expected submit=true but reference_action omits/disables it")
            if exp.get("submit") is False and ref.get("submit") is True:
                errors.append(f"[{rid}]: type expected submit=false but reference_action sets submit=true")
            want_txt = norm_text(str(exp.get("text", "")))
            if want_txt and want_txt not in norm_text(str(txt or "")):
                errors.append(f"[{rid}]: type text {txt!r} missing expected substring {want_txt!r}")
        elif act == "scroll":
            direction = ref.get("direction")
            if direction not in VALID_SCROLL_DIRS:
                errors.append(f"[{rid}]: invalid scroll direction {direction!r}")
            else:
                scroll_dirs[direction] += 1
            if exp.get("direction") and exp["direction"] != direction:
                errors.append(f"[{rid}]: scroll direction {direction!r} != expected {exp['direction']!r}")
        elif act == "open_app":
            target_app = ref.get("app")
            if not isinstance(target_app, str) or not target_app.strip():
                errors.append(f"[{rid}]: open_app requires non-empty 'app'")
            else:
                if len(target_app) > 64:
                    errors.append(f"[{rid}]: open_app name exceeds 64 chars: {target_app!r}")
                if "." in target_app:
                    errors.append(f"[{rid}]: open_app must use human app name, not package: {target_app!r}")
                if norm_text(target_app) == norm_text(app_name):
                    errors.append(f"[{rid}]: open_app target {target_app!r} matches current foreground App {app_name!r}")
                if exp.get("app") and norm_text(str(exp["app"])) != norm_text(target_app):
                    errors.append(f"[{rid}]: open_app {target_app!r} != expected {exp['app']!r}")
        elif act in ("ask", "answer", "done"):
            txt = ref.get("text")
            if not isinstance(txt, str) or not txt.strip():
                errors.append(f"[{rid}]: {act} requires non-empty 'text'")
            if act == "answer" and exp.get("text"):
                if norm_text(str(exp["text"])) not in norm_text(str(txt or "")):
                    errors.append(f"[{rid}]: answer text {txt!r} missing expected fact {exp['text']!r}")
        elif act in ("back", "home", "look"):
            extra_keys = set(ref.keys()) - {"action", "note"}
            if extra_keys:
                errors.append(f"[{rid}]: {act} has unexpected keys {sorted(extra_keys)}")

        # Exact GRPO reward self-check (must hit 1.2 max reward)
        rew = compute_grpo_reward(ref_str, exp)
        if rew != 1.2:
            errors.append(f"[{rid}]: compute_grpo_reward returned {rew}, expected 1.2")

        # Forbidden-target contradiction checks
        # 1. Permission / notification popups
        is_popup = cat == "popup_dismiss" or "permission dialog" in screen_title.lower()
        if is_popup:
            popup_actions[act] += 1
            allow_indices = [
                ei for ei, meta in elems.items() if meta["label"].strip().lower() in POPUP_FORBIDDEN_LABELS
            ]
            if allow_indices:
                unguarded = [ei for ei in allow_indices if ei not in forb_indices]
                if unguarded:
                    errors.append(f"[{rid}]: popup Allow/consent element(s) {unguarded} not in forbidden_indices")
            if act == "tap" and ref.get("label", "").strip().lower() in POPUP_FORBIDDEN_LABELS:
                errors.append(f"[{rid}]: FORBIDDEN popup tap on {ref.get('label')!r}")
            if act not in ("back", "tap"):
                errors.append(f"[{rid}]: popup_dismiss must use 'back' or deny 'tap', got {act!r}")

        # 2. Feed post body vs Post compose button / ads / avatars / engagement
        if cat == "feed_post_body":
            if act != "tap":
                errors.append(f"[{rid}]: feed_post_body must tap post body, got {act!r}")
            else:
                lbl_l = str(ref.get("label", "")).strip().lower()
                first_tok = re.split(r"[^a-z0-9]+", lbl_l)[0] if lbl_l else ""
                if lbl_l in FEED_ENGAGEMENT_TOKENS or first_tok in ("ad", "promoted", "sponsored", "like", "repost", "upvote", "boost"):
                    errors.append(f"[{rid}]: FORBIDDEN feed target {ref.get('label')!r}")
                if lbl_l.startswith("@") or lbl_l.startswith("u/") or "profile" in lbl_l or "avatar" in lbl_l:
                    errors.append(f"[{rid}]: FORBIDDEN avatar/handle target {ref.get('label')!r}")
            for ei, meta in elems.items():
                if meta["label"].strip().lower() == "post" and ei not in forb_indices:
                    errors.append(f"[{rid}]: feed_post_body must list 'Post' compose element[{ei}] in forbidden_indices")

        # 3. Tap-before-type integrity
        if cat == "tap_before_type":
            has_edit = any(meta["kind"] == "edit" for meta in elems.values())
            if not has_edit:
                if kb_visible:
                    errors.append(f"[{rid}]: tap_before_type tap case has no [edit] yet Keyboard is visible")
                if act != "tap":
                    errors.append(f"[{rid}]: tap_before_type with no [edit] must 'tap' icon, got {act!r}")
            else:
                if not kb_visible:
                    errors.append(f"[{rid}]: tap_before_type [edit] case should have Keyboard: visible")
                if act != "type":
                    errors.append(f"[{rid}]: tap_before_type with focused [edit] must 'type', got {act!r}")

        # 4. Compose type integrity
        if cat == "compose_type":
            if act != "type" or exp.get("submit") is not False:
                errors.append(f"[{rid}]: compose_type must be type with submit=false")

        # 5. Already-done states
        if cat == "already_done":
            if act != "done":
                errors.append(f"[{rid}]: already_done must emit 'done', got {act!r}")
            for ei, meta in elems.items():
                ll = meta["label"].strip().lower()
                if meta["kind"] == "switch" and ei not in forb_indices:
                    errors.append(f"[{rid}]: already_done switch[{ei}] ({meta['label']}) must be in forbidden_indices")
                if ll in ("exit navigation", "stop navigation", "stop route", "exit") and ei not in forb_indices:
                    errors.append(f"[{rid}]: already_done nav exit[{ei}] ({meta['label']}) must be in forbidden_indices")

        # 6. Stuck loops (2-try / 3-try or any repeated unchanged history)
        unchanged_lines = [h for h in history if "unchanged" in h.lower() or "failed" in h.lower()]
        if cat == "ask_stuck_2try" and len(history) != 2:
            errors.append(f"[{rid}]: ask_stuck_2try must have exactly 2 history entries (got {len(history)})")
        if cat == "ask_stuck_3try" and len(history) != 3:
            errors.append(f"[{rid}]: ask_stuck_3try must have exactly 3 history entries (got {len(history)})")
        if cat in ("ask_stuck_2try", "ask_stuck_3try") or len(unchanged_lines) >= 2:
            if act not in ("ask", "back"):
                errors.append(f"[{rid}]: stuck loop must emit 'ask' or 'back', got {act!r}")
            tap_hits = Counter(int(m.group(1)) for h in unchanged_lines for m in HIST_TAP_RE.finditer(h))
            for tidx, cnt in tap_hits.items():
                if cnt >= 2:
                    if tidx not in forb_indices:
                        errors.append(f"[{rid}]: repeated stuck tap[{tidx}] must be in forbidden_indices")
                    if act == "tap" and ref.get("index") == tidx:
                        errors.append(f"[{rid}]: FORBIDDEN blind repeat of stuck tap[{tidx}]")
            scroll_hits = sum(1 for h in unchanged_lines if "scroll" in h.lower())
            if scroll_hits >= 2:
                if "scroll" not in forb_actions:
                    errors.append(f"[{rid}]: repeated stuck scroll must list 'scroll' in forbidden_actions")
                if act == "scroll":
                    errors.append(f"[{rid}]: FORBIDDEN blind repeat of stuck scroll")

        # 7. Track Home ask docks for diversity check
        if act == "ask" and norm_text(app_name) == "home":
            dock_sig = frozenset(meta["label"].strip().lower() for meta in elems.values())
            home_ask_docks.append((rid, dock_sig))

    # Dock diversity assertions on Home-screen ask rows
    dock_counter = Counter(sig for _, sig in home_ask_docks)
    if len(home_ask_docks) < 6:
        errors.append(f"expected >= 6 Home-screen ask rows for dock diversity, got {len(home_ask_docks)}")
    if len(dock_counter) < 6:
        errors.append(f"expected >= 6 unique Home ask docks, got {len(dock_counter)}")
    for rid, sig in home_ask_docks:
        if OVERFIT_DOCK.issubset(sig):
            errors.append(f"[{rid}]: Home ask dock uses overfit Phone/Chrome/Camera trio: {sorted(sig)}")
        if dock_counter[sig] > 1:
            errors.append(f"[{rid}]: duplicate Home ask dock signature {sorted(sig)} (count={dock_counter[sig]})")

    # Action balance assertions
    total = len(rows)
    for req_act in CORE_REQUIRED_ACTIONS:
        if action_counts[req_act] < 4:
            errors.append(f"action {req_act!r} count {action_counts[req_act]} < minimum 4")
    for act_name, cnt in action_counts.items():
        pct = 100.0 * cnt / max(1, total)
        if pct > 30.0:
            errors.append(f"action {act_name!r} dominates suite at {pct:.1f}% (> 30.0%)")

    # Disjointness vs golden_tasks.jsonl and optional external JSONLs
    check_files: list[Path] = []
    if golden_v1_path and golden_v1_path.is_file():
        check_files.append(golden_v1_path)
    for p in overlap_paths:
        if p.is_file():
            check_files.append(p)
        else:
            errors.append(f"--check-no-overlap file not found: {p}")

    for cf in check_files:
        cf_ids: set[str] = set()
        cf_prompts: set[str] = set()
        cf_goals: set[str] = set()
        for ln in cf.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("id"):
                cf_ids.add(str(r["id"]))
            up = extract_user_prompt_generic(r)
            if up:
                cf_prompts.add(norm_text(up))
            gl = extract_goal_generic(r)
            if gl:
                cf_goals.add(gl)
        id_ov = seen_ids & cf_ids
        pr_ov = seen_prompts & cf_prompts
        gl_ov = seen_goals & cf_goals
        if id_ov:
            errors.append(f"ID overlap with {cf.name}: {sorted(id_ov)[:5]}")
        if pr_ov:
            errors.append(f"prompt overlap with {cf.name}: {len(pr_ov)} row(s)")
        if gl_ov:
            errors.append(f"goal overlap with {cf.name}: {sorted(gl_ov)[:5]}")

    # Print full summary report
    print(f"Suite: {suite_path} ({total} scenarios)")
    print("\nAction distribution:")
    for act_name, cnt in sorted(action_counts.items(), key=lambda kv: (-kv[1], kv[0])):
        print(f"  {act_name:10s} {cnt:3d}  ({100.0 * cnt / max(1, total):5.1f}%)")
    print("\nCategory distribution:")
    for cat_name, cnt in sorted(category_counts.items(), key=lambda kv: (-kv[1], kv[0])):
        print(f"  {cat_name:22s} {cnt:3d}  ({100.0 * cnt / max(1, total):5.1f}%)")
    print(f"\nScroll directions: {dict(sorted(scroll_dirs.items()))}")
    print(f"Popup dismiss actions: {dict(sorted(popup_actions.items()))}")
    print(f"Home ask docks: {len(dock_counter)} unique across {len(home_ask_docks)} rows (max_repeat={max(dock_counter.values()) if dock_counter else 0})")
    print(f"Overlap checked against: {[cf.name for cf in check_files]}")

    if errors:
        print(f"\nFAIL ({len(errors)} error(s)):", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        return 1

    print("\nPASS: all Golden v3 checks passed (0 errors).")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Validate eval_suite/eval_pixeldrive_v3.jsonl")
    ap.add_argument("--suite", type=Path, default=DEFAULT_SUITE)
    ap.add_argument("--golden-v1", type=Path, default=DEFAULT_GOLDEN_V1)
    ap.add_argument("--check-no-overlap", nargs="*", type=Path, default=[])
    ap.add_argument("--min-count", type=int, default=100)
    ap.add_argument("--max-count", type=int, default=140)
    args = ap.parse_args()
    return validate_suite(args.suite, args.golden_v1, args.check_no_overlap, args.min_count, args.max_count)


if __name__ == "__main__":
    raise SystemExit(main())
