#!/usr/bin/env python3
"""Build balanced 5,998-row ep3 polish slice from distill_v4/mlx_gemma4_e2b/train.jsonl."""

from __future__ import annotations

import json
import pathlib
import random
import re
import shutil
from collections import Counter, defaultdict

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
DATA = SCRIPT_DIR / "data"
V4_EP1 = DATA / "distill_v4" / "mlx_gemma4_e2b"
V4_EP3 = DATA / "distill_v4" / "mlx_gemma4_e2b_ep3"
V3_VALID = DATA / "distill_v3" / "valid_v3.jsonl"
GOLDEN_V2 = DATA / "distill_v2" / "mlx_gemma4_e2b" / "eval_pixeldrive_v2.jsonl"

TARGETS = {
    "tap": 1800,
    "scroll": 1500,
    "done": 900,
    "type": 720,
    "open_app": 480,
    "back": 360,
    "ask": 238,
}


def load_jsonl(p: pathlib.Path) -> list[dict]:
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def action_of(row: dict) -> str:
    return str(json.loads(row["messages"][2]["content"]).get("action", "")).lower()


def app_stratified_pick(rows: list[dict], k: int, rng: random.Random) -> list[dict]:
    if k <= 0 or not rows:
        return []
    if len(rows) <= k:
        out = list(rows)
        rng.shuffle(out)
        return out
    by_app: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_app[str(r.get("app", ""))].append(r)
    for lst in by_app.values():
        rng.shuffle(lst)
    apps = list(by_app.keys())
    picked: list[dict] = []
    while len(picked) < k and apps:
        rng.shuffle(apps)
        next_apps = []
        for a in apps:
            if len(picked) >= k:
                next_apps.append(a)
                continue
            picked.append(by_app[a].pop())
            if by_app[a]:
                next_apps.append(a)
        apps = next_apps
    return picked


def pick_with_priority(pri: list[dict], rest: list[dict], target: int, rng: random.Random) -> list[dict]:
    if len(pri) >= target:
        return app_stratified_pick(pri, target, rng)
    return list(pri) + app_stratified_pick(rest, target - len(pri), rng)


def main() -> int:
    rng = random.Random(4242)
    all_rows = load_jsonl(V4_EP1 / "train.jsonl")
    by_act: dict[str, list[dict]] = defaultdict(list)
    for r in all_rows:
        by_act[action_of(r)].append(r)

    selected: list[dict] = []
    breakdown = {}

    # tap: 1,800 (keep v4 tap-before-type & hard-negative tap rows + app-stratified androidcontrol_tap)
    tap_pri = [r for r in by_act["tap"] if r.get("source") in ("v4_tap_before_type", "v4_hardneg_post_body") or str(r.get("source", "")).startswith("v4_hardneg_")]
    tap_ac = [r for r in by_act["tap"] if r.get("source") == "androidcontrol_tap"]
    tap_sel = pick_with_priority(tap_pri, tap_ac, TARGETS["tap"], rng)
    selected.extend(tap_sel)
    breakdown["tap"] = {"priority": len(tap_pri), "ac_pool": len(tap_ac), "picked": len(tap_sel)}

    # scroll: 1,500 (prioritize non-AC + app-stratified AC)
    scr_pri = [r for r in by_act["scroll"] if r.get("source") != "androidcontrol_scroll"]
    scr_ac = [r for r in by_act["scroll"] if r.get("source") == "androidcontrol_scroll"]
    scr_sel = pick_with_priority(scr_pri, scr_ac, TARGETS["scroll"], rng)
    selected.extend(scr_sel)
    breakdown["scroll"] = {"priority": len(scr_pri), "ac_pool": len(scr_ac), "picked": len(scr_sel)}

    # done: 900 (prioritize termination_done, dynamic_settings_toggles, v4 hard negatives + stratified AC done)
    done_pri = [
        r for r in by_act["done"]
        if r.get("source") in ("termination_done", "dynamic_settings_toggles")
        or str(r.get("source", "")).startswith("v4_hardneg_")
    ]
    done_ac = [r for r in by_act["done"] if r.get("source") == "androidcontrol_done"]
    done_sel = pick_with_priority(done_pri, done_ac, TARGETS["done"], rng)
    selected.extend(done_sel)
    breakdown["done"] = {"priority": len(done_pri), "ac_pool": len(done_ac), "picked": len(done_sel)}

    # type: 720 (prioritize non-AC + stratified AC)
    type_pri = [r for r in by_act["type"] if r.get("source") != "androidcontrol_type"]
    type_ac = [r for r in by_act["type"] if r.get("source") == "androidcontrol_type"]
    type_sel = pick_with_priority(type_pri, type_ac, TARGETS["type"], rng)
    selected.extend(type_sel)
    breakdown["type"] = {"priority": len(type_pri), "ac_pool": len(type_ac), "picked": len(type_sel)}

    # open_app: 480 (app-stratified)
    oa_sel = app_stratified_pick(by_act["open_app"], TARGETS["open_app"], rng)
    selected.extend(oa_sel)
    breakdown["open_app"] = {"pool": len(by_act["open_app"]), "picked": len(oa_sel)}

    # back: 360 (prioritize e4b_v3_back_recovery & popup_dismiss_back / v4_hardneg_popup_back)
    back_pri = [
        r for r in by_act["back"]
        if r.get("source") in ("e4b_v3_back_recovery", "popup_dismiss_back", "v4_hardneg_popup_back")
        or "popup" in str(r.get("source", "")).lower()
    ]
    back_pri_ids = {id(r) for r in back_pri}
    back_rest = [r for r in by_act["back"] if id(r) not in back_pri_ids]
    back_sel = pick_with_priority(back_pri, back_rest, TARGETS["back"], rng)
    selected.extend(back_sel)
    breakdown["back"] = {"priority": len(back_pri), "rest_pool": len(back_rest), "picked": len(back_sel)}

    # ask: ALL 238 rows (no duplication)
    ask_sel = list(by_act["ask"])
    assert len(ask_sel) == TARGETS["ask"], f"Expected 238 ask rows, got {len(ask_sel)}"
    selected.extend(ask_sel)
    breakdown["ask"] = {"pool": len(by_act["ask"]), "picked": len(ask_sel)}

    rng.shuffle(selected)

    # Assertions
    assert len(selected) == 5998, f"Expected 5998 rows, got {len(selected)}"
    act_counts = Counter(action_of(r) for r in selected)
    assert dict(act_counts) == TARGETS, f"Action mismatch: {dict(act_counts)} vs {TARGETS}"

    valid_v3 = load_jsonl(V3_VALID)
    golden_v2 = load_jsonl(GOLDEN_V2)
    valid_prompts = {norm_text(r["messages"][1]["content"]) for r in valid_v3}
    golden_prompts = {norm_text(next(m["content"] for m in r["prompt"] if m["role"] == "user")) for r in golden_v2}
    sel_prompts = {norm_text(r["messages"][1]["content"]) for r in selected}

    ov_v3 = len(sel_prompts & valid_prompts)
    ov_g2 = len(sel_prompts & golden_prompts)
    assert ov_v3 == 0, f"Overlap with valid_v3: {ov_v3}"
    assert ov_g2 == 0, f"Overlap with golden_v2: {ov_g2}"

    # Q1-Q4 shuffle uniformity check
    n = len(selected)
    q = n // 4
    max_dev = 0.0
    q_devs = {}
    for qi in range(4):
        chunk = selected[qi * q : (qi + 1) * q if qi < 3 else n]
        cc = Counter(action_of(r) for r in chunk)
        row_devs = {}
        for act in TARGETS:
            gp = 100.0 * act_counts[act] / n
            qp = 100.0 * cc[act] / len(chunk)
            dev = abs(qp - gp)
            row_devs[act] = round(dev, 2)
            max_dev = max(max_dev, dev)
        q_devs[f"Q{qi+1}"] = row_devs
    assert max_dev <= 2.0, f"Shuffle max_dev {max_dev:.2f}% > 2.0% ({q_devs})"

    # Write outputs
    V4_EP3.mkdir(parents=True, exist_ok=True)
    (V4_EP3 / "train.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in selected) + "\n",
        encoding="utf-8",
    )
    shutil.copy2(V4_EP1 / "valid.jsonl", V4_EP3 / "valid.jsonl")

    stats = {
        "total_rows": len(selected),
        "unique_prompts": len(sel_prompts),
        "actions": dict(act_counts),
        "breakdown": breakdown,
        "overlap_valid_v3": ov_v3,
        "overlap_golden_v2": ov_g2,
        "max_quarter_dev_pct": round(max_dev, 2),
        "quarter_devs": q_devs,
    }
    (V4_EP3 / "stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))
    print(f"PASS ep3 slice: n={len(selected)} unique={len(sel_prompts)} ov_v3={ov_v3} ov_g2={ov_g2} max_q_dev={max_dev:.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
