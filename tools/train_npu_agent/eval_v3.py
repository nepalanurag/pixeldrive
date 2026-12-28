#!/usr/bin/env python3
"""Detailed evaluator for valid_v3.jsonl (n=479) + eval_pixeldrive_v2.jsonl (n=34).

Reports overall metrics, unseen-app accuracy, and per-action accuracy for
tap, type, scroll, back, done, open_app, ask.
"""

from __future__ import annotations

import argparse
import json
import resource
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from eval_distill_v2 import make_runner, parse_json_action, score_valid_row, strip_thinking
from train_sft_grpo import compute_grpo_reward

TRACKED_ACTIONS = ("tap", "type", "scroll", "back", "done", "open_app", "ask")


def run(args: argparse.Namespace) -> int:
    t0 = time.monotonic()
    backend_used, gen_fn, mx = make_runner(args.model, str(args.adapter) if args.adapter else None, args.backend)

    # Identify unseen apps (apps absent from train_v3_balanced.jsonl)
    train_apps = set()
    if args.train_ref.is_file():
        for ln in args.train_ref.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    train_apps.add(str(json.loads(ln).get("app", "")).strip())
                except Exception:
                    pass

    valid_rows = [json.loads(ln) for ln in args.valid.read_text(encoding="utf-8").splitlines() if ln.strip()]
    n_json = n_act = n_exact = n_idx_tot = n_idx_ok = 0
    unseen_c = Counter()
    per_act: dict[str, Counter] = defaultdict(Counter)
    latencies: list[float] = []
    sample_fails: list[dict[str, Any]] = []

    for i, row in enumerate(valid_rows, start=1):
        msgs = row["messages"][:2]
        ref_str = row["messages"][2]["content"]
        ref = json.loads(ref_str)
        ra = str(ref.get("action", "")).lower()
        src = str(row.get("source", ""))
        app = str(row.get("app", "")).strip()
        is_unseen_ac = src.startswith("androidcontrol_") and app not in train_apps

        raw, dt_ms = gen_fn(msgs, args.max_tokens)
        latencies.append(dt_ms)
        pred = parse_json_action(raw)
        vj, aok, iok, ex = score_valid_row(pred, ref)

        n_json += int(vj)
        n_act += int(aok)
        n_exact += int(ex)
        if iok is not None:
            n_idx_tot += 1
            n_idx_ok += int(iok)
        if is_unseen_ac:
            unseen_c["n"] += 1
            unseen_c["json"] += int(vj)
            unseen_c["act"] += int(aok)
            unseen_c["exact"] += int(ex)
        if ra in TRACKED_ACTIONS:
            per_act[ra]["n"] += 1
            per_act[ra]["act"] += int(aok)
            per_act[ra]["exact"] += int(ex)
        if not ex and len(sample_fails) < 10:
            sample_fails.append({
                "id": row.get("id"),
                "source": src,
                "app": app,
                "expected": ref_str,
                "predicted": strip_thinking(raw)[:160],
            })
        if i % 100 == 0 or i == len(valid_rows):
            mx.clear_cache()

    n = max(1, len(valid_rows))
    un_n = max(1, unseen_c["n"])
    valid_summary = {
        "n": len(valid_rows),
        "valid_json_pct": round(100.0 * n_json / n, 2),
        "action_acc_pct": round(100.0 * n_act / n, 2),
        "target_index_acc_pct": round(100.0 * n_idx_ok / max(1, n_idx_tot), 2),
        "exact_match_pct": round(100.0 * n_exact / n, 2),
        "median_ms": round(statistics.median(latencies), 1) if latencies else 0.0,
        "unseen_apps": {
            "n": unseen_c["n"],
            "valid_json_pct": round(100.0 * unseen_c["json"] / un_n, 2),
            "action_acc_pct": round(100.0 * unseen_c["act"] / un_n, 2),
            "exact_match_pct": round(100.0 * unseen_c["exact"] / un_n, 2),
        },
        "per_action": {
            a: {
                "n": per_act[a]["n"],
                "action_acc_pct": round(100.0 * per_act[a]["act"] / max(1, per_act[a]["n"]), 1),
                "exact_match_pct": round(100.0 * per_act[a]["exact"] / max(1, per_act[a]["n"]), 1),
            }
            for a in TRACKED_ACTIONS
        },
        "sample_failures": sample_fails,
    }

    g_rows = [json.loads(ln) for ln in args.golden.read_text(encoding="utf-8").splitlines() if ln.strip()]
    g_rew = []
    g_pass = g_forb = g_json = 0
    g_fails = []
    for r in g_rows:
        raw, _ = gen_fn(r["prompt"], args.max_tokens)
        cl = strip_thinking(raw)
        if parse_json_action(raw) is not None:
            g_json += 1
        rw = compute_grpo_reward(cl, r.get("expected") or {})
        g_rew.append(rw)
        if rw < 0:
            g_forb += 1
        if rw >= 1.1:
            g_pass += 1
        else:
            g_fails.append({"id": r["id"], "reward": rw, "predicted": cl[:140]})
    mx.clear_cache()

    gn = max(1, len(g_rows))
    golden_summary = {
        "n": len(g_rows),
        "valid_json_pct": round(100.0 * g_json / gn, 2),
        "pass_count": g_pass,
        "pass_pct": round(100.0 * g_pass / gn, 2),
        "mean_reward": round(sum(g_rew) / gn, 4),
        "forbidden_hits": g_forb,
        "failures": g_fails,
    }

    report = {
        "label": args.label,
        "model": args.model,
        "adapter": str(args.adapter) if args.adapter else None,
        "backend": backend_used,
        "elapsed_s": round(time.monotonic() - t0, 1),
        "peak_mlx_gb": round(mx.get_peak_memory() / 1e9, 2),
        "peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2),
        "valid_v3": valid_summary,
        "golden_v2": golden_summary,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[{args.label}] valid_v3: JSON={valid_summary['valid_json_pct']:.1f}% "
        f"Act={valid_summary['action_acc_pct']:.1f}% Ex={valid_summary['exact_match_pct']:.1f}% "
        f"Unseen={valid_summary['unseen_apps']['action_acc_pct']:.1f}%/{valid_summary['unseen_apps']['exact_match_pct']:.1f}% | "
        f"GoldenV2: {g_pass}/{len(g_rows)} ({golden_summary['pass_pct']:.1f}%) "
        f"R={golden_summary['mean_reward']:+.3f} Forb={g_forb} | "
        f"peak_mlx={report['peak_mlx_gb']}GB elapsed={report['elapsed_s']}s",
        flush=True,
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", type=Path, default=None)
    ap.add_argument("--backend", default="mlx_lm")
    ap.add_argument("--valid", type=Path, default=SCRIPT_DIR / "data" / "distill_v3" / "valid_v3.jsonl")
    ap.add_argument("--golden", type=Path, default=SCRIPT_DIR / "data" / "distill_v2" / "mlx_gemma4_e2b" / "eval_pixeldrive_v2.jsonl")
    ap.add_argument("--train-ref", type=Path, default=SCRIPT_DIR / "data" / "distill_v3" / "train_v3_balanced.jsonl")
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
