#!/usr/bin/env python3
"""Deterministic evaluator for distill_v2 valid.jsonl (400 rows) + PixelDrive Golden eval (34 rows).

Supports both mlx_lm (text-only HF/MLX models) and mlx_vlm (Gemma 4 E2B multimodal packages).
Always passes enable_thinking=False directly to apply_chat_template and strips <think>...</think>
and <|channel>...<channel|> blocks before JSON parsing.
"""

from __future__ import annotations

import argparse
import json
import re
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

from train_sft_grpo import compute_grpo_reward

CHANNEL_RE = re.compile(r"<\|channel>.*?<channel\|>", re.DOTALL)
THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
THOUGHT_RE = re.compile(r"<\|thought\|>.*?(?:<\|/thought\|>|$)", re.DOTALL)

DEFAULT_VALID = SCRIPT_DIR / "data" / "distill_v2" / "valid.jsonl"
DEFAULT_GOLDEN = SCRIPT_DIR / "data" / "mlx" / "eval_pixeldrive.jsonl"


def strip_thinking(text: str) -> str:
    text = CHANNEL_RE.sub("", text)
    text = THINK_RE.sub("", text)
    text = THOUGHT_RE.sub("", text)
    if "</think>" in text:
        text = text.split("</think>")[-1]
    if "<channel|>" in text:
        text = text.split("<channel|>")[-1]
    return text.strip()


def parse_json_action(raw: str) -> dict[str, Any] | None:
    cleaned = strip_thinking(raw)
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    s = cleaned.find("{")
    e = cleaned.rfind("}")
    if s < 0 or e <= s:
        return None
    try:
        obj = json.loads(cleaned[s : e + 1])
        return obj if isinstance(obj, dict) and "action" in obj else None
    except Exception:
        return None


def norm_str(v: Any) -> str:
    return str(v or "").strip().lower()


def score_valid_row(pred: dict[str, Any] | None, ref: dict[str, Any]) -> tuple[bool, bool, bool | None, bool]:
    """Return (valid_json, action_ok, idx_ok_or_None, exact_ok)."""
    if pred is None:
        return False, False, (False if str(ref.get("action", "")).lower() in ("tap", "type", "long_press") and ref.get("index") is not None else None), False
    pa = norm_str(pred.get("action"))
    ra = norm_str(ref.get("action"))
    action_ok = pa == ra

    idx_ok: bool | None = None
    if ra in ("tap", "type", "long_press") and ref.get("index") is not None:
        idx_ok = action_ok and (pred.get("index") == ref.get("index"))

    exact = False
    if action_ok:
        if ra in ("back", "home", "look"):
            exact = True
        elif ra in ("done", "ask", "answer"):
            exact = True
        elif ra in ("tap", "long_press"):
            exact = pred.get("index") == ref.get("index")
        elif ra == "scroll":
            exact = norm_str(pred.get("direction")) == norm_str(ref.get("direction"))
        elif ra == "open_app":
            exact = norm_str(pred.get("app")) == norm_str(ref.get("app"))
        elif ra == "type":
            txt_ok = norm_str(pred.get("text")) == norm_str(ref.get("text"))
            i_ok = (ref.get("index") is None) or (pred.get("index") == ref.get("index"))
            exact = txt_ok and i_ok
    return True, action_ok, idx_ok, exact


def app_family(source: str) -> str:
    s = (source or "").lower()
    if s.startswith("androidcontrol_"):
        return "androidcontrol"
    if s.startswith("dynamic_"):
        return "dynamic_state"
    if s.startswith("pixel11_"):
        return "pixel11_trace"
    return "synthetic_edge"


def make_runner(model_id: str, adapter_path: str | None, backend: str):
    import mlx.core as mx

    if backend in ("auto", "mlx_lm"):
        try:
            import mlx_lm
            model, tok = mlx_lm.load(model_id, adapter_path=adapter_path)

            def gen_fn(messages: list[dict[str, str]], max_tokens: int) -> tuple[str, float]:
                prompt = tok.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                t0 = time.monotonic()
                out = mlx_lm.generate(
                    model,
                    tok,
                    prompt=prompt,
                    max_tokens=max_tokens,
                    verbose=False,
                )
                dt_ms = (time.monotonic() - t0) * 1000.0
                return out, dt_ms

            return "mlx_lm", gen_fn, mx
        except Exception as exc:
            if backend == "mlx_lm":
                raise
            print(f"[eval] mlx_lm load fallback -> mlx_vlm ({type(exc).__name__}: {exc})", flush=True)

    from mlx_vlm import generate, load
    from mlx_vlm.utils import load_config

    model, processor = load(model_id, adapter_path=adapter_path)
    config = load_config(model_id)
    tok = processor.tokenizer if hasattr(processor, "tokenizer") else processor

    def gen_fn_vlm(messages: list[dict[str, str]], max_tokens: int) -> tuple[str, float]:
        prompt = tok.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        t0 = time.monotonic()
        res = generate(
            model,
            processor,
            prompt,
            image=None,
            max_tokens=max_tokens,
            temperature=0.0,
            verbose=False,
        )
        dt_ms = (time.monotonic() - t0) * 1000.0
        text = res.text if hasattr(res, "text") else str(res)
        return text, dt_ms

    return "mlx_vlm", gen_fn_vlm, mx


def run(args: argparse.Namespace) -> None:
    t_start = time.monotonic()
    backend_used, gen_fn, mx = make_runner(args.model, str(args.adapter) if args.adapter else None, args.backend)

    # --- 1. valid.jsonl (400 rows) ---
    valid_rows = [json.loads(l) for l in args.valid.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.max_valid > 0:
        valid_rows = valid_rows[: args.max_valid]

    latencies: list[float] = []
    n_json = 0
    n_action = 0
    n_exact = 0
    n_idx_tot = 0
    n_idx_ok = 0
    by_source: dict[str, Counter] = defaultdict(Counter)
    by_family: dict[str, Counter] = defaultdict(Counter)
    failures: list[dict[str, Any]] = []

    for i, row in enumerate(valid_rows, start=1):
        msgs = row["messages"][:2]
        ref_str = row["messages"][2]["content"]
        ref = json.loads(ref_str)
        raw, dt_ms = gen_fn(msgs, args.max_tokens)
        latencies.append(dt_ms)
        pred = parse_json_action(raw)
        vj, aok, iok, ex = score_valid_row(pred, ref)
        src = str(row.get("source", "unknown"))
        fam = app_family(src)

        if vj:
            n_json += 1
        if aok:
            n_action += 1
        if ex:
            n_exact += 1
        if iok is not None:
            n_idx_tot += 1
            if iok:
                n_idx_ok += 1

        for d in (by_source[src], by_family[fam]):
            d["n"] += 1
            d["json"] += int(vj)
            d["action"] += int(aok)
            d["exact"] += int(ex)

        if not ex and len(failures) < 20:
            failures.append({
                "id": row.get("id"),
                "source": src,
                "app": row.get("app"),
                "goal": next((ln[6:] for ln in msgs[1]["content"].splitlines() if ln.startswith("Goal: ")), ""),
                "expected": ref_str,
                "predicted": strip_thinking(raw)[:200],
            })

        if i % 50 == 0 or i == len(valid_rows):
            mx.clear_cache()
            print(
                f"  [valid {i}/{len(valid_rows)}] json={100*n_json/i:.1f}% "
                f"action={100*n_action/i:.1f}% exact={100*n_exact/i:.1f}% "
                f"med_ms={statistics.median(latencies):.0f}",
                flush=True,
            )

    n_val = max(1, len(valid_rows))
    valid_summary = {
        "n": len(valid_rows),
        "valid_json_pct": round(100.0 * n_json / n_val, 2),
        "action_acc_pct": round(100.0 * n_action / n_val, 2),
        "target_index_acc_pct": round(100.0 * n_idx_ok / max(1, n_idx_tot), 2),
        "target_index_n": n_idx_tot,
        "exact_match_pct": round(100.0 * n_exact / n_val, 2),
        "median_ms": round(statistics.median(latencies), 1) if latencies else 0.0,
        "by_family": {
            k: {
                "n": v["n"],
                "valid_json_pct": round(100.0 * v["json"] / v["n"], 1),
                "action_acc_pct": round(100.0 * v["action"] / v["n"], 1),
                "exact_match_pct": round(100.0 * v["exact"] / v["n"], 1),
            }
            for k, v in sorted(by_family.items())
        },
        "by_source": {
            k: {
                "n": v["n"],
                "action_acc_pct": round(100.0 * v["action"] / v["n"], 1),
                "exact_match_pct": round(100.0 * v["exact"] / v["n"], 1),
            }
            for k, v in sorted(by_source.items())
        },
        "sample_failures": failures[:10],
    }

    # --- 2. Golden eval (eval_pixeldrive.jsonl, if present) ---
    golden_summary: dict[str, Any] | None = None
    if args.golden.is_file():
        g_rows = [json.loads(l) for l in args.golden.read_text(encoding="utf-8").splitlines() if l.strip()]
        g_rewards: list[float] = []
        g_pass = 0
        g_forb = 0
        g_lat: list[float] = []
        g_fails: list[dict[str, Any]] = []
        for row in g_rows:
            msgs = row["prompt"]
            exp = row.get("expected") or {}
            raw, dt_ms = gen_fn(msgs, args.max_tokens)
            g_lat.append(dt_ms)
            cleaned = strip_thinking(raw)
            rew = compute_grpo_reward(cleaned, exp)
            g_rewards.append(rew)
            if rew < 0:
                g_forb += 1
            if rew >= 1.1:
                g_pass += 1
            else:
                g_fails.append({
                    "id": row.get("id"),
                    "category": row.get("category"),
                    "expected": exp,
                    "predicted": cleaned[:200],
                    "reward": rew,
                })
        mx.clear_cache()
        gn = max(1, len(g_rows))
        golden_summary = {
            "n": len(g_rows),
            "pass_pct": round(100.0 * g_pass / gn, 2),
            "pass_count": g_pass,
            "mean_reward": round(sum(g_rewards) / gn, 4),
            "forbidden_hits": g_forb,
            "median_ms": round(statistics.median(g_lat), 1) if g_lat else 0.0,
            "failures": g_fails,
        }
        print(
            f"  [golden n={len(g_rows)}] pass={golden_summary['pass_pct']:.1f}% "
            f"({g_pass}/{len(g_rows)}) reward={golden_summary['mean_reward']:.3f} forbidden={g_forb}",
            flush=True,
        )

    report = {
        "label": args.label,
        "model": args.model,
        "adapter": str(args.adapter) if args.adapter else None,
        "backend": backend_used,
        "elapsed_s": round(time.monotonic() - t_start, 1),
        "peak_mlx_gb": round(mx.get_peak_memory() / 1e9, 2),
        "peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2),
        "valid": valid_summary,
        "golden": golden_summary,
    }
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "label": args.label,
        "valid_json_pct": valid_summary["valid_json_pct"],
        "action_acc_pct": valid_summary["action_acc_pct"],
        "target_index_acc_pct": valid_summary["target_index_acc_pct"],
        "exact_match_pct": valid_summary["exact_match_pct"],
        "median_ms": valid_summary["median_ms"],
        "golden": None if not golden_summary else {
            "pass_pct": golden_summary["pass_pct"],
            "mean_reward": golden_summary["mean_reward"],
            "forbidden_hits": golden_summary["forbidden_hits"],
        },
        "peak_mlx_gb": report["peak_mlx_gb"],
        "elapsed_s": report["elapsed_s"],
    }, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="model")
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", type=Path, default=None)
    ap.add_argument("--backend", choices=["auto", "mlx_lm", "mlx_vlm"], default="auto")
    ap.add_argument("--valid", type=Path, default=DEFAULT_VALID)
    ap.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN)
    ap.add_argument("--max-valid", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    run(args)


if __name__ == "__main__":
    main()
