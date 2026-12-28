#!/usr/bin/env python3
"""Deterministic 34-case Golden v2 GGUF evaluator using exact MLX scoring helpers.

Reuses compute_grpo_reward from train_sft_grpo.py and strip_thinking/parse_json_action
from eval_distill_v2.py. Uses llama-server on 127.0.0.1 (single model load) with automatic
fallback to llama-completion.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from eval_distill_v2 import parse_json_action, strip_thinking
from train_sft_grpo import compute_grpo_reward

DEFAULT_MODEL = SCRIPT_DIR / "out" / "pixeldrive-gemma4-e2b-v2-q4_k_m.gguf"
DEFAULT_GOLDEN = SCRIPT_DIR / "data" / "distill_v2" / "mlx_gemma4_e2b" / "eval_pixeldrive_v2.jsonl"
DEFAULT_MLX_REF = SCRIPT_DIR / "out" / "mlx" / "gemma4_e2b_v2_eval_sft_soup_a80.json"
DEFAULT_OUT = SCRIPT_DIR / "out" / "mlx" / "gemma4_e2b_v2_gguf_golden_report.json"


def format_gemma4_prompt(messages: list[dict[str, str]]) -> str:
    """Exact Gemma 4 chat template with enable_thinking=False."""
    parts = []
    for m in messages:
        role = m["role"]
        content = m["content"]
        parts.append(f"<|turn>{role}\n{content}<turn|>\n")
    parts.append("<|turn>model\n")
    return "".join(parts)


def wait_for_server(base_url: str, timeout_s: float = 60.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=2.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.5)
    return False


def query_server(base_url: str, prompt: str, max_tokens: int) -> tuple[str, float]:
    payload = {
        "prompt": prompt,
        "n_predict": max_tokens,
        "temperature": 0.0,
        "top_k": 1,
        "stop": ["<turn|>", "<end_of_turn>", "<eos>"],
        "cache_prompt": False,
    }
    req = urllib.request.Request(
        f"{base_url}/completion",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=60.0) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt_ms = (time.monotonic() - t0) * 1000.0
    return str(data.get("content", "")), dt_ms


def run(args: argparse.Namespace) -> int:
    rows = [json.loads(l) for l in args.golden.read_text(encoding="utf-8").splitlines() if l.strip()]
    use_server = args.server_bin.is_file()
    proc: subprocess.Popen | None = None
    base_url = f"http://127.0.0.1:{args.port}"

    try:
        if use_server:
            cmd = [
                str(args.server_bin),
                "-m", str(args.model),
                "--host", "127.0.0.1",
                "--port", str(args.port),
                "-c", "1024",
                "-ngl", str(args.ngl),
                "--log-disable",
            ]
            print(f"[eval_gguf] Starting llama-server on {base_url}...", flush=True)
            proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if not wait_for_server(base_url, timeout_s=90.0):
                raise RuntimeError("llama-server failed to become healthy within 90s")
            print("[eval_gguf] llama-server ready.", flush=True)

        results: list[dict[str, Any]] = []
        rewards: list[float] = []
        latencies: list[float] = []
        n_pass = 0
        n_forb = 0
        n_json = 0

        for i, row in enumerate(rows, start=1):
            prompt = format_gemma4_prompt(row["prompt"])
            if use_server:
                raw, dt_ms = query_server(base_url, prompt, args.max_tokens)
            else:
                pf = Path("/tmp/_eval_gguf_prompt.txt")
                pf.write_text(prompt, encoding="utf-8")
                t0 = time.monotonic()
                out = subprocess.check_output(
                    [
                        str(args.completion_bin),
                        "-m", str(args.model),
                        "-f", str(pf),
                        "--temp", "0",
                        "--top-k", "1",
                        "-n", str(args.max_tokens),
                        "--no-conversation",
                        "-c", "1024",
                        "-no-cnv",
                        "-ngl", str(args.ngl),
                        "--simple-io",
                    ],
                    stderr=subprocess.DEVNULL,
                ).decode("utf-8", errors="replace")
                dt_ms = (time.monotonic() - t0) * 1000.0
                raw = out.split("<|turn>model\n")[-1] if "<|turn>model\n" in out else out

            cleaned = strip_thinking(raw)
            parsed = parse_json_action(raw)
            vj = parsed is not None
            rew = compute_grpo_reward(cleaned, row.get("expected") or {})
            ok = rew >= 1.1
            forb = rew < 0
            if vj:
                n_json += 1
            if ok:
                n_pass += 1
            if forb:
                n_forb += 1
            rewards.append(rew)
            latencies.append(dt_ms)
            results.append({
                "id": row["id"],
                "category": row.get("category"),
                "expected": row.get("expected"),
                "reference_action": row.get("reference_action"),
                "predicted": cleaned,
                "valid_json": vj,
                "reward": rew,
                "pass": ok,
                "forbidden": forb,
                "latency_ms": round(dt_ms, 1),
            })
            if i % 10 == 0 or i == len(rows):
                print(
                    f"  [{i}/{len(rows)}] pass={n_pass}/{i} ({100*n_pass/i:.1f}%) "
                    f"json={100*n_json/i:.1f}% forb={n_forb} med_ms={statistics.median(latencies):.0f}",
                    flush=True,
                )
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()

    n = len(rows)
    pass_pct = round(100.0 * n_pass / max(1, n), 2)
    mean_rew = round(sum(rewards) / max(1, n), 4)
    valid_json_pct = round(100.0 * n_json / max(1, n), 2)
    med_ms = round(statistics.median(latencies), 1) if latencies else 0.0

    # Compute per-case flips vs MLX SFT_soup_a80 baseline
    flips: list[dict[str, Any]] = []
    mlx_cmp: dict[str, Any] | None = None
    if args.mlx_ref.is_file():
        mref = json.loads(args.mlx_ref.read_text(encoding="utf-8"))
        mg = mref["golden"]
        mlx_fails = {f["id"]: f for f in mg["failures"]}
        for r in results:
            mlx_passed = r["id"] not in mlx_fails
            gguf_passed = r["pass"]
            if mlx_passed != gguf_passed:
                flips.append({
                    "id": r["id"],
                    "category": r["category"],
                    "change": "MLX_FAIL->GGUF_PASS" if gguf_passed else "MLX_PASS->GGUF_FAIL",
                    "mlx_pred": mlx_fails[r["id"]]["predicted"] if not mlx_passed else r["reference_action"],
                    "gguf_pred": r["predicted"],
                    "gguf_reward": r["reward"],
                })
        mlx_cmp = {
            "mlx_pass_pct": mg["pass_pct"],
            "mlx_pass_count": mg["pass_count"],
            "mlx_mean_reward": mg["mean_reward"],
            "mlx_forbidden_hits": mg["forbidden_hits"],
            "delta_pass_pct": round(pass_pct - mg["pass_pct"], 2),
            "delta_mean_reward": round(mean_rew - mg["mean_reward"], 4),
            "delta_forbidden": n_forb - mg["forbidden_hits"],
        }

    report = {
        "model": str(args.model),
        "golden": str(args.golden),
        "backend": "llama-server" if use_server else "llama-completion",
        "ngl": args.ngl,
        "n": n,
        "pass_count": n_pass,
        "pass_pct": pass_pct,
        "mean_reward": mean_rew,
        "forbidden_hits": n_forb,
        "valid_json_pct": valid_json_pct,
        "median_ms": med_ms,
        "vs_mlx_sft_soup_a80": mlx_cmp,
        "flips": flips,
        "failures": [r for r in results if not r["pass"]],
        "cases": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== GGUF GOLDEN V2 SUMMARY ===")
    print(f"Pass: {n_pass}/{n} ({pass_pct:.2f}%) | Mean Reward: {mean_rew:+.4f} | Forbidden: {n_forb} | Valid JSON: {valid_json_pct:.2f}% | Median: {med_ms:.1f} ms")
    if mlx_cmp:
        print(
            f"Delta vs MLX SFT_soup_a80 ({mlx_cmp['mlx_pass_pct']:.2f}%, {mlx_cmp['mlx_mean_reward']:+.4f}, forb={mlx_cmp['mlx_forbidden_hits']}): "
            f"pass={mlx_cmp['delta_pass_pct']:+.2f}pp reward={mlx_cmp['delta_mean_reward']:+.4f} forb={mlx_cmp['delta_forbidden']:+d}"
        )
    if flips:
        print(f"Per-case flips ({len(flips)}):")
        for fl in flips:
            print(f"  [{fl['change']}] {fl['id']} | MLX={fl['mlx_pred']} | GGUF={fl['gguf_pred']} (r={fl['gguf_reward']})")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN)
    ap.add_argument("--mlx-ref", type=Path, default=DEFAULT_MLX_REF)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--server-bin", type=Path, default=Path("/tmp/llama_mac_build/bin/llama-server"))
    ap.add_argument("--completion-bin", type=Path, default=Path("/tmp/llama_mac_build/bin/llama-completion"))
    ap.add_argument("--port", type=int, default=18089)
    ap.add_argument("--ngl", type=int, default=99)
    ap.add_argument("--max-tokens", type=int, default=96)
    args = ap.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
