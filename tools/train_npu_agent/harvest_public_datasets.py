#!/usr/bin/env python3
"""Harvest full-scale multi-app Android trajectories in exact TpuRouter.kt format.

Streams public HuggingFace datasets (no 100+ GB full archive downloads):
1. `ckg/AndroidControlParsed-20k` (all ~20,000 real multi-step trajectories across ~800 Android apps,
   emitting exact TpuRouter.kt `top/mid/bot` zones, numbered prose `History:`, and `done` steps).
2. Optional `--multimodal-out` + `--multimodal-max`: streams real third-party app screenshots +
   accessibility trees (default `smolagents/android-control` or `mllmTeam/MobileViews`) so
   Gemma 4 E4B (`--enable-thinking`) can distill visually across hundreds of real apps.
"""

import argparse
import io
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

# Reuse the proven accessibility-tree parser and hit-tester from import_android_control.py
sys.path.insert(0, str(Path(__file__).resolve().parent))
import import_android_control as iac  # noqa: E402


def _tpu_zone(z: str) -> str:
    return "bot" if z == "bottom" else z


def _convert_ac_row_tpu_exact(
    ep: Dict[str, Any],
    max_elements: int = 35,
    include_open_app: bool = True,
    include_done: bool = True,
) -> List[Dict[str, Any]]:
    rows = iac._convert_parsed_messages_row(
        ep,
        skip_open_app=not include_open_app,
        max_elements=max_elements,
        include_status_done=include_done,
    )
    if not rows:
        return []

    # Upgrade to exact TpuRouter.kt format: `bot` zone + numbered prose `History:`
    out: List[Dict[str, Any]] = []
    for r in rows:
        for el in r.get("elements") or []:
            if "zone" in el:
                el["zone"] = _tpu_zone(el["zone"])

        # Reformat JSON history entries into TpuRouter.kt prose lines
        raw_hist = r.get("history") or []
        prose_hist: List[str] = []
        for idx, h in enumerate(raw_hist, start=1):
            if isinstance(h, str) and h.startswith("{"):
                try:
                    ho = json.loads(h)
                    act = ho.get("action", "")
                    if act == "open_app":
                        prose_hist.append(f"{idx}. open_app {ho.get('app', '')} -> ok")
                    elif act == "type":
                        prose_hist.append(f"{idx}. type '{ho.get('text', '')}' -> ok")
                    elif act == "scroll":
                        prose_hist.append(f"{idx}. scroll {ho.get('direction', 'down')} -> ok")
                    elif act == "back":
                        prose_hist.append(f"{idx}. back -> ok")
                    elif act == "home":
                        prose_hist.append(f"{idx}. home -> ok")
                    else:
                        prose_hist.append(f"{idx}. {act} -> ok")
                except Exception:
                    prose_hist.append(f"{idx}. {h}")
            else:
                prose_hist.append(str(h))
        r["history"] = prose_hist
        out.append(r)
    return out


def _patch_datasets_shm() -> None:
    """Avoid POSIX shared-memory failure when torch is imported inside sandboxed macOS shells."""
    try:
        import datasets.iterable_dataset as _ids
        _ids._maybe_share_with_torch_persistent_workers = lambda value: value
    except Exception:
        pass


def harvest_android_control_text(
    dataset_id: str,
    split: str,
    max_steps: int,
    max_elements: int,
    out_path: Path,
) -> Dict[str, Any]:
    from datasets import load_dataset
    _patch_datasets_shm()

    print(f"[1/2] Streaming {dataset_id} ({split}) up to {max_steps} TpuRouter-exact steps...")
    ds = load_dataset(dataset_id, split=split, streaming=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    seen_rows = 0
    actions = Counter()
    apps = Counter()

    with out_path.open("w", encoding="utf-8") as f:
        for ep in ds:
            seen_rows += 1
            rows = _convert_ac_row_tpu_exact(
                ep,
                max_elements=max_elements,
                include_open_app=True,
                include_done=True,
            )
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                written += 1
                actions[r["action"]["action"]] += 1
                apps[r.get("app") or "none"] += 1
                if written >= max_steps:
                    break
            if written >= max_steps:
                break
            if seen_rows % 1000 == 0:
                print(
                    f"  seen={seen_rows} written={written} unique_apps={len(apps)} actions={dict(actions)}",
                    flush=True,
                )

    summary = {
        "dataset": dataset_id,
        "seen_rows": seen_rows,
        "written_steps": written,
        "unique_apps": len(apps),
        "top_apps": apps.most_common(12),
        "actions": dict(actions),
        "out_path": str(out_path),
    }
    print(f"DONE AndroidControl: {written} steps across {len(apps)} apps -> {out_path}")
    print(f"  Actions: {dict(actions)}")
    return summary


def harvest_multimodal_slice(
    dataset_id: str,
    split: str,
    max_screens: int,
    max_elements: int,
    out_dir: Path,
) -> Dict[str, Any]:
    """Stream real third-party app screenshots + accessibility trees for Gemma 4 E4B vision distillation."""
    from datasets import load_dataset

    screens_dir = out_dir / "screens"
    screens_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"

    print(f"[2/2] Streaming multimodal slice from {dataset_id} ({split}) up to {max_screens} screens...")
    ds = load_dataset(dataset_id, split=split, streaming=True)

    saved = 0
    apps = Counter()
    seen_ep = 0

    with manifest_path.open("w", encoding="utf-8") as mf:
        for ep in ds:
            seen_ep += 1
            goal = str(ep.get("goal") or ep.get("instruction") or "").strip()
            trees = ep.get("accessibility_trees") or ep.get("accessibility_tree") or []
            imgs = ep.get("screenshots") or ep.get("images") or []
            raw_actions = ep.get("actions") or []
            if not isinstance(trees, list) or not isinstance(imgs, list) or not trees or not imgs:
                continue

            ep_id = str(ep.get("episode_id") or ep.get("id") or seen_ep)
            # Sample up to 2 dynamic steps per episode (start + mid/end) for maximum app & state diversity
            step_indices = [0]
            if len(trees) >= 3:
                step_indices.append(len(trees) // 2)
            elif len(trees) == 2:
                step_indices.append(1)

            for sidx in step_indices:
                if sidx >= len(trees) or sidx >= len(imgs):
                    continue
                img = imgs[sidx]
                if img is None:
                    continue
                elements, bounds_map, pkg, focused, screen_title, visible_text = iac.extract_elements(
                    trees[sidx], max_elements=max_elements
                )
                if not elements or len(elements) < 3:
                    continue
                for el in elements:
                    if "zone" in el:
                        el["zone"] = _tpu_zone(el["zone"])

                # Save compact JPEG/PNG screenshot
                fname = f"ac_{ep_id}_s{sidx}.jpg"
                fpath = screens_dir / fname
                try:
                    if hasattr(img, "save"):
                        img.convert("RGB").save(fpath, format="JPEG", quality=85)
                    elif isinstance(img, dict) and img.get("bytes"):
                        from PIL import Image
                        Image.open(io.BytesIO(img["bytes"])).convert("RGB").save(fpath, format="JPEG", quality=85)
                    else:
                        continue
                except Exception:
                    continue

                # Format TpuRouter.kt-exact Elements lines for distill_gemma4_e4b.py
                el_lines = []
                for el in elements:
                    parts = [el["kind"]]
                    if "checked" in el:
                        parts.append(f"checked={str(el['checked']).lower()}")
                    if el.get("selected"):
                        parts.append("selected=true")
                    parts.append(el["zone"])
                    el_lines.append(f"{el['i']}: {el['label']} [{', '.join(parts)}]")

                # Optional ground-truth action if available
                gt_action = None
                if sidx < len(raw_actions):
                    ra = raw_actions[sidx]
                    if isinstance(ra, str):
                        try:
                            ra = json.loads(ra)
                        except Exception:
                            ra = None
                    if isinstance(ra, dict):
                        gt_action = ra

                rec = {
                    "id": f"mm_ac_{ep_id}_s{sidx}",
                    "app": pkg,
                    "goal": goal,
                    "screenTitle": screen_title,
                    "visibleText": visible_text,
                    "screenshot": str(fpath),
                    "elements": elements,
                    "elements_text": "\n".join(el_lines),
                    "gt_action_raw": gt_action,
                }
                mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                saved += 1
                apps[pkg] += 1
                if saved >= max_screens:
                    break
            if saved >= max_screens:
                break
            if seen_ep % 25 == 0:
                print(f"  episodes={seen_ep} saved_screens={saved} unique_apps={len(apps)}", flush=True)

    summary = {
        "dataset": dataset_id,
        "saved_screens": saved,
        "unique_apps": len(apps),
        "top_apps": apps.most_common(12),
        "manifest": str(manifest_path),
    }
    print(f"DONE Multimodal slice: {saved} screens across {len(apps)} apps -> {manifest_path}")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ac-dataset", default="ckg/AndroidControlParsed-20k")
    ap.add_argument("--ac-max-steps", type=int, default=20000)
    ap.add_argument(
        "--ac-out",
        type=Path,
        default=Path("tools/train_npu_agent/data/android_control_20k_tpu.jsonl"),
    )
    ap.add_argument("--multimodal-dataset", default="smolagents/android-control")
    ap.add_argument("--multimodal-max", type=int, default=250)
    ap.add_argument(
        "--multimodal-dir",
        type=Path,
        default=Path("tools/train_npu_agent/data/public_multimodal"),
    )
    ap.add_argument("--skip-multimodal", action="store_true")
    ap.add_argument("--max-elements", type=int, default=35)
    args = ap.parse_args()

    s1 = harvest_android_control_text(
        args.ac_dataset, "train", args.ac_max_steps, args.max_elements, args.ac_out
    )
    s2 = None
    if not args.skip_multimodal and args.multimodal_max > 0:
        try:
            s2 = harvest_multimodal_slice(
                args.multimodal_dataset, "train", args.multimodal_max, args.max_elements, args.multimodal_dir
            )
        except Exception as exc:
            print(f"WARNING: Multimodal slice from {args.multimodal_dataset} failed: {exc}")

    report_path = args.ac_out.parent / "harvest_summary.json"
    report_path.write_text(json.dumps({"android_control": s1, "multimodal": s2}, indent=2), encoding="utf-8")
    print(f"Summary saved -> {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
