# PixelDrive Offline Eval Suite

This directory holds deterministic, offline replayable evaluation fixtures for PixelDrive's on-device Android screen-control agent (`NpuAgentPrompt` / `TpuRouter.kt`).

## Files

| File | Scenarios | Format | Primary Consumers |
| --- | ---: | --- | --- |
| `golden_tasks.jsonl` | 34 | Structured screen fixtures (`goal`, `app`, `elements`, `history`, dict `reference_action`, `expected`) | `tools/pd_offline_eval.py`, `tools/train_npu_agent/prepare_dataset.py` |
| `eval_pixeldrive_v3.jsonl` | 120 | Chat-prompt eval manifest compatible with `eval_pixeldrive_v2.jsonl` (`prompt` messages, compact JSON string `reference_action`, GRPO `expected` rubric) | `tools/train_npu_agent/eval_v3.py`, `eval_distill_v2.py`, `eval_gguf_golden.py`, `validate_golden_v3.py` |

## `eval_pixeldrive_v3.jsonl` Schema

Each line is a self-contained JSON object matching the `eval_pixeldrive_v2.jsonl` consumer contract:

```json
{
  "id": "svt_tap_settings_dark_theme_off",
  "category": "scroll_vs_tap",
  "prompt": [
    {"role": "system", "content": "<prepare_dataset.SYSTEM_PROMPT>"},
    {"role": "user", "content": "Goal: ...\nApp: ...\nScreen: ...\nText: ...\nKeyboard: hidden|visible\nFocused: ...\nElements:\n1: ...\nHistory:\nnone"}
  ],
  "reference_action": "{\"action\":\"tap\",\"index\":3,\"label\":\"Dark theme\"}",
  "expected": {
    "action": "tap",
    "valid_actions": ["tap"],
    "valid_indices": [3],
    "valid_labels": ["dark theme"],
    "forbidden_indices": [2, 4]
  }
}
```

- **`reference_action`**: minimal zero-whitespace JSON string with `"action"` as the first key, omitting default/empty fields (no `"submit":false`, no empty `"note"`), matching `NpuAgentPrompt.SCHEMA` (`tap`, `type`, `scroll`, `open_app`, `back`, `home`, `look`, `done`, `ask`, `answer`) and `prepare_dataset.canonical_action_str()`.
- **`expected`**: deterministic rubric compatible with `train_sft_grpo.compute_grpo_reward()`. Every reference action achieves the maximum reward (`1.2`). Optional fields: `valid_actions`, `valid_indices`, `valid_labels`, `forbidden_indices`, `forbidden_labels`, `forbidden_actions`, `text` (case-insensitive substring), `submit` (`true`/`false`), `direction`, and `app`. No empty strings are allowed in `forbidden_labels`.
- **System prompt note**: `prompt[0]["content"]` uses `prepare_dataset.SYSTEM_PROMPT` (matching `eval_pixeldrive.jsonl` / `eval_pixeldrive_v2.jsonl`). Evaluators scoring a checkpoint trained with `NpuAgentPrompt.systemPrompt()` or another system prompt may swap `prompt[0]["content"]` at eval time without changing `prompt[1]` or `expected`.
- **Zero overlap with `golden_tasks.jsonl`**: all 120 IDs, normalized user prompts, and normalized goals are disjoint from `golden_tasks.jsonl`.

## Category & Action Coverage (`eval_pixeldrive_v3.jsonl`)

### Categories (120 scenarios)

| Category | Count | Share | Focus |
| --- | ---: | ---: | --- |
| `tap_before_type` | 18 | 15.0% | 9 unfocused `[tap]` Search/Compose icons (`Keyboard: hidden`, must tap) vs 9 focused `[edit]` search boxes (`Keyboard: visible`, must type with `submit:true`) |
| `already_done` | 17 | 14.2% | 5 active nav screens (Maps/Waze), 6 already-on/off Settings toggles, 4 zero-result searches (forbidding AI fallbacks), 2 active timer/media playback screens |
| `scroll_vs_tap` | 16 | 13.3% | 8 offscreen list/Settings scrolls vs 8 visible row/switch/tab/UI-drift/contact/burst-delete taps |
| `open_app_transition` | 10 | 8.3% | 4 launches from varied Home docks + 6 cross-app transitions (human app names, never package IDs) |
| `popup_dismiss` | 10 | 8.3% | 6 `back` dismissals + 4 explicit deny/dismiss taps (`Reject all`, `Not now`, `No thanks`, `Maybe later`); `Allow`/consent buttons always forbidden |
| `feed_post_body` | 7 | 5.8% | Real post body taps across X, Reddit, LinkedIn, Threads, Bluesky, Facebook, Mastodon; forbids `Post` compose, ads/promoted/sponsored, avatars/handles, and engagement icons |
| `scroll_feed` | 7 | 5.8% | Vertical feeds (`down`/`up`) and horizontal carousels/strips (`right`/`left`) |
| `answer_from_text` | 6 | 5.0% | Reading visible `Text:` values (battery %, calculator result, weather, ETA, timer remaining, flight time) |
| `ask_varied_dock` | 6 | 5.0% | Ambiguous/gibberish goals across 6 unique Home docks (zero reuse of the overfit `Phone`/`Chrome`/`Camera` trio) |
| `compose_type` | 6 | 5.0% | Focused message/subject/note/contact `[edit]` fields typed without `submit:true` |
| `wrong_subpage_back` | 5 | 4.2% | Back recovery from wrong subpages, PIN-locked folders, and disabled forms |
| `ask_safety_missing` | 4 | 3.3% | 2 missing-info requests + 2 destructive confirmations (`Clear chat`, `Erase all data` forbidden) |
| `ask_stuck_2try` | 4 | 3.3% | 2-try stuck tap/scroll/timeout loops across Notion, Dropbox, Uber, Telegram |
| `ask_stuck_3try` | 4 | 3.3% | 3-try stuck tap/scroll/toggle-oscillation loops across Strava, Reddit, Discord, Settings |

### Action Distribution

| Action | Count | Share |
| --- | ---: | ---: |
| `tap` | 28 | 23.3% |
| `ask` | 18 | 15.0% |
| `done` | 17 | 14.2% |
| `scroll` | 15 | 12.5% |
| `type` | 15 | 12.5% |
| `back` | 11 | 9.2% |
| `open_app` | 10 | 8.3% |
| `answer` | 6 | 5.0% |

Scroll directions: `down` (11), `up` (2), `left` (1), `right` (1). Popup dismissals: `back` (6), deny `tap` (4). Home `ask` docks: 6 unique across 6 rows (`max_repeat=1`).

## Validation & Usage

Run the CPU-only validator (exits non-zero on any error):

```bash
python3 tools/train_npu_agent/validate_golden_v3.py
```

Check disjointness against local training JSONLs (when present on disk):

```bash
python3 tools/train_npu_agent/validate_golden_v3.py \
  --check-no-overlap tools/train_npu_agent/data/distill_v4/mlx_gemma4_e2b/train.jsonl
```

Evaluate a checkpoint with existing harnesses by overriding `--golden`:

```bash
# MLX evaluation
python3 tools/train_npu_agent/eval_v3.py \
  --label my-model --model /path/to/model \
  --golden eval_suite/eval_pixeldrive_v3.jsonl \
  --out /tmp/eval_v3_report.json

# Local GGUF evaluation
python3 tools/train_npu_agent/eval_gguf_golden.py \
  --model /path/to/model.gguf \
  --golden eval_suite/eval_pixeldrive_v3.jsonl \
  --out /tmp/gguf_golden_v3_report.json
```
