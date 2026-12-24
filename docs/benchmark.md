# PixelDrive device verification and benchmarks

## Device
- Google Pixel 11, Tensor G6, Android 17 (API 37), arm64-v8a.
- Debug package: `com.pixeldrive.agent.debug`.
- Accessibility service:
  `com.pixeldrive.agent.debug/com.pixeldrive.agent.system.PixelDriveWindows`.

## Model setup
`scripts/download_models.sh` downloads only the active files:
`gemma-4-E2B-it_Google_Tensor_G6.litertlm` (unified Gemma 4 E2B text + vision
Tensor G6 NPU bundle) and `embeddinggemma-300m.litertlm` (EmbeddingGemma-300m
semantic shortlisting and skills). `scripts/push_models.sh` pushes those two
files to `/sdcard/Android/data/com.pixeldrive.agent.debug/files/models` and fixes
FUSE permissions. The 6 MB sherpa-onnx keyword spotter is bundled under
`app/src/main/assets/models/kws/`.

## Required log checks
- Shared engine init (`PixelDriveGemma4`):
  `LiteRT-LM Gemma 4 E2B ready backend=NPU visionBackend=NPU visionBackendFallback=false model=gemma-4-E2B-it_Google_Tensor_G6.litertlm ... initMs=...`.
- Agent pre-warm (`PixelDriveRouter`):
  `Gemma 4 E2B NPU pre-warm ready backend=NPU visionBackend=NPU visionBackendFallback=false initMs=... elapsedMs=...`.
- Embedding init:
  `EmbeddingGemma ready backend=NPU model=embeddinggemma-300m.litertlm` (on
  Android the embedder never tries CPU; host JVM unit tests may use CPU).
- NPU-only rules: the Gemma 4 E2B text decoder must report `backend=NPU`. The
  vision encoder tries NPU first; if the Tensor G6 bundle rejects an NPU vision
  encoder, only `visionBackend` falls back to GPU and logs
  `visionBackend=GPU visionBackendFallback=true` while the text backend stays
  NPU. No CPU generator should report ready.
- NPU step lines use tag `PixelDriveRouter` and include the step number,
  `npuMs=`, `nodes=`, `shortlist=`, `foreground=`, `promptChars=`,
  `warmReuse=`, `warmFallbackFresh=`, `action=`, and raw JSON, for example:
  `NPU step=2 ... npuMs=467 ... promptChars=633 warmReuse=true warmFallbackFresh=false action=Tap(index=8, label=Dark theme) ...`
- Action and finish lines use tag `PixelDriveLocal`, for example:
  `NPU tap [5] 'Use dark theme' -> ok (screen changed, switch off->on, state now on) in ... ms`
  and `Finish ok=true 'Done' [NPU · 4 step(s) · 10 s]`.
- Vision steps log `Gemma 4 E2B vision generate done in ... ms ... backend=NPU visionBackend=NPU ...`
  under tag `PixelDriveVlm`, and `VLM ... ms engine=Gemma4-E2B-NPU ...` under
  `PixelDriveLocal`.
- `PixelDriveLocal` logs `ConfirmationGate shown:` before a guarded Send/Call/etc.

## Device scenarios
1. **Toggle dark mode:** start at Settings top level with Night mode off and ask
   "toggle dark mode". Expect three taps (`Display & touch` -> `Dark theme` ->
   `Use dark theme`), a single `switch off->on, state now on` record, then a
   fourth decision `Done`. `adb shell cmd uimode night` reports `Night mode: yes`.
2. **Unclear single word:** ask "Slip" on Home. Expect 1 NPU decision
   `Ask(text=What do you mean?)`, 0 taps, and finish `ok=true 'Question'`.
3. **Unnamed visual goal:** ask "Open that video" on Home. Expect no Discover
   launch and no random taps; the task routes to the Gemma 4 E2B agent, which
   uses `look` or `ask` to resolve the visual reference. Expect
   `discover_hits=0`.
4. **WhatsApp gate:** "open WhatsApp and send hello to <existing contact>".
   Expect `open_app` then chat tap, typed "hello", and `ConfirmationGate shown:
   WHATSAPP_SEND` with the confirm pill visible and Send not tapped.
5. **Camera and fast paths:** "open camera", "flip the camera to the front",
   "click a picture"; "open Modes" in Settings; "go to wifi settings".
6. **Voice:** on-device SpeechRecognizer log shows `locale=... maxResults=5
   biasing=...`; Settings menu cycles speech language between `en-IN` and device
   default.

## Verification summary
- `./gradlew testDebugUnitTest assembleDebug assembleRelease`: 250 tests, 0 failures, 0 errors, 0 skipped.
- Merged manifests: debug and release `INTERNET=0`, `ACCESS_NETWORK_STATE=0`;
  `DebugStateProvider=1` in debug and `0` in release.
- `:app:verifySherpaOnnxAar` passed (offline SHA-256 check; AAR removed from git
  and fetched reproducibly via `scripts/download_deps.sh`).

## Recorded Pixel 11 live traces (Dec 21, 2026)

### Engine & voice init
- `LiteRT-LM Gemma 4 E2B ready backend=NPU visionBackend=NPU visionBackendFallback=false model=gemma-4-E2B-it_Google_Tensor_G6.litertlm ... initMs=1494–1735`
- `EmbeddingGemma ready backend=NPU model=embeddinggemma-300m.litertlm`
- `STT engine active: System On-Device STT (SpeechRecognizer)` — `en-IN` returned
  `error=13` and fell back cleanly to `en-US` (`maxResults=5 biasing=150 offline=true endpointMs=500`, `aec=true ns=true`).

### Text loop & compound flows
- **`"toggle dark mode"` from Settings top level (clean `skills.db`, Night mode off):**

  | Step | Pick | npuMs | warmReuse | promptChars |
  |---|---|---|---|---|
  | 1 | Tap [10] Display & touch | 4045 | false | 568 |
  | 2 | Tap [8] Dark theme | 574 | true | 652 |
  | 3 | Tap [5] Use dark theme (`switch off->on`) | 675 | true | 637 |
  | 4 | Done | 389 | true | 661 |

  - Compiled NPU skill `64e6cf95-46ba-482d-aa80-be68ec71e35e` (3 steps, `com.android.settings`).
  - Finish: `ok=true 'Done' [NPU · 4 step(s) · 12 s]`; `cmd uimode night`: `Night mode: yes`.
- **`"open Settings and turn on dark mode"` from Home:**
  - Compound pre-launch `Settings` ok in **112 ms** → `Display & touch` (4226 ms, cold) → `Dark theme` (543 ms, warm) → `switch widget` (624 ms, warm, `switch off->on`; allowed on `Screen: Dark theme` by `SwitchTargetGuard`) → `Done` (413 ms, warm). `Night mode: yes`.
- **`SkillStore` replay (`"toggle dark mode"`, second run):**
  - Step 1 (`Display & touch`) replayed deterministically in **151 ms** with **0 screenshots**; step 2 hit `NO_SNAPSHOT` mid-transition and fell back cleanly to `TpuRouter` (`Dark theme` → `Use dark theme` `switch off->on` → `Done`, `Night mode: yes`).
- **`SwitchTargetGuard` live save (Battery screen, `"Open that video"`):**
  - Gemma 4 E2B emitted `Tap [6] Battery percentage` on `Screen: Battery`; `SwitchTargetGuard` rejected it (`NPU switch guard rejected unrelated switch [6] 'Battery percentage' on screen='Battery'`), model recovered in **344 ms** → `Look` → `Ask("Which one do you mean?")` (`ok=true`).
- **`"Slip"` on Home:** `Ask("What do you mean?")` in **1 step, 0 taps, 0.2 s**.
- **`"Open that video"` on Home (post-fix):** `Ask("What do you mean?")`, **0 taps**, `foregroundPackage=com.google.android.apps.nexuslauncher`, battery widget untouched.
- **Camera fast paths:** `FLIP_FRONT` (`Switch to front camera`) ok in **650 ms**; `SHUTTER` (`Take Night Sight photo`) ok in **613 ms**; mic paused/resumed cleanly after each action.
- **YouTube ReVanced (`app.revanced.android.youtube`):** opened a real video and interacted with player controls; surfaced dense-feed warm context overflow (`1802 + 455 >= 2048`), now proactively reset via `getTokenCount()` before `RESOURCE_EXHAUSTED`.

### Vision (`look`) & LiteRT-LM 0.20.1 hardware findings
- **`Conversation.clone()` on Tensor G6 NPU:** `litertlm-android:0.20.1` returns `UNIMPLEMENTED: GetRuntimeConfig not implemented for backend: LiteRT NPU Compiled Model`. `LiteRtVisionEngine` skips template prefill on `backendName == "NPU"` (`visionCache=direct_npu`, avoiding ~2.07 s wasted prefill), uses a compact `staticSystemPrompt()` (`sysChars=592`, down from `1328`), and enables constrained JSON `responseFormat()` (`enableResponseFormat = true`).
- **Measured `direct_npu` vision calls at `maxEdge=768` (`visionBackend=NPU`, `visionBackendFallback=false`):**
  - Battery screen (`dynChars=712`, `image=39 KB`): `totalTokens=771`, **4216 ms**.
  - Settings screen (`dynChars=662`, `image=48 KB`, fresh leg): `totalTokens=967`, **2667 ms** (eliminated 2071 ms wasted `clone()` attempt).
  - Home screen (`dynChars=1219`, `image=70 KB`): `totalTokens=1078`, **5527 ms**.
- **Pending live re-checks:** Twitter/X feed `look`, WhatsApp full draft → `ConfirmationGate` pause with an exact matching contact, Google Photos `ListNavigation.pickFirst` (avoiding top-bar `"Creations, new content"`), and isolated `maxImageEdge` `512` vs `640` vs `768` sweep.

## Safety/cleanup checks
- `adb shell dumpsys package com.pixeldrive.agent.debug | grep -i permission`
  contains no `INTERNET` or `ACCESS_NETWORK_STATE`.
- Merged manifests: debug and release both have `INTERNET=0` and
  `ACCESS_NETWORK_STATE=0`; `DebugStateProvider` is present only in debug.
- No legacy upstream project name or old model names remain in tracked sources or
  docs.
- `.litertlm`, `.apk`, `.aab`, `models/`, `.freebuff/`, `.cloud-attachments/`, and
  `docs/verify/` are not tracked.
