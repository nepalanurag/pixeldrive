# PixelDrive

PixelDrive is a 100% on-device, silent (visual-overlay only, no TTS) voice-and-text
Android assistant for **Pixel 11 (Tensor G6, Android 17)**. It controls the phone
through accessibility nodes, gestures, intents, and Tensor G6 NPU models.

## Screenshots

<table>
  <tr>
    <td align="center">
      <img src="docs/screenshots/pixeldrive_home.png" width="240" alt="PixelDrive Home" /><br />
      <sub><b>On-Device Launch &amp; Wake Pill</b></sub>
    </td>
    <td align="center">
      <img src="docs/screenshots/pixeldrive_guide_hud.png" width="240" alt="PixelDrive Guide Mode HUD" /><br />
      <sub><b>Guide Mode Target Highlight</b></sub>
    </td>
    <td align="center">
      <img src="docs/screenshots/pixeldrive_answer_overlay.png" width="240" alt="PixelDrive Answer Overlay" /><br />
      <sub><b>Instant Answer Overlay (Android 17)</b></sub>
    </td>
  </tr>
</table>

## Privacy and hardware rules

- **Zero network permissions:** `INTERNET` and `ACCESS_NETWORK_STATE` are stripped
  from the merged manifest with `tools:node="remove"`. There is no account or cloud
  transport.
- **NPU-only heavy AI:** one unified **Gemma 4 E2B** multimodal bundle runs both
  the screen-control loop and screenshot steps with a single resident engine. The
  text decoder always uses `Backend.NPU()`; the vision encoder tries
  `Backend.NPU()` first and can fall back to `Backend.GPU()` only for the vision
  encoder (`visionBackendFallback=true`). There is no CPU LLM/VLM fallback.
  **EmbeddingGemma-300m** runs on the NPU for semantic skill matching and UI-node
  shortlisting (host JVM tests may use CPU when no Tensor NPU is present).
- **Active model files only** (pushed to the app's external files dir):
  - `models/gemma-4-E2B-it_Google_Tensor_G6.litertlm` — unified Gemma 4 E2B
    text + vision screen-control agent (one resident engine for text and vision).
  - `models/embeddinggemma-300m.litertlm` — semantic skill matching and UI-node
    shortlisting (runs on the NPU on device).
  - `assets/models/kws/*` — 6 MB sherpa-onnx keyword spotter for hands-free
    TikTok/Reels/Shorts only.

## Phone control

1. **Local PhoneIndex + Tier 1A instant commands** (`PhoneIndex`, `CommandParser`,
   `Tier1AExecutor`): at startup `PhoneIndex` builds an on-device index with
   `PackageManager.queryIntentActivities()` of every launchable app (label,
   package name, generated common aliases) plus standard `Settings.*`
   destinations. `open_app` resolves against this index with exact, fuzzy, and
   `EmbeddingGemma-300m` semantic matching; no package-name app table is
   hardcoded. Instant commands cover Android version/battery, back/home/recents/
   notifications/quick settings, Settings pages, timers, maps, WhatsApp intents,
   and natural phrases such as `close it` or `show me the photos`.
2. **Deterministic accessibility fast path** (`AccessibilityGoalParser`,
   `PixelDriveWindows`): taps/switches/scroll/type/search, plus camera commands
   (`open camera`, `flip the camera to the front/back`, `flip it around`,
   `snap a pic`/`click a picture`, `start recording`/`stop recording`) and list
   navigation (`next`, `open the first one`). `interactiveNodes()` captures
   clickable/editable/checkable controls with clean labels from text,
   `contentDescription`, hint text, or a humanized `viewId` tail
   (`shutter_button` -> `shutter button`). Battery Saver opens its Settings page
   when the row is not on screen.
3. **Compiled skills** (`SkillStore`, SQLite): verified multi-step trajectories are
   distilled into compact local skills and replayed without screenshots. Broken
   steps halt and self-heal via the NPU vision path, then patch the skill.
4. **Gemma 4 E2B NPU loop** (`TpuRouter`, `AgentRuntime`, `Gemma4Engine`): up to
   `MAX_NPU_STEPS = 10` steps using `(Goal, App, Keyboard/Focused, Elements,
   History)`. Static decision rules and JSON examples live once in
   `NpuAgentPrompt.systemPrompt()`. The accessible nodes are ranked with
   EmbeddingGemma semantic similarity (with literal overlap only as a small
   tie-breaker) into a compact shortlist; editable fields, search controls,
   send/confirm buttons, camera shutter/switch controls, switches, and a named
   message recipient row are always retained even when every slot is full.
   Warm conversation reuse sends only a compact delta (App, Keyboard, Focused,
   current Elements, last 2 History lines); a fresh conversation or a warm
   failure sends the full prompt (Goal, Recent turns, full History).
   The unified schema emits one JSON action per step: `tap`, `type`, `scroll`,
   `open_app`, `back`, `home`, `look`, `ask`, `answer`, `done` (invalid or
   truncated output is fed back to the model as `invalid` history). Switch taps
   poll the screen after the tap (first check 240 ms, then every 120 ms up to
   about 950 ms) and stop once the switch flips or the redraw settles, so a
   switch is never tapped twice. Verified multi-step trajectories are persisted
   into the local SQLite `SkillStore` for offline replay.
5. **Messaging and safety:** "open WhatsApp and send 'hello' to <contact>" opens
   the app, finds the chat from the shortlist, types the message, then pauses at
   `ConfirmationGate` before tapping Send. A verified recipient row is opened
   directly, and taps on unrelated chat rows are rejected while a message draft
   has no compose field. The gate also guards Post/Call/Pay/Buy/Transfer/Delete/
   Install/Uninstall actions, and any human touch cancels in-flight work
   immediately. `SecurityGuardrails` block banking, password-manager, and
   authenticator apps and skip password fields.
6. **Vision (`look`):** the model emits `look` when the accessibility tree is
   empty/unlabeled, the target is purely visual, or the Goal refers to an unnamed
   visual item (for example `that video`). `LiteRtVisionEngine` then shares the
   resident Gemma 4 E2B engine, captures the screen with the overlay hidden,
   annotates shortlisted controls, and returns one action (`tap` with coordinates
   or an Elements index, `type`, `ask`, `answer`, `guide`, or `done`). It asks
   for clarification instead of guessing on unclear deictic goals.

## Voice

- Primary command STT is Android's built-in on-device `SpeechRecognizer`
  (`SpeechRecognizer.createOnDeviceSpeechRecognizer(context)`).
- Settings cycles the speech language between `en-IN` and the device default
  locale.
- Recognition sends `EXTRA_MAX_RESULTS = 5`, `EXTRA_BIASING_STRINGS` populated
  from visible screen labels plus installed app names from `PhoneIndex`, and 500 ms
  complete-silence endpointing. The five hypotheses are reranked against the same
  biasing strings (`TranscriptReranker`).
- **Continuous listening:** the voice session stays active after each completed
  command (tap Start once, then chain `open camera` -> `flip it around` ->
  `snap a pic` -> `close it` -> `open Clock`). Microphone capture pauses while an
  action executes and immediately resumes on completion; confirmation prompts
  resume listening so `yes` / `stop` work by voice.
- **Clean stop:** say `stop` / `close assistant`, tap Stop, or touch the screen to
  pause takeover. Human touch cancels in-flight work and pauses the mic. Quiet
  auto-dismiss is configurable in Settings / AgentSettings (default **12 s**,
  range 5-60 s, menu cycles 10/12/15/30 s).
- The 6 MB sherpa-onnx `KeywordSpotter` runs only for hands-free blind control in
  TikTok, Instagram Reels, and YouTube Shorts. No other app uses KWS.

## Build and install

```sh
export JAVA_HOME=/opt/homebrew/opt/openjdk@21/libexec/openjdk.jdk/Contents/Home
export ANDROID_HOME=/opt/homebrew/share/android-commandlinetools

scripts/download_deps.sh                   # once on a fresh checkout (fetches sherpa-onnx-2.0.4.aar, SHA-256 verified)
./gradlew testDebugUnitTest assembleDebug
scripts/download_models.sh                 # only if ./models is missing files
scripts/push_models.sh                     # pushes the 2 active models to com.pixeldrive.agent.debug
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

Debug application ID: `com.pixeldrive.agent.debug`; release: `com.pixeldrive.agent`.
The accessibility service component is
`com.pixeldrive.agent.debug/com.pixeldrive.agent.system.PixelDriveWindows`.

Release signing reads `PIXELDRIVE_STORE`, `PIXELDRIVE_PASSWORD`, and optional
`PIXELDRIVE_KEY_DIR` (see `scripts/release.sh`).

## Unit tests

`./gradlew testDebugUnitTest` (297 JVM tests) covers command parsing and instant
routing, PhoneIndex app matching, semantic shortlist ranking, unified Gemma 4
E2B prompts (warm delta vs full prompt, toggle completion rule, unclear
single-word guard, switch settlement), Gemma 4 vision clarification rules, model
residency, skill matching and the SQLite skill engine, voice reranking and
session handling, confirmation gate, and frame/coordinate gates.

See `GAPS.md` for verification status and known limits, and `docs/benchmark.md`
for device checks and logs.
