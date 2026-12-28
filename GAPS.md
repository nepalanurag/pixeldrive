# PixelDrive gaps and verification notes

## Invariants
The enforced privacy, NPU, and safety rules are listed in `README.md` under
"Privacy and hardware rules" and "Phone control". In short: no network
permissions; Gemma 4 E2B text decoder and EmbeddingGemma-300m run on the NPU
(vision encoder prefers NPU and may fall back to GPU only, never CPU);
`ConfirmationGate` and `SecurityGuardrails` guard external actions; human touch
cancels work.

## Verification
- Verified Pixel 11 baseline (prior to `ba05c67`, recorded in `docs/benchmark.md`):
  `./gradlew testDebugUnitTest assembleDebug --no-daemon --offline` passed 299
  JVM tests with 0 failures; C++20/NEON host suite passed 6/6 tests; offline
  eval (`tools/pd_offline_eval.py --run`) passed 34/34 (100.0%, 0 forbidden
  hits); merged debug and release manifests had no `INTERNET` or
  `ACCESS_NETWORK_STATE`; `DebugStateProvider` was present only in debug.
- Priorities 1-4 are implemented and verified on Pixel 11 (Android 17, Tensor G6):
  `ChromeFingerprint` 64-bit FNV-1a + `ActTreeCachePolicy` + `LS_CLOSE` circuit
  breaker and `taintedByRecovery` SQLite hygiene; physical Volume-Down kill switch
  + off-main-thread `npuCloseExecutor` + hollow 3 dp Target Highlight HUD;
  `LauncherShortcutPolicy` + `RemoteInput` 32-entry/15-min LRU reply cache with
  `FLAG_GROUP_SUMMARY` and Android 15-17 redaction guard; C++20/NEON strided
  `HardwareBuffer` diff/crop/switch-asymmetry + `ScreenshotCapturePolicy` +
  `UnlabeledCropSelector` + lazy ML Kit OCR release.
- Landed in `ba05c67` (covered by `FsbUpgradesTest.kt` and C++20 host tests;
  pending fresh Gradle + live Pixel 11 re-verification):
  - **FSB-adapted runtime helpers** (MIT attribution): `SettledWait` two-phase
    monotonic screen-settle waiter (`afterActionNodes`, `awaitStableScreen`);
    `ScreenChangeVerifier` structured snapshot differ; `TextTargetMatcher`
    word-boundary-safe + CJK + segment-aware matcher wired into
    `AccessibilityMatchPolicy.labelScoreKotlin`; `ScrollPathPlanner` safe-area
    clamped single/multi-stroke swipes (`performScroll`, `AgentAction.Scroll`);
    `ConfirmationPolicy.systemScreenKind` gating `PermissionController` and
    `PackageInstaller` actions (`ActionKind.PERMISSION_GRANT`); expanded
    `AppTipsProvider` stock Android app hints (Settings, Clock, Calculator,
    Calendar, Contacts, Photos, Files, Play Store, Keep).
  - **Security & privacy hardening**: expanded authenticator/wallet denylist
    (Okta, Aegis, 2FAS, FreeOTP, Ente Auth, Proton Authenticator, Yubico, Google
    Wallet) and `OtpAndSecretMask` redaction across `visibleScreenText`,
    `snapshot` (including cross-node OTP cues), `interactiveNodes`, and the
    pre-screenshot capture guard in `AgentRuntime.kt`.
  - **Guide Mode password skip & fuzzy scoring**: `PixelDriveWindows.findNodeByText`
    now skips `node.isPassword` nodes (after queuing non-password children) and
    ranks via `labelScore(label, q)` instead of raw substring matching.
  - **C++20 `text_matcher.cpp` & `screen_diff.cpp` upgrades**: UTF-8 CJK
    codepoint handling, word-boundary-safe phrase matching, separator-delimited
    row segment matching (`,`, `|`, `\n`, `·`, `•`), and bounded Levenshtein
    parity in `text_matcher.cpp`; dialog-opened detection, spatial region-bucket
    input updates, and `+added` / `-removed` control cues in `screen_diff.cpp`;
    `NativeCore.fallbackTransitionSummary` enriched via `ScreenChangeVerifier.diff`.
  - **Transition summaries**: `AgentRuntime.kt` now records
    `NativeCore.transitionSummary` for `type` and `scroll` actions in addition
    to `tap`, with `ScreenChangeVerifier.diff` enrichment when `tap` falls back
    to `"screen changed"`.
  - **Offline training pipeline scripts**: `tools/train_npu_agent/` distill v2-v4,
    DPO, RFT (`d1-2B` verifier), AndroidControl import, and MLX local scripts.
- C++20 host-verified follow-ups (this pass; pending NDK/Gradle + device run):
  `chrome_fingerprint_fnv1a` and `resolve_app_match` JNI bridges with exact JVM
  fallbacks in `NativeCore.kt` (ready for `ChromeFingerprint.hashLong` and
  `PhoneIndex.resolveApp` to adopt); UTF-8 boundary-safe `sanitize_inline`
  (prevents mid-codepoint truncation before `NewStringUTF`); stride overflow
  guards in `vision_prep.cpp`; hot-path allocation/lookup speedups across
  `bpe_tokenizer.cpp`, `ui_ranker.cpp`, and `screen_diff.cpp`.
- Pixel 11 memory & stability baseline: `1,250-1,568 MiB` `TOTAL PSS` (well under
  the `3,686 MiB` soft cap), `0` crashes, and automated visual+state QA via
  `tools/pd_visual_judge.py --extended`.
- Local release signing: `scripts/release.sh` expects signing files from
  `PIXELDRIVE_KEY_DIR`; no keys are stored in the repository.

## Open gaps & pending checks
- Re-run `./gradlew testDebugUnitTest assembleDebug --offline` and merged
  manifest checks (`INTERNET=0`, `ACCESS_NETWORK_STATE=0`) after `ba05c67` and
  current worker changes.
- Re-verify `ba05c67` behaviors live on Pixel 11: `SettledWait` settle timings,
  `ScrollPathPlanner` multi-stroke scrolls, `PermissionController` /
  `PackageInstaller` `ConfirmationGate` pauses, `OtpAndSecretMask` redaction +
  capture block, Guide Mode password skipping, and transition summaries in History.
- Wire `NativeCore.chromeFingerprintHash` into `ChromeFingerprint.hashLong` and
  `NativeCore.resolveAppMatch` into `PhoneIndex.resolveApp` once validated on
  arm64-v8a NDK build.
- Live device re-checks still pending from `docs/benchmark.md`: Twitter/X feed
  `look`, WhatsApp full draft → `ConfirmationGate` pause with an exact matching
  contact, Google Photos `ListNavigation.pickFirst`, and `maxImageEdge`
  `512` vs `640` vs `768` sweep.
- Public LiteRT Tensor G6 AOT compilation and runtime NPU LoRA for Gemma 4 are
  not yet available; custom NPU agent training in `tools/train_npu_agent/`
  targets `GGML_G6NPU` while keeping `Gemma 4 E2B` `.litertlm` for vision.

## Known limits
- Wake phrase / hands-free KWS is intentionally limited to blind-control keywords
  for TikTok, Instagram Reels, and YouTube Shorts.
- If the system on-device `SpeechRecognizer` is unavailable, PixelDrive reports
  that voice input is unavailable instead of falling back to a CPU STT model.
- A fully on-device model that is not installed on the phone cannot run; missing
  models produce an explicit error or fall back to deterministic tiers.
- Battery Saver's quick-setting row can still be tapped on a charging Pixel 11
  (the row may say "Use Battery Saver" without changing `low_power` while plugged
  in); the action is reported as the tap result.
- Vision depends on the Gemma 4 E2B Tensor G6 bundle and accessibility
  screenshot support; some secure/DRM windows block capture by design.
- The agent deliberately asks for clarification (for example on an unclear
  single word or an unnamed visual item) rather than guessing taps.
- `app/libs/sherpa-onnx-2.0.4.aar` (~55 MiB) is gitignored and fetched at build
  setup time by `scripts/download_deps.sh` from the official
  `k2-fsa/sherpa-onnx` `v2.0.4` release with SHA-256 verification;
  `verifySherpaOnnxAar` checks it offline during `preBuild`. Runtime remains
  100% offline.
