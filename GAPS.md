# PixelDrive gaps and verification notes

## Invariants
The enforced privacy, NPU, and safety rules are listed in `README.md` under
"Privacy and hardware rules" and "Phone control". In short: no network
permissions; Gemma 4 E2B text decoder and EmbeddingGemma-300m run on the NPU
(vision encoder prefers NPU and may fall back to GPU only, never CPU);
`ConfirmationGate` and `SecurityGuardrails` guard external actions; human touch
cancels work.

## Verification
- Latest test, manifest, and Pixel 11 device results are recorded in
  `docs/benchmark.md`. Current verified baseline: `./gradlew testDebugUnitTest
  assembleDebug --no-daemon --offline` passes 299 JVM tests with 0 failures;
  C++20/NEON host suite passes 6/6 tests; offline eval (`tools/pd_offline_eval.py --run`)
  passes 34/34 (100.0%, 0 forbidden hits); merged debug and release manifests
  have no `INTERNET` or `ACCESS_NETWORK_STATE`; `DebugStateProvider` is present
  only in debug.
- Priorities 1-4 are implemented and verified on Pixel 11 (Android 17, Tensor G6):
  `ChromeFingerprint` 64-bit FNV-1a + `ActTreeCachePolicy` + `LS_CLOSE` circuit
  breaker and `taintedByRecovery` SQLite hygiene; physical Volume-Down kill switch
  + off-main-thread `npuCloseExecutor` + hollow 3 dp Target Highlight HUD;
  `LauncherShortcutPolicy` + `RemoteInput` 32-entry/15-min LRU reply cache with
  `FLAG_GROUP_SUMMARY` and Android 15-17 redaction guard; C++20/NEON strided
  `HardwareBuffer` diff/crop/switch-asymmetry + `ScreenshotCapturePolicy` +
  `UnlabeledCropSelector` + lazy ML Kit OCR release.
- Pixel 11 memory & stability baseline: `1,250-1,568 MiB` `TOTAL PSS` (well under
  the `3,686 MiB` soft cap), `0` crashes, and automated visual+state QA via
  `tools/pd_visual_judge.py --extended`.
- Local release signing: `scripts/release.sh` expects signing files from
  `PIXELDRIVE_KEY_DIR`; no keys are stored in the repository.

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
