package com.pixeldrive.agent.agent

import com.pixeldrive.agent.nativecore.NativeCore

import com.pixeldrive.agent.agent.skill.UiNode
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Unit tests for modules adapted from fullselfbrowsing/FSB (MIT License):
 * SettledWait, ScreenChangeVerifier, TextTargetMatcher, ScrollPathPlanner,
 * system-screen ConfirmationPolicy, OtpAndSecretMask, and expanded AppTipsProvider.
 */
class FsbUpgradesTest {

    // ---- SettledWait -------------------------------------------------------

    @Test
    fun settledWaitTwoPhaseTruncatesSleepAtQuietBoundary() = runBlocking {
        val (waiter, elapsed) = SettledWait.virtualClock()
        var poll = 0
        val outcome = waiter.await(
            baseline = "sig_before",
            maxWaitMs = 900L,
            firstChangeMs = 300L,
            quietMs = 120L,
            sampleMs = 50L,
        ) {
            poll++
            when {
                poll == 1 -> SettledWait.Snapshot("sig_before", "old")
                poll == 2 -> null // transient empty read during animation must not mask change
                else -> SettledWait.Snapshot("sig_after", "new")
            }
        }
        assertTrue(outcome.settled)
        assertTrue(outcome.changedFromBaseline)
        assertEquals("sig_after", outcome.signature)
        assertEquals("new", outcome.value)
        // Change detected at 100 ms (2 x 50 ms), then quiet for 120 ms -> exact 220 ms (not 250 ms!).
        assertEquals(220L, elapsed())
    }

    @Test
    fun settledWaitStopsAtFirstChangeDeadlineWhenScreenNeverChanges() = runBlocking {
        val (waiter, elapsed) = SettledWait.virtualClock()
        val outcome = waiter.await(
            baseline = "same",
            maxWaitMs = 1_000L,
            firstChangeMs = 200L,
            quietMs = 100L,
            sampleMs = 45L,
        ) {
            SettledWait.Snapshot("same", "unchanged")
        }
        assertFalse(outcome.changedFromBaseline)
        assertEquals("same", outcome.signature)
        assertEquals(200L, elapsed())
    }

    // ---- ScreenChangeVerifier ----------------------------------------------

    @Test
    fun screenChangeVerifierDetectsDialogOpenedAndAddedButtons() {
        val before = listOf(
            PickNode(1, "Share", "tap"),
            PickNode(2, "Edit", "tap"),
            PickNode(3, "Delete", "tap"),
            PickNode(4, "Info", "tap"),
            PickNode(5, "Archive", "tap"),
        )
        val after = listOf(
            PickNode(1, "Move to trash", "tap"),
            PickNode(2, "Cancel", "tap"),
        )
        val report = ScreenChangeVerifier.diff(
            beforePackage = "com.google.android.apps.photos",
            afterPackage = "com.google.android.apps.photos",
            beforeNodes = before,
            afterNodes = after,
        )
        assertTrue(report.hadEffect)
        assertTrue(report.dialogOpened)
        assertTrue(report.compactSummary().contains("dialog opened"))
        assertTrue(report.compactSummary().contains("Move to trash"))
    }

    @Test
    fun screenChangeVerifierMatchesInputChangesAcrossIndexShifts() {
        val before = listOf(
            PickNode(1, "Search", "edit", bounds = NormalizedRect(50, 80, 950, 140), viewId = "app:id/search_box"),
        )
        val after = listOf(
            PickNode(1, "Back", "tap", bounds = NormalizedRect(10, 80, 90, 140)),
            PickNode(2, "lofi hip hop", "edit", bounds = NormalizedRect(50, 80, 950, 140), viewId = "app:id/search_box"),
        )
        val report = ScreenChangeVerifier.diff(
            beforePackage = "com.google.android.youtube",
            afterPackage = "com.google.android.youtube",
            beforeNodes = before,
            afterNodes = after,
        )
        assertTrue(report.hadEffect)
        assertEquals(1, report.inputsChanged.size)
        assertEquals("lofi hip hop", report.inputsChanged.first().after)
    }

    // ---- TextTargetMatcher -------------------------------------------------

    @Test
    fun textTargetMatcherBlocksSubstringCollisionsAndSupportsCjkAndSegments() {
        assertNull(TextTargetMatcher.score("Unfollow", "Follow"))
        assertNull(TextTargetMatcher.score("Uninstall", "Install"))
        assertEquals(0, TextTargetMatcher.score("Follow", "follow"))
        assertEquals(5, TextTargetMatcher.score("Wi-Fi, Connected", "wi-fi"))
        assertNotNull(TextTargetMatcher.score("設定を開く", "設定"))
        assertNull(AccessibilityMatchPolicy.labelScoreKotlin("Uninstall", "Install"))
        // Bounded Levenshtein parity with native C++20 text_matcher.cpp
        val fuzzy = TextTargetMatcher.score("Bluetooth", "bluetoth")
        assertNotNull(fuzzy)
        assertTrue(fuzzy!! >= 50)
    }

    @Test
    fun textTargetMatcherPrefersInteractiveAndFlagsAmbiguity() {
        val interactiveWin = TextTargetMatcher.resolve(
            "Settings",
            listOf(
                TextTargetMatcher.Candidate("heading", "Settings", interactive = false),
                TextTargetMatcher.Candidate("button", "Settings", interactive = true),
            ),
        )
        assertEquals(TextTargetMatcher.MatchResult.One("button"), interactiveWin)

        val ambiguous = TextTargetMatcher.resolve(
            "Follow",
            listOf(
                TextTargetMatcher.Candidate("row1", "Follow", interactive = true),
                TextTargetMatcher.Candidate("row2", "Follow", interactive = true),
            ),
        )
        assertTrue(ambiguous is TextTargetMatcher.MatchResult.Several)
        assertEquals(listOf("row1", "row2"), (ambiguous as TextTargetMatcher.MatchResult.Several).values)
    }

    // ---- ScrollPathPlanner -------------------------------------------------

    @Test
    fun scrollPathPlannerClampsToSafeAreaAndRespectsMinTravel() {
        val geom = ScreenGeometry(
            left = 0, top = 0, right = 1080, bottom = 2400,
            imeHeight = 600, cutoutTop = 96, cutoutBottom = 64,
        )
        val safe = ScrollPathPlanner.safeArea(geom)
        val plan = ScrollPathPlanner.plan(geom, "down", distanceFraction = 0.5f, touchSlopPx = 24)
        assertEquals(1, plan.segments.size)
        val seg = plan.segments.first()
        assertTrue(seg.travelPx >= 48f)
        assertTrue(seg.fromY > seg.toY) // scroll down = swipe finger up
        assertTrue(seg.fromY <= safe.bottom && seg.toY >= safe.top)
        assertTrue(seg.fromX >= safe.left && seg.fromX <= safe.right)

        val multi = ScrollPathPlanner.plan(geom, "down", distanceFraction = 1.6f, touchSlopPx = 24)
        assertTrue(multi.segments.size >= 2)
    }

    // ---- Safety: System screens, Authenticators, OTP/Password Masking ------

    @Test
    fun confirmationPolicyGatesPermissionControllerAndPackageInstallerButtons() {
        val perm = ConfirmationPolicy.detectUi("While using the app", null, "com.google.android.permissioncontroller")
        assertEquals(ActionKind.PERMISSION_GRANT, perm?.kind)

        val allow = ConfirmationPolicy.detectUi("Only this time", null, "com.android.permissioncontroller")
        assertEquals(ActionKind.PERMISSION_GRANT, allow?.kind)

        val deny = ConfirmationPolicy.detectUi("Don't allow", null, "com.google.android.permissioncontroller")
        assertNull(deny)

        val installOk = ConfirmationPolicy.detectUi("Update", null, "com.google.android.packageinstaller")
        assertEquals(ActionKind.INSTALL, installOk?.kind)

        val cancel = ConfirmationPolicy.detectUi("Cancel", null, "com.google.android.packageinstaller")
        assertNull(cancel)

        // Post-install completion buttons must not re-trigger install confirmation.
        assertNull(ConfirmationPolicy.detectUi("Done", null, "com.google.android.packageinstaller"))
        assertNull(ConfirmationPolicy.detectUi("Open", null, "com.google.android.packageinstaller"))
    }

    @Test
    fun securityGuardrailsAndOtpMaskBlockAuthenticatorsAndRedactCodes() {
        assertTrue(SecurityGuardrails.isDeniedPackage("com.beemdevelopment.aegis"))
        assertTrue(SecurityGuardrails.isDeniedPackage("com.twofasapp"))
        assertTrue(SecurityGuardrails.isDeniedPackage("io.ente.auth"))
        assertTrue(SecurityGuardrails.isDeniedPackage("com.yubico.yubioath"))

        assertTrue(OtpAndSecretMask.isLikelyOtp("Your verification code is 482 913"))
        assertTrue(OtpAndSecretMask.isLikelyOtp("Code: 482-913"))
        assertTrue(OtpAndSecretMask.isLikelyOtp("482913", adjacentContext = "Google Authenticator 2FA"))
        assertFalse(OtpAndSecretMask.isLikelyOtp("Population 482913", adjacentContext = "Wikipedia"))

        // Non-secret "code" / "pin" phrases must NOT false-positive or block screenshots.
        assertFalse(OtpAndSecretMask.isLikelyOtp("ZIP code 94107"))
        assertFalse(OtpAndSecretMask.isLikelyOtp("Area code 4151"))
        assertFalse(OtpAndSecretMask.isLikelyOtp("Error code 4040"))
        assertFalse(OtpAndSecretMask.isLikelyOtp("Promo code 2026"))
        assertFalse(OtpAndSecretMask.isLikelyOtp("Map pin 1234"))
        assertEquals("ZIP code 94107", OtpAndSecretMask.maskSecretsInText("ZIP code 94107"))
        assertEquals("Error code: 4040", OtpAndSecretMask.maskSecretsInText("Error code: 4040"))

        assertEquals(
            "Your verification code is [REDACTED]",
            OtpAndSecretMask.maskSecretsInText("Your verification code is 482 913"),
        )
        assertEquals(
            "[REDACTED]",
            OtpAndSecretMask.maskSecretsInText("482913", adjacentContext = "Enter verification code"),
        )
        assertEquals(
            "Order #482913 delivered",
            OtpAndSecretMask.maskSecretsInText("Order #482913 delivered"),
        )

        assertTrue(
            OtpAndSecretMask.screenShowsSecret(
                listOf(
                    UiNode(text = "Enter verification code"),
                    UiNode(text = "482-913"),
                )
            )
        )
        assertTrue(
            OtpAndSecretMask.pickNodesShowSecret(
                listOf(PickNode(1, "Password", "edit")),
                visibleText = null,
            )
        )
        assertFalse(
            OtpAndSecretMask.pickNodesShowSecret(
                listOf(PickNode(1, "Search", "edit")),
                visibleText = "Battery is 85%, ZIP code 94107",
            )
        )
    }

    // ---- Expanded AppTipsProvider ------------------------------------------

    @Test
    fun appTipsProviderCoversStockAndroidApps() {
        assertNotNull(AppTipsProvider.tipForPackage("com.android.settings"))
        assertNotNull(AppTipsProvider.tipForPackage("com.google.android.deskclock"))
        assertNotNull(AppTipsProvider.tipForPackage("com.google.android.calculator"))
        assertNotNull(AppTipsProvider.tipForPackage("com.google.android.calendar"))
        assertNotNull(AppTipsProvider.tipForPackage("com.google.android.contacts"))
        assertNotNull(AppTipsProvider.tipForPackage("com.google.android.apps.photos"))
        assertNotNull(AppTipsProvider.tipForPackage("com.google.android.apps.nbu.files"))
        assertNotNull(AppTipsProvider.tipForPackage("com.android.vending"))
        assertNotNull(AppTipsProvider.tipForPackage("com.google.android.keep"))
    }

    @Test
    fun nativeCoreTransitionSummaryFallbackEnrichesDialogAndInput() {
        val beforeDialog = listOf(
            PickNode(1, "Wi-Fi", "btn"),
            PickNode(2, "Bluetooth", "btn"),
            PickNode(3, "Display", "btn"),
            PickNode(4, "Sound", "btn"),
            PickNode(5, "Battery", "btn"),
        )
        val afterDialog = listOf(
            PickNode(1, "Cancel", "btn"),
            PickNode(2, "Turn off", "btn"),
        )
        val dialogEffect = NativeCore.transitionSummary(
            changed = true,
            switchChange = null,
            repeatedTap = false,
            beforeTitle = "Settings",
            afterTitle = "Settings",
            beforeNodes = beforeDialog,
            afterNodes = afterDialog,
        )
        assertTrue("Expected dialog opened summary, got: $dialogEffect", dialogEffect.contains("dialog opened"))

        val beforeInput = listOf(
            PickNode(1, "Search", "edit"),
            PickNode(2, "Settings", "btn"),
        )
        val afterInput = listOf(
            PickNode(1, "pixel drive", "edit"),
            PickNode(2, "Settings", "btn"),
        )
        val inputEffect = NativeCore.transitionSummary(
            changed = true,
            switchChange = null,
            repeatedTap = false,
            beforeTitle = "Search",
            afterTitle = "Search",
            beforeNodes = beforeInput,
            afterNodes = afterInput,
        )
        assertTrue("Expected input updated summary, got: $inputEffect", inputEffect.contains("input updated"))
    }
}
