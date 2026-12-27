package com.pixeldrive.agent.agent

import com.pixeldrive.agent.agent.skill.HashedNgramEmbedder
import com.pixeldrive.agent.agent.skill.SkillDistiller
import com.pixeldrive.agent.agent.skill.TrajectoryStep
import com.pixeldrive.agent.agent.skill.VerifiedTrajectory
import com.pixeldrive.agent.system.NotificationReplyPolicy
import com.pixeldrive.agent.system.ReplyableMessage
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class PriorityUpgradesTest {

    // -------------------------------------------------------------------------
    // Priority 1: ChromeFingerprint, ActTreeCachePolicy, LS_CLOSE & tainting
    // -------------------------------------------------------------------------

    @Test fun chromeHashIgnoresScrollablesBadgesAndTransientWindows() {
        val baseNodes = listOf(
            ChromeFingerprint.ChromeNode(
                role = "TextView",
                viewId = "com.app:id/header_title",
                label = "Inbox 3 unread",
                bounds = NormalizedRect(40, 60, 500, 120),
                isSelected = false,
                className = "android.widget.TextView",
            ),
            ChromeFingerprint.ChromeNode(
                role = "FrameLayout",
                viewId = "com.app:id/tab_home",
                label = "Home 12+",
                bounds = NormalizedRect(20, 880, 260, 960),
                isSelected = true,
                className = "android.widget.FrameLayout",
            ),
        )
        val withNoisyContentAndBadges = listOf(
            // Different badge numbers and "new" word must normalize identically (same 16-bucket).
            ChromeFingerprint.ChromeNode(
                role = "TextView",
                viewId = "com.app:id/header_title",
                label = "Inbox 99 new",
                bounds = NormalizedRect(41, 61, 499, 119),
                isSelected = false,
                className = "android.widget.TextView",
            ),
            ChromeFingerprint.ChromeNode(
                role = "FrameLayout",
                viewId = "com.app:id/tab_home",
                label = "Home 4",
                bounds = NormalizedRect(21, 881, 259, 959),
                isSelected = true,
                className = "android.widget.FrameLayout",
            ),
            // Scrollable container must be excluded.
            ChromeFingerprint.ChromeNode(
                role = "RecyclerView",
                viewId = "com.app:id/feed",
                label = "Post 1",
                bounds = NormalizedRect(0, 120, 1000, 900),
                isScrollable = true,
                className = "androidx.recyclerview.widget.RecyclerView",
            ),
            // Transient window (IME / overlay) must be excluded.
            ChromeFingerprint.ChromeNode(
                role = "Button",
                viewId = "com.ime:id/key_a",
                label = "A",
                bounds = NormalizedRect(0, 880, 100, 950),
                isTransientWindow = true,
            ),
            // Middle content (top > 180 and bottom < 850) must be excluded.
            ChromeFingerprint.ChromeNode(
                role = "TextView",
                viewId = "com.app:id/row_title",
                label = "Scrollable feed item",
                bounds = NormalizedRect(40, 300, 800, 420),
            ),
        )

        val h1 = ChromeFingerprint.hash("com.app", baseNodes)
        val h2 = ChromeFingerprint.hash("com.app", withNoisyContentAndBadges)
        assertEquals(h1, h2)

        // Changing package name or selected chrome tab must change chromeHash.
        val hDiffPkg = ChromeFingerprint.hash("com.other", baseNodes)
        assertNotEquals(h1, hDiffPkg)
        val hDiffSelected = ChromeFingerprint.hash(
            "com.app",
            listOf(baseNodes[0], baseNodes[1].copy(isSelected = false)),
        )
        assertNotEquals(h1, hDiffSelected)
    }

    @Test fun actTreePreAndPostReplayGuardsEnforceDriftAndAmbiguity() {
        val density = 3f // 48 dp = 144 px
        val cached = ActTreeCachePolicy.CachedTarget(
            label = "Save",
            viewIdTail = "btn_save",
            className = "android.widget.Button",
            parentViewIdTail = "card_primary",
            centerXPx = 500,
            centerYPx = 800,
        )
        // Too far (> 48 dp = 144 px) -> null.
        val far = ActTreeCachePolicy.TargetCandidate(
            id = 1, label = "Save", viewId = "com.app:id/btn_save",
            className = "android.widget.Button", parentViewId = "com.app:id/card_primary",
            isClickable = true, isEditable = false, centerXPx = 500, centerYPx = 980,
        )
        assertNull(ActTreeCachePolicy.matchTarget(cached, listOf(far), density))

        // Ambiguous without matching parent -> resolved via parentViewIdTail.
        val c1 = far.copy(id = 1, centerYPx = 820, parentViewId = "com.app:id/card_secondary")
        val c2 = far.copy(id = 2, centerYPx = 840, parentViewId = "com.app:id/card_primary")
        assertEquals(2, ActTreeCachePolicy.matchTarget(cached, listOf(c1, c2), density)?.id)
        // Ambiguous when no parentViewIdTail is known -> fail closed (null).
        assertNull(ActTreeCachePolicy.matchTarget(cached.copy(parentViewIdTail = ""), listOf(c1, c2), density))

        // Post-replay check requires chromeHash change, target mutation, or >= 15% node delta.
        val keys = (1..10).map { "tap|item_$it|null" }.toSet()
        assertFalse(ActTreeCachePolicy.postReplayVerified("abc", "abc", false, keys, keys))
        assertTrue(ActTreeCachePolicy.postReplayVerified("abc", "def", false, keys, keys))
        assertTrue(ActTreeCachePolicy.postReplayVerified("abc", "abc", true, keys, keys))
        val keysChanged = keys - "tap|item_1|null" - "tap|item_2|null" + "tap|item_new|null"
        assertTrue(ActTreeCachePolicy.postReplayVerified("abc", "abc", false, keys, keysChanged))
    }

    @Test fun lsCloseSuppressesMemoryAndMarksTaintedByRecovery() {
        val tracker = ActionStateLoopTracker(maxUnchangedRepeats = 2)
        assertFalse(tracker.lsCloseActive)
        assertFalse(tracker.taintedByRecovery)
        assertFalse(tracker.shouldSuppressMemoryAndTips())

        val first = tracker.record("chrome_a", "tap", "Submit", stateDelta = false)
        assertEquals(ActionStateLoopTracker.Verdict.RECOVER_HINT, first.verdict)
        assertFalse(tracker.lsCloseActive)

        val second = tracker.record("chrome_a", "tap", "Submit", stateDelta = false)
        assertEquals(ActionStateLoopTracker.Verdict.STOP, second.verdict)
        assertTrue(second.lsCloseTripped)
        assertTrue(tracker.lsCloseActive)
        assertTrue(tracker.taintedByRecovery)
        assertTrue(tracker.shouldSuppressMemoryAndTips())

        // Transitioning off stuck chrome clears lsCloseActive, keeps taintedByRecovery latched for the goal.
        tracker.onChromeTransition("chrome_b")
        assertFalse(tracker.lsCloseActive)
        assertFalse(tracker.shouldSuppressMemoryAndTips())
        assertTrue(tracker.taintedByRecovery)

        // New goal reset clears both flags.
        tracker.reset()
        assertFalse(tracker.lsCloseActive)
        assertFalse(tracker.taintedByRecovery)

        // Tainted trajectory must NEVER be distilled into SkillStore.
        val distiller = SkillDistiller(HashedNgramEmbedder())
        val taintedTraj = VerifiedTrajectory(
            goal = "Submit form",
            targetPackage = "com.example.app",
            versionCode = 1L,
            steps = listOf(TrajectoryStep(action = "TAP", anchorText = "Submit", prePackage = "com.example.app", postPackage = "com.example.app")),
            finalStateVerified = true,
            taintedByRecovery = true,
        )
        assertNull(distiller.distill(taintedTraj))
        val cleanSkill = distiller.distill(taintedTraj.copy(taintedByRecovery = false))
        assertNotNull(cleanSkill)
        assertFalse(cleanSkill!!.taintedByRecovery)
    }

    // -------------------------------------------------------------------------
    // Priority 2: Volume-Down Kill Switch & deadlock-free abort flag
    // -------------------------------------------------------------------------

    @Test fun volumeDownKillSwitchPassesThroughWhenIdleAndAbortsWhenBusy() {
        // Idle: never consume Volume-Down or Volume-Up so media volume & shortcuts work natively.
        assertEquals(
            VolumeDownKillSwitch.Decision(consume = false, triggerAbort = false),
            VolumeDownKillSwitch.evaluate(isBusy = false, keyCode = 25, action = 0),
        )
        assertEquals(
            VolumeDownKillSwitch.Decision(consume = false, triggerAbort = false),
            VolumeDownKillSwitch.evaluate(isBusy = false, keyCode = 25, action = 1),
        )

        // Busy: consume both ACTION_DOWN (0) and ACTION_UP (1) for KEYCODE_VOLUME_DOWN (25), abort on DOWN.
        assertEquals(
            VolumeDownKillSwitch.Decision(consume = true, triggerAbort = true),
            VolumeDownKillSwitch.evaluate(isBusy = true, keyCode = 25, action = 0),
        )
        assertEquals(
            VolumeDownKillSwitch.Decision(consume = true, triggerAbort = false),
            VolumeDownKillSwitch.evaluate(isBusy = true, keyCode = 25, action = 1),
        )

        // Busy with Volume-Up (24): do not hijack.
        assertEquals(
            VolumeDownKillSwitch.Decision(consume = false, triggerAbort = false),
            VolumeDownKillSwitch.evaluate(isBusy = true, keyCode = 24, action = 0),
        )
    }

    @Test fun gemma4AbortFlagSignalsWithoutReleasingResidentEngine() {
        Gemma4SharedEngine.clearAbort()
        assertFalse(Gemma4SharedEngine.isAbortRequested())
        val genBefore = Gemma4SharedEngine.generation
        Gemma4SharedEngine.requestAbort()
        assertTrue(Gemma4SharedEngine.isAbortRequested())
        // Resident Engine generation must stay unchanged (no cold reload triggered).
        assertEquals(genBefore, Gemma4SharedEngine.generation)
        Gemma4SharedEngine.clearAbort()
        assertFalse(Gemma4SharedEngine.isAbortRequested())
    }

    // -------------------------------------------------------------------------
    // Priority 3: LauncherApps shortcuts policy & RemoteInput redaction / LRU
    // -------------------------------------------------------------------------

    @Test fun launcherShortcutPolicyFallsBackWhenHostPermissionDenied() {
        assertFalse(Tier1AExecutor.LauncherShortcutPolicy.canQueryOrLaunch(hasShortcutHostPermission = false))
        assertTrue(Tier1AExecutor.LauncherShortcutPolicy.shouldFallbackToStandardIntents(hasShortcutHostPermission = false))
        assertTrue(Tier1AExecutor.LauncherShortcutPolicy.canQueryOrLaunch(hasShortcutHostPermission = true))
        assertFalse(Tier1AExecutor.LauncherShortcutPolicy.shouldFallbackToStandardIntents(hasShortcutHostPermission = true))
    }

    @Test fun notificationReplyPolicyGuardsGroupSummaryRedactionTtlAndDisambiguation() {
        // FLAG_GROUP_SUMMARY (0x200) must be skipped.
        assertFalse(
            NotificationReplyPolicy.shouldCacheNotification(
                flags = 0x200,
                isMessagingStyle = true,
                extraMessagesCount = 2,
                extraText = "Hey!",
                extraBigText = null,
            )
        )
        // Android 15-17 MessagingStyle with empty EXTRA_MESSAGES must be skipped.
        assertFalse(
            NotificationReplyPolicy.shouldCacheNotification(
                flags = 0,
                isMessagingStyle = true,
                extraMessagesCount = 0,
                extraText = "Hey!",
                extraBigText = null,
            )
        )
        // System redaction placeholders must be rejected.
        assertFalse(
            NotificationReplyPolicy.shouldCacheNotification(
                flags = 0,
                isMessagingStyle = false,
                extraMessagesCount = 0,
                extraText = "Sensitive notification content hidden",
                extraBigText = null,
            )
        )
        assertFalse(
            NotificationReplyPolicy.shouldCacheNotification(
                flags = 0,
                isMessagingStyle = false,
                extraMessagesCount = 0,
                extraText = "Contents hidden",
                extraBigText = null,
            )
        )
        // Clean message passes.
        assertTrue(
            NotificationReplyPolicy.shouldCacheNotification(
                flags = 0,
                isMessagingStyle = true,
                extraMessagesCount = 1,
                extraText = "On my way",
                extraBigText = null,
            )
        )

        // 32-entry cap + 15-min TTL pruning.
        val now = 2_000_000L
        val map = LinkedHashMap<String, ReplyableMessage>()
        map["old"] = ReplyableMessage("old", "com.wa", "Old", "Old", "Old", "hi", now - NotificationReplyPolicy.TTL_MS - 1, "Reply")
        for (i in 1..35) {
            map["k$i"] = ReplyableMessage("k$i", "com.wa", "User $i", "User $i", "User $i", "hi", now - 1000L, "Reply")
        }
        NotificationReplyPolicy.pruneExpiredAndCap(map, now)
        assertFalse(map.containsKey("old"))
        assertEquals(NotificationReplyPolicy.MAX_CACHE_ENTRIES, map.size)

        // Dual-thread disambiguation fails closed when >1 distinct thread matches.
        val m1 = ReplyableMessage("k1", "com.whatsapp", "Alex", "Alex Work", "Alex", "ping", now, "Reply")
        val m2 = ReplyableMessage("k2", "com.google.android.apps.messaging", "Alex", "Alex Personal", "Alex", "yo", now, "Reply")
        assertTrue(NotificationReplyPolicy.resolveSenderThread("alex", listOf(m1)) is NotificationReplyPolicy.SenderMatch.Unique)
        assertTrue(NotificationReplyPolicy.resolveSenderThread("alex", listOf(m1, m2)) is NotificationReplyPolicy.SenderMatch.Ambiguous)
        assertTrue(NotificationReplyPolicy.resolveSenderThread("nobody", listOf(m1, m2)) is NotificationReplyPolicy.SenderMatch.None)
    }

    // -------------------------------------------------------------------------
    // Priority 4: Strided RGBA MAE, switch asymmetry flip, cooldown & crop cap
    // -------------------------------------------------------------------------

    @Test fun stridedRgbaDiffAndSwitchAsymmetryFlipIgnoreRowPadding() {
        val w = 32
        val h = 16
        val stride = 40 * 4 // 32 bytes padding per row
        val offBuf = ByteArray(stride * h) { 0x77.toByte() }
        val onBuf = ByteArray(stride * h) { 0xEE.toByte() }
        for (y in 0 until h) {
            val row = y * stride
            for (x in 0 until w) {
                val right = x >= w / 2
                val lo = (if (right) 40 else 230).toByte()
                val ln = (if (right) 230 else 40).toByte()
                val o = row + x * 4
                offBuf[o] = lo; offBuf[o + 1] = lo; offBuf[o + 2] = lo; offBuf[o + 3] = 255.toByte()
                onBuf[o] = ln; onBuf[o + 1] = ln; onBuf[o + 2] = ln; onBuf[o + 3] = 255.toByte()
            }
        }
        val offClone = offBuf.copyOf()
        for (y in 0 until h) {
            for (x in w * 4 until stride) offClone[y * stride + x] = 0x11
        }
        assertEquals(0f, com.pixeldrive.agent.nativecore.NativeCore.stridedRgbaMae(offBuf, stride, offClone, stride, w, h), 0.001f)
        assertTrue(com.pixeldrive.agent.nativecore.NativeCore.stridedRgbaMae(offBuf, stride, onBuf, stride, w, h) > 50f)

        val pre = com.pixeldrive.agent.nativecore.NativeCore.switchLuminanceAsymmetry(offBuf, w, h, stride, 0, 0, w, h)
        val post = com.pixeldrive.agent.nativecore.NativeCore.switchLuminanceAsymmetry(onBuf, w, h, stride, 0, 0, w, h)
        assertTrue(pre < -100f)
        assertTrue(post > 100f)
        assertTrue(com.pixeldrive.agent.nativecore.NativeCore.switchAsymmetryFlipped(pre, post, 25f))
        assertFalse(com.pixeldrive.agent.nativecore.NativeCore.switchAsymmetryFlipped(pre, pre, 25f))
    }

    @Test fun screenshotCapturePolicyEnforcesCooldownSecureBlacklistAndCropCap() {
        val policy = ScreenshotCapturePolicy()
        assertTrue(policy.canCapture("com.app", 10_000L))
        policy.recordSuccess(10_000L)
        // Too soon (< 1,050 ms).
        assertFalse(policy.canCapture("com.app", 10_500L))
        // ERROR_INTERVAL_TIME_SHORT (3) reuses cache when < 1,500 ms old.
        assertTrue(policy.recordError("com.app", ScreenshotCapturePolicy.ERROR_INTERVAL_TIME_SHORT, 11_000L))
        assertFalse(policy.recordError("com.app", ScreenshotCapturePolicy.ERROR_INTERVAL_TIME_SHORT, 12_000L))
        // Allowed after >= 1,050 ms.
        assertTrue(policy.canCapture("com.app", 11_050L))
        // ERROR_SECURE_WINDOW (6) blacklists package for 60 s.
        assertFalse(policy.recordError("com.bank", ScreenshotCapturePolicy.ERROR_SECURE_WINDOW, 12_000L))
        assertFalse(policy.canCapture("com.bank", 50_000L))
        assertTrue(policy.canCapture("com.bank", 72_001L))

        // Unlabeled crop selector caps at 6 and skips media containers > 45% screen height.
        val nodes = buildList {
            add(UnlabeledCropSelector.NodeRect(0, true, "", 0, 0, 100, 600)) // too tall (>450)
            add(UnlabeledCropSelector.NodeRect(1, true, "Already labeled", 0, 0, 100, 80))
            for (i in 2..10) {
                add(UnlabeledCropSelector.NodeRect(i, true, "", 0, 0, 80, 80))
            }
        }
        val selected = UnlabeledCropSelector.select(nodes, screenHeight = 1000)
        assertEquals(6, selected.size)
        assertEquals(listOf(2, 3, 4, 5, 6, 7), selected.map { it.index })
    }

    @Test fun alreadyFocusedEditTapTriggersTypeHintInsteadOfRepeatTap() {
        val searchEdit = PickNode(index = 2, label = "Ask Meta AI or Search", kind = "edit")
        val regularButton = PickNode(index = 3, label = "Search", kind = "tap")

        // Matches focusedElement directly -> true.
        assertTrue(
            AgentLoopPolicy.isAlreadyFocusedEditTap(
                node = searchEdit,
                focusedElement = "Ask Meta AI or Search",
                keyboardVisible = true,
                alreadyTappedElement = false,
            )
        )
        // Already tapped once with keyboard visible -> true even if focusedElement is null.
        assertTrue(
            AgentLoopPolicy.isAlreadyFocusedEditTap(
                node = searchEdit,
                focusedElement = null,
                keyboardVisible = true,
                alreadyTappedElement = true,
            )
        )
        // Visible keyboard on a relocated search EditText -> true even on first tap when focus is generic/null.
        assertTrue(
            AgentLoopPolicy.isAlreadyFocusedEditTap(
                node = PickNode(index = 4, label = "Search...", kind = "edit"),
                focusedElement = "EditText",
                keyboardVisible = true,
                alreadyTappedElement = false,
            )
        )
        // First tap on unfocused edit with keyboard hidden -> false.
        assertFalse(
            AgentLoopPolicy.isAlreadyFocusedEditTap(
                node = searchEdit,
                focusedElement = null,
                keyboardVisible = false,
                alreadyTappedElement = false,
            )
        )
        // Non-edit button -> false.
        assertFalse(
            AgentLoopPolicy.isAlreadyFocusedEditTap(
                node = regularButton,
                focusedElement = "Search",
                keyboardVisible = true,
                alreadyTappedElement = true,
            )
        )

        val hint = AgentLoopPolicy.alreadyFocusedEditHint(searchEdit)
        assertTrue(hint.length <= 100)
        assertTrue(hint.contains("type"))
        assertTrue(hint.contains("[2]"))
    }

    @Test fun listNavigationPickFirstSkipsAuthorLinksFeedActionsAndClippedTopCards() {
        val nodes = listOf(
            PickNode(
                index = 1,
                label = "@mrpete",
                kind = "tap",
                bounds = NormalizedRect(20, 200, 300, 260),
                viewId = "com.twitter.android:id/user_name",
            ),
            PickNode(
                index = 2,
                label = "Like 42",
                kind = "tap",
                bounds = NormalizedRect(20, 260, 220, 320),
                viewId = "com.twitter.android:id/inline_like",
            ),
            PickNode(
                index = 3,
                label = "Clipped top post",
                kind = "tap",
                bounds = NormalizedRect(20, 120, 980, 340),
            ),
            PickNode(
                index = 4,
                label = "Full visible first post body",
                kind = "tap",
                bounds = NormalizedRect(20, 240, 980, 560),
            ),
        )
        val picked = ListNavigation.pickFirst(nodes)
        assertNotNull(picked)
        assertEquals(4, picked!!.index)

        // Wide thin author display-name row (area >= 20k, height < 120) must lose to a full post card.
        val twitterNodes = listOf(
            PickNode(
                index = 1,
                label = "cloe | DOOMSDAY SPOILERS",
                kind = "tap",
                bounds = NormalizedRect(120, 195, 840, 240),
            ),
            PickNode(
                index = 2,
                label = "keep ur movies coming !! pls reply w your birthday and fav movie",
                kind = "tap",
                bounds = NormalizedRect(20, 245, 980, 760),
            ),
        )
        assertEquals(2, ListNavigation.pickPost(twitterNodes)?.index)
        assertEquals(2, ListNavigation.pickFirst(twitterNodes)?.index)
    }

    @Test fun youtubeSearchDeepLinkMatchesCrossAppQueryButNotPlainInAppSearch() {
        val installed = setOf("com.google.android.youtube")
        val jump = DeepLinkRetriever.matchDirectJump("search YouTube for lofi hip hop", installed)
        assertNotNull(jump)
        assertEquals("com.google.android.youtube", jump!!.packageName)
        assertTrue(jump.resolvedUri.contains("lofi", ignoreCase = true))

        // Generic in-app search without a target app must not hijack AccessibilityGoal.Search.
        assertNull(DeepLinkRetriever.matchDirectJump("search for lofi hip hop", installed))
    }

    @Test fun createContactOrGroupGuardBlocksMessagingDetoursOnly() {
        assertTrue(AgentLoopPolicy.isSendOrMessageGoal("open WhatsApp and send hello to TestContactQA"))
        assertFalse(AgentLoopPolicy.isSendOrMessageGoal("open WhatsApp and add a new contact"))
        assertTrue(AgentLoopPolicy.isCreateContactOrGroupControl("New contact"))
        assertTrue(AgentLoopPolicy.isCreateContactOrGroupControl("New group"))
        assertFalse(AgentLoopPolicy.isCreateContactOrGroupControl("New chat"))
        assertFalse(AgentLoopPolicy.isCreateContactOrGroupControl("Search"))
    }
}
