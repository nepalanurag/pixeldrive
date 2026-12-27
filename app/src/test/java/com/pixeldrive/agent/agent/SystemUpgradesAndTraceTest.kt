package com.pixeldrive.agent.agent

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.file.Files

class SystemUpgradesAndTraceTest {

    @Test fun actionStateLoopTrackerDetectsNonConvergenceAndResetsOnProgress() {
        val tracker = ActionStateLoopTracker(maxUnchangedRepeats = 2)
        val first = tracker.record("hashA", "scroll:down", screenChanged = false)
        assertEquals(ActionStateLoopTracker.Verdict.RECOVER_HINT, first.verdict)
        assertNotNull(first.hint)

        val second = tracker.record("hashA", "scroll:down", screenChanged = false)
        assertEquals(ActionStateLoopTracker.Verdict.STOP, second.verdict)

        val progress = tracker.record("hashB", "tap:3:Next", screenChanged = true)
        assertEquals(ActionStateLoopTracker.Verdict.OK, progress.verdict)

        // After progress, a new unchanged action starts fresh at RECOVER_HINT.
        val afterReset = tracker.record("hashB", "scroll:down", screenChanged = false)
        assertEquals(ActionStateLoopTracker.Verdict.RECOVER_HINT, afterReset.verdict)
    }

    @Test fun deepLinkRetrieverScopesToPackageAndFusesLexicalAndSemanticViaRrf() {
        val catalog = listOf(
            VerifiedDeepLinkEntry(
                packageName = "com.google.android.apps.maps",
                uriTemplate = "https://maps.google.com/?daddr={dest}&dirflg=w",
                description = "Walking directions to a destination",
                afterFiringNote = "Tap Start once route loads",
                embedding = floatArrayOf(0.9f, 0.1f, 0f),
            ),
            VerifiedDeepLinkEntry(
                packageName = "com.google.android.apps.maps",
                uriTemplate = "geo:0,0?q={query}",
                description = "Search places nearby on map",
                embedding = floatArrayOf(0.2f, 0.9f, 0f),
            ),
            VerifiedDeepLinkEntry(
                packageName = "com.whatsapp",
                uriTemplate = "https://wa.me/{phone}",
                description = "Open chat with phone number",
                embedding = floatArrayOf(0.9f, 0.1f, 0f),
            ),
        )
        val hits = DeepLinkRetriever.retrieve(
            goal = "walking directions to coffee shop",
            catalog = catalog,
            targetPackage = "com.google.android.apps.maps",
            goalEmbedding = floatArrayOf(0.95f, 0.05f, 0f),
            topK = 10,
        )
        assertTrue(hits.isNotEmpty())
        assertTrue(hits[0].uriTemplate.contains("dirflg=w"))
        assertTrue(hits.all { it.packageName == "com.google.android.apps.maps" })
    }

    @Test fun kvPrefixCanonicalizationEmitsSemiStaticContextBeforeVolatileState() {
        val state = PhoneState(
            foregroundPackage = "com.google.android.apps.maps",
            screenTitle = "Lafayette Cafe",
            visibleText = "Open until 5 PM",
            activeContext = "App: Google Maps | Entity: Lafayette Cafe",
            appTip = AppTipsProvider.tipForPackage("com.google.android.apps.maps"),
        )
        val prompt = NpuAgentPrompt.prompt(
            goal = "Show me the menu",
            foregroundPackage = "com.google.android.apps.maps",
            nodes = listOf(PickNode(1, "Menu", "tap")),
            history = emptyList(),
            phoneState = state,
        )
        val goalIdx = prompt.indexOf("Goal: ")
        val ctxIdx = prompt.indexOf("\nActiveContext: ")
        val tipIdx = prompt.indexOf("\nTip: ")
        val appIdx = prompt.indexOf("\nApp: ")
        val elemsIdx = prompt.indexOf("\nElements:")
        assertTrue(goalIdx in 0 until ctxIdx)
        assertTrue(ctxIdx < tipIdx)
        assertTrue(tipIdx < appIdx)
        assertTrue(appIdx < elemsIdx)
    }

    @Test fun appTipsProviderCoversMajorConsumerAppsWithoutBloatingSettings() {
        assertNotNull(AppTipsProvider.tipForPackage("com.twitter.android"))
        assertNotNull(AppTipsProvider.tipForPackage("com.zhiliaoapp.musically"))
        assertNotNull(AppTipsProvider.tipForPackage("com.google.android.gm"))
        assertNotNull(AppTipsProvider.tipForPackage("com.google.android.youtube"))
    }

    @Test fun traceLogWriterSerializesNestedTrainingStepElementsAndRedactsSecrets() {
        val dir = Files.createTempDirectory("pd-train-step-test").toFile()
        try {
            val writer = TraceLogWriter(dir, maxBytes = 32_768L, clock = { 5_000L })
            writer.append(
                "train_step",
                mapOf(
                    "goal" to "open menu",
                    "stepIndex" to 1,
                    "foregroundPkg" to "com.google.android.apps.maps",
                    "visibleText" to "password: superSecret99",
                    "elements" to listOf(
                        mapOf("i" to 1, "label" to "Menu", "kind" to "tap", "bounds" to listOf(10, 20, 100, 80)),
                        mapOf("i" to 2, "label" to "More options", "kind" to "tap", "bounds" to listOf(900, 20, 990, 80)),
                    ),
                    "action" to """{"action":"tap","index":1,"label":"Menu"}""",
                    "ok" to true,
                    "screenChanged" to true,
                ),
            )
            val obj = JSONObject(writer.currentFile.readLines().single())
            assertEquals("train_step", obj.getString("event"))
            assertFalse(obj.getString("visibleText").contains("superSecret99"))
            val elems = obj.getJSONArray("elements")
            assertEquals(2, elems.length())
            assertEquals("Menu", elems.getJSONObject(0).getString("label"))
            assertEquals(10, elems.getJSONObject(0).getJSONArray("bounds").getInt(0))
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test fun directDeepLinkJumpMatchesInstalledAppsAndEncodesQueries() {
        val installed = setOf(
            "com.google.android.youtube",
            "com.twitter.android",
            "com.spotify.music",
            "com.instagram.android",
        )
        val ytSubs = DeepLinkRetriever.matchDirectJump("open my YouTube subscriptions", installed)
        assertNotNull(ytSubs)
        assertEquals("com.google.android.youtube", ytSubs!!.packageName)
        assertEquals("https://www.youtube.com/feed/subscriptions", ytSubs.resolvedUri)

        val ytSearch = DeepLinkRetriever.matchDirectJump("search YouTube for lofi hip hop", installed)
        assertNotNull(ytSearch)
        assertEquals("com.google.android.youtube", ytSearch!!.packageName)
        assertEquals("https://www.youtube.com/results?search_query=lofi+hip+hop", ytSearch.resolvedUri)

        val twNotifs = DeepLinkRetriever.matchDirectJump("check Twitter notifications", installed)
        assertNotNull(twNotifs)
        assertEquals("com.twitter.android", twNotifs!!.packageName)
        assertEquals("https://twitter.com/notifications", twNotifs.resolvedUri)

        val spSearch = DeepLinkRetriever.matchDirectJump("search Spotify for Daft Punk", installed)
        assertNotNull(spSearch)
        assertEquals("com.spotify.music", spSearch!!.packageName)
        assertEquals("spotify:search:Daft%20Punk", spSearch.resolvedUri)
    }

    @Test fun directDeepLinkJumpBlocksRiskyUninstalledAndInAppFeedGoals() {
        val installed = setOf("com.google.android.youtube", "com.twitter.android", "com.whatsapp")
        assertEquals(null, DeepLinkRetriever.matchDirectJump("search Spotify for Daft Punk", installed))
        assertEquals(null, DeepLinkRetriever.matchDirectJump("open Twitter and post hello world", installed))
        assertEquals(null, DeepLinkRetriever.matchDirectJump("open WhatsApp and send hello to TestContactQA", installed))
        assertEquals(null, DeepLinkRetriever.matchDirectJump("open the first post", installed))
        assertEquals(null, DeepLinkRetriever.matchDirectJump("open YouTube", installed))
    }
}

