package com.pixeldrive.agent.agent

import android.provider.Settings
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class PhoneIndexTest {
    private fun index(): PhoneIndex {
        val apps = listOf(
            "Clock" to "com.google.android.deskclock",
            "Google Photos" to "com.google.android.apps.photos",
            "Google Maps" to "com.google.android.apps.maps",
            "WhatsApp" to "com.whatsapp",
            "Instagram" to "com.instagram.android",
            "Spotify" to "com.spotify.music",
            "Pixel Camera" to "com.google.android.GoogleCamera",
            "X" to "com.twitter.android",
            "Settings" to "com.android.settings",
        ).map { (label, pkg) ->
            PhoneApp(label, pkg, aliases = PhoneIndex.commonAliases(label, pkg))
        }
        return PhoneIndex(apps, PhoneIndex.defaultSettings())
    }

    @Test fun commonAliasesComeFromLabelAndPackageWithoutAppTable() {
        val clock = PhoneIndex.commonAliases("Clock", "com.google.android.deskclock")
        assertTrue("clock" in clock)
        assertTrue("alarm" in clock)
        assertTrue("timer" in clock)
        val photos = PhoneIndex.commonAliases("Google Photos", "com.google.android.apps.photos")
        assertTrue("photos" in photos)
        assertTrue("gallery" in photos)
        assertTrue("google photos" in photos)
        val camera = PhoneIndex.commonAliases("Pixel Camera", "com.google.android.GoogleCamera")
        assertTrue("camera" in camera)
        val messages = PhoneIndex.commonAliases("Messages", "com.google.android.apps.messaging")
        assertTrue("sms" in messages)
    }

    @Test fun resolveAppIsExactOrHighConfidenceFuzzyOnlyAndNeverEmbeds() {
        val idx = index()
        idx.resolveApp("Clock")?.let {
            assertEquals("Clock", it.app.label)
            assertEquals(AppMatchKind.EXACT, it.kind)
        } ?: error("exact label failed")
        assertEquals("Google Photos", idx.resolveApp("photos")?.app?.label)
        assertEquals(AppMatchKind.EXACT, idx.resolveApp("photos")?.kind)
        assertEquals("Instagram", idx.resolveApp("insta")?.app?.label)
        assertEquals(AppMatchKind.EXACT, idx.resolveApp("insta")?.kind)
        assertEquals("WhatsApp", idx.resolveApp("whats app")?.app?.label)

        // Exact literal names/aliases resolve immediately for camera, WhatsApp, X and Settings.
        assertEquals("Pixel Camera", idx.resolveApp("camera")?.app?.label)
        assertEquals(AppMatchKind.EXACT, idx.resolveApp("camera")?.kind)
        assertEquals("WhatsApp", idx.resolveApp("WhatsApp")?.app?.label)
        assertEquals(AppMatchKind.EXACT, idx.resolveApp("WhatsApp")?.kind)
        assertEquals("X", idx.resolveApp("X")?.app?.label)
        assertEquals(AppMatchKind.EXACT, idx.resolveApp("X")?.kind)
        assertEquals("Settings", idx.resolveApp("Settings")?.app?.label)
        assertEquals(AppMatchKind.EXACT, idx.resolveApp("Settings")?.kind)

        // High-confidence fuzzy typo and prefix matches.
        val typo = idx.resolveApp("whatsap")
        assertNotNull(typo)
        assertEquals("WhatsApp", typo!!.app.label)
        assertEquals(AppMatchKind.FUZZY, typo.kind)
        assertTrue(typo.score >= 0.80f)
        val prefix = idx.resolveApp("spot")
        assertNotNull(prefix)
        assertEquals("Spotify", prefix!!.app.label)
        assertEquals(AppMatchKind.FUZZY, prefix.kind)
        assertTrue(prefix.score >= 0.80f)
        val clockTypo = idx.resolveApp("clok")
        assertNotNull(clockTypo)
        assertEquals("Clock", clockTypo!!.app.label)
        assertEquals(AppMatchKind.FUZZY, clockTypo.kind)
        assertTrue(clockTypo.score >= 0.80f)
        assertNull("unrelated words must not resolve", idx.resolveApp("modes"))

        // Loose semantic matching is gone: unrelated phrases return null without embedding.
        var embedCalls = 0
        val countingEmbedder: (String) -> FloatArray = { text ->
            embedCalls++
            val t = text.lowercase()
            when {
                listOf("memory", "memories", "photo", "picture", "gallery", "image", "video").any { t.contains(it) } ->
                    floatArrayOf(1f, 0f, 0f)
                else -> floatArrayOf(0f, 0f, 1f)
            }
        }
        assertNull("that video must not resolve to Photos/Discover", idx.resolveApp("that video", embedder = countingEmbedder))
        assertNull("memories must not resolve semantically", idx.resolveApp("memories", embedder = countingEmbedder))
        assertEquals("resolveApp must never call the embedder", 0, embedCalls)

        // Denied packages are never returned, even for exact or fuzzy names.
        assertNull(idx.resolveApp("Instagram") { it == "com.instagram.android" })
        assertNull(idx.resolveApp("insta") { it == "com.instagram.android" })
        assertNull(idx.resolveApp("spot") { it == "com.spotify.music" })
        assertNull(idx.resolveApp("camera") { it == "com.google.android.GoogleCamera" })
    }

    @Test fun indexIncludesStandardSettingsDestinations() {
        val idx = index()
        assertEquals(Settings.ACTION_WIFI_SETTINGS, idx.settingsFor(SettingsPage.WIFI)?.action)
        assertEquals(Settings.ACTION_BLUETOOTH_SETTINGS, idx.settingsFor(SettingsPage.BLUETOOTH)?.action)
        assertEquals(Settings.ACTION_BATTERY_SAVER_SETTINGS, idx.settingsFor(SettingsPage.BATTERY_SAVER)?.action)
        assertEquals(Settings.ACTION_DEVICE_INFO_SETTINGS, idx.settingsFor(SettingsPage.ABOUT_PHONE)?.action)
        assertEquals(Settings.ACTION_ACCESSIBILITY_SETTINGS, idx.settingsFor(SettingsPage.ACCESSIBILITY)?.action)
        assertEquals(Settings.ACTION_LOCATION_SOURCE_SETTINGS, idx.settingsFor(SettingsPage.LOCATION)?.action)
        assertNotNull(idx.settingsDestinations)
        assertTrue(idx.settingsDestinations.size >= 12)
    }

    @Test fun viewIdTailBecomesHumanReadableLabel() {
        assertEquals("shutter button", AccessibilityLabels.humanizeViewId("com.google.android.GoogleCamera:id/shutter_button"))
        assertEquals("camera switch button", AccessibilityLabels.humanizeViewId("com.foo:id/cameraSwitchButton"))
        assertEquals("send button", AccessibilityLabels.humanizeViewId("com.foo:id/send-button"))
        assertNull(AccessibilityLabels.humanizeViewId(null))
        assertNull(AccessibilityLabels.humanizeViewId(""))
        assertNull(AccessibilityLabels.humanizeViewId("com.foo:id/123"))
        assertNull(AccessibilityLabels.humanizeViewId("com.foo:id/icon"))
        assertNull(AccessibilityLabels.humanizeViewId("com.foo:id/button"))
    }

    @Test fun exactVisibleRowWinsOverSemanticAppMatch() {
        assertTrue(PhoneIndex.isExactVisibleRow("open Modes", "Modes"))
        assertTrue(PhoneIndex.isExactVisibleRow("the modes", "Modes"))
        assertFalse(PhoneIndex.isExactVisibleRow("open Modes", "Mobile network"))
        assertFalse(PhoneIndex.isExactVisibleRow("memories", null))
    }

    private class FakePhoneIndexSource : PhoneIndexSource {
        val launcher = mutableListOf<LauncherAppEntry>()
        val deepLinks = mutableMapOf<String, List<ResolvedDeepLinkActivity>>()

        override fun launcherApps(): List<LauncherAppEntry> = launcher.toList()

        override fun applicationLabel(packageName: String): String =
            launcher.firstOrNull { it.packageName == packageName }?.label.orEmpty()

        override fun resolveDeepLink(queryUri: String, category: String): List<ResolvedDeepLinkActivity> =
            deepLinks["$queryUri|$category"].orEmpty()
    }

    @Test fun refreshPathSwapsLiveIndexAndResolvesNewDeepLink() {
        val source = FakePhoneIndexSource()
        source.launcher += LauncherAppEntry("com.example.newbank", "com.example.newbank.Main", "NewBank")
        source.deepLinks["newbank://open|${DeepLinkDiscoveryRules.CATEGORY_BROWSABLE}"] = listOf(
            ResolvedDeepLinkActivity(
                "com.example.newbank",
                "com.example.newbank.Main",
                RawDeepLinkFilter(schemes = listOf("newbank")),
            ),
        )
        PhoneIndex.clearCacheForTest()
        try {
            val first = PhoneIndex.refresh(source)
            assertEquals(first, PhoneIndex.cachedForTest())
            assertEquals(listOf("newbank"), first.deepLinkSchemesFor("com.example.newbank"))
            assertEquals("com.example.newbank", first.resolveDeepLink("newbank://account/123")?.packageName)

            // A later package change adds a host-specific app link; refresh swaps it in.
            source.deepLinks["https://www.newbank.com|${DeepLinkDiscoveryRules.CATEGORY_DEFAULT}"] = listOf(
                ResolvedDeepLinkActivity(
                    "com.example.newbank",
                    "com.example.newbank.Main",
                    RawDeepLinkFilter(
                        schemes = listOf("https"),
                        authorities = listOf(RawDeepLinkAuthority("www.newbank.com")),
                    ),
                ),
            )
            val second = PhoneIndex.refresh(source)
            assertEquals(second, PhoneIndex.cachedForTest())
            assertEquals(listOf("https", "newbank"), second.deepLinkSchemesFor("com.example.newbank"))
            assertEquals(
                "www.newbank.com",
                second.resolveDeepLink("https://www.newbank.com/pay")?.pattern?.host,
            )
        } finally {
            PhoneIndex.clearCacheForTest()
        }
    }

    @Test fun deepLinkFilterRulesParseSchemesHostsAndFallbacks() {
        assertEquals(
            listOf(DeepLinkDiscoveryRules.CATEGORY_BROWSABLE, DeepLinkDiscoveryRules.CATEGORY_DEFAULT),
            DeepLinkDiscoveryRules.CATEGORY_VARIANTS,
        )
        val parsed = DeepLinkDiscoveryRules.parseFilter(
            RawDeepLinkFilter(
                schemes = listOf(" HTTPS ", "https", "instagram", ""),
                authorities = listOf(
                    RawDeepLinkAuthority("www.instagram.com"),
                    RawDeepLinkAuthority(".instagram.com"),
                    RawDeepLinkAuthority("*.instagram.com"),
                    RawDeepLinkAuthority("  "),
                ),
            ),
            fallbackScheme = "https",
            fallbackHost = "fallback.example",
        )
        assertEquals(listOf("https", "instagram"), parsed.map { it.scheme }.distinct())
        assertEquals(listOf("www.instagram.com", "*.instagram.com"), parsed.map { it.host }.distinct())

        assertEquals(
            listOf(DeepLinkFilterMatch("myapp", "host.example")),
            DeepLinkDiscoveryRules.parseFilter(null, "myapp", "host.example"),
        )
        assertEquals(
            listOf(DeepLinkFilterMatch("myapp", null)),
            DeepLinkDiscoveryRules.parseFilter(
                RawDeepLinkFilter(schemes = listOf("myapp")),
                fallbackScheme = "https",
                fallbackHost = "fallback.example",
            ),
        )
        assertEquals(
            listOf(DeepLinkFilterMatch("https", null)),
            DeepLinkDiscoveryRules.parseFilter(
                RawDeepLinkFilter(schemes = emptyList()),
                fallbackScheme = "https",
                fallbackHost = "fallback.example",
            ),
        )
    }

    @Test fun deepLinkQueryRulesGenerateCandidatesAndDeduplicate() {
        val newBank = PhoneApp("NewBank", "com.example.newbank")
        val instagram = PhoneApp("Instagram", "com.instagram.android")
        assertTrue("newbank" in DeepLinkDiscoveryRules.candidateSchemes(newBank))
        assertTrue("newbank.com" in DeepLinkDiscoveryRules.candidateHosts(newBank))
        assertTrue("www.newbank.com" in DeepLinkDiscoveryRules.candidateHosts(newBank))
        val uris = DeepLinkDiscoveryRules.queryUris(listOf(newBank, instagram, newBank))
        assertEquals(uris.size, uris.distinct().size)
        assertTrue("https://open" in uris)
        assertTrue("whatsapp://send" in uris)
        assertTrue("newbank://open" in uris)
        assertTrue("https://newbank.com" in uris)
        assertTrue("https://www.newbank.com" in uris)
        assertTrue("instagram://open" in uris)
        assertTrue("https://www.instagram.com" in uris)
        assertTrue("https://www.tiktok.com" in uris)
    }

    @Test fun deepLinksResolveBySchemeHostAndWildcard() {
        val apps = listOf(
            PhoneApp(
                "Instagram",
                "com.instagram.android",
                deepLinks = listOf(
                    DeepLinkPattern("instagram", null, "com.instagram.android.MainActivity"),
                    DeepLinkPattern("https", "www.instagram.com", "com.instagram.android.MainActivity"),
                    DeepLinkPattern("https", "*.instagram.com", "com.instagram.android.MainActivity"),
                ),
            ),
            PhoneApp(
                "WhatsApp",
                "com.whatsapp",
                deepLinks = listOf(DeepLinkPattern("whatsapp", null, "com.whatsapp.Main")),
            ),
            PhoneApp(
                "Maps",
                "com.google.android.apps.maps",
                deepLinks = listOf(
                    DeepLinkPattern("geo", null, "com.google.android.apps.maps.MapsActivity"),
                    DeepLinkPattern("https", "maps.google.com", "com.google.android.apps.maps.MapsActivity"),
                ),
            ),
        )
        val idx = PhoneIndex(apps, PhoneIndex.defaultSettings())

        assertEquals(listOf("https", "instagram"), idx.deepLinkSchemesFor("com.instagram.android"))
        assertTrue(idx.deepLinkSchemesFor("com.unknown").isEmpty())

        val instagram = idx.resolveDeepLink("instagram://story/123")
        assertNotNull(instagram)
        assertEquals("com.instagram.android", instagram!!.packageName)
        assertEquals("instagram", instagram.pattern.scheme)
        assertNull(instagram.pattern.host)
        assertEquals("com.instagram.android.MainActivity", instagram.activityName)

        // Exact host wins over the wildcard host.
        val exact = idx.resolveDeepLink("https://www.instagram.com/reel/abc")
        assertNotNull(exact)
        assertEquals("com.instagram.android", exact!!.packageName)
        assertEquals("www.instagram.com", exact.pattern.host)
        assertEquals(
            "com.instagram.android",
            idx.resolveDeepLink("https://www.instagram.com/reel/abc", "com.instagram.android")?.packageName,
        )
        assertNull(idx.resolveDeepLink("https://www.instagram.com/reel/abc", "com.whatsapp"))

        val wildcard = idx.resolveDeepLink("https://reels.instagram.com/abc")
        assertNotNull(wildcard)
        assertEquals("com.instagram.android", wildcard!!.packageName)
        assertEquals("*.instagram.com", wildcard.pattern.host)

        val whatsapp = idx.resolveDeepLink("whatsapp://send?phone=12345")
        assertNotNull(whatsapp)
        assertEquals("com.whatsapp", whatsapp!!.packageName)

        val maps = idx.resolveDeepLink("geo:0,0?q=central%20station")
        assertNotNull(maps)
        assertEquals("com.google.android.apps.maps", maps!!.packageName)

        assertNull(idx.resolveDeepLink("https://example.com/no-handler"))
        assertNull(idx.resolveDeepLink("unknown://foo"))
        assertNull(idx.resolveDeepLink("not a uri"))
    }

    @Test fun firstAndNextNavigationHelpersExcludeChrome() {
        val nodes = listOf(
            PickNode(1, "Back", "tap", bounds = NormalizedRect(0, 0, 100, 100)),
            PickNode(2, "Search", "edit", bounds = NormalizedRect(100, 0, 900, 100)),
            PickNode(3, "Central Station", "tap", bounds = NormalizedRect(50, 360, 950, 430)),
            PickNode(4, "Airport", "tap", bounds = NormalizedRect(50, 450, 950, 520)),
            PickNode(5, "Wi-Fi", "switch", bounds = NormalizedRect(50, 100, 300, 140)),
        )
        assertEquals(3, ListNavigation.pickFirst(nodes)?.index)
        assertTrue(ListNavigation.isNextControlLabel("Next"))
        assertTrue(ListNavigation.isNextControlLabel("Next photo"))
        assertFalse(ListNavigation.isNextControlLabel("Next alarm"))
        assertFalse(ListNavigation.isNextControlLabel("Back"))
        assertTrue(ListNavigation.isChromeLabel("More options"))
        assertFalse(ListNavigation.isChromeLabel("Central Station"))
        assertTrue(ListNavigation.isNextControlLabel("next button"))
        val rows = listOf(
            PickNode(1, "Central Station", "tap", bounds = NormalizedRect(50, 120, 950, 190)),
            PickNode(2, "Airport", "tap", bounds = NormalizedRect(50, 220, 950, 290)),
            PickNode(3, "Museum", "tap", bounds = NormalizedRect(50, 320, 950, 390)),
            PickNode(4, "Park", "tap", bounds = NormalizedRect(50, 420, 950, 490)),
        )
        assertEquals(ListNavigation.NextGesture.VERTICAL_FORWARD, ListNavigation.nextGesture(rows))
        val viewer = listOf(
            PickNode(1, "Back", "tap", bounds = NormalizedRect(0, 0, 100, 100)),
            PickNode(2, "Share", "tap", bounds = NormalizedRect(800, 0, 900, 100)),
            PickNode(3, "Holiday photo", "tap", bounds = NormalizedRect(100, 150, 900, 850)),
        )
        assertEquals(ListNavigation.NextGesture.HORIZONTAL_FORWARD, ListNavigation.nextGesture(viewer))
        assertTrue(ListNavigation.isPrevControlLabel("Previous"))
        assertTrue(ListNavigation.isPrevControlLabel("Previous photo"))
        assertFalse(ListNavigation.isPrevControlLabel("Back"))
        assertEquals(ListNavigation.NextGesture.VERTICAL_FORWARD, ListNavigation.nextGesture(viewer, verticalFeed = true))
    }

    @Test fun pickFirstExcludesTwitterAndPhotosChromeAndBands() {
        val twitterNodes = listOf(
            PickNode(1, "Show navigation drawer", "tap", bounds = NormalizedRect(10, 40, 120, 110)),
            PickNode(2, "For you", "tap", bounds = NormalizedRect(150, 120, 480, 165)),
            PickNode(3, "Following", "tap", bounds = NormalizedRect(500, 120, 850, 165)),
            PickNode(4, "X", "tap", bounds = NormalizedRect(420, 190, 580, 250)),
            PickNode(5, "New posts", "tap", bounds = NormalizedRect(360, 200, 640, 270)),
            PickNode(6, "Post options", "tap", bounds = NormalizedRect(892, 186, 1000, 238)),
            PickNode(7, "Wong Updates", "tap", bounds = NormalizedRect(20, 203, 137, 255)),
            PickNode(8, "Image", "tap", bounds = NormalizedRect(155, 416, 546, 676)),
            PickNode(9, "Post", "tap", bounds = NormalizedRect(830, 790, 960, 860)),
            PickNode(10, "Notifications tab", "tap", bounds = NormalizedRect(600, 910, 800, 980)),
        )
        assertEquals(7, ListNavigation.pickFirst(twitterNodes, allowMedia = false)?.index)
        assertEquals(8, ListNavigation.pickFirst(twitterNodes, allowMedia = true)?.index)

        val photosNodes = listOf(
            PickNode(1, "Creations, new content", "tap", bounds = NormalizedRect(520, 50, 740, 110)),
            PickNode(2, "Creations", "tap", bounds = NormalizedRect(520, 50, 740, 110)),
            PickNode(3, "Signed in as Test User test@example.com", "tap", bounds = NormalizedRect(860, 50, 970, 110)),
            PickNode(4, "2,295 photos backed up", "tap", bounds = NormalizedRect(39, 179, 961, 257)),
            PickNode(5, "RAW photo taken on Dec 20, 2026 10:31 PM", "tap", bounds = NormalizedRect(0, 605, 331, 752)),
            PickNode(6, "Collections", "tap", bounds = NormalizedRect(400, 910, 620, 980)),
            PickNode(7, "Photos", "tap", bounds = NormalizedRect(80, 910, 300, 980)),
        )
        assertEquals(5, ListNavigation.pickFirst(photosNodes)?.index)

        val photosWithFeatured = listOf(
            PickNode(1, "Featured", "tap", bounds = NormalizedRect(20, 260, 480, 560)),
            PickNode(2, "Selfies, 2023", "tap", bounds = NormalizedRect(20, 260, 480, 560)),
            PickNode(3, "Memories from 2 years ago", "tap", bounds = NormalizedRect(500, 260, 960, 560)),
            PickNode(4, "Photo taken on Dec 22, 2026", "tap", bounds = NormalizedRect(0, 605, 331, 752)),
        )
        assertEquals(4, ListNavigation.pickFirst(photosWithFeatured)?.index)

        val twitterWithAd = listOf(
            PickNode(1, "Grok Build works where you work", "tap", context = "@grok Ad Build your AI software factory", bounds = NormalizedRect(20, 260, 980, 560)),
            PickNode(2, "Promoted post about cloud tools", "tap", bounds = NormalizedRect(20, 580, 980, 720)),
            PickNode(3, "Sponsored", "tap", bounds = NormalizedRect(20, 730, 980, 770)),
            PickNode(4, "Just shipped our open-source local model benchmark!", "tap", context = "@dev_handle", bounds = NormalizedRect(20, 780, 980, 900)),
        )
        assertEquals(4, ListNavigation.pickFirst(twitterWithAd)?.index)
        assertTrue(ListNavigation.isAdOrPromoted("Sponsored post"))
        assertTrue(ListNavigation.isAdOrPromoted("Grok Build", "@grok Ad Build your AI software factory"))
        assertFalse(ListNavigation.isAdOrPromoted("Adding a dark theme toggle", "@androiddev"))
    }

    @Test fun twitterRebrandAliasAndPackageTokenFallbackResolveInstantly() {
        val index = PhoneIndex.build(object : PhoneIndexSource {
            override fun launcherApps() = listOf(
                LauncherAppEntry("com.twitter.android", "com.twitter.android.MainActivity", "X"),
                LauncherAppEntry("com.zhiliaoapp.musically", "com.ss.android.ugc.aweme.splash.SplashActivity", "TikTok"),
            )
            override fun applicationLabel(packageName: String) = when (packageName) {
                "com.twitter.android" -> "X"
                "com.zhiliaoapp.musically" -> "TikTok"
                else -> ""
            }
            override fun resolveDeepLink(queryUri: String, category: String) = emptyList<ResolvedDeepLinkActivity>()
        })
        assertEquals("com.twitter.android", index.resolveApp("twitter")?.app?.packageName)
        assertEquals("com.twitter.android", index.resolveApp("x")?.app?.packageName)
        assertEquals("com.zhiliaoapp.musically", index.resolveApp("tiktok")?.app?.packageName)
    }
}
