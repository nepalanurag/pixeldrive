package com.pixeldrive.agent.agent

import com.pixeldrive.agent.agent.skill.NormalizedRect
import com.pixeldrive.agent.agent.skill.UiNode
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/** Hardening unit tests for AgentActionParser, index-based router/vision parsing, and CommandParser. */
class ParserHardeningTest {

    // ---- AgentActionParser: malformed, truncated, fenced, prose, escapes ----

    @Test fun actionParserRejectsEmptyWhitespaceAndTruncatedJson() {
        assertNull(AgentActionParser.parse(""))
        assertNull(AgentActionParser.parse("   \t\n  "))
        assertNull(AgentActionParser.parse("{"))
        assertNull(AgentActionParser.parse("""{"action":"tap","x":500"""))
        assertNull(AgentActionParser.parse("""{"action":"type","text":"unterminated"""))
        assertNull(AgentActionParser.parse("""["tap", 1, 2]"""))
        assertNull(AgentActionParser.parse("not json at all"))
        assertNull(AgentActionParser.parse("""<think>{"action":"tap","x":1,"y":2}</think>   """))
        assertNull(AgentActionParser.parse("""<tool_call>{"action":"tap","x":1</tool_call>"""))
    }

    @Test fun actionParserHandlesCodeFencesTrailingProseAndMultipleObjects() {
        assertEquals(
            AgentAction.Scroll("down"),
            AgentActionParser.parse("```json\n{\"action\":\"scroll\",\"direction\":\"down\"}\n```"),
        )
        assertEquals(
            AgentAction.Done,
            AgentActionParser.parse("```\n{\"action\":\"done\"}\n```"),
        )
        assertEquals(
            AgentAction.Tap(100, 200),
            AgentActionParser.parse(
                "Here is the action: {\"action\":\"tap\",\"x\":100,\"y\":200} then maybe {\"action\":\"done\"}",
            ),
        )
        assertEquals(
            AgentAction.Tap(500, 300),
            AgentActionParser.parse("""{"action":"tap","x":500,"y":300}}"""),
        )
        assertEquals(
            AgentAction.Done,
            AgentActionParser.parse("""[{"action":"done"}]"""),
        )
        assertEquals(
            AgentAction.Tap(123, 456),
            AgentActionParser.parse(
                """<think>decoy {broken json</think>{"action":"tap","x":123,"y":456} done!""",
            ),
        )
    }

    @Test fun actionParserHandlesBracesAndEscapesInsideStringsAndRejectsInvalidEscapes() {
        assertEquals(
            AgentAction.TypeText("hello {world} }"),
            AgentActionParser.parse("""{"action":"type","text":"hello {world} }"}"""),
        )
        assertEquals(
            AgentAction.TypeText("say \"hi } there\""),
            AgentActionParser.parse("""{"action":"type","text":"say \"hi } there\""}"""),
        )
        assertEquals(
            AgentAction.TypeText("c:\\path\\"),
            AgentActionParser.parse("""{"action":"type","text":"c:\\path\\"}"""),
        )
        assertNull(AgentActionParser.parse("""{"action":"type","text":"bad\qescape"}"""))
        assertNull(AgentActionParser.parse("""{"action":"type","text":"bad\u12"}"""))
        assertNull(AgentActionParser.extractJsonObject("""{"text":"unterminated { brace"""))
        assertEquals(
            """{"a":"}"}""",
            AgentActionParser.extractJsonObject("""prefix {"a":"}"} trailing {}"""),
        )
    }

    @Test fun actionParserHandlesToolCallsAndExtractsSummary() {
        assertEquals(
            AgentAction.Key("back"),
            AgentActionParser.parse("""<tool_call>{"action_type":"navigate_back"}</tool_call>"""),
        )
        assertEquals(
            AgentAction.Key("home"),
            AgentActionParser.parse("""<tool_call>{"action_type":"navigate_home"}</tool_call>"""),
        )
        assertEquals(
            AgentAction.Tap(400, 600),
            AgentActionParser.parse("""<tool_call>{"action_type":"click","coordinate":[400,600]}</tool_call>"""),
        )
        assertEquals(
            AgentAction.Tap(100, 201),
            AgentActionParser.parse("""{"action_type":"click","coordinate":[100.4,200.6]}"""),
        )
        assertEquals(
            AgentAction.Key("back"),
            AgentActionParser.parse("""{"action_type":"navigate_back","action":"done"}"""),
        )
        assertEquals(
            "Opening Wi-Fi settings.",
            AgentActionParser.extractSummary("<SUMMARY>  Opening\n  Wi-Fi   settings. </SUMMARY>"),
        )
        assertEquals("", AgentActionParser.extractSummary("no summary tag here"))
    }

    // ---- AgentActionParser: unknown keys, wrong types, bounds, limits, fallbacks ----

    @Test fun actionParserIgnoresUnknownKeysAndChecksTypes() {
        assertEquals(
            AgentAction.Tap(500, 300),
            AgentActionParser.parse("""{"action":"tap","x":500,"y":300,"unknown":true,"extra":"ignored"}"""),
        )
        assertEquals(
            AgentAction.Tap(500, 300),
            AgentActionParser.parse("""{"action":"tap","x":500,"y":300,}"""),
        )
        assertNull(AgentActionParser.parse("""{"action":"unknown_op"}"""))
        assertNull(AgentActionParser.parse("""{"action_type":"unknown_op"}"""))

        // Non-numeric / boolean / null coordinates fail validation.
        assertNull(AgentActionParser.parse("""{"action":"tap","x":"abc","y":300}"""))
        assertNull(AgentActionParser.parse("""{"action":"tap","x":true,"y":300}"""))
        assertNull(AgentActionParser.parse("""{"action":"tap","x":null,"y":300}"""))
        // org.json coerces numeric strings via optInt.
        assertEquals(
            AgentAction.Tap(500, 300),
            AgentActionParser.parse("""{"action":"tap","x":"500","y":"300"}"""),
        )

        // Official coordinate array type/length checks.
        assertNull(AgentActionParser.parse("""{"action_type":"click","coordinate":[100]}"""))
        assertNull(AgentActionParser.parse("""{"action_type":"click","coordinate":[null,200]}"""))
        assertNull(AgentActionParser.parse("""{"action_type":"click","coordinate":["x",200]}"""))
        assertNull(AgentActionParser.parse("""{"action_type":"click","coordinate":[true,200]}"""))

        // Empty / null / whitespace-only strings and bad enum values.
        assertNull(AgentActionParser.parse("""{"action":"type","text":""}"""))
        assertNull(AgentActionParser.parse("""{"action":"type","text":null}"""))
        assertNull(AgentActionParser.parse("""{"action":"answer","text":"   "}"""))
        assertNull(AgentActionParser.parse("""{"action":"open_app","app":"   "}"""))
        assertNull(AgentActionParser.parse("""{"action":"scroll","direction":"diagonal"}"""))
        assertNull(AgentActionParser.parse("""{"action":"scroll","direction":123}"""))
        assertNull(AgentActionParser.parse("""{"action":"key","key":"volume_up"}"""))
    }

    @Test fun actionParserEnforcesCoordinateBoundsClampsAndLengthCaps() {
        assertEquals(AgentAction.Tap(0, 1000), AgentActionParser.parse("""{"action":"tap","x":0,"y":1000}"""))
        assertNull(AgentActionParser.parse("""{"action":"tap","x":-1,"y":0}"""))
        assertNull(AgentActionParser.parse("""{"action":"tap","x":1001,"y":0}"""))

        assertEquals(
            AgentAction.Scroll("up"),
            AgentActionParser.parse("""{"action":"scroll","direction":"up"}"""),
        )
        assertEquals(
            AgentAction.Swipe(100, 800, 100, 200, 240),
            AgentActionParser.parse("""{"action":"scroll","direction":"up","from_x":100,"from_y":800,"to_x":100,"to_y":200}"""),
        )
        assertEquals(
            AgentAction.Swipe(0, 500, 1000, 500, 40),
            AgentActionParser.parse("""{"action":"swipe","from_x":0,"from_y":500,"to_x":1000,"to_y":500,"duration_ms":5}"""),
        )
        assertEquals(
            AgentAction.Swipe(0, 500, 1000, 500, 2000),
            AgentActionParser.parse("""{"action_type":"drag","start_coordinate":[0,500],"end_coordinate":[1000,500],"duration_ms":9999}"""),
        )
        assertEquals(AgentAction.Wait(0), AgentActionParser.parse("""{"action":"wait","ms":-100}"""))
        assertEquals(AgentAction.Wait(5000), AgentActionParser.parse("""{"action":"wait","ms":99999}"""))
        assertEquals(AgentAction.Wait(3000), AgentActionParser.parse("""{"action_type":"wait","ms":99999}"""))

        val maxType = "x".repeat(4096)
        assertEquals(AgentAction.TypeText(maxType), AgentActionParser.parse("""{"action":"type","text":"$maxType"}"""))
        assertNull(AgentActionParser.parse("""{"action":"type","text":"${"x".repeat(4097)}"}"""))

        val maxAnswer = "a".repeat(8192)
        assertEquals(AgentAction.Answer(maxAnswer), AgentActionParser.parse("""{"action":"answer","text":"$maxAnswer"}"""))
        assertNull(AgentActionParser.parse("""{"action":"answer","text":"${"a".repeat(8193)}"}"""))

        val maxApp = "A".repeat(64)
        assertEquals(AgentAction.OpenApp(maxApp), AgentActionParser.parse("""{"action":"open_app","app":"$maxApp"}"""))
        assertNull(AgentActionParser.parse("""{"action":"open_app","app":"${"A".repeat(65)}"}"""))

        assertEquals(AgentAction.AskUser("Confirm?"), AgentActionParser.parse("""{"action":"ask","text":"   "}"""))
        assertEquals(
            AgentAction.AskUser("q".repeat(200)),
            AgentActionParser.parse("""{"action":"ask","text":"${"q".repeat(250)}"}"""),
        )
        assertEquals(
            AgentAction.Guide("Here", null, null),
            AgentActionParser.parse("""{"action":"guide","x":-5,"y":1001}"""),
        )
        assertEquals(
            AgentAction.Guide("L".repeat(24), 50, 60),
            AgentActionParser.parse("""{"action":"guide","label":"${"L".repeat(40)}","x":50,"y":60}"""),
        )
    }

    @Test fun actionParserHardensAppFunctionAndFallbackSyntax() {
        assertNull(AgentActionParser.parse("""{"action":"app_function","package":"com.chase.sig.android","function":"pay"}"""))
        assertNull(AgentActionParser.parse("""{"action":"app_function","package":"com.example.app","function":""}"""))
        assertNull(AgentActionParser.parse("""{"action":"app_function","package":"","function":"run"}"""))

        val tooManyArgs = JSONObject()
            .put("action", "app_function")
            .put("package", "com.example.app")
            .put("function", "do_work")
            .put("args", JSONObject().apply {
                for (i in 1..20) put("k$i", "v$i")
            })
        val parsedFn = AgentActionParser.parse(tooManyArgs.toString()) as AgentAction.AppFunction
        assertEquals(16, parsedFn.params.size)

        val longParam = JSONObject()
            .put("action", "app_function")
            .put("package", "com.example.app")
            .put("function", "long_arg")
            .put("params", JSONObject().put("k".repeat(80), "v".repeat(600)))
        val parsedLong = AgentActionParser.parse(longParam.toString()) as AgentAction.AppFunction
        assertEquals("k".repeat(64), parsedLong.params.keys.single())
        assertEquals("v".repeat(512), parsedLong.params.values.single())

        assertEquals(AgentAction.Tap(0, 1000), AgentActionParser.parse("tap(0, 1000)"))
        assertEquals(AgentAction.DoubleTap(10, 20), AgentActionParser.parse("double_tap(10, 20)"))
        assertEquals(AgentAction.LongPress(30, 40), AgentActionParser.parse("long_press(30, 40)"))
        assertEquals(AgentAction.Swipe(1, 2, 3, 4), AgentActionParser.parse("swipe(1, 2, 3, 4)"))
        assertNull(AgentActionParser.parse("tap(-1, 20)"))
        assertNull(AgentActionParser.parse("tap(1001, 20)"))
        assertNull(AgentActionParser.parse("tap(a, b)"))
        assertNull(AgentActionParser.parse("tap(100)"))
        assertNull(AgentActionParser.parse("guide(10, 20)"))
        assertEquals(AgentAction.Done, AgentActionParser.parse("`DONE`"))
        assertEquals(AgentAction.Done, AgentActionParser.parse("finish"))
        assertEquals(AgentAction.Done, AgentActionParser.parse("stop"))
        assertNull(AgentActionParser.parse("maybe"))
    }

    // ---- Element indices: NpuAgentPrompt & LiteRtVisionEngine.normalizeExtraction ----

    @Test fun routerPromptParserHardensIndicesMalformedJsonAndNotes() {
        assertEquals(RouterPick.Look, NpuAgentPrompt.parse(null))
        assertEquals(RouterPick.Look, NpuAgentPrompt.parse(""))
        assertEquals(RouterPick.Look, NpuAgentPrompt.parse("   \n  "))
        assertEquals(RouterPick.Invalid("malformed JSON"), NpuAgentPrompt.parse("""{"action":"tap","index":1"""))
        assertEquals(
            RouterPick.Invalid("malformed JSON"),
            NpuAgentPrompt.parse("""{"action":"type","text":"bad\q"}"""),
        )
        // org.json JSONObject stops at the first balanced object, ignoring trailing prose/objects.
        assertEquals(
            RouterPick.Tap(4, "Next"),
            NpuAgentPrompt.parse("""{"action":"tap","index":4,"label":"Next"} trailing {"action":"done"}"""),
        )

        // Valid boundary indices (1..80).
        assertEquals(RouterPick.Tap(1, null), NpuAgentPrompt.parse("""{"action":"tap","index":1}"""))
        assertEquals(RouterPick.Tap(80, null), NpuAgentPrompt.parse("""{"action":"tap","index":80}"""))

        // Out-of-bounds, negative, zero, and non-numeric indices without a label are rejected.
        for (bad in listOf("0", "-3", "81", "999", "\"abc\"", "null")) {
            assertTrue(
                "Expected Invalid for index=$bad",
                NpuAgentPrompt.parse("""{"action":"tap","index":$bad}""") is RouterPick.Invalid,
            )
        }
        // Label fallback works when index is invalid/non-numeric.
        assertEquals(RouterPick.Tap(-1, "Send"), NpuAgentPrompt.parse("""{"action":"tap","index":-1,"label":"Send"}"""))
        assertEquals(RouterPick.Tap(-1, "Send"), NpuAgentPrompt.parse("""{"action":"tap","index":"abc","label":"Send"}"""))

        // Invalid type index degrades to null index when text is present; blank text is Invalid.
        for (bad in listOf("0", "-5", "81", "\"foo\"")) {
            assertEquals(
                RouterPick.Type(null, "hello", false),
                NpuAgentPrompt.parse("""{"action":"type","index":$bad,"text":"hello"}"""),
            )
        }
        assertEquals(RouterPick.Type(3, "hello", true), NpuAgentPrompt.parse("""{"action":"type","index":3,"text":"hello","submit":true}"""))
        assertEquals(RouterPick.Invalid("type needs text"), NpuAgentPrompt.parse("""{"action":"type","index":3,"text":"   "}"""))

        // Unknown keys, unknown action, legacy JSON bounds, and note sanitization.
        assertEquals(
            RouterPick.Tap(2, "OK"),
            NpuAgentPrompt.parse("""{"action":"tap","index":2,"label":"OK","extra":123}"""),
        )
        assertEquals(RouterPick.Look, NpuAgentPrompt.parse("""{"action":"install_apk"}"""))
        assertEquals(RouterPick.Back, NpuAgentPrompt.parse("Sure!\n```json\n{\"action\":\"back\"}\n```\nDone."))
        assertEquals(RouterPick.Tap(80), NpuAgentPrompt.parse("""{"tap":80}"""))
        for (bad in listOf("0", "-1", "81", "\"bad\"")) {
            assertEquals(RouterPick.Look, NpuAgentPrompt.parse("""{"tap":$bad}"""))
        }
        assertEquals(RouterPick.Type(null, "hi", false), NpuAgentPrompt.parse("""{"type":81,"text":"hi"}"""))

        val withNote = NpuAgentPrompt.parseWithNote("""{"action":"tap","index":1,"note":"  line1\n  line2  "}""")
        assertEquals("line1 line2", withNote.note)
        assertNull(NpuAgentPrompt.parseWithNote("""{"action":"tap","index":2,"note":"   "}""").note)
        assertEquals(
            "a".repeat(NpuAgentPrompt.MAX_NOTE_CHARS),
            NpuAgentPrompt.parseWithNote("""{"action":"tap","index":1,"note":"${"a".repeat(100)}"}""").note,
        )
    }

    @Test fun visionNormalizeExtractionRejectsInvalidIndicesAndFallsBackToCoords() {
        val marks = listOf(
            UiNode(text = "Search", bounds = NormalizedRect(100, 100, 300, 200), clickable = true),
        )
        val prompt = "Task: Tap Search"
        for (bad in listOf("0", "-2", "99", "\"abc\"")) {
            assertNull(
                "Expected null for index=$bad without valid coords",
                LiteRtVisionEngine.normalizeExtraction("""{"index":$bad}""", prompt, marks),
            )
        }
        val fallback = JSONObject(
            LiteRtVisionEngine.normalizeExtraction("""{"index":99,"x":400,"y":500,"target":"Fallback"}""", prompt, marks)!!,
        )
        assertEquals("tap", fallback.getString("action"))
        assertEquals(400, fallback.getInt("x"))
        assertEquals(500, fallback.getInt("y"))
        assertEquals("Fallback", fallback.getString("label"))
        assertFalse(fallback.has("index"))

        val resolved = JSONObject(
            LiteRtVisionEngine.normalizeExtraction("""{"index":1,"x":1,"y":1,"target":"wrong"}""", prompt, marks)!!,
        )
        assertEquals("tap", resolved.getString("action"))
        assertEquals(200, resolved.getInt("x"))
        assertEquals(150, resolved.getInt("y"))
        assertEquals("Search", resolved.getString("label"))
        assertEquals(1, resolved.getInt("index"))
    }

    // ---- CommandParser, AsrNormalizer, VerbCarryOver edge cases ----

    @Test fun commandParserHandlesEmptyPunctuationPolitePrefixesAndCasing() {
        assertNull(CommandParser.parse(""))
        assertNull(CommandParser.parse("   \t\n  "))
        assertNull(CommandParser.parse("..."))
        assertNull(CommandParser.parse("?!;"))
        assertNull(CommandParser.parse("a".repeat(161)))

        assertEquals("wi-fi settings", CommandParser.normalize("  Wi-Fi   SETTINGS!!! "))
        assertEquals("what's the time", CommandParser.normalize("What's   the time?:;"))

        assertEquals("open Spotify", CommandParser.stripPolitePrefix("Could you please just open Spotify"))
        assertEquals("go back", CommandParser.stripPolitePrefix("you can would you go back"))
        assertEquals("please", CommandParser.stripPolitePrefix("please"))
        assertNull(CommandParser.parse("please"))
        assertEquals(InstantCommand.GoBack, CommandParser.parse("Could you please just go back!!!"))
        assertEquals(InstantCommand.OpenApp("spotify"), CommandParser.parse("  Open   SPOTIFY??? "))
    }

    @Test fun commandParserBlocksNonAppTargetsMultiClausesAndAmbiguousContacts() {
        for (phrase in listOf(
            "open it",
            "open this one",
            "open that video",
            "open those items",
            "open 1st",
            "open next",
            "open prev",
            "open the first result",
            "open second photo",
            "launch 3rd tweet",
        )) {
            assertNull("Expected null for non-app target: $phrase", CommandParser.parse(phrase))
        }

        // Multi-clause / multi-step connectors escalate instead of firing partially.
        assertNull(CommandParser.parse("open spotify and play jazz"))
        assertNull(CommandParser.parse("call Mom then text Dad"))
        assertNull(CommandParser.parse("navigate to the airport and grab coffee"))

        val contacts = ContactIndex(
            listOf(
                ContactRecord("Alex Chen", number = "555-0101", email = "alex.chen@example.com"),
                ContactRecord("Alex Rivera", number = "555-0102", email = "alex.rivera@example.com"),
            ),
        )
        assertNull(CommandParser.parse("text Alex saying hi", contacts = contacts))
        assertEquals(
            InstantCommand.SmsDraft("alex chen", "hi"),
            CommandParser.parse("text Alex Chen saying hi", contacts = contacts),
        )
        assertNull(contacts.phone("alex"))
        assertNull(contacts.email("alex"))
        assertNull(
            FastIntentRegistry.buildIntentSpec(
                InstantCommand.EmailDraft("alex", "lunch", ""),
                contacts = contacts,
            ),
        )

        val stored = StoredIntent(
            id = 1L,
            trigger = "open camera",
            aliases = listOf("launch cam"),
            action = "android.intent.action.VIEW",
            dataUri = "https://example.com/cam",
        )
        assertEquals(
            InstantCommand.StoredIntentMatch(stored),
            CommandParser.parse("Could you please open camera!", storedIntents = listOf(stored)),
        )
    }

    @Test fun commandParserChecksNumberBoundsAndDurationMath() {
        assertEquals(InstantCommand.SetVolumePercent(0), CommandParser.parse("SET VOLUME TO 0%"))
        assertEquals(InstantCommand.SetVolumePercent(100), CommandParser.parse("set volume to 100"))
        assertNull(CommandParser.parse("set volume to 101%"))

        assertEquals(InstantCommand.SetTimer(90, "Timer"), CommandParser.parse("SET A TIMER FOR 1.5 MINUTES"))
        assertNull(CommandParser.parse("set a 0 second timer"))
        assertNull(CommandParser.parse("set a timer for 25 hours"))

        assertEquals(5400, CommandParser.durationSeconds(1.5, "hours"))
        assertEquals(150, CommandParser.durationSeconds(2.5, "min"))
        assertEquals(1, CommandParser.durationSeconds(0.6, "s"))

        assertEquals(InstantCommand.SetAlarm(0, 0), CommandParser.parse("SET AN ALARM FOR 12:00 AM"))
        assertEquals(InstantCommand.SetAlarm(12, 0), CommandParser.parse("set an alarm for 12:00 pm"))
        assertNull(CommandParser.parse("set an alarm for 25:00"))
        assertNull(CommandParser.parse("set an alarm for 7:60 am"))
    }

    @Test fun asrNormalizerRepairsScopedGlitchesWithoutOverfiring() {
        assertEquals("", AsrNormalizer.normalize("", null))
        assertEquals("", AsrNormalizer.normalize("   ", "com.twitter.android"))
        assertEquals("tap Send", AsrNormalizer.normalize("tab Send", null))
        assertEquals("tab bar", AsrNormalizer.normalize("tab bar", null))
        assertEquals("open the first tweet", AsrNormalizer.normalize("hoping the first tweet", null))
        assertEquals("hoping for rain", AsrNormalizer.normalize("hoping for rain", null))

        assertEquals("open that tweet", AsrNormalizer.normalize("open that to it", null))
        assertEquals("open that tweet", AsrNormalizer.normalize("open that to it", "com.twitter.android"))
        assertEquals("open that to it", AsrNormalizer.normalize("open that to it", "com.android.settings"))

        assertEquals("tap ok", AsrNormalizer.normalize("tap on okay", null))
        assertEquals("select ok", AsrNormalizer.normalize("select okay", null))

        assertEquals("like that tweet", AsrNormalizer.normalize("like that wait", "com.twitter.android"))
        assertEquals("like that wait", AsrNormalizer.normalize("like that wait", "com.google.android.apps.maps"))

        assertEquals("show photos", AsrNormalizer.normalize("so photos", "com.google.android.GoogleCamera"))
        assertEquals("so photos", AsrNormalizer.normalize("so photos", "com.android.chrome"))
    }

    @Test fun verbCarryOverEnforcesPhrasePackageAndWindowBoundaries() {
        assertTrue(VerbCarryOver.isCarryOverPhrase("this one as well"))
        assertTrue(VerbCarryOver.isCarryOverPhrase("and that one too"))
        assertTrue(VerbCarryOver.isCarryOverPhrase("same thing"))
        assertTrue(VerbCarryOver.isCarryOverPhrase("Do it again!"))
        assertTrue(VerbCarryOver.isCarryOverPhrase("repeat that"))
        assertFalse(VerbCarryOver.isCarryOverPhrase("scroll down"))

        assertEquals("delete", VerbCarryOver.extractVerb("Please delete this"))
        assertEquals("bookmark", VerbCarryOver.extractVerb("Could you bookmark that"))
        assertNull(VerbCarryOver.extractVerb("scroll down"))

        assertEquals(
            "like this one",
            VerbCarryOver.resolve("this one too", "LIKE", "com.twitter.android", "com.twitter.android", 0L),
        )
        assertEquals(
            "like this one",
            VerbCarryOver.resolve("do it again", "like", "com.twitter.android", "com.twitter.android", VerbCarryOver.WINDOW_MS),
        )
        assertNull(
            VerbCarryOver.resolve("do it again", "like", "com.twitter.android", "com.twitter.android", -1L),
        )
        assertNull(
            VerbCarryOver.resolve("do it again", "like", "com.twitter.android", "com.twitter.android", VerbCarryOver.WINDOW_MS + 1L),
        )
        assertNull(
            VerbCarryOver.resolve("do it again", "like", "com.twitter.android", "com.android.settings", 100L),
        )
        assertNull(
            VerbCarryOver.resolve("do it again", "like", "", "", 100L),
        )
        assertNull(
            VerbCarryOver.resolve("do it again", "   ", "com.twitter.android", "com.twitter.android", 100L),
        )
        assertNull(
            VerbCarryOver.resolve("open settings", "like", "com.twitter.android", "com.twitter.android", 100L),
        )
    }
}
